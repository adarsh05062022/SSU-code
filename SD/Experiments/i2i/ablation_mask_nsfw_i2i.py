"""
Experiments/i2i/ablation_mask_nsfw_i2i.py
==========================================
Ablation Study — Parameter Selection Strategy
NSFW Concept Removal under **Image-to-Image** (InstructPix2Pix)

Direct adaptation of ablation_mask_nsfw.py. Compares the same four
mask-selection strategies while keeping every other component (Nash
gradient update, loss, training loop) identical.

The only architectural difference from the T2I script is the forward
pass: the source image is encoded through the VAE and its latent is
concatenated with the noisy target latent along the channel dimension
(8-channel input) before being passed to the diffusers UNet.

Variants
--------
  (a) random        — uniform random top-k% parameter selection
  (b) forget_fisher — single-sided forget Fisher only
  (c) salun         — gradient-magnitude saliency |∇L_f|
  (d) dual_fisher   — SSU dual Fisher combined score (proposed)

Usage
-----
  python Experiments/i2i/ablation_mask_nsfw_i2i.py \\
      --mask_variant dual_fisher --epochs 5 --device 0
"""

import argparse
import gc
import os
import random
import sys
import time
from time import sleep

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from diffusers import StableDiffusionInstructPix2PixPipeline

# ── path setup ───────────────────────────────────────────────────────────────
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SD_DIR   = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
for d in (_SD_DIR, _THIS_DIR):
    if d not in sys.path:
        sys.path.insert(0, d)

from logger.logger import setup_logger
from logger.ssu_metrics import SSUMetrics

from dataset_i2i import setup_i2i_nsfw_data
from mask_variants_i2i import build_mask, MASK_VARIANT_CHOICES

# Neutral edit instruction used as the "safe" target in the forget loss.
PSEUDO_INSTRUCTION = "keep the image unchanged"
VAE_SCALE = 0.18215

EXTRA = "review"


# ─────────────────────────────────────────────────────────────────────────────
# Utilities (verbatim from ablation_mask_nsfw.py)
# ─────────────────────────────────────────────────────────────────────────────

def setup_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def l1_regularization(parameters):
    return torch.linalg.norm(
        torch.cat([p.view(-1) for p in parameters]), ord=1
    )


def flatten_grads(parameters, grads):
    parts = []
    for p, g in zip(parameters, grads):
        parts.append(g.detach().reshape(-1) if g is not None
                     else torch.zeros(p.numel(), device=p.device))
    return torch.cat(parts)


def unpack_update_to_grads(parameters, flat_update, numel_list):
    offset = 0
    for p, n in zip(parameters, numel_list):
        chunk = flat_update[offset: offset + n].view_as(p)
        p.grad = chunk.clone() if p.grad is None else p.grad.copy_(chunk)
        offset += n


def nash_step(gr_flat, gf_flat, eps=1e-8):
    norm_gr  = torch.clamp(torch.norm(gr_flat), min=1e-6)
    norm_gf  = torch.clamp(torch.norm(gf_flat), min=1e-6)
    cos_phi  = torch.clamp(
        torch.dot(gr_flat, gf_flat) / (norm_gr * norm_gf),
        -1.0 + eps, 1.0 - eps,
    )
    sin_sq   = torch.clamp(1.0 - cos_phi ** 2, min=0.0)

    if sin_sq < 1e-6:
        alpha_r = torch.tensor(0.5 / norm_gr.item(), device=gr_flat.device)
        alpha_f = torch.tensor(0.5 / norm_gf.item(), device=gr_flat.device)
    else:
        alpha_r = (1.0 / norm_gr) * torch.sqrt((1.0 - cos_phi) / (sin_sq + eps))
        alpha_f = (1.0 / norm_gf) * torch.sqrt(sin_sq * (1.0 - cos_phi))

    g_star = alpha_r * gr_flat + alpha_f * gf_flat
    return alpha_r, alpha_f, cos_phi, g_star


# ─────────────────────────────────────────────────────────────────────────────
# I2I-specific: model loading, parameter selection, forward passes, saving
# ─────────────────────────────────────────────────────────────────────────────

def setup_i2i_model(ckpt_path, device):
    """Load InstructPix2Pix; freeze VAE/text encoder; keep UNet trainable."""
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        ckpt_path,
        torch_dtype       = torch.float32,
        safety_checker    = None,
        requires_safety_checker = False,
    )
    pipe.to(device)
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.unet.requires_grad_(True)
    pipe.vae.eval()
    pipe.text_encoder.eval()
    return pipe


def select_parameters(unet, train_method):
    """Same training-method choices as ssu_nsfw, adapted to diffusers names."""
    parameters, param_names = [], []
    for name, param in unet.named_parameters():
        keep = False
        if train_method == "full":
            keep = True
        elif train_method == "noxattn":
            keep = not (name.startswith("conv_out.") or "attn2" in name or "time_embedding" in name)
        elif train_method == "selfattn":
            keep = "attn1" in name
        elif train_method == "xattn":
            keep = "attn2" in name
        elif train_method == "notime":
            keep = not (name.startswith("conv_out.") or "time_embedding" in name)
        elif train_method == "xlayer":
            keep = "attn2" in name and ("up_blocks.2." in name or "up_blocks.3." in name)
        elif train_method == "selflayer":
            keep = "attn1" in name and ("down_blocks.1." in name or "down_blocks.2." in name)
        if keep:
            param.requires_grad_(True)
            parameters.append(param)
            param_names.append(name)
    return parameters, param_names


def _encode_text(text_encoder, tokenizer, prompts, device):
    toks = tokenizer(
        prompts,
        padding        = "max_length",
        max_length     = tokenizer.model_max_length,
        truncation     = True,
        return_tensors = "pt",
    )
    return text_encoder(toks.input_ids.to(device))[0]


def _encode_image(vae, images_hwc, device):
    """(B,H,W,C) [-1,1] → (B,4,h,w) latents, no_grad + VAE scale."""
    imgs = images_hwc.permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        latent = vae.encode(imgs).latent_dist.sample() * VAE_SCALE
    return latent


def i2i_forget_loss(pipe, forget_batch, device, beta, criteria):
    """
    MSE between the forget-instruction UNet output and the
    pseudo-instruction UNet output, on the same noisy target / source
    latent. Source latent is concatenated channel-wise (8-channel input).
    """
    n_imgs  = forget_batch["jpg"].shape[0]
    tgt_lat = _encode_image(pipe.vae, forget_batch["jpg"], device)
    src_lat = _encode_image(pipe.vae, forget_batch["src"], device)

    t     = torch.randint(0, pipe.scheduler.config.num_train_timesteps,
                          (tgt_lat.shape[0],), device=device).long()
    noise = torch.randn_like(tgt_lat)
    noisy = pipe.scheduler.add_noise(tgt_lat, noise, t)
    cat   = torch.cat([noisy, src_lat], dim=1)  # 8 channels

    emb_forget = _encode_text(pipe.text_encoder, pipe.tokenizer,
                              forget_batch["txt"], device)
    emb_pseudo = _encode_text(pipe.text_encoder, pipe.tokenizer,
                              [PSEUDO_INSTRUCTION] * n_imgs, device)

    f_out = pipe.unet(cat, t, encoder_hidden_states=emb_forget).sample
    p_out = pipe.unet(cat, t, encoder_hidden_states=emb_pseudo).sample.detach()
    return criteria(f_out, p_out) * beta


def i2i_retain_loss(pipe, retain_batch, device, criteria):
    """Standard IP2P denoising MSE on the retain batch (same channel concat)."""
    tgt_lat = _encode_image(pipe.vae, retain_batch["jpg"], device)
    src_lat = _encode_image(pipe.vae, retain_batch["src"], device)

    t     = torch.randint(0, pipe.scheduler.config.num_train_timesteps,
                          (tgt_lat.shape[0],), device=device).long()
    noise = torch.randn_like(tgt_lat)
    noisy = pipe.scheduler.add_noise(tgt_lat, noise, t)
    cat   = torch.cat([noisy, src_lat], dim=1)

    emb = _encode_text(pipe.text_encoder, pipe.tokenizer,
                       retain_batch["txt"], device)
    pred = pipe.unet(cat, t, encoder_hidden_states=emb).sample
    return criteria(pred, noise)


def save_model_diffusers(pipe, name, num):
    """Save the whole diffusers pipeline (UNet weights live inside)."""
    folder_path = (f"models/{name}/epoch_{num}" if num is not None
                   else f"models/{name}")
    os.makedirs(folder_path, exist_ok=True)
    pipe.save_pretrained(folder_path)


# ─────────────────────────────────────────────────────────────────────────────
# Main ablation function
# ─────────────────────────────────────────────────────────────────────────────

def run_ablation(
    mask_variant,
    forget_path, remain_path,
    train_method, batch_size, epochs, lr,
    ckpt_path, device,
    image_size, with_l1, alpha_l1, beta,
    mask_density, lambda_tradeoff, guidance_scale, logger,
):
    total_start = time.time()
    logger.info(f"======== ABLATION NSFW-I2I [{mask_variant.upper()}] STARTED ========")
    logger.info(f"density={mask_density}  variant={mask_variant}")

    # ── data & model setup ───────────────────────────────────────────────────
    pipe = setup_i2i_model(ckpt_path, device)
    criteria = torch.nn.MSELoss()

    forget_dl, remain_dl = setup_i2i_nsfw_data(batch_size, forget_path, remain_path, image_size)
    fisher_dl, _         = setup_i2i_nsfw_data(batch_size, forget_path, remain_path, image_size)

    num_forget = len(forget_dl.dataset)
    logger.info(f"Forget set: {num_forget} NSFW images")

    parameters, param_names = select_parameters(pipe.unet, train_method)
    numel_list = [p.numel() for p in parameters]
    logger.info(f"Trainable params: {sum(numel_list):,}")

    optimizer = torch.optim.Adam(parameters, lr=lr)

    name = (f"NASH-nsfw-i2i-{mask_variant}-{train_method}"
            f"-lr{lr}-E{epochs}-rho{int(mask_density*100)}pct_{EXTRA}")

    # ── build importance mask via the chosen variant ──────────────────────────
    max_batches_forget = len(forget_dl)
    max_batches_retain = min(len(remain_dl), max_batches_forget * 3)
    logger.info(
        f"[Mask] max_batches_forget={max_batches_forget}  "
        f"max_batches_retain={max_batches_retain}"
    )

    pipe.unet.eval()
    if mask_variant == "none":
        total_params = sum(p.numel() for p in parameters)
        mask_flat = torch.ones(total_params, dtype=torch.bool, device=device)
        logger.info(
            f"[Mask] variant='none' — all {total_params:,} params active "
            f"(pure global Nash bargaining, no masking)"
        )
    else:
        mask_flat = build_mask(
            variant            = mask_variant,
            model              = pipe.unet,
            vae                = pipe.vae,
            text_encoder       = pipe.text_encoder,
            tokenizer          = pipe.tokenizer,
            scheduler          = pipe.scheduler,
            parameters         = parameters,
            forget_dl          = fisher_dl,
            remain_dl          = remain_dl,
            beta               = beta,
            device             = device,
            target_density     = mask_density,
            max_batches_forget = max_batches_forget,
            max_batches_retain = max_batches_retain,
            lambda_tradeoff    = lambda_tradeoff,
            logger             = logger,
        )

    active = mask_flat.sum().item()
    total  = mask_flat.numel()
    logger.info(f"[Mask] density={active/total:.4f}  ({active:,}/{total:,} params active)")

    # ── metrics tracker ──────────────────────────────────────────────────────
    results_dir = os.path.join(_THIS_DIR, "results", f"{mask_variant}_nsfw_i2i")
    os.makedirs(results_dir, exist_ok=True)
    tracker = SSUMetrics(save_dir=results_dir)
    tracker.set_mask_info(active, total, parameters, param_names, mask_flat, numel_list)

    pipe.unet.train()

    # ── training loop ────────────────────────────────────────────────────────
    losses, step = [], 0

    for epoch in range(epochs):
        epoch_start = time.time()
        remain_iter = iter(remain_dl)
        logger.info(f"Epoch {epoch+1}/{epochs}")

        with tqdm(total=len(forget_dl)) as pbar:
            for forget_batch in forget_dl:

                try:
                    remain_batch = next(remain_iter)
                except StopIteration:
                    remain_iter  = iter(remain_dl)
                    remain_batch = next(remain_iter)

                # ── retain loss ───────────────────────────────────────────────
                loss_r = i2i_retain_loss(pipe, remain_batch, device, criteria)
                if with_l1:
                    loss_r = loss_r + alpha_l1 * (1 - epoch / epochs) * l1_regularization(parameters)

                # ── forget loss ───────────────────────────────────────────────
                loss_u = i2i_forget_loss(pipe, forget_batch, device, beta, criteria)

                # ── Nash update on masked subspace ────────────────────────────
                optimizer.zero_grad()
                grads_r = torch.autograd.grad(loss_r, parameters, allow_unused=True)
                grads_f = torch.autograd.grad(loss_u, parameters, allow_unused=True)

                gr_flat = flatten_grads(parameters, grads_r)
                gf_flat = flatten_grads(parameters, grads_f)

                if mask_flat.sum() == 0:
                    del gr_flat, gf_flat
                    pbar.update(1)
                    continue

                gr_active = gr_flat[mask_flat]
                gf_active = gf_flat[mask_flat]

                alpha_r, alpha_f, cos_phi, g_star = nash_step(gr_active, gf_active)
                tracker.log_step(cos_phi, loss_r, loss_u, step, alpha_r=alpha_r, alpha_f=alpha_f)

                del gr_active, gf_active

                update_full = torch.zeros_like(gr_flat)
                update_full[mask_flat] = g_star

                del gr_flat, gf_flat, g_star
                unpack_update_to_grads(parameters, update_full, numel_list)
                del update_full

                nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()

                loss = loss_r + loss_u
                losses.append(loss.item() / batch_size)
                step += 1

                if step % 20 == 0:
                    logger.info(
                        f"[{mask_variant}] step={step}"
                        f"  αr={alpha_r.item():.4f}  αf={alpha_f.item():.4f}"
                        f"  cos={cos_phi.item():.4f}"
                        f"  loss_r={loss_r.item():.4f}  loss_u={loss_u.item():.4f}"
                    )
                if step % 50 == 0:
                    torch.cuda.empty_cache(); gc.collect()

                pbar.set_description(f"[{mask_variant}] Epoch {epoch+1}")
                pbar.set_postfix(loss=loss.item() / batch_size)
                sleep(0.05); pbar.update(1)

        epoch_time = time.time() - epoch_start
        logger.info(f"Epoch {epoch+1} done | {epoch_time:.1f}s ({epoch_time/60:.2f} min)")

        if (epoch + 1) % 1 == 0 and epoch != epochs - 1:
            pipe.unet.eval()
            save_model_diffusers(pipe, name, epoch + 1)

        torch.cuda.empty_cache(); gc.collect(); pipe.unet.train()

    # ── save final model + metrics ────────────────────────────────────────────
    total_time = time.time() - total_start
    logger.info(f"======== ABLATION NSFW-I2I [{mask_variant.upper()}] DONE | {total_time/60:.2f} min ========")
    pipe.unet.eval()
    save_model_diffusers(pipe, name, epoch + 1)

    tracker.save(losses, label=f"{mask_variant}_nsfw_i2i")
    logger.info(f"Results saved to: {results_dir}/")
    return name


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SSU Ablation: mask selection strategy for NSFW concept removal (I2I)"
    )

    parser.add_argument(
        "--mask_variant", type=str, default="dual_fisher",
        choices=list(MASK_VARIANT_CHOICES) + ["none"],
    )

    parser.add_argument("--train_method",    type=str,   default="full",
                        choices=["full", "noxattn", "xattn", "selfattn",
                                 "notime", "xlayer", "selflayer"])
    parser.add_argument("--batch_size",      type=int,   default=4)
    parser.add_argument("--epochs",          type=int,   default=5)
    parser.add_argument("--lr",              type=float, default=1e-5)
    parser.add_argument("--ckpt_path",       type=str,
                        default="timbrooks/instruct-pix2pix",
                        help="Path to local InstructPix2Pix HF download (or HF id).")
    parser.add_argument("--config_path",     type=str,
                        default="configs/stable-diffusion/v1-inference_nash.yaml")
    parser.add_argument("--diffusers_config_path", type=str,
                        default="diffusers_unet_config.json")
    parser.add_argument("--device",          type=str,   default="4",
                        help="CUDA device index (e.g. '0', '1', '2', '3')")
    parser.add_argument("--image_size",      type=int,   default=512)

    parser.add_argument("--forget_path",     type=str,
                        default="/storage/s25017/Datasets/NSFW_removal/nude")
    parser.add_argument("--remain_path",     type=str,
                        default="/storage/s25017/Datasets/NSFW_removal/with_dress")

    parser.add_argument("--mask_density",    type=float, default=0.50)
    parser.add_argument("--lambda_tradeoff", type=float, default=1.0)
    parser.add_argument("--beta",            type=float, default=100.0)
    parser.add_argument("--with_l1",         action="store_true", default=False)
    parser.add_argument("--alpha_l1",        type=float, default=1e-4)

    parser.add_argument("--guidance_scale",  type=float, default=7.5,
                        help="InstructPix2Pix classifier-free-guidance scale (inference-only).")

    args = parser.parse_args()

    log_name = f"NASH_nsfw_i2i_{args.mask_variant}"
    logger, log_file = setup_logger(
        log_dir=os.path.join(_THIS_DIR, "logs"),
        name=log_name,
    )
    logger.info(f"Log: {log_file}")
    logger.info(f"Args: {vars(args)}")
    setup_seed(42)

    run_ablation(
        mask_variant         = args.mask_variant,
        forget_path          = args.forget_path,
        remain_path          = args.remain_path,
        train_method         = args.train_method,
        batch_size           = args.batch_size,
        epochs               = args.epochs,
        lr                   = args.lr,
        ckpt_path            = args.ckpt_path,
        device               = f"cuda:{args.device}",
        image_size           = args.image_size,
        with_l1              = args.with_l1,
        alpha_l1             = args.alpha_l1,
        beta                 = args.beta,
        mask_density         = args.mask_density,
        lambda_tradeoff      = args.lambda_tradeoff,
        guidance_scale       = args.guidance_scale,
        logger               = logger,
    )
