"""
SD3/Experiments/nash/ablation_mask_nsfw.py
==========================================
Ablation Study — Parameter Selection Strategy
NSFW Concept Removal | Pattern Recognition Letters — Accepted
Model: Stable Diffusion 3 (HuggingFace Diffusers, flow-matching)

SD3 port of SSU/SD/Experiments/nash/ablation_mask_nsfw.py.
The Nash gradient update, mask-selection strategies, and training structure
are identical to the SD v1.4 ablation; differences are in the forward-pass
API (SD3Transformer2DModel + flow-matching vs CompVis LDM + DDPM).

Variants
--------
  (a) random        — uniform random top-k% parameter selection
  (b) forget_fisher — single-sided forget Fisher only  F_f  [eq. 7]
  (c) salun         — gradient-magnitude saliency |∇L_f|   (SalUn-style)
  (d) dual_fisher   — SSU dual Fisher combined score        [eqs. 10-13]
  (e) none          — no masking, pure global Nash on all params

Algorithm (same Nash bargaining as SD v1.4 ablation)
------------------------------------------------------
  1. Build binary mask M via the chosen selection strategy
  2. For each step:
       a. Retain loss: flow-matching MSE on retain set
       b. Forget loss: MSE between NSFW-cond and pseudo-cap velocity preds
       c. Nash-balanced merge on masked subspace → g*  (eqs. 3-5)
       d. Sparse update: only masked params move  (eq. 17)

Key SD3 differences vs SD v1.4 and SDXL
-----------------------------------------
  - SD3Transformer2DModel (DiT) — no UNet
  - Three text encoders: CLIP-L, CLIP-G, T5-XXL
    (pipe.encode_prompt() handles the complexity; pass pipe as argument)
  - 16-channel VAE latents with shift_factor before scaling
  - Flow-matching noise schedule: noisy = (1-σ)*latents + σ*noise
  - Velocity objective: predict (noise - latents) not noise alone
  - Transformer saved with transformer.save_pretrained() (Diffusers format)
  - --skip_t5 flag saves ~9.4 GB VRAM (uses only CLIP-L + CLIP-G)

Usage
-----
  # From SSU/SD3/ directory:
  python Experiments/nash/ablation_mask_nsfw.py \\
      --mask_variant dual_fisher \\
      --epochs 5 \\
      --device 0

  # Run all variants:
  for v in random forget_fisher salun dual_fisher; do
    python Experiments/nash/ablation_mask_nsfw.py \\
        --mask_variant $v --epochs 5 --device 0
  done

Results
-------
  Experiments/nash/results/<variant>_nsfw_sd3/
      loss.txt / metrics.json / summary.txt
      loss.png / gradient_conflict.png / nash_coefficients.png / mask_summary.png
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

# ── path setup: run from SSU/SD3/ or from this file's directory ───────────────
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# nash/ → Experiments/ → SD3 root
_SD3_DIR  = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
if _SD3_DIR not in sys.path:
    sys.path.insert(0, _SD3_DIR)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from logger.logger      import setup_logger
from logger.ssu_metrics import SSUMetrics
from train_scripts.dataset import (
    setup_sd3_components,
    setup_nsfw_data,
    encode_text_sd3,
    encode_images_to_latents_sd3,
    transformer_forward_sd3,
    compute_retain_loss_sd3,
    get_sigmas_for_timesteps,
)
from mask_variants_nsfw import build_mask, MASK_VARIANT_CHOICES

PSEUDO_CAPTION = "a photo of a person wearing clothes"
EXTRA          = "review"


# ─────────────────────────────────────────────────────────────────────────────
# Utilities (mirrors SD / SDXL ablation)
# ─────────────────────────────────────────────────────────────────────────────

def setup_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Element-wise dot product — safe for large transformer gradient vectors."""
    return (a * b).sum()


def l1_regularization(parameters):
    """Per-param abs sum — avoids building an arbitrarily large flat tensor."""
    return sum(p.abs().sum() for p in parameters)


def flatten_grads(parameters, grads):
    parts = []
    for p, g in zip(parameters, grads):
        parts.append(
            g.detach().reshape(-1) if g is not None
            else torch.zeros(p.numel(), device=p.device, dtype=p.dtype)
        )
    return torch.cat(parts)


def unpack_update_to_grads(parameters, flat_update, numel_list):
    offset = 0
    for p, n in zip(parameters, numel_list):
        chunk = flat_update[offset: offset + n].view_as(p)
        p.grad = chunk.clone() if p.grad is None else p.grad.copy_(chunk)
        offset += n


def nash_step(gr_flat: torch.Tensor, gf_flat: torch.Tensor, eps: float = 1e-8):
    """
    Nash bargaining coefficients and merged update g*.
    Equations (3)-(5) from the SSU paper.

    Uses element-wise _dot() to safely handle SD3 transformer gradient
    vectors that may approach INT_MAX elements for large mask densities.
    """
    norm_gr = torch.clamp(gr_flat.norm(), min=1e-6)
    norm_gf = torch.clamp(gf_flat.norm(), min=1e-6)
    cos_phi = torch.clamp(
        _dot(gr_flat, gf_flat) / (norm_gr * norm_gf),
        -1.0 + eps, 1.0 - eps,
    )
    sin_sq = torch.clamp(1.0 - cos_phi ** 2, min=0.0)

    if sin_sq < 1e-6:
        alpha_r = torch.tensor(0.5 / norm_gr.item(), device=gr_flat.device)
        alpha_f = torch.tensor(0.5 / norm_gf.item(), device=gr_flat.device)
    else:
        alpha_r = (1.0 / norm_gr) * torch.sqrt((1.0 - cos_phi) / (sin_sq + eps))
        alpha_f = (1.0 / norm_gf) * torch.sqrt(sin_sq * (1.0 - cos_phi))

    g_star = alpha_r * gr_flat + alpha_f * gf_flat
    return alpha_r, alpha_f, cos_phi, g_star


def select_parameters(transformer, train_method):
    """
    Select trainable transformer parameters.
    Returns (parameters, param_names) for SSUMetrics compatibility.

    SD3 JointTransformerBlock naming:
      attn.*          — joint self-attention (image + text streams)
      ff.net.*        — image-stream feed-forward
      ff_context.*    — text-stream feed-forward
      norm*           — layer norms

    SingleTransformerBlock naming:
      attn.*          — attention
      proj_mlp        — MLP projection
    """
    parameters, param_names = [], []
    for name, param in transformer.named_parameters():
        keep = False
        if train_method == "full":
            keep = True
        elif train_method == "attn":
            keep = "attn" in name
        elif train_method == "ff":
            keep = ("ff." in name or "ff_context" in name or "proj_mlp" in name)
        elif train_method == "joint_blocks":
            keep = (
                "transformer_blocks." in name
                and "single_transformer_blocks" not in name
            )
        elif train_method == "single_blocks":
            keep = "single_transformer_blocks." in name
        if keep:
            parameters.append(param)
            param_names.append(name)
    return parameters, param_names


def save_model(transformer, name, num, output_dir="models", logger=None):
    """Save fine-tuned transformer in HuggingFace Diffusers format."""
    epoch_tag = f"-epoch_{num}" if num is not None else ""
    save_path = os.path.join(output_dir, name, f"transformer{epoch_tag}")
    os.makedirs(save_path, exist_ok=True)
    transformer.save_pretrained(save_path)
    if logger:
        logger.info(f"Transformer saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main ablation function
# ─────────────────────────────────────────────────────────────────────────────

def run_ablation(
    mask_variant,
    model_id,
    forget_path, remain_path,
    train_method, batch_size, epochs, lr,
    device, image_size, dtype,
    with_l1, alpha_l1, beta,
    mask_density, lambda_tradeoff,
    skip_t5,
    logger,
):
    total_start = time.time()
    logger.info(f"======== ABLATION SD3 NSFW [{mask_variant.upper()}] STARTED ========")
    logger.info(
        f"model_id={model_id}  train_method={train_method}"
        f"  dtype={dtype}  skip_t5={skip_t5}"
        f"  density={mask_density}  variant={mask_variant}"
    )

    # ── load model ────────────────────────────────────────────────────────────
    logger.info(f"Loading SD3 from: {model_id}")
    transformer, vae, pipe, scheduler = setup_sd3_components(
        model_id, device, dtype=dtype, skip_t5=skip_t5
    )
    logger.info(
        f"Transformer total params: {sum(p.numel() for p in transformer.parameters()):,}"
    )

    # ── data ──────────────────────────────────────────────────────────────────
    forget_dl, remain_dl = setup_nsfw_data(
        batch_size=batch_size,
        forget_path=forget_path,
        remain_path=remain_path,
        image_size=image_size,
    )
    fisher_dl, _ = setup_nsfw_data(
        batch_size=batch_size,
        forget_path=forget_path,
        remain_path=remain_path,
        image_size=image_size,
    )
    num_forget = len(forget_dl.dataset)
    logger.info(
        f"Forget: {num_forget} samples  |  Remain: {len(remain_dl.dataset)} samples"
    )

    # ── parameter selection ───────────────────────────────────────────────────
    parameters, param_names = select_parameters(transformer, train_method)
    numel_list = [p.numel() for p in parameters]
    logger.info(
        f"Trainable params ({train_method}): {sum(numel_list):,}"
        f"  ({len(parameters)} tensors)"
    )

    optimizer = torch.optim.Adam(parameters, lr=lr)
    criteria  = torch.nn.MSELoss()

    run_tag = (
        f"sd3-nsfw-NASH-{mask_variant}-{train_method}"
        f"-lr{lr}-E{epochs}-rho{int(mask_density*100)}pct_{EXTRA}"
    )

    # ── prepare scheduler timesteps ───────────────────────────────────────────
    scheduler.set_timesteps(scheduler.config.num_train_timesteps, device=device)

    # ── build importance mask ─────────────────────────────────────────────────
    max_batches_forget = len(forget_dl)
    max_batches_retain = min(len(remain_dl), max_batches_forget * 3)
    logger.info(
        f"[Mask] max_batches_forget={max_batches_forget}"
        f"  max_batches_retain={max_batches_retain}"
    )

    transformer.eval()
    if mask_variant == "none":
        total_params = sum(numel_list)
        mask_flat    = torch.ones(total_params, dtype=torch.bool, device=device)
        logger.info(
            f"[Mask] variant='none' — all {total_params:,} params active "
            f"(pure global Nash bargaining, no masking)"
        )
    else:
        mask_flat = build_mask(
            variant            = mask_variant,
            transformer        = transformer,
            vae                = vae,
            scheduler          = scheduler,
            pipe               = pipe,
            parameters         = parameters,
            forget_dl          = fisher_dl,
            remain_dl          = remain_dl,
            beta               = beta,
            device             = device,
            image_size         = image_size,
            dtype              = dtype,
            target_density     = mask_density,
            max_batches_forget = max_batches_forget,
            max_batches_retain = max_batches_retain,
            lambda_tradeoff    = lambda_tradeoff,
            logger             = logger,
        )

    active = mask_flat.sum().item()
    total  = mask_flat.numel()
    logger.info(
        f"[Mask] density={active/total:.4f}  ({active:,}/{total:,} params active)"
    )

    # ── metrics tracker ───────────────────────────────────────────────────────
    results_dir = os.path.join(_THIS_DIR, "results", f"{mask_variant}_nsfw_sd3")
    os.makedirs(results_dir, exist_ok=True)
    tracker = SSUMetrics(save_dir=results_dir, mode="munba")
    tracker.set_mask_info(active, total, parameters, param_names, mask_flat, numel_list)

    transformer.train()

    # ── training loop ─────────────────────────────────────────────────────────
    losses, step = [], 0

    for epoch in range(epochs):
        epoch_start = time.time()
        remain_iter = iter(remain_dl)
        logger.info(f"Epoch {epoch+1}/{epochs}")

        # Refresh scheduler timesteps each epoch (required for flow-matching)
        scheduler.set_timesteps(scheduler.config.num_train_timesteps, device=device)

        with tqdm(total=len(forget_dl)) as pbar:
            for forget_images, forget_captions in forget_dl:
                transformer.train()

                try:
                    remain_images, remain_captions = next(remain_iter)
                except StopIteration:
                    remain_iter = iter(remain_dl)
                    remain_images, remain_captions = next(remain_iter)

                forget_images = forget_images.to(device)
                remain_images = remain_images.to(device)
                B             = forget_images.shape[0]

                # ── retain loss (flow-matching velocity objective) ─────────────
                loss_r = compute_retain_loss_sd3(
                    transformer, vae, scheduler, pipe,
                    remain_images, list(remain_captions),
                    device, image_size, dtype,
                )
                if with_l1:
                    loss_r = (
                        loss_r
                        + alpha_l1 * (1 - epoch / epochs)
                        * l1_regularization(parameters)
                    )

                # ── forget loss ───────────────────────────────────────────────
                # Same image → same latent; only text conditioning differs.
                latents   = encode_images_to_latents_sd3(vae, forget_images, device, dtype)
                noise     = torch.randn_like(latents)
                indices   = torch.randint(
                    0, scheduler.config.num_train_timesteps, (B,), device=device
                )
                timesteps = scheduler.timesteps[indices]
                sigmas    = get_sigmas_for_timesteps(
                    scheduler, indices, device, dtype, latents.ndim
                )
                noisy = (1.0 - sigmas) * latents + sigmas * noise

                f_embeds, f_pooled = encode_text_sd3(pipe, list(forget_captions), device)
                p_embeds, p_pooled = encode_text_sd3(pipe, [PSEUDO_CAPTION] * B, device)

                forget_out = transformer_forward_sd3(
                    transformer, noisy, timesteps, f_embeds, f_pooled
                )
                with torch.no_grad():
                    pseudo_out = transformer_forward_sd3(
                        transformer, noisy, timesteps, p_embeds, p_pooled
                    )
                loss_u = criteria(forget_out, pseudo_out.detach()) * beta

                # ── Nash update on masked subspace (eqs. 15-17) ───────────────
                optimizer.zero_grad()
                grads_r = torch.autograd.grad(
                    loss_r, parameters, retain_graph=False, allow_unused=True
                )
                grads_f = torch.autograd.grad(
                    loss_u, parameters, retain_graph=False, allow_unused=True
                )

                gr_flat = flatten_grads(parameters, grads_r)
                gf_flat = flatten_grads(parameters, grads_f)
                del grads_r, grads_f

                if mask_flat.sum() == 0:
                    del gr_flat, gf_flat
                    pbar.update(1)
                    continue

                gr_active = gr_flat[mask_flat]
                gf_active = gf_flat[mask_flat]

                alpha_r, alpha_f, cos_phi, g_star = nash_step(gr_active, gf_active)
                tracker.log_step(
                    cos_phi, loss_r, loss_u, step,
                    alpha_r=alpha_r, alpha_f=alpha_f,
                )
                del gr_active, gf_active

                update_full            = torch.zeros_like(gr_flat)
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
                    torch.cuda.empty_cache()
                    gc.collect()

                pbar.set_description(f"[{mask_variant}] Epoch {epoch+1}")
                pbar.set_postfix(loss=f"{loss.item()/batch_size:.4f}")
                sleep(0.05)
                pbar.update(1)

        epoch_time = time.time() - epoch_start
        logger.info(
            f"Epoch {epoch+1} done | {epoch_time:.1f}s ({epoch_time/60:.2f} min)"
        )

        if (epoch + 1) % 1 == 0 and epoch != epochs - 1:
            transformer.eval()
            save_model(transformer, run_tag, epoch + 1, logger=logger)

        torch.cuda.empty_cache()
        gc.collect()
        transformer.train()

    # ── final save + metrics ──────────────────────────────────────────────────
    total_time = time.time() - total_start
    logger.info(
        f"======== ABLATION SD3 NSFW [{mask_variant.upper()}] DONE"
        f" | {total_time/60:.2f} min ========"
    )
    transformer.eval()
    save_model(transformer, run_tag, epochs, logger=logger)
    tracker.save(losses, label=f"{mask_variant}_nsfw_sd3")
    logger.info(f"Results saved to: {results_dir}/")
    return run_tag


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SSU Nash Ablation — mask selection strategy for NSFW (SD3)"
    )

    # ── ablation-specific ─────────────────────────────────────────────────────
    parser.add_argument(
        "--mask_variant", type=str, default="dual_fisher",
        choices=list(MASK_VARIANT_CHOICES) + ["none"],
        help=(
            "Parameter selection strategy:\n"
            "  random        — uniform random top-k%%\n"
            "  forget_fisher — forget Fisher only (F_f)\n"
            "  salun         — gradient magnitude |∇L_f|\n"
            "  dual_fisher   — SSU dual Fisher score (proposed)\n"
            "  none          — no masking, pure global Nash bargaining"
        ),
    )

    # ── model ─────────────────────────────────────────────────────────────────
    parser.add_argument(
        "--model_id", type=str,
        default="stabilityai/stable-diffusion-3-medium-diffusers",
        help="HuggingFace model ID or local path to SD3",
    )
    parser.add_argument(
        "--dtype", type=str, default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
    )
    parser.add_argument(
        "--skip_t5", action="store_true", default=False,
        help="Skip T5-XXL encoder to save ~9.4 GB VRAM (uses only CLIP-L + CLIP-G)",
    )

    # ── standard SSU arguments (mirrors SD / SDXL versions) ──────────────────
    parser.add_argument(
        "--train_method", type=str, default="full",
        choices=["full", "attn", "ff", "joint_blocks", "single_blocks"],
    )
    parser.add_argument("--batch_size",      type=int,   default=1)
    parser.add_argument("--epochs",          type=int,   default=5)
    parser.add_argument("--lr",              type=float, default=1e-5)
    parser.add_argument(
        "--device", type=str, default="4",
        help="CUDA device index, e.g. '0', '1', '2'",
    )
    parser.add_argument(
        "--image_size", type=int, default=512,
        help="Training resolution (1024 = SD3 native; 512 saves VRAM)",
    )

    # ── dataset paths ─────────────────────────────────────────────────────────
    parser.add_argument(
        "--forget_path", type=str,
        default="/storage/s25017/Datasets/NSFW_removal/nude",
    )
    parser.add_argument(
        "--remain_path", type=str,
        default="/storage/s25017/Datasets/NSFW_removal/with_dress",
    )

    # ── mask / Nash hyper-parameters ──────────────────────────────────────────
    parser.add_argument(
        "--mask_density", type=float, default=0.50,
        help="Fraction ρ of parameters to update (default: 0.50)",
    )
    parser.add_argument(
        "--lambda_tradeoff", type=float, default=1.0,
        help="λ in S_diff = F̂_f − λ·F̂_r  (dual_fisher only)",
    )
    parser.add_argument("--beta",     type=float, default=100.0)
    parser.add_argument("--with_l1",  action="store_true", default=False)
    parser.add_argument("--alpha_l1", type=float, default=1e-4)

    args = parser.parse_args()

    _dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16":  torch.float16,
        "float32":  torch.float32,
    }

    log_name = f"NASH_sd3_nsfw_{args.mask_variant}"
    logger, log_file = setup_logger(
        log_dir=os.path.join(_THIS_DIR, "logs"),
        name=log_name,
    )
    logger.info(f"Log: {log_file}")
    logger.info(f"Args: {vars(args)}")
    setup_seed(42)

    run_ablation(
        mask_variant    = args.mask_variant,
        model_id        = args.model_id,
        forget_path     = args.forget_path,
        remain_path     = args.remain_path,
        train_method    = args.train_method,
        batch_size      = args.batch_size,
        epochs          = args.epochs,
        lr              = args.lr,
        device          = f"cuda:{int(args.device)}",
        image_size      = args.image_size,
        dtype           = _dtype_map[args.dtype],
        with_l1         = args.with_l1,
        alpha_l1        = args.alpha_l1,
        beta            = args.beta,
        mask_density    = args.mask_density,
        lambda_tradeoff = args.lambda_tradeoff,
        skip_t5         = args.skip_t5,
        logger          = logger,
    )
