"""
SSU: Selective Subspace Unlearning — Class-wise Forgetting (Imagenette-10)
==========================================================================
Pattern Recognition Letters — Accepted

Algorithm:
  1. Compute dual empirical Fisher from forget + retain sets  → eqs. (7)-(9)
  2. Score parameters via ratio + difference signals         → eqs. (10)-(13)
  3. Build top-k% binary mask (ρ = 0.10)                    → eq. (14)
  4. Compute Nash-balanced gradient on masked subspace       → eqs. (3)-(5)
  5. Apply sparse parameter update (frozen outside mask)     → eqs. (15)-(17)
"""

import argparse
import gc
import os
import random
import time
from time import sleep

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from logger.logger import setup_logger
from saliency.fisher_mask import compute_dual_importance_mask
from train_scripts.convertModels import savemodelDiffusers
from dataset import setup_forget_data, setup_model, setup_remain_data
from logger.ssu_metrics import SSUMetrics


# ── Utilities ─────────────────────────────────────────────────────────────────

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
    """Flatten all per-parameter gradients into ONE contiguous vector."""
    parts = []
    for p, g in zip(parameters, grads):
        parts.append(g.detach().reshape(-1) if g is not None
                     else torch.zeros(p.numel(), device=p.device))
    return torch.cat(parts)


def unpack_update_to_grads(parameters, flat_update, numel_list):
    """Write a flat update vector back into p.grad."""
    offset = 0
    for p, n in zip(parameters, numel_list):
        chunk = flat_update[offset: offset + n].view_as(p)
        p.grad = chunk.clone() if p.grad is None else p.grad.copy_(chunk)
        offset += n


def nash_step(gr_masked, gf_masked, eps=1e-8):
    """
    Compute Nash bargaining coefficients αr, αf and the merged update g*.

    Equations (3)-(5) from the paper:
        cos φ = (gr·gf) / (‖gr‖·‖gf‖)
        αr = (1/‖gr‖) √((1−cos φ)/(sin²φ + ε))
        αf = (1/‖gf‖) √(sin²φ·(1−cos φ))
    Falls back to equal weighting when gradients are nearly collinear.
    """
    norm_gr  = torch.clamp(torch.norm(gr_masked), min=1e-6)
    norm_gf  = torch.clamp(torch.norm(gf_masked), min=1e-6)
    cos_phi  = torch.clamp(torch.dot(gr_masked, gf_masked) / (norm_gr * norm_gf),
                           -1.0 + eps, 1.0 - eps)
    sin_sq   = torch.clamp(1.0 - cos_phi ** 2, min=0.0)

    if sin_sq < 1e-6:                      # nearly collinear — fallback
        alpha_r = torch.tensor(0.5 / norm_gr.item(), device=gr_masked.device)
        alpha_f = torch.tensor(0.5 / norm_gf.item(), device=gr_masked.device)
    else:
        alpha_r = (1.0 / norm_gr) * torch.sqrt((1.0 - cos_phi) / (sin_sq + eps))
        alpha_f = (1.0 / norm_gf) * torch.sqrt(sin_sq * (1.0 - cos_phi))

    g_star = alpha_r * gr_masked + alpha_f * gf_masked     # eq. (16)
    return alpha_r, alpha_f, cos_phi, g_star


def select_parameters(model, train_method):
    parameters, param_names = [], []
    for name, param in model.model.diffusion_model.named_parameters():
        keep = False
        if train_method == "full":
            keep = True
        elif train_method == "noxattn":
            keep = not (name.startswith("out.") or "attn2" in name or "time_embed" in name)
        elif train_method == "selfattn":
            keep = "attn1" in name
        elif train_method == "xattn":
            keep = "attn2" in name
        elif train_method == "notime":
            keep = not (name.startswith("out.") or "time_embed" in name)
        elif train_method == "xlayer":
            keep = "attn2" in name and ("output_blocks.6." in name or "output_blocks.8." in name)
        elif train_method == "selflayer":
            keep = "attn1" in name and ("input_blocks.4." in name or "input_blocks.7." in name)
        if keep:
            parameters.append(param)
            param_names.append(name)
    return parameters, param_names


# ── Save helpers ──────────────────────────────────────────────────────────────

def save_model(
    model,
    name,
    num,
    compvis_config_file=None,
    diffusers_config_file=None,
    device="cpu",
    save_compvis=True,
    save_diffusers=True,
):
    # SAVE MODEL
    folder_path = f"models/{name}"
    os.makedirs(folder_path, exist_ok=True)
    if num is not None:
        path = f"{folder_path}/{name}-epoch_{num}.pt"
    else:
        path = f"{folder_path}/{name}.pt"
    if save_compvis:
        torch.save(model.state_dict(), path)

    if save_diffusers:
        logger.info("Saving Model in Diffusers Format")
        savemodelDiffusers(
            name, compvis_config_file, diffusers_config_file, device=device, num=num,
        )



# ── Main training ─────────────────────────────────────────────────────────────

def SSU(
    class_to_forget, train_method, batch_size, epochs, lr,
    config_path, ckpt_path, diffusers_config_path, device,
    image_size, with_l1, alpha_l1, beta,
    mask_density, lambda_tradeoff, importance_variant, logger,
):
    total_start = time.time()
    logger.info("======== SSU CLASS UNLEARNING STARTED ========")

    # ── setup ──────────────────────────────────────────────────────────────────
    model = setup_model(config_path, ckpt_path, device)
    criteria = torch.nn.MSELoss()

    remain_dl,  descriptions = setup_remain_data(class_to_forget, batch_size, image_size)
    forget_dl,  _            = setup_forget_data(class_to_forget, batch_size, image_size)
    fisher_dl,  _            = setup_forget_data(class_to_forget, batch_size, image_size)

    num_forget = len(forget_dl.dataset)
    logger.info(f"Forget set: {num_forget} samples  |  class: {class_to_forget}")

    parameters, param_names = select_parameters(model, train_method)
    numel_list = [p.numel() for p in parameters]
    logger.info(f"Trainable params: {sum(numel_list):,}")

    optimizer = torch.optim.Adam(parameters, lr=lr)
    name = (f"SSU-cls_{class_to_forget}-{train_method}"
            f"-lr_{lr}-E{epochs}-rho{int(mask_density*100)}pct"
            f"-{importance_variant}")

    # ── compute importance mask (once, before training) ───────────────────────
    steps_per_epoch    = len(forget_dl)
    # max_fisher_batches = min(80, max(1, steps_per_epoch // 3))
    max_fisher_batches = steps_per_epoch
    logger.info(f"[Mask] Using {max_fisher_batches} Fisher batches (steps/epoch={steps_per_epoch})")
    model.eval()
    mask, mask_flat = compute_dual_importance_mask(
        model=model,
        forget_dl=fisher_dl,
        remain_dl=remain_dl,
        parameters=parameters,
        param_names=param_names,
        descriptions=descriptions,
        class_to_forget=class_to_forget,
        beta=beta,
        device=device,
        target_density=mask_density,
        lambda_tradeoff=lambda_tradeoff,
        importance_variant=importance_variant,
        logger=logger,
        max_fisher_batches=max_fisher_batches,
        task="cls",
        num_classes=10,
    )
    active = mask_flat.sum().item()
    total  = mask_flat.numel()
    logger.info(f"[Mask] Final density: {active/total:.4f} ({active:,}/{total:,} params active)")
    save_dir = f"models/{name}"
    tracker  = SSUMetrics(save_dir=save_dir)          # <── new
    tracker.set_mask_info(                             # <── new
        active, total,
        parameters, param_names, mask_flat, numel_list
    )
    model.train()

    # ── training loop ──────────────────────────────────────────────────────────
    losses, step = [], 0

    for epoch in range(epochs):
        epoch_start  = time.time()
        remain_iter  = iter(remain_dl)
        logger.info(f"Epoch {epoch+1}/{epochs}")

        with tqdm(total=len(forget_dl)) as pbar:
            for forget_images, forget_labels in forget_dl:

                try:
                    remain_images, remain_labels = next(remain_iter)
                except StopIteration:
                    remain_iter = iter(remain_dl)
                    remain_images, remain_labels = next(remain_iter)

                # prompts
                remain_prompts = [descriptions[int(l)] for l in remain_labels]
                forget_prompts = [descriptions[int(l)] for l in forget_labels]
                pseudo_prompts = [descriptions[(class_to_forget + 1) % 10] for _ in forget_labels]

                # ── retain loss ───────────────────────────────────────────────
                remain_batch = {"jpg": remain_images.permute(0, 2, 3, 1), "txt": remain_prompts}
                loss_r = model.shared_step(remain_batch)[0]
                if with_l1:
                    loss_r = loss_r + alpha_l1 * (1 - epoch / epochs) * l1_regularization(parameters)

                # ── forget loss ───────────────────────────────────────────────
                f_batch = {"jpg": forget_images.permute(0, 2, 3, 1), "txt": forget_prompts}
                p_batch = {"jpg": forget_images.permute(0, 2, 3, 1), "txt": pseudo_prompts}

                f_in, f_emb = model.get_input(f_batch, model.first_stage_key)
                p_in, p_emb = model.get_input(p_batch, model.first_stage_key)

                t     = torch.randint(0, model.num_timesteps, (f_in.shape[0],), device=model.device).long()
                noise = torch.randn_like(f_in)
                f_out = model.apply_model(model.q_sample(f_in, t, noise), t, f_emb)
                p_out = model.apply_model(model.q_sample(p_in, t, noise), t, p_emb).detach()
                loss_u = criteria(f_out, p_out) * beta

                # ── SSU: masked Nash update (eqs. 15–17) ─────────────────────
                optimizer.zero_grad()
                grads_r = torch.autograd.grad(loss_r, parameters, allow_unused=True)
                grads_f = torch.autograd.grad(loss_u, parameters, allow_unused=True)

                gr_flat = flatten_grads(parameters, grads_r)
                gf_flat = flatten_grads(parameters, grads_f)

                gr_masked = gr_flat[mask_flat]      # eq. (15)
                gf_masked = gf_flat[mask_flat]

                if gr_masked.numel() == 0:
                    del gr_flat, gf_flat, gr_masked, gf_masked
                    pbar.update(1); continue

                alpha_r, alpha_f, cos_phi, g_star = nash_step(gr_masked, gf_masked)
                tracker.log_step(cos_phi, alpha_r, alpha_f, loss_r, loss_u, step)

                update_full = torch.zeros_like(gr_flat)
                update_full[mask_flat] = g_star          # eq. (17): only salient params

                del gr_flat, gf_flat, gr_masked, gf_masked, g_star
                unpack_update_to_grads(parameters, update_full, numel_list)
                del update_full

                nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()

                loss = loss_r + loss_u
                losses.append(loss.item() / batch_size)
                step += 1

                if step % 20 == 0:
                    logger.info(
                        f"step={step}  αr={alpha_r.item():.4f}  αf={alpha_f.item():.4f}"
                        f"  cos={cos_phi.item():.4f}"
                        f"  loss_r={loss_r.item():.4f}  loss_u={loss_u.item():.4f}"
                    )
                if step % 50 == 0:
                    torch.cuda.empty_cache(); gc.collect()

                pbar.set_description(f"Epoch {epoch+1}")
                pbar.set_postfix(loss=loss.item() / batch_size)
                sleep(0.05); pbar.update(1)

        epoch_time = time.time() - epoch_start
        logger.info(f"Epoch {epoch+1} done | {epoch_time:.1f}s ({epoch_time/60:.2f} min)")
        if (epoch + 1) % 2 == 0 and epoch != epochs - 1:
            model.eval()
            
            save_model(model, name, epoch+1, save_compvis=True, save_diffusers=True, compvis_config_file=config_path, diffusers_config_file=diffusers_config_path)

            
        torch.cuda.empty_cache(); gc.collect(); model.train()

    # ── save final model ───────────────────────────────────────────────────────
    total_time = time.time() - total_start
    logger.info(f"======== SSU TRAINING DONE | {total_time/60:.2f} min ========")
    model.eval()
    save_model(model, name, epoch+1, save_compvis=True, save_diffusers=True, compvis_config_file=config_path, diffusers_config_file=diffusers_config_path)

    tracker.save(losses, label=f"cls_{class_to_forget}")
    logger.info(f"Model saved: models/{name}/")
    logger.info(f"Metrics saved to: {save_dir}/")
    return name


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SSU: Class-wise Unlearning on Imagenette-10")

    parser.add_argument("--class_to_forget", type=int, default=0,
                        help="Imagenette class index to erase (0-9)")
    parser.add_argument("--train_method", type=str, default="full",
                        choices=["full", "noxattn", "xattn", "selfattn",
                                 "notime", "xlayer", "selflayer"])
    parser.add_argument("--batch_size",   type=int,   default=8)
    parser.add_argument("--epochs",       type=int,   default=1)
    parser.add_argument("--lr",           type=float, default=1e-5)
    parser.add_argument("--ckpt_path",    type=str,
                        default="models/ldm/sd-v1-4-full-ema.ckpt")
    parser.add_argument("--config_path",  type=str,
                        default="configs/stable-diffusion/v1-inference_nash.yaml")
    parser.add_argument("--diffusers_config_path", type=str,
                        default="diffusers_unet_config.json")
    parser.add_argument("--device",       type=str,   default="3",
                        help="CUDA device index (e.g. '0', '1')")
    parser.add_argument("--image_size",   type=int,   default=256)
    parser.add_argument("--ddim_steps",   type=int,   default=50)

    # SSU-specific
    parser.add_argument("--mask_density",      type=float, default=0.10,
                        help="Fraction ρ of parameters to update (paper default: 0.10)")
    parser.add_argument("--importance_variant", type=str, default="both",
                        choices=["ratio", "difference", "both"])
    parser.add_argument("--lambda_tradeoff",   type=float, default=1.0)
    parser.add_argument("--beta",              type=float, default=1.0)
    parser.add_argument("--with_l1",           action="store_true", default=False)
    parser.add_argument("--alpha_l1",          type=float, default=1e-4)

    args = parser.parse_args()

    logger, log_file = setup_logger(name=f"SSU_cls{args.class_to_forget}")
    logger.info(f"Log: {log_file}")
    logger.info(f"Args: {vars(args)}")
    setup_seed(42)

    SSU(
        class_to_forget      = args.class_to_forget,
        train_method         = args.train_method,
        batch_size           = args.batch_size,
        epochs               = args.epochs,
        lr                   = args.lr,
        config_path          = args.config_path,
        ckpt_path            = args.ckpt_path,
        diffusers_config_path= args.diffusers_config_path,
        device               = f"cuda:{args.device}",
        image_size           = args.image_size,
        with_l1              = args.with_l1,
        alpha_l1             = args.alpha_l1,
        beta                 = args.beta,
        mask_density         = args.mask_density,
        lambda_tradeoff      = args.lambda_tradeoff,
        importance_variant   = args.importance_variant,
        logger               = logger,
    )
