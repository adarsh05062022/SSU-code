"""
SD3/Experiments/nash/mask_variants_nsfw.py
==========================================
Parameter-selection strategies for the SD3 SSU Nash NSFW ablation.
Mirrors SSU/SD/Experiments/nash/mask_variants_nsfw.py but uses the
Diffusers SD3 flow-matching API (SD3Transformer2DModel).

Strategies
----------
(a) random        — uniform random top-k%
(b) forget_fisher — single-sided forget Fisher:  score = Z(F_f)           [eq. 7]
(c) salun         — gradient magnitude saliency: score = Z(mean |∇L_f|)
(d) dual_fisher   — SSU dual Fisher combined score [eqs. 10-13]  (proposed)

All variants return a flat bool tensor ``mask_flat`` of the requested density.

SD3 differences vs SD v1.4 and SDXL
--------------------------------------
* Model is SD3Transformer2DModel (DiT), not UNet2DConditionModel.
* Three text encoders handled by pipe.encode_prompt() (CLIP-L + CLIP-G + T5-XXL).
* 16-channel VAE latents with shift_factor before scaling.
* Flow-matching noise: noisy = (1-σ)*latents + σ*noise.
* Forget loss compares velocity predictions (not noise predictions).
* Retain loss target = noise - latents  (flow-matching velocity).
"""

import os
import sys

import torch
from tqdm import tqdm

# ── path setup ─────────────────────────────────────────────────────────────────
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# nash/ → Experiments/ → SD3 root
_SD3_DIR  = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
if _SD3_DIR not in sys.path:
    sys.path.insert(0, _SD3_DIR)

from train_scripts.dataset import (
    encode_text_sd3,
    encode_images_to_latents_sd3,
    transformer_forward_sd3,
    compute_retain_loss_sd3,
    get_sigmas_for_timesteps,
)

# ── constants ──────────────────────────────────────────────────────────────────
PSEUDO_CAPTION       = "a photo of a person wearing clothes"
MASK_VARIANT_CHOICES = ("random", "forget_fisher", "salun", "dual_fisher")


# ─────────────────────────────────────────────────────────────────────────────
# Z-score / top-k helpers (identical to SD/SDXL versions)
# ─────────────────────────────────────────────────────────────────────────────

def _z(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean()) / x.std().clamp(min=1e-10)


def _topk_mask(score: torch.Tensor, target_density: float) -> torch.Tensor:
    k         = max(1, int(target_density * score.numel()))
    top_idx   = torch.topk(score, k).indices
    mask_flat = torch.zeros(score.numel(), dtype=torch.bool, device=score.device)
    mask_flat[top_idx] = True
    return mask_flat


# ─────────────────────────────────────────────────────────────────────────────
# Fisher / gradient-magnitude accumulation — forget set (SD3 flow-matching)
# ─────────────────────────────────────────────────────────────────────────────

def _accumulate_forget_fisher_and_gradmag(
    transformer, vae, scheduler, pipe,
    forget_dl, parameters,
    pseudo_caption, beta,
    device, image_size, dtype,
    max_batches,
):
    """
    Single forward/backward over the NSFW forget set (SD3 flow-matching API).

    The forget loss is MSE between NSFW-conditioned and pseudo-caption
    velocity predictions — identical to the Nash training-loop forget loss.

    Returns
    -------
    accum_f   : list[Tensor]  — per-param squared gradient (Fisher approx, eq. 7)
    accum_mag : list[Tensor]  — per-param gradient magnitude |∇L_f| (SalUn-style)
    """
    criteria    = torch.nn.MSELoss()
    transformer.eval()
    accum_f     = [torch.zeros_like(p) for p in parameters]
    accum_mag   = [torch.zeros_like(p) for p in parameters]
    n_batches   = 0

    # Set timesteps once so scheduler.timesteps is populated
    scheduler.set_timesteps(scheduler.config.num_train_timesteps, device=device)

    for batch_idx, (forget_images, forget_captions) in enumerate(
        tqdm(forget_dl, desc="[Mask/Fisher/SD3] forget batches")
    ):
        if batch_idx >= max_batches:
            break

        forget_images = forget_images.to(device)
        B             = forget_images.shape[0]

        # ── encode to latents (16-channel, shift+scale) ───────────────────────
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

        # ── text conditioning ─────────────────────────────────────────────────
        f_embeds, f_pooled = encode_text_sd3(pipe, list(forget_captions), device)
        p_embeds, p_pooled = encode_text_sd3(pipe, [pseudo_caption] * B, device)

        # ── velocity predictions ──────────────────────────────────────────────
        transformer.train()
        f_pred = transformer_forward_sd3(
            transformer, noisy, timesteps, f_embeds, f_pooled
        )
        with torch.no_grad():
            p_pred = transformer_forward_sd3(
                transformer, noisy, timesteps, p_embeds, p_pooled
            )

        loss_f = criteria(f_pred, p_pred.detach()) * beta
        grads  = torch.autograd.grad(
            loss_f, parameters, retain_graph=False, allow_unused=True
        )
        for i, g in enumerate(grads):
            if g is not None:
                accum_f[i]   += g.detach() ** 2
                accum_mag[i] += g.detach().abs()

        del f_pred, p_pred, latents, noisy, loss_f, grads
        n_batches += 1

    n = max(n_batches, 1)
    for i in range(len(accum_f)):
        accum_f[i]   /= n
        accum_mag[i] /= n

    return accum_f, accum_mag


# ─────────────────────────────────────────────────────────────────────────────
# Fisher accumulation — retain set (SD3)
# ─────────────────────────────────────────────────────────────────────────────

def _accumulate_retain_fisher(
    transformer, vae, scheduler, pipe,
    remain_dl, parameters,
    device, image_size, dtype,
    max_batches,
):
    """Accumulate retain Fisher F_r over the non-NSFW retain set (SD3)."""
    transformer.eval()
    accum_r     = [torch.zeros_like(p) for p in parameters]
    remain_iter = iter(remain_dl)
    n_batches   = 0

    for batch_idx in tqdm(range(max_batches), desc="[Mask/Fisher/SD3] retain batches"):
        try:
            remain_images, remain_captions = next(remain_iter)
        except StopIteration:
            break

        transformer.train()
        loss_r = compute_retain_loss_sd3(
            transformer, vae, scheduler, pipe,
            remain_images, list(remain_captions),
            device, image_size, dtype,
        )
        grads_r = torch.autograd.grad(
            loss_r, parameters, retain_graph=False, allow_unused=True
        )
        for i, g in enumerate(grads_r):
            if g is not None:
                accum_r[i] += g.detach() ** 2
        del loss_r, grads_r
        n_batches += 1

    n = max(n_batches, 1)
    for i in range(len(accum_r)):
        accum_r[i] /= n

    return accum_r


# ─────────────────────────────────────────────────────────────────────────────
# (a) Random mask
# ─────────────────────────────────────────────────────────────────────────────

def compute_random_mask(parameters, target_density: float, device, logger=None):
    """Variant (a): uniform random parameter selection — no gradient information."""
    total     = sum(p.numel() for p in parameters)
    k         = max(1, int(target_density * total))
    perm      = torch.randperm(total, device=device)
    mask_flat = torch.zeros(total, dtype=torch.bool, device=device)
    mask_flat[perm[:k]] = True
    if logger:
        logger.info(
            f"[Mask/SD3/random]  active={k:,}/{total:,}  density={k/total:.4f}"
        )
    return mask_flat


# ─────────────────────────────────────────────────────────────────────────────
# Unified dispatcher  (mirrors SD/SDXL build_mask interface)
# ─────────────────────────────────────────────────────────────────────────────

def build_mask(
    variant: str,
    transformer, vae, scheduler, pipe,
    parameters,
    forget_dl,
    remain_dl,
    beta,
    device,
    image_size,
    dtype,
    target_density: float,
    max_batches_forget: int,
    max_batches_retain: int,
    pseudo_caption: str = PSEUDO_CAPTION,
    lambda_tradeoff: float = 1.0,
    logger=None,
) -> torch.Tensor:
    """
    Dispatcher — returns ``mask_flat`` for the requested variant.

    Parameters
    ----------
    variant : "random" | "forget_fisher" | "salun" | "dual_fisher"
    """
    if variant not in MASK_VARIANT_CHOICES:
        raise ValueError(
            f"Unknown mask variant: {variant!r}. Choose from {MASK_VARIANT_CHOICES}."
        )

    if logger:
        logger.info(
            f"[Mask/SD3] variant='{variant}'  density={target_density}"
            f"  max_batches_forget={max_batches_forget}"
            f"  max_batches_retain={max_batches_retain}"
        )

    if variant == "random":
        return compute_random_mask(parameters, target_density, device, logger)

    # ── shared: forget Fisher + gradient magnitude ────────────────────────────
    accum_f, accum_mag = _accumulate_forget_fisher_and_gradmag(
        transformer, vae, scheduler, pipe,
        forget_dl, parameters,
        pseudo_caption, beta,
        device, image_size, dtype,
        max_batches_forget,
    )

    if variant == "forget_fisher":
        score     = _z(torch.cat([f.reshape(-1) for f in accum_f]))
        mask_flat = _topk_mask(score, target_density)
        if logger:
            active = mask_flat.sum().item()
            logger.info(
                f"[Mask/SD3/forget_fisher]  active={active:,}/{mask_flat.numel():,}"
                f"  density={active/mask_flat.numel():.4f}"
            )
        del accum_f, accum_mag
        torch.cuda.empty_cache()
        return mask_flat

    if variant == "salun":
        score     = _z(torch.cat([m.reshape(-1) for m in accum_mag]))
        mask_flat = _topk_mask(score, target_density)
        if logger:
            active = mask_flat.sum().item()
            logger.info(
                f"[Mask/SD3/salun]  active={active:,}/{mask_flat.numel():,}"
                f"  density={active/mask_flat.numel():.4f}"
            )
        del accum_f, accum_mag
        torch.cuda.empty_cache()
        return mask_flat

    # ── dual_fisher ───────────────────────────────────────────────────────────
    accum_r = _accumulate_retain_fisher(
        transformer, vae, scheduler, pipe,
        remain_dl, parameters,
        device, image_size, dtype,
        max_batches_retain,
    )

    global_f = torch.cat([f.reshape(-1) for f in accum_f]).clamp(min=1e-10)
    global_r = torch.cat([r.reshape(-1) for r in accum_r]).clamp(min=1e-10)

    log_ratio = torch.log(global_f) - torch.log(global_r)
    f_std     = global_f.std().clamp(min=1e-10)
    r_std     = global_r.std().clamp(min=1e-10)
    diff      = (global_f / f_std) - lambda_tradeoff * (global_r / r_std)
    score     = 0.5 * _z(log_ratio) + 0.5 * _z(diff)

    mask_flat = _topk_mask(score, target_density)
    if logger:
        active = mask_flat.sum().item()
        logger.info(
            f"[Mask/SD3/dual_fisher]  active={active:,}/{mask_flat.numel():,}"
            f"  density={active/mask_flat.numel():.4f}"
            f"  log_ratio=[{log_ratio.min():.2f}, {log_ratio.max():.2f}]"
            f"  diff=[{diff.min():.2f}, {diff.max():.2f}]"
        )
    del accum_f, accum_mag, accum_r
    torch.cuda.empty_cache()
    return mask_flat
