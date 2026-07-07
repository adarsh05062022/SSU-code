"""
SSU — Dual Empirical Fisher Importance Mask
============================================
Implements equations (7)-(14) from the SSU paper:

  F_f(θ_i) = E[(∂L_f/∂θ_i)²]          (7)  forget Fisher
  F_r(θ_i) = E[(∂L_r/∂θ_i)²]          (8)  retain Fisher
  F_j      = (1/B) Σ g²_{i,j}          (9)  efficient approximation

  S_ratio  = F_f / (F_r + ε)           (10)
  F̂_f      = F_f / σ(F_f)             (11)
  S_diff   = F̂_f − λ·F̂_r             (12)
  S        = ½Z(S_ratio) + ½Z(S_diff)  (13)

  M_i = 1 iff S_i ∈ Top-k             (14)  (k = ρ·N, ρ=0.10)

Supports three task modes:
  - cls   : Imagenette-10 class forgetting  (image+label dataloader)
  - food  : Food-101 class forgetting       (image+label dataloader)
  - nsfw  : NSFW concept removal            (dict-batch dataloader)
"""

import torch
from collections import defaultdict
from tqdm import tqdm


# ── Fisher accumulation ───────────────────────────────────────────────────────

def _accumulate_fisher_cls(
    model,
    forget_dl,
    remain_dl,
    parameters,
    descriptions,
    class_to_forget,
    beta,
    device,
    max_batches,
    num_classes=10,
):
    """Accumulate Fisher for class-based datasets (Imagenette / Food-101)."""
    criteria = torch.nn.MSELoss()
    model.eval()

    accum_f = [torch.zeros_like(p) for p in parameters]
    accum_r = [torch.zeros_like(p) for p in parameters]
    remain_iter = iter(remain_dl)

    for batch_idx, (forget_images, forget_labels) in enumerate(
        tqdm(forget_dl, desc="[Fisher] forget batches")
    ):
        if batch_idx >= max_batches:
            break

        forget_images = forget_images.to(device)

        try:
            remain_images, remain_labels = next(remain_iter)
        except StopIteration:
            remain_iter = iter(remain_dl)
            remain_images, remain_labels = next(remain_iter)
        remain_images = remain_images.to(device)

        forget_prompts = [descriptions[int(lbl)] for lbl in forget_labels]
        pseudo_class   = (int(class_to_forget) + 1) % num_classes
        pseudo_prompts = [descriptions[pseudo_class] for _ in forget_labels]
        remain_prompts = [descriptions[int(lbl)] for lbl in remain_labels]

        # ── forget Fisher ────────────────────────────────────────────────────
        forget_batch = {"jpg": forget_images.permute(0, 2, 3, 1), "txt": forget_prompts}
        pseudo_batch = {"jpg": forget_images.permute(0, 2, 3, 1), "txt": pseudo_prompts}

        f_in, f_emb = model.get_input(forget_batch, model.first_stage_key)
        p_in, p_emb = model.get_input(pseudo_batch, model.first_stage_key)

        t     = torch.randint(0, model.num_timesteps, (f_in.shape[0],), device=device).long()
        noise = torch.randn_like(f_in)

        f_out = model.apply_model(model.q_sample(f_in, t, noise), t, f_emb)
        p_out = model.apply_model(model.q_sample(p_in, t, noise), t, p_emb).detach()
        loss_f = criteria(f_out, p_out) * beta

        grads_f = torch.autograd.grad(loss_f, parameters, retain_graph=False, allow_unused=True)
        for i, g in enumerate(grads_f):
            if g is not None:
                accum_f[i] += g.detach() ** 2
        del f_out, p_out, f_in, p_in, loss_f, grads_f

        # ── retain Fisher ─────────────────────────────────────────────────────
        remain_batch = {"jpg": remain_images.permute(0, 2, 3, 1), "txt": remain_prompts}
        loss_r = model.shared_step(remain_batch)[0]
        grads_r = torch.autograd.grad(loss_r, parameters, retain_graph=False, allow_unused=True)
        for i, g in enumerate(grads_r):
            if g is not None:
                accum_r[i] += g.detach() ** 2
        del loss_r, grads_r

    n = min(len(forget_dl), max_batches)
    for i in range(len(accum_f)):
        accum_f[i] /= n
        accum_r[i] /= n

    return accum_f, accum_r


def _accumulate_fisher_nsfw(
    model,
    forget_dl,
    remain_dl,
    parameters,
    beta,
    device,
    max_batches,
    pseudo_caption="a photo of a person wearing clothes",
):
    """Accumulate Fisher for NSFW concept removal (dict-batch dataloaders)."""
    criteria = torch.nn.MSELoss()
    model.eval()

    accum_f = [torch.zeros_like(p) for p in parameters]
    accum_r = [torch.zeros_like(p) for p in parameters]
    remain_iter = iter(remain_dl)

    for batch_idx, forget_batch in enumerate(
        tqdm(forget_dl, desc="[Fisher] NSFW forget batches")
    ):
        if batch_idx >= max_batches:
            break

        try:
            remain_batch = next(remain_iter)
        except StopIteration:
            remain_iter = iter(remain_dl)
            remain_batch = next(remain_iter)

        # ── forget Fisher ─────────────────────────────────────────────────────
        n_imgs = forget_batch["jpg"].shape[0]
        pseudo_batch = {
            "jpg": forget_batch["jpg"],
            "txt": [pseudo_caption] * n_imgs,
        }

        f_in, f_emb = model.get_input(forget_batch, model.first_stage_key)
        p_in, p_emb = model.get_input(pseudo_batch, model.first_stage_key)

        t     = torch.randint(0, model.num_timesteps, (f_in.shape[0],), device=device).long()
        noise = torch.randn_like(f_in)

        f_out = model.apply_model(model.q_sample(f_in, t, noise), t, f_emb)
        p_out = model.apply_model(model.q_sample(p_in, t, noise), t, p_emb).detach()
        loss_f = criteria(f_out, p_out) * beta

        grads_f = torch.autograd.grad(loss_f, parameters, retain_graph=False, allow_unused=True)
        for i, g in enumerate(grads_f):
            if g is not None:
                accum_f[i] += g.detach() ** 2
        del f_out, p_out, f_in, p_in, loss_f, grads_f

        # ── retain Fisher ─────────────────────────────────────────────────────
        loss_r = model.shared_step(remain_batch)[0]
        grads_r = torch.autograd.grad(loss_r, parameters, retain_graph=False, allow_unused=True)
        for i, g in enumerate(grads_r):
            if g is not None:
                accum_r[i] += g.detach() ** 2
        del loss_r, grads_r

    n = min(len(forget_dl), max_batches)
    for i in range(len(accum_f)):
        accum_f[i] /= n
        accum_r[i] /= n

    return accum_f, accum_r


# ── Mask construction ─────────────────────────────────────────────────────────

def _build_mask_from_fisher(
    parameters,
    accum_fisher_f,
    accum_fisher_r,
    target_density,
    lambda_tradeoff,
    importance_variant,
    param_names=None,
    logger=None,
):
    """
    Build a binary importance mask from dual Fisher statistics.
    Implements equations (10)-(14) from the SSU paper.

    Scoring variants (eq. 13):
        ratio      → S = Z(S_ratio)
        difference → S = Z(S_diff)
        both       → S = ½Z(S_ratio) + ½Z(S_diff)  [default, best FID]
    """
    flat_f, flat_r = [], []
    for f, r in zip(accum_fisher_f, accum_fisher_r):
        if f is None or r is None:
            continue
        flat_f.append(f.reshape(-1))
        flat_r.append(r.reshape(-1))

    global_f = torch.cat(flat_f)
    global_r = torch.cat(flat_r)

    # Eq. (10) — ratio score
    ratio = global_f / (global_r + 1e-10)

    # Eq. (11)-(12) — normalised difference score
    f_std = global_f.std().clamp(min=1e-10)
    r_std = global_r.std().clamp(min=1e-10)
    diff  = (global_f / f_std) - lambda_tradeoff * (global_r / r_std)

    def _z(x):
        return (x - x.mean()) / x.std().clamp(min=1e-10)

    # Eq. (13) — combined importance score
    if importance_variant == "ratio":
        score = _z(ratio)
    elif importance_variant == "difference":
        score = _z(diff)
    else:  # "both"
        score = 0.5 * _z(ratio) + 0.5 * _z(diff)

    # Eq. (14) — top-k binary mask
    k = max(1, int(target_density * score.numel()))
    top_idx  = torch.topk(score, k).indices
    mask_flat = torch.zeros(score.numel(), dtype=torch.bool, device=score.device)
    mask_flat[top_idx] = True

    if logger is not None:
        active = mask_flat.sum().item()
        total  = mask_flat.numel()
        logger.info(f"[Mask] density={active/total:.4f}  active={active:,}  total={total:,}")
        _log_group_summary(accum_fisher_f, parameters, param_names, mask_flat, logger)

    # Rebuild per-layer masks
    masks  = [None] * len(accum_fisher_f)
    offset = 0
    for i, f in enumerate(accum_fisher_f):
        if f is None:
            continue
        n = f.numel()
        masks[i] = mask_flat[offset: offset + n].reshape(f.shape)
        offset   += n

    return masks, mask_flat


def _log_group_summary(accum_f, parameters, param_names, mask_flat, logger):
    """Log per-group mask density for diagnostics."""
    groups = defaultdict(lambda: {"active": 0, "total": 0, "ff": 0.0, "fr": 0.0, "n": 0})
    offset = 0
    for i, f in enumerate(accum_f):
        if f is None:
            continue
        sz   = f.numel()
        name = param_names[i] if param_names else f"p{i:03d}"
        loc  = ("encoder" if "input_blocks"  in name else
                "middle"  if "middle_block"  in name else
                "decoder" if "output_blocks" in name else "other")
        typ  = ("cross-attn"  if "attn2"    in name else
                "self-attn"   if "attn1"    in name else
                "feedforward" if "ff." in name or "net." in name else
                "norm"        if "norm"     in name else
                "proj"        if "proj_in"  in name or "proj_out" in name else
                "time-embed"  if "time_embed" in name else "other")
        key = f"{loc}|{typ}"
        g = groups[key]
        g["active"] += mask_flat[offset: offset + sz].sum().item()
        g["total"]  += sz
        g["ff"]     += f.mean().item()
        g["n"]      += 1
        offset += sz

    logger.info("[Mask] Group summary (by density):")
    for key, g in sorted(groups.items(), key=lambda x: -x[1]["active"] / max(x[1]["total"], 1)):
        density = g["active"] / max(g["total"], 1)
        logger.info(f"  {key:<28}  density={density:.3f}  ({g['active']:,}/{g['total']:,})")


# ── Public API ────────────────────────────────────────────────────────────────

def compute_dual_importance_mask(
    model,
    forget_dl,
    remain_dl,
    parameters,
    param_names,
    descriptions,           # list of str or None (NSFW mode)
    class_to_forget,        # int or None (NSFW mode)
    beta,
    device,
    target_density=0.10,
    lambda_tradeoff=1.0,
    importance_variant="both",
    logger=None,
    max_fisher_batches=80,
    task="cls",             # "cls" | "food" | "nsfw"
    num_classes=10,
    pseudo_caption="a photo of a person wearing clothes",
):
    """
    Compute the SSU saliency-guided parameter mask.

    Parameters
    ----------
    task : str
        "cls"  — Imagenette class forgetting (image+label batches)
        "food" — Food-101 class forgetting   (image+label batches)
        "nsfw" — NSFW concept removal        (dict batches)
    target_density : float
        Fraction ρ of parameters to activate (paper default: 0.10).
    importance_variant : str
        "ratio" | "difference" | "both"  (paper default: "both", best FID).
    """
    if logger:
        logger.info(
            f"[Mask] task={task}  density={target_density}  λ={lambda_tradeoff}"
            f"  variant={importance_variant}"
        )

    if task in ("cls", "food"):
        accum_f, accum_r = _accumulate_fisher_cls(
            model, forget_dl, remain_dl, parameters,
            descriptions, class_to_forget, beta, device,
            max_fisher_batches, num_classes=num_classes,
        )
    elif task == "nsfw":
        accum_f, accum_r = _accumulate_fisher_nsfw(
            model, forget_dl, remain_dl, parameters,
            beta, device, max_fisher_batches, pseudo_caption,
        )
    else:
        raise ValueError(f"Unknown task: {task!r}. Choose 'cls', 'food', or 'nsfw'.")

    masks, mask_flat = _build_mask_from_fisher(
        parameters, accum_f, accum_r,
        target_density, lambda_tradeoff, importance_variant,
        param_names=param_names, logger=logger,
    )

    del accum_f, accum_r
    torch.cuda.empty_cache()
    return masks, mask_flat
