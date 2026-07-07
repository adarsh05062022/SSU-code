"""
train_scripts/utils/text_encoder.py
Utility wrappers for text encoding in SSU training.
Provides helpers for tokenising and encoding prompts using the
CLIP text encoder that is embedded inside the Stable Diffusion model.
"""

import torch


def encode_text(model, prompts, device):
    """
    Encode a list of text prompts into CLIP text embeddings
    using the conditioning stage model already loaded in `model`.

    Parameters
    ----------
    model   : LDM LatentDiffusion instance (from setup_model)
    prompts : list[str]
    device  : str  e.g. "cuda:0"

    Returns
    -------
    Tensor of shape [B, seq_len, context_dim]
    """
    with torch.no_grad():
        embeddings = model.get_learned_conditioning(prompts)
    return embeddings


def get_uncond_embedding(model, batch_size, device):
    """Return unconditional (empty-string) embeddings for classifier-free guidance."""
    return encode_text(model, [""] * batch_size, device)


def prompts_from_descriptions(descriptions, labels):
    """
    Map a list of integer labels to their description strings.

    Parameters
    ----------
    descriptions : list[str]   e.g. ["an image of a tench", ...]
    labels       : Tensor or list of int indices

    Returns
    -------
    list[str]
    """
    return [descriptions[int(lbl)] for lbl in labels]


def pseudo_prompts(descriptions, class_to_forget, n, num_classes=10):
    """
    Build pseudo-prompts for the forget step.
    Uses the next class (circular) as the pseudo-target.

    Parameters
    ----------
    descriptions    : list[str]
    class_to_forget : int
    n               : int  batch size
    num_classes     : int

    Returns
    -------
    list[str]
    """
    pseudo_cls = (int(class_to_forget) + 1) % num_classes
    return [descriptions[pseudo_cls]] * n
