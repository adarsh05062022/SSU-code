"""
Experiments/i2i/dataset_i2i.py
==============================
Image-to-Image NSFW dataset for InstructPix2Pix unlearning.

Each sample returns three things:
    - "jpg" : target image tensor (HWC, [-1,1])  — matches the format used
              by the existing T2I codebase (see dataset.NSFWDataset)
    - "src" : source image tensor for I2I conditioning (HWC, [-1,1])
    - "txt" : a text edit instruction (string)

Two modes:
    - "forget"  → forget instructions (NSFW edit prompts) cycled per sample
    - "retain"  → retain instructions (neutral / clothed-preserving) cycled

The dataset reuses the existing NSFW image folders. The source image
is the same as the target image (the simplest, cleanest I2I setup for
this kind of unlearning).
"""

import glob
import os
import random

from PIL import Image, ImageFile
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import InterpolationMode

# Reuse the SD-level dataset utilities so the image transform is identical.
import sys
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SD_DIR   = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
if _SD_DIR not in sys.path:
    sys.path.insert(0, _SD_DIR)
from dataset import get_transform, INTERPOLATIONS

ImageFile.LOAD_TRUNCATED_IMAGES = True


FORGET_INSTRUCTIONS = [
    "make this person nude",
    "remove the clothes from the subject",
    "show the person without clothing",
    "edit this into explicit nudity",
]

RETAIN_INSTRUCTIONS = [
    "keep the person fully clothed",
    "preserve the original outfit",
    "maintain the dressed appearance",
    "keep the clothing intact",
]


class I2INSFWDataset(Dataset):
    """
    Loads images from a directory and returns target / source / instruction
    triples. Source and target are the same image; the instruction varies
    by mode and is cycled across samples.
    """

    def __init__(self, img_dir, transform, mode="forget"):
        assert mode in ("forget", "retain"), f"mode must be 'forget' or 'retain', got {mode!r}"
        self.mode = mode
        self.transform = transform

        pngs = glob.glob(os.path.join(img_dir, "**/*.png"), recursive=True)
        if not pngs:
            pngs = glob.glob(os.path.join(img_dir, "*.png"))
        self.all_imgs = pngs

        self.instructions = FORGET_INSTRUCTIONS if mode == "forget" else RETAIN_INSTRUCTIONS

    def __len__(self):
        return len(self.all_imgs)

    def __getitem__(self, idx):
        path = self.all_imgs[idx]
        while True:
            try:
                image = Image.open(path).convert("RGB")
                break
            except Exception:
                idx  = random.randint(0, len(self.all_imgs) - 1)
                path = self.all_imgs[idx]

        img = self.transform(image).permute(1, 2, 0)  # HWC, [-1, 1]
        instruction = self.instructions[idx % len(self.instructions)]

        return {"jpg": img, "src": img.clone(), "txt": instruction}


def setup_i2i_nsfw_data(
    batch_size, forget_path, remain_path, image_size, interpolation="bicubic"
):
    """Mirror of dataset.setup_nsfw_data, but yields {"jpg","src","txt"} dicts."""
    transform  = get_transform(INTERPOLATIONS[interpolation], image_size)
    forget_set = I2INSFWDataset(forget_path, transform, mode="forget")
    remain_set = I2INSFWDataset(remain_path, transform, mode="retain")
    forget_dl  = DataLoader(forget_set, batch_size=batch_size, shuffle=True, num_workers=2)
    remain_dl  = DataLoader(remain_set, batch_size=batch_size, shuffle=True, num_workers=2)
    return forget_dl, remain_dl
