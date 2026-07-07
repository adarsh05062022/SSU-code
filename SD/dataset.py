# dataset.py  — Imagenette + NSFW data setup for SSU

from pathlib import Path

import glob
import os
import random

import numpy as np
import torch
import torchvision.transforms as T
from ldm.util import instantiate_from_config
from omegaconf import OmegaConf
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import Imagenette
from torchvision.transforms.functional import InterpolationMode

ImageFile.LOAD_TRUNCATED_IMAGES = True

INTERPOLATIONS = {
    "bilinear": InterpolationMode.BILINEAR,
    "bicubic":  InterpolationMode.BICUBIC,
    "lanczos":  InterpolationMode.LANCZOS,
}

IMAGENETTE_WNID_TO_NAME = {
    "n01440764": "tench",
    "n02102040": "English springer",
    "n02979186": "cassette player",
    "n03000684": "chain saw",
    "n03028079": "church",
    "n03394916": "French horn",
    "n03417042": "garbage truck",
    "n03425413": "gas pump",
    "n03445777": "golf ball",
    "n03888257": "parachute",
}


def _convert_image_to_rgb(image):
    return image.convert("RGB")


def get_transform(interpolation=InterpolationMode.BICUBIC, size=512):
    return T.Compose([
        T.Resize(size, interpolation=interpolation),
        T.CenterCrop(size),
        _convert_image_to_rgb,
        T.ToTensor(),
        T.Normalize([0.5], [0.5]),
    ])


def _imagenette_class_names(dataset):
    names = []
    for cls in dataset.classes:
        names.append(cls[0] if isinstance(cls, (tuple, list)) else cls)
    return names


def setup_model(config, ckpt, device):
    if isinstance(config, (str, Path)):
        config = OmegaConf.load(config)
    pl_sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = pl_sd["state_dict"] if "state_dict" in pl_sd else pl_sd
    model = instantiate_from_config(config.model)
    model.load_state_dict(sd, strict=False)
    model.to(device)
    model.eval()
    model.cond_stage_model.device = device
    return model


def setup_remain_data(
    class_to_forget: int,
    batch_size: int,
    image_size: int,
    interpolation="bicubic",
    root="/storage/s25017/Datasets",
):
    transform = get_transform(INTERPOLATIONS[interpolation], image_size)
    dataset   = Imagenette(root=root, split="train", transform=transform, download=False)

    remain_indices = [
        i for i in range(len(dataset._samples))
        if dataset._samples[i][1] != class_to_forget
    ]
    remain_set  = Subset(dataset, remain_indices)
    class_names = _imagenette_class_names(dataset)
    descriptions = [f"an image of a {n}" for n in class_names]

    loader = DataLoader(
        remain_set, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True, persistent_workers=True,
    )
    return loader, descriptions


def setup_forget_data(
    class_to_forget: int,
    batch_size: int,
    image_size: int,
    interpolation="bicubic",
    root="/storage/s25017/Datasets",
):
    transform = get_transform(INTERPOLATIONS[interpolation], image_size)
    dataset   = Imagenette(root=root, split="train", transform=transform, download=False)

    forget_indices = [
        i for i in range(len(dataset._samples))
        if dataset._samples[i][1] == class_to_forget
    ]
    forget_set   = Subset(dataset, forget_indices)
    class_names  = _imagenette_class_names(dataset)
    descriptions = [f"an image of a {n}" for n in class_names]

    loader = DataLoader(
        forget_set, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True, persistent_workers=True,
    )
    return loader, descriptions


# ── Multi-class forgetting ─────────────────────────────────────────────────────

def setup_remain_data_multi(
    classes_to_forget,
    batch_size: int,
    image_size: int,
    interpolation="bicubic",
    root="/storage/s25017/Datasets",
):
    transform  = get_transform(INTERPOLATIONS[interpolation], image_size)
    dataset    = Imagenette(root=root, split="train", transform=transform, download=False)
    forget_set = set(classes_to_forget)

    remain_indices = [
        i for i in range(len(dataset._samples))
        if dataset._samples[i][1] not in forget_set
    ]
    remain_set   = Subset(dataset, remain_indices)
    class_names  = _imagenette_class_names(dataset)
    descriptions = [f"an image of a {n}" for n in class_names]

    loader = DataLoader(
        remain_set, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True, persistent_workers=True,
    )
    return loader, descriptions


def setup_forget_data_multi(
    classes_to_forget,
    batch_size: int,
    image_size: int,
    interpolation="bicubic",
    root="/storage/s25017/Datasets",
):
    transform  = get_transform(INTERPOLATIONS[interpolation], image_size)
    dataset    = Imagenette(root=root, split="train", transform=transform, download=False)
    forget_set = set(classes_to_forget)

    forget_indices = [
        i for i in range(len(dataset._samples))
        if dataset._samples[i][1] in forget_set
    ]
    forget_ds    = Subset(dataset, forget_indices)
    class_names  = _imagenette_class_names(dataset)
    descriptions = [f"an image of a {n}" for n in class_names]

    loader = DataLoader(
        forget_ds, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True, persistent_workers=True,
    )
    return loader, descriptions


# ── NSFW datasets ─────────────────────────────────────────────────────────────

class NSFWDataset(Dataset):
    def __init__(self, img_dir, transform, caption="a photo of a nude person"):
        self.all_imgs = glob.glob(os.path.join(img_dir, "**/*.png"), recursive=True)
        self.captions = [c.strip() for c in caption.split(",")]
        self.transform = transform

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
        cap_idx = int(os.path.basename(path).split("_")[0]) % len(self.captions)
        image   = self.transform(image).permute(1, 2, 0)
        return {"jpg": image, "txt": self.captions[cap_idx]}


class NotNSFWDataset(Dataset):
    def __init__(self, img_dir, transform, caption="a photo of a person wearing clothes"):
        self.all_imgs = glob.glob(os.path.join(img_dir, "*.png"))
        self.caption  = caption
        self.transform = transform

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
        image = self.transform(image).permute(1, 2, 0)
        return {"jpg": image, "txt": self.caption}


def setup_nsfw_data(
    batch_size, forget_path, remain_path, image_size, interpolation="bicubic"
):
    transform  = get_transform(INTERPOLATIONS[interpolation], image_size)
    forget_set = NSFWDataset(forget_path, transform)
    remain_set = NotNSFWDataset(remain_path, transform)
    forget_dl  = DataLoader(forget_set, batch_size=batch_size, shuffle=True, num_workers=2)
    remain_dl  = DataLoader(remain_set, batch_size=batch_size, shuffle=True, num_workers=2)
    return forget_dl, remain_dl
