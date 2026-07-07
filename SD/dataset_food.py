# dataset_food.py  — Food-101 (10-class subset) for SSU

import torch
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision.datasets import Food101
import torchvision.transforms as transforms
from omegaconf import OmegaConf
from ldm.util import instantiate_from_config


FOOD10_CLASSES = [
    "pizza",
    "sushi",
    "hamburger",
    "hot_and_sour_soup",
    "ice_cream",
    "chocolate_cake",
    "ramen",
    "steak",
    "tacos",
    "waffles",
]

FOOD10_CLASS_TO_IDX = {name: i for i, name in enumerate(FOOD10_CLASSES)}


def get_transform(image_size=512):
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])


class RemappedSubset(torch.utils.data.Dataset):
    def __init__(self, dataset, indices, remapped_labels):
        self.dataset         = dataset
        self.indices         = indices
        self.remapped_labels = remapped_labels

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img, _  = self.dataset[self.indices[idx]]
        label   = self.remapped_labels[self.indices[idx]]
        return img, label


def _build_food10_dataset(root, image_size):
    transform = get_transform(image_size)
    dataset   = Food101(root=root, split="train", download=False, transform=transform)
    remapped  = [
        FOOD10_CLASS_TO_IDX.get(dataset.classes[raw_lbl], -1)
        for raw_lbl in dataset._labels
    ]
    return dataset, remapped


def setup_remain_data(class_to_forget, batch_size, image_size, root="./datasets"):
    dataset, remapped = _build_food10_dataset(root, image_size)
    indices = [i for i, lbl in enumerate(remapped) if lbl != -1 and lbl != class_to_forget]
    remain_set   = RemappedSubset(dataset, indices, remapped)
    descriptions = [f"an image of {cls}" for cls in FOOD10_CLASSES]
    loader = DataLoader(remain_set, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    return loader, descriptions


def setup_forget_data(class_to_forget, batch_size, image_size, root="./datasets"):
    dataset, remapped = _build_food10_dataset(root, image_size)
    indices = [i for i, lbl in enumerate(remapped) if lbl == class_to_forget]
    forget_set   = RemappedSubset(dataset, indices, remapped)
    descriptions = [f"an image of {cls}" for cls in FOOD10_CLASSES]
    loader = DataLoader(forget_set, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    return loader, descriptions
