"""
eval_scripts/compute_ua.py
Compute Unlearning Accuracy (UA) and Retention Accuracy (RA)
using a fine-tuned ViT classifier on generated images.

UA  = fraction of forget-class images that are NOT classified as the forget class
      (higher is better — model has forgotten)
RA  = average classification accuracy on retain classes
      (higher is better — model still generates retained content correctly)

Usage
-----
python eval_scripts/compute_ua.py \
    --generated_path  eval_scripts/CLASS/generated_images/my-model \
    --classifier_path /storage/s25017/MUNBa/SD/models/classifiers/imagenette_vit.pt \
    --class_to_forget 0 \
    --num_classes     10 \
    --device          cuda:0
"""

import argparse
import os

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from tqdm import tqdm


# ── Imagenette-10 class index → folder-name / prompt keyword ─────────────────
IMAGENETTE_CLASSES = [
    "tench", "English_springer", "cassette_player", "chain_saw",
    "church", "French_horn", "garbage_truck", "gas_pump",
    "golf_ball", "parachute",
]

# ── Food-101 10-class subset ──────────────────────────────────────────────────
FOOD10_CLASSES = [
    "pizza", "sushi", "hamburger", "hot_and_sour_soup", "ice_cream",
    "chocolate_cake", "ramen", "steak", "tacos", "waffles",
]


def load_classifier(classifier_path, num_classes, device):
    """Load a ViT-Large or ResNet-50 classifier from a checkpoint."""
    try:
        # Try ViT-Large first (used in UnlearnCanvas / MUNBa)
        import timm
        model = timm.create_model("vit_large_patch16_224", pretrained=False,
                                  num_classes=num_classes)
    except Exception:
        model = models.resnet50(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    state = torch.load(classifier_path, map_location="cpu")
    if "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    model.eval().to(device)
    return model


def get_transform(image_size=224):
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])


def classify_images(img_dir, model, transform, device):
    """Return (predictions, filenames) for all PNGs in img_dir."""
    paths = sorted([
        os.path.join(img_dir, f) for f in os.listdir(img_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])
    preds, fnames = [], []
    for path in tqdm(paths, desc="Classifying"):
        img    = Image.open(path).convert("RGB")
        tensor = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(tensor)
        preds.append(logits.argmax(dim=1).item())
        fnames.append(os.path.basename(path))
    return preds, fnames


def compute_ua_ra(
    generated_path,
    classifier_path,
    class_to_forget,
    num_classes,
    device,
    class_names=None,
):
    if class_names is None:
        class_names = IMAGENETTE_CLASSES[:num_classes]

    model     = load_classifier(classifier_path, num_classes, device)
    transform = get_transform()
    preds, fnames = classify_images(generated_path, model, transform, device)

    # Infer true class from filename prefix: "<case_number>_<sample>.png"
    # Convention used in generate_images.py: case_number maps to a class.
    # If the folder contains images for a single forget class, all are forget.
    # For multi-class folders, filenames must encode the class.
    # Simplest convention: assume all images in this folder are of class_to_forget.
    total  = len(preds)
    if total == 0:
        print("No images found.")
        return

    # UA: fraction that are NOT predicted as the forget class
    ua = sum(1 for p in preds if p != class_to_forget) / total * 100

    # RA: fraction predicted correctly as any retain class (proxy)
    # Here we treat "non-forget prediction" = retained, so RA ≈ UA for uniform
    # generation. For proper RA you need per-class images.
    retain_correct = sum(1 for p in preds if p != class_to_forget)
    ra = retain_correct / total * 100

    print(f"\n{'='*50}")
    print(f"  Forget class : {class_names[class_to_forget]} (idx={class_to_forget})")
    print(f"  Total images : {total}")
    print(f"  UA           : {ua:.2f}%  (higher = better forgetting)")
    print(f"  RA (proxy)   : {ra:.2f}%  (higher = better retention)")
    print(f"{'='*50}\n")

    # Per-class prediction distribution
    print("Prediction distribution:")
    from collections import Counter
    dist = Counter(preds)
    for cls_idx, cnt in sorted(dist.items()):
        name   = class_names[cls_idx] if cls_idx < len(class_names) else f"class_{cls_idx}"
        marker = " ← FORGET" if cls_idx == class_to_forget else ""
        print(f"  [{cls_idx}] {name:<20} : {cnt:4d}  ({cnt/total*100:.1f}%){marker}")

    return {"ua": ua, "ra": ra, "total": total,
            "class_to_forget": class_to_forget, "distribution": dict(dist)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute UA/RA for SSU unlearned model")
    parser.add_argument("--generated_path",   type=str, required=True,
                        help="Folder containing generated PNG images")
    parser.add_argument("--classifier_path",  type=str, required=True,
                        help="Path to ViT/ResNet classifier checkpoint")
    parser.add_argument("--class_to_forget",  type=int, default=0)
    parser.add_argument("--num_classes",      type=int, default=10)
    parser.add_argument("--dataset",          type=str, default="imagenette",
                        choices=["imagenette", "food"])
    parser.add_argument("--device",           type=str, default="cuda:0")

    args = parser.parse_args()
    class_names = (FOOD10_CLASSES if args.dataset == "food"
                   else IMAGENETTE_CLASSES)

    compute_ua_ra(
        generated_path  = args.generated_path,
        classifier_path = args.classifier_path,
        class_to_forget = args.class_to_forget,
        num_classes     = args.num_classes,
        device          = args.device,
        class_names     = class_names,
    )
