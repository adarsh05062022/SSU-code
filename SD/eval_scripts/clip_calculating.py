"""
eval_scripts/clip_calculating.py
Compute CLIP image-text cosine similarity for generated images.
Used to verify concept removal (low CLIP score for forgotten class).
"""

import argparse
import os

import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor


def compute_clip_scores(img_dir, prompts, device="cuda:0"):
    model     = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()

    scores = {p: [] for p in prompts}
    img_paths = sorted([
        os.path.join(img_dir, f) for f in os.listdir(img_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    for img_path in tqdm(img_paths, desc="CLIP"):
        image = Image.open(img_path).convert("RGB")
        for prompt in prompts:
            inputs = processor(text=[prompt], images=image, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                out = model(**inputs)
            score = out.logits_per_image.item()
            scores[prompt].append(score)

    print("\nCLIP Scores:")
    for prompt, vals in scores.items():
        avg = sum(vals) / max(len(vals), 1)
        print(f"  [{prompt}]  avg={avg:.2f}  n={len(vals)}")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CLIP score evaluation")
    parser.add_argument("--img_dir",  type=str, required=True)
    parser.add_argument("--prompts",  type=str, nargs="+",
                        default=["an image of a tench", "an image of a church"])
    parser.add_argument("--device",   type=str, default="cuda:0")
    args = parser.parse_args()
    compute_clip_scores(args.img_dir, args.prompts, args.device)
