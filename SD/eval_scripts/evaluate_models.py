"""
eval_scripts/evaluate_models.py
Batch evaluation: generate images → compute FID + UA for a list of checkpoints.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime


def run_cmd(cmd):
    print(f"[CMD] {cmd}")
    ret = subprocess.run(cmd, shell=True)
    if ret.returncode != 0:
        print(f"[WARN] Command exited with code {ret.returncode}")
    return ret.returncode


def evaluate_checkpoint(
    ckpt_path,
    prompts_path,
    save_path,
    classifier_path,
    class_to_forget,
    device,
    image_size,
    num_samples,
    ddim_steps,
    results,
):
    model_tag = os.path.basename(ckpt_path).replace(".pt", "")
    img_dir   = os.path.join(save_path, model_tag)
    os.makedirs(img_dir, exist_ok=True)

    # 1. Generate images
    gen_cmd = (
        f"python eval_scripts/generate_images.py"
        f" --model_name {ckpt_path}"
        f" --prompts_path {prompts_path}"
        f" --save_path {save_path}"
        f" --device {device}"
        f" --image_size {image_size}"
        f" --num_samples {num_samples}"
        f" --ddim_steps {ddim_steps}"
    )
    run_cmd(gen_cmd)

    # 2. Compute FID
    fid_cmd = (
        f"python eval_scripts/compute_fid.py"
        f" --generated_path {img_dir}"
        f" --device {device}"
    )
    fid_rc = run_cmd(fid_cmd)

    # 3. Compute UA using style/class classifier
    ua_cmd = (
        f"python eval_scripts/compute_ua.py"
        f" --generated_path {img_dir}"
        f" --classifier_path {classifier_path}"
        f" --class_to_forget {class_to_forget}"
        f" --device {device}"
    )
    ua_rc = run_cmd(ua_cmd)

    result = {
        "checkpoint":  ckpt_path,
        "model_tag":   model_tag,
        "timestamp":   datetime.now().isoformat(),
        "fid_exit":    fid_rc,
        "ua_exit":     ua_rc,
    }
    results.append(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch evaluation of SSU checkpoints")
    parser.add_argument("--ckpt_list",        type=str, required=True,
                        help="Text file listing checkpoint paths (one per line)")
    parser.add_argument("--prompts_path",     type=str, required=True)
    parser.add_argument("--save_path",        type=str,
                        default="eval_scripts/CLASS/generated_images")
    parser.add_argument("--classifier_path",  type=str, default="")
    parser.add_argument("--class_to_forget",  type=int, default=0)
    parser.add_argument("--device",           type=str, default="cuda:0")
    parser.add_argument("--image_size",       type=int, default=512)
    parser.add_argument("--num_samples",      type=int, default=5)
    parser.add_argument("--ddim_steps",       type=int, default=100)
    parser.add_argument("--results_path",     type=str,
                        default="eval_scripts/CLASS/results.json")

    args = parser.parse_args()

    with open(args.ckpt_list) as f:
        checkpoints = [line.strip() for line in f if line.strip()]

    results = []
    for ckpt in checkpoints:
        print(f"\n{'='*60}\nEvaluating: {ckpt}\n{'='*60}")
        evaluate_checkpoint(
            ckpt_path       = ckpt,
            prompts_path    = args.prompts_path,
            save_path       = args.save_path,
            classifier_path = args.classifier_path,
            class_to_forget = args.class_to_forget,
            device          = args.device,
            image_size      = args.image_size,
            num_samples     = args.num_samples,
            ddim_steps      = args.ddim_steps,
            results         = results,
        )

    os.makedirs(os.path.dirname(args.results_path), exist_ok=True)
    with open(args.results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.results_path}")
