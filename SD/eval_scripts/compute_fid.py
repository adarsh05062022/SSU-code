"""
eval_scripts/compute_fid.py
Compute Frechet Inception Distance between generated and reference images.
Wraps pytorch-fid (pip install pytorch-fid).
"""

import argparse
import subprocess
import sys


def compute_fid(generated_path, reference_path, device="cuda:0"):
    cmd = (
        f"python -m pytorch_fid {reference_path} {generated_path}"
        f" --device {device} --num-workers 4"
    )
    print(f"[FID] {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
    return result.returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute FID")
    parser.add_argument("--generated_path",  type=str, required=True)
    parser.add_argument("--reference_path",  type=str,
                        default="/storage/s25017/Datasets/imagenette2/val")
    parser.add_argument("--device",          type=str, default="cuda:0")
    args = parser.parse_args()
    compute_fid(args.generated_path, args.reference_path, args.device)
