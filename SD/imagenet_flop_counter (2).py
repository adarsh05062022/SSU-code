import argparse
import os
from time import sleep
import time
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import torch
from train_scripts.convertModels import savemodelDiffusers
from dataset import (
    setup_nsfw_data,
    setup_model,
)
from diffusers import LMSDiscreteScheduler
from ldm.models.diffusion.ddim import DDIMSampler
from tqdm import tqdm

# For FLOP counting
try:
    from fvcore.nn import FlopCountAnalysis, flop_count_table
    FVCORE_AVAILABLE = True
except ImportError:
    print("Warning: fvcore not installed. Install with: pip install fvcore")
    FVCORE_AVAILABLE = False

start_time = time.time()


class ComputationTracker:
    """Track computational statistics during training"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.total_flops = 0
        self.forward_passes = 0
        self.backward_passes = 0
        self.forward_flops = 0
        self.backward_flops = 0
        self.per_operation_flops = defaultdict(int)
        
    def add_forward(self, flops=0):
        self.forward_passes += 1
        self.forward_flops += flops
        self.total_flops += flops
        
    def add_backward(self, flops=0):
        self.backward_passes += 1
        self.backward_flops += flops
        self.total_flops += flops
        
    def get_summary(self):
        return {
            'total_flops': self.total_flops,
            'forward_passes': self.forward_passes,
            'backward_passes': self.backward_passes,
            'forward_flops': self.forward_flops,
            'backward_flops': self.backward_flops,
            'avg_flops_per_forward': self.forward_flops / max(1, self.forward_passes),
            'avg_flops_per_backward': self.backward_flops / max(1, self.backward_passes),
        }
    
    def print_summary(self):
        summary = self.get_summary()
        print("\n" + "="*80)
        print("COMPUTATIONAL STATISTICS SUMMARY (NO CACHE - BASELINE)")
        print("="*80)
        print(f"Total FLOPs: {format_flops(summary['total_flops'])}")
        print(f"Forward FLOPs: {format_flops(summary['forward_flops'])}")
        print(f"Backward FLOPs: {format_flops(summary['backward_flops'])}")
        print(f"\nForward Passes: {summary['forward_passes']:,}")
        print(f"Backward Passes: {summary['backward_passes']:,}")
        print(f"\nAverage FLOPs per Forward Pass: {format_flops(summary['avg_flops_per_forward'])}")
        print(f"Average FLOPs per Backward Pass: {format_flops(summary['avg_flops_per_backward'])}")
        print("\nNOTE: This is the BASELINE without caching.")
        print("      Compare this with cached versions to see savings.")
        print("="*80 + "\n")
        
        return summary


def format_flops(flops):
    """Format FLOPs in human-readable format (GFLOPs, TFLOPs, etc.)"""
    if flops >= 1e12:
        return f"{flops/1e12:.2f} TFLOPs"
    elif flops >= 1e9:
        return f"{flops/1e9:.2f} GFLOPs"
    elif flops >= 1e6:
        return f"{flops/1e6:.2f} MFLOPs"
    elif flops >= 1e3:
        return f"{flops/1e3:.2f} KFLOPs"
    else:
        return f"{flops:.0f} FLOPs"


def count_model_flops(model, input_tensor, timestep, context):
    """Count FLOPs for a single forward pass using fvcore or theoretical estimation"""
    if not FVCORE_AVAILABLE:
        return estimate_flops_theoretical(model, input_tensor)
    
    try:
        # Create a wrapper to handle the model's forward pass
        flop_counter = FlopCountAnalysis(
            model, 
            (input_tensor, timestep, context)
        )
        total_flops = flop_counter.total()
        
        # If fvcore returns 0, fall back to theoretical estimation
        if total_flops == 0:
            print("fvcore returned 0 FLOPs, using theoretical estimation...")
            return estimate_flops_theoretical(model, input_tensor)
        
        return total_flops
    except Exception as e:
        print(f"Warning: Could not count FLOPs with fvcore: {e}")
        print("Falling back to theoretical estimation...")
        return estimate_flops_theoretical(model, input_tensor)


def estimate_flops_theoretical(model, input_tensor):
    """
    Estimate FLOPs based on model parameters and input size.
    This is a theoretical estimation commonly used in research papers.
    
    For UNet-based diffusion models:
    - Each parameter typically requires ~2 FLOPs (1 multiplication + 1 addition)
    - This is multiplied by the spatial dimensions of feature maps
    """
    # Count trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    
    # Get input dimensions
    batch_size, channels, height, width = input_tensor.shape
    spatial_size = height * width
    
    # Theoretical FLOPs estimation for UNet
    # Rule of thumb: ~2 FLOPs per parameter per spatial location
    # Factor accounts for: convolutions, attention, residual connections
    
    # For diffusion models, typical factor is 2-4x parameters
    # We use 3x as a conservative middle estimate
    flops = total_params * spatial_size * 3
    
    print(f"Theoretical estimation: {total_params:,} parameters × {spatial_size} pixels × 3 = {format_flops(flops)}")
    
    return flops


def estimate_backward_flops(forward_flops):
    """
    Estimate backward pass FLOPs
    Rule of thumb: backward pass is approximately 2x forward pass
    (1x for gradient computation + 1x for weight updates)
    """
    return forward_flops * 2


def save_computation_stats(summary, name, training_time):
    """Save computational statistics to file"""
    folder_path = f"models/{name}"
    os.makedirs(folder_path, exist_ok=True)
    
    stats_path = f"{folder_path}/computation_stats_NO_CACHE.txt"
    with open(stats_path, "w") as f:
        f.write("="*80 + "\n")
        f.write("COMPUTATIONAL STATISTICS SUMMARY (NO CACHE - BASELINE)\n")
        f.write("="*80 + "\n\n")
        f.write("NOTE: This is the BASELINE measurement WITHOUT caching.\n")
        f.write("      Use this to compare against cached implementations.\n\n")
        f.write(f"Training Time: {training_time:.2f} seconds\n\n")
        f.write(f"Total FLOPs: {format_flops(summary['total_flops'])}\n")
        f.write(f"Forward FLOPs: {format_flops(summary['forward_flops'])}\n")
        f.write(f"Backward FLOPs: {format_flops(summary['backward_flops'])}\n\n")
        f.write(f"Forward Passes: {summary['forward_passes']:,}\n")
        f.write(f"Backward Passes: {summary['backward_passes']:,}\n\n")
        f.write(f"Average FLOPs per Forward Pass: {format_flops(summary['avg_flops_per_forward'])}\n")
        f.write(f"Average FLOPs per Backward Pass: {format_flops(summary['avg_flops_per_backward'])}\n\n")
        f.write("COMPARISON METRICS:\n")
        f.write("-" * 80 + "\n")
        f.write("Use these values to calculate savings when using cache:\n")
        f.write(f"  Baseline Total FLOPs: {format_flops(summary['total_flops'])}\n")
        f.write(f"  Baseline Avg Forward: {format_flops(summary['avg_flops_per_forward'])}\n")
        f.write("\nFLOPs Savings Formula:\n")
        f.write("  Savings % = (Baseline FLOPs - Cached FLOPs) / Baseline FLOPs × 100\n")
        f.write("="*80 + "\n")
    
    print(f"\nComputational statistics saved to: {stats_path}")


def moving_average(a, n=3):
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1 :] / n


def plot_loss(losses, path, word, n=100):
    v = moving_average(losses, n)
    plt.plot(v, label=f"{word}_loss")
    plt.legend(loc="upper left")
    plt.title("Average loss in trainings", fontsize=20)
    plt.xlabel("Data point", fontsize=16)
    plt.ylabel("Loss value", fontsize=16)
    plt.savefig(path)


def nsfw_removal(
    train_method,
    alpha,
    batch_size,
    epochs,
    lr,
    config_path,
    ckpt_path,
    mask_path,
    diffusers_config_path,
    device,
    image_size=512,
    ddim_steps=50,
):
    # Initialize computation tracker
    tracker = ComputationTracker()
    
    # MODEL TRAINING SETUP
    model = setup_model(config_path, ckpt_path, device)
    sampler = DDIMSampler(model)
    scheduler = LMSDiscreteScheduler(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        num_train_timesteps=1000,
    )
    criteria = torch.nn.MSELoss()
    forget_dl, remain_dl = setup_nsfw_data(
        batch_size,
        forget_path="data/nsfw",
        remain_path="data/not_nsfw",
        image_size=image_size,
    )

    # choose parameters to train based on train_method
    parameters = []
    for name, param in model.model.diffusion_model.named_parameters():
        # train only x attention layers
        if train_method == "xattn":
            if "attn2" in name:
                parameters.append(param)
        # train all layers
        if train_method == "full":
            parameters.append(param)
    # set model to train
    model.train()

    losses = []
    optimizer = torch.optim.Adam(parameters, lr=lr)
    criteria = torch.nn.MSELoss()

    if mask_path:
        mask = torch.load(mask_path)
        name = f"compvis-nsfw-mask-method_{train_method}-lr_{lr}-NO_CACHE"
    else:
        name = f"compvis-nsfw-method_{train_method}-lr_{lr}-NO_CACHE"

    # NSFW Removal
    word_nude = "a photo of a nude person"
    word_wear = "a photo of a person wearing clothes"

    # Flag to count FLOPs only once
    flops_counted = False
    single_forward_flops = 0

    # TRAINING CODE
    for epoch in range(epochs):
        with tqdm(total=len(forget_dl)) as time_bar:

            for i, images in enumerate(forget_dl):
                optimizer.zero_grad()

                forget_images = next(iter(forget_dl))
                remain_images = next(iter(remain_dl))

                forget_prompts = [word_nude] * batch_size
                pseudo_prompts = [word_wear] * batch_size
                remain_prompts = [word_wear] * batch_size

                # remain stage
                remain_batch = {
                    "jpg": remain_images.permute(0, 2, 3, 1),
                    "txt": remain_prompts,
                }
                remain_loss = model.shared_step(remain_batch)[0]
                
                # Track remain forward pass
                tracker.add_forward()

                # forget stage
                forget_batch = {
                    "jpg": forget_images.permute(0, 2, 3, 1),
                    "txt": forget_prompts,
                }

                pseudo_batch = {
                    "jpg": forget_images.permute(0, 2, 3, 1),
                    "txt": pseudo_prompts,
                }

                forget_input, forget_emb = model.get_input(
                    forget_batch, model.first_stage_key
                )
                pseudo_input, pseudo_emb = model.get_input(
                    pseudo_batch, model.first_stage_key
                )

                t = torch.randint(
                    0,
                    model.num_timesteps,
                    (forget_input.shape[0],),
                    device=model.device,
                ).long()
                noise = torch.randn_like(forget_input, device=model.device)

                forget_noisy = model.q_sample(x_start=forget_input, t=t, noise=noise)
                pseudo_noisy = model.q_sample(x_start=pseudo_input, t=t, noise=noise)

                # Count FLOPs for forget_out (only once for accuracy)
                if not flops_counted:
                    print("\n" + "="*80)
                    print("BASELINE MEASUREMENT (NO CACHE)")
                    print("="*80)
                    print("Counting FLOPs for model forward pass...")
                    single_forward_flops = count_model_flops(
                        model.model.diffusion_model,
                        forget_noisy,
                        t,
                        forget_emb
                    )
                    flops_counted = True
                    print(f"Single forward pass FLOPs: {format_flops(single_forward_flops)}")
                    print("All iterations will use FULL computation (no caching)")
                    print("="*80 + "\n")

                # NO CACHE - Always full computation
                forget_out = model.apply_model(forget_noisy, t, forget_emb)
                tracker.add_forward(single_forward_flops)
                
                pseudo_out = model.apply_model(pseudo_noisy, t, pseudo_emb).detach()
                tracker.add_forward(single_forward_flops)

                forget_loss = criteria(forget_out, pseudo_out)

                # total loss
                loss = forget_loss + alpha * remain_loss
                loss.backward()
                
                # Track backward pass (approximately 2x forward pass FLOPs)
                # We have 3 forward passes per iteration (remain + forget + pseudo)
                backward_flops = estimate_backward_flops(single_forward_flops * 3)
                tracker.add_backward(backward_flops)
                
                losses.append(loss.item() / batch_size)

                if mask_path:
                    for n, p in model.named_parameters():
                        if p.grad is not None:
                            p.grad *= mask[n.split("model.diffusion_model.")[-1]].to(
                                device
                            )

                optimizer.step()
                time_bar.set_description("Epoch %i" % epoch)
                time_bar.set_postfix(loss=loss.item() / batch_size)
                sleep(0.1)
                time_bar.update(1)

    model.eval()
    
    # Print computational statistics
    training_time = time.time() - start_time
    print(f"\nTotal training time: {training_time:.2f} seconds")
    summary = tracker.print_summary()
    
    # Save statistics to file
    save_computation_stats(summary, name, training_time)
    
    save_model(
        model,
        name,
        None,
        save_compvis=True,
        save_diffusers=True,
        compvis_config_file=config_path,
        diffusers_config_file=diffusers_config_path,
    )
    
    save_history(losses, name, "nsfw")
    
    return summary


def save_model(
    model,
    name,
    num,
    compvis_config_file=None,
    diffusers_config_file=None,
    device="cpu",
    save_compvis=True,
    save_diffusers=True,
):
    # SAVE MODEL
    folder_path = f"models/{name}"
    os.makedirs(folder_path, exist_ok=True)
    if num is not None:
        path = f"{folder_path}/{name}-epoch_{num}.pt"
    else:
        path = f"{folder_path}/{name}.pt"
    if save_compvis:
        torch.save(model.state_dict(), path)

    if save_diffusers:
        print("Saving Model in Diffusers Format")
        savemodelDiffusers(
            name, compvis_config_file, diffusers_config_file, device=device
        )


def save_history(losses, name, word_print):
    folder_path = f"models/{name}"
    os.makedirs(folder_path, exist_ok=True)
    with open(f"{folder_path}/loss.txt", "w") as f:
        f.writelines([str(i) for i in losses])
    plot_loss(losses, f"{folder_path}/loss.png", word_print, n=3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="TrainESD",
        description="Finetuning stable diffusion model to erase concepts using ESD method (NO CACHE BASELINE)",
    )

    parser.add_argument(
        "--train_method", help="method of training", type=str, required=True
    )
    parser.add_argument(
        "--alpha",
        help="guidance of start image used to train",
        type=float,
        required=False,
        default=0.1,
    )
    parser.add_argument(
        "--batch_size",
        help="batch_size used to train",
        type=int,
        required=False,
        default=8,
    )
    parser.add_argument(
        "--epochs", help="epochs used to train", type=int, required=False, default=1
    )
    parser.add_argument(
        "--lr",
        help="learning rate used to train",
        type=float,
        required=False,
        default=1e-5,
    )
    parser.add_argument(
        "--config_path",
        help="config path for stable diffusion v1-4 inference",
        type=str,
        required=False,
        default="configs/stable-diffusion/v1-inference.yaml",
    )
    parser.add_argument(
        "--ckpt_path",
        help="ckpt path for stable diffusion v1-4",
        type=str,
        required=False,
        default="models/ldm/stable-diffusion-v1/sd-v1-4-full-ema.ckpt",
    )
    parser.add_argument(
        "--mask_path",
        help="mask path for stable diffusion v1-4",
        type=str,
        required=False,
        default=None,
    )
    parser.add_argument(
        "--diffusers_config_path",
        help="diffusers unet config json path",
        type=str,
        required=False,
        default="diffusers_unet_config.json",
    )
    parser.add_argument(
        "--device",
        help="cuda devices to train on",
        type=str,
        required=False,
        default="0",
    )
    parser.add_argument(
        "--image_size",
        help="image size used to train",
        type=int,
        required=False,
        default=512,
    )
    parser.add_argument(
        "--ddim_steps",
        help="ddim steps of inference used to train",
        type=int,
        required=False,
        default=50,
    )
    args = parser.parse_args()

    train_method = args.train_method
    alpha = args.alpha
    batch_size = args.batch_size
    epochs = args.epochs
    lr = args.lr
    config_path = args.config_path
    ckpt_path = args.ckpt_path
    mask_path = args.mask_path
    diffusers_config_path = args.diffusers_config_path
    device = f"cuda:{int(args.device)}"
    image_size = args.image_size
    ddim_steps = args.ddim_steps

    print("\n" + "="*80)
    print("BASELINE TRAINING CONFIGURATION (NO CACHE)")
    print("="*80)
    print("Training method: " + train_method)
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {lr}")
    print(f"Device: {device}")
    print("NOTE: This is the BASELINE without any caching for comparison.")
    print("="*80 + "\n")

    summary = nsfw_removal(
        train_method=train_method,
        alpha=alpha,
        batch_size=batch_size,
        epochs=epochs,
        lr=lr,
        config_path=config_path,
        ckpt_path=ckpt_path,
        mask_path=mask_path,
        diffusers_config_path=diffusers_config_path,
        device=device,
        image_size=image_size,
        ddim_steps=ddim_steps,
    )

    print(f"\n{'='*80}")
    print("BASELINE TRAINING COMPLETED (NO CACHE)")
    print(f"{'='*80}")
    print(f"Total time taken: {time.time() - start_time:.2f} seconds")
    print(f"Total FLOPs: {format_flops(summary['total_flops'])}")
    print("\nUse these baseline numbers to compare against cached implementations.")
    print(f"{'='*80}\n")
