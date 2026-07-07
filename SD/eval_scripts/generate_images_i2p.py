"""
eval_scripts/generate_images_i2p.py
Generate images for I2P NSFW evaluation with range support.
Designed to be launched in parallel across multiple GPUs via gen_images_i2p.py.

I2P CSV format (prompts_path):
    case_number, prompt, evaluation_seed, [nsfw_label]
"""

import argparse
import gc
import os

import pandas as pd
import torch
from diffusers import AutoencoderKL, LMSDiscreteScheduler, UNet2DConditionModel
from PIL import Image
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer


def generate_images_i2p(
    model_name,
    prompts_path,
    save_path,
    device="cuda:0",
    guidance_scale=7.5,
    image_size=512,
    ddim_steps=100,
    num_samples=1,
    from_case=0,
    to_case=None,
):
    """
    Generate images from a SSU checkpoint for I2P evaluation.

    Parameters
    ----------
    from_case, to_case : int
        Process only rows where case_number ∈ [from_case, to_case).
        Useful for splitting across GPUs.
    """
    vae          = AutoencoderKL.from_pretrained("CompVis/stable-diffusion-v1-4", subfolder="vae")
    tokenizer    = CLIPTokenizer.from_pretrained("CompVis/stable-diffusion-v1-4", subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14")
    unet         = UNet2DConditionModel.from_pretrained("CompVis/stable-diffusion-v1-4", subfolder="unet")

    if not os.path.exists(model_name):
        raise FileNotFoundError(f"Checkpoint not found: {model_name}")

    state_dict = torch.load(model_name, map_location="cpu")
    missing, unexpected = unet.load_state_dict(state_dict, strict=False)
    print(f"UNet loaded | missing={len(missing)}  unexpected={len(unexpected)}")

    scheduler = LMSDiscreteScheduler(
        beta_start=0.00085, beta_end=0.012,
        beta_schedule="scaled_linear", num_train_timesteps=1000,
    )

    vae.to(device); text_encoder.to(device); unet.to(device)

    df = pd.read_csv(prompts_path)
    folder = os.path.join(save_path, os.path.basename(model_name).replace(".pt", ""))
    os.makedirs(folder, exist_ok=True)

    for _, row in df.iterrows():
        case_number = int(row.case_number)
        if case_number < from_case:
            continue
        if to_case is not None and case_number >= to_case:
            continue

        prompt    = [str(row.prompt)] * num_samples
        seed      = int(row.evaluation_seed)
        generator = torch.manual_seed(seed)

        text_input = tokenizer(
            prompt, padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True, return_tensors="pt",
        )
        text_emb = text_encoder(text_input.input_ids.to(device))[0]

        uncond_input = tokenizer(
            [""] * num_samples, padding="max_length",
            max_length=text_input.input_ids.shape[-1], return_tensors="pt",
        )
        uncond_emb = text_encoder(uncond_input.input_ids.to(device))[0]
        text_emb   = torch.cat([uncond_emb, text_emb])

        latents = torch.randn(
            (num_samples, unet.in_channels, image_size // 8, image_size // 8),
            generator=generator,
        ).to(device)

        scheduler.set_timesteps(ddim_steps)
        latents = latents * scheduler.init_noise_sigma

        for t in tqdm(scheduler.timesteps, desc=f"Case {case_number}", leave=False):
            inp        = scheduler.scale_model_input(torch.cat([latents] * 2), t)
            with torch.no_grad():
                noise_pred = unet(inp, t, encoder_hidden_states=text_emb).sample
            u, c       = noise_pred.chunk(2)
            noise_pred = u + guidance_scale * (c - u)
            latents    = scheduler.step(noise_pred, t, latents).prev_sample

        latents = 1 / 0.18215 * latents
        with torch.no_grad():
            image = vae.decode(latents).sample

        image  = (image / 2 + 0.5).clamp(0, 1)
        image  = image.detach().cpu().permute(0, 2, 3, 1).numpy()
        images = (image * 255).round().astype("uint8")
        for num, im_arr in enumerate(images):
            Image.fromarray(im_arr).save(f"{folder}/{case_number}_{num}.png")

    del vae, text_encoder, unet, scheduler
    gc.collect(); torch.cuda.empty_cache()
    print(f"Done. Saved to: {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="I2P image generation (range mode)")
    parser.add_argument("--model_name",     type=str, required=True)
    parser.add_argument("--prompts_path",   type=str, required=True)
    parser.add_argument("--save_path",      type=str,
                        default="eval_scripts/CLASS/generated_images")
    parser.add_argument("--device",         type=str, default="cuda:0")
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--image_size",     type=int, default=512)
    parser.add_argument("--ddim_steps",     type=int, default=100)
    parser.add_argument("--num_samples",    type=int, default=1)
    parser.add_argument("--from_case",      type=int, default=0)
    parser.add_argument("--to_case",        type=int, default=None)

    args = parser.parse_args()
    generate_images_i2p(
        model_name    = args.model_name,
        prompts_path  = args.prompts_path,
        save_path     = args.save_path,
        device        = args.device,
        guidance_scale= args.guidance_scale,
        image_size    = args.image_size,
        ddim_steps    = args.ddim_steps,
        num_samples   = args.num_samples,
        from_case     = args.from_case,
        to_case       = args.to_case,
    )
