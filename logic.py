import torch
import gc
import numpy as np
from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
from diffusers import EulerAncestralDiscreteScheduler, DPMSolverMultistepScheduler, DDIMScheduler
from PIL import Image, ImageDraw

def load_models_cached():
    """Loads Stable Diffusion models to GPU."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading models to {device}...")

    # Text to Image Pipeline
    pipe_txt2img = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16
    ).to(device)

    # Img2Img Pipeline (Used as a bulletproof fallback for inpainting)
    pipe_img2img = StableDiffusionImg2ImgPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16
    ).to(device)

    return pipe_txt2img, pipe_img2img

def flush_memory():
    """Clears CUDA memory to prevent OOM errors."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("Memory flushed")

def set_scheduler(pipe, scheduler_name):
    """Swaps the scheduler of the pipeline."""
    if scheduler_name == "Euler A":
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    elif scheduler_name == "DPM++":
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    elif scheduler_name == "DDIM":
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    return pipe

def generate_image(pipe, prompt, neg_prompt, seed, steps, cfg, num_images=1, scheduler_name="Euler A"):
    """Generates images from text."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device).manual_seed(int(seed))
    pipe = set_scheduler(pipe, scheduler_name)

    result = pipe(
        prompt=[prompt] * num_images,
        negative_prompt=[neg_prompt] * num_images,
        guidance_scale=cfg,
        num_inference_steps=steps,
        generator=generator
    ).images

    return result

def create_mask_from_canvas(canvas_image_data):
    """Creates a proper PIL mask from canvas RGBA data."""
    mask_array = np.where(canvas_image_data[:, :, 3] > 0, 255, 0).astype(np.uint8)
    mask = Image.fromarray(mask_array, mode='L')
    return mask

def run_inpainting_fallback(pipe_img2img, original_image, mask_image, prompt, strength=0.85):
    """
    BULLETPROOF INPAINTING FALLBACK.
    Instead of relying on the finicky InpaintPipeline, this uses Img2Img 
    to generate a new variation, and then uses PIL.Image.composite to physically 
    cut and paste the new generation into the original image using the mask.
    """
    target_size = (512, 512)
    original_resized = original_image.convert("RGB").resize(target_size)
    mask_resized = mask_image.convert("L").resize(target_size)

    # 1. Generate a brand new image variation based on the prompt + original image
    print("Generating variation...")
    generated_variation = pipe_img2img(
        prompt=prompt,
        image=original_resized,
        strength=strength, # High strength = completely new image
        num_inference_steps=30
    ).images[0]

    # 2. Hard composite: Paste the generated variation ONLY where the mask is white
    print("Compositing mask...")
    final_result = Image.composite(generated_variation, original_resized, mask_resized)
    
    return final_result

def prepare_outpainting(image, expand_pixels=128):
    """Prepares an image for outpainting by expanding the canvas."""
    w, h = image.size
    new_w = w + 2 * expand_pixels
    new_h = h + 2 * expand_pixels

    new_image = Image.new("RGB", (new_w, new_h), (255, 255, 255))
    new_image.paste(image, (expand_pixels, expand_pixels))

    mask = Image.new("L", (new_w, new_h), 255)
    draw = ImageDraw.Draw(mask)
    draw.rectangle([expand_pixels, expand_pixels, expand_pixels + w, expand_pixels + h], fill=0)

    return new_image, mask
