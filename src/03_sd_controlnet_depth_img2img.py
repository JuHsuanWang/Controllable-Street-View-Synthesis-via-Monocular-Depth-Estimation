"""03_sd_controlnet_depth_img2img.py

Step 3: Generate novel-view frames using Stable Diffusion img2img + ControlNet(Depth).

Inputs (default):
outputs/<run_name>/02_warp_<direction>/warped_frames/
outputs/<run_name>/02_warp_<direction>/warped_depth_vis/

Outputs:
outputs/<run_name>/03_sd_results/
    sd_outputs/             generated frames (PNG)
    sd_outputs_video.mp4    (optional, if --save_video)

Example:
python scripts/03_sd_controlnet_depth_img2img.py --run_name demo --direction right --prompt "a realistic street scene" --save_video
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def list_images(folder: Path) -> List[Path]:
    paths: List[Path] = []
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        paths += list(folder.glob(ext))
    return sorted(paths)


def open_video_writer(output_path: Path, fps: float, size: Tuple[int, int]) -> cv2.VideoWriter:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc_candidates = ["mp4v", "avc1", "XVID", "MJPG"]
    for code in fourcc_candidates:
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*code), fps, size)
        if writer.isOpened():
            print(f"[video] Using FOURCC: {code}")
            return writer
        writer.release()
    raise RuntimeError("Failed to open VideoWriter. Try another extension/codecs.")


def frames_to_video(frames_dir: Path, output_path: Path, fps: float = 8.0) -> None:
    frame_paths = list_images(frames_dir)
    if not frame_paths:
        raise RuntimeError(f"No frames found in: {frames_dir}")
    first = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"Failed to read: {frame_paths[0]}")
    h, w = first.shape[:2]
    writer = open_video_writer(output_path, fps=fps, size=(w, h))

    written = 0
    for p in frame_paths:
        fr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if fr is None:
            continue
        if fr.shape[:2] != (h, w):
            fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
        writer.write(fr)
        written += 1

    writer.release()
    print(f"[video] Saved: {output_path} (frames={written})")


def load_depth_gray_as_rgb(path: Path, target_size: Optional[Tuple[int, int]] = None) -> Image.Image:
    """Load grayscale depth PNG and convert to 3-channel RGB (ControlNet requires 3 channels)."""
    img = Image.open(path).convert("L")
    if target_size is not None:
        img = img.resize(target_size, Image.BILINEAR)
    arr = np.array(img)
    rgb = np.stack([arr] * 3, axis=-1).astype(np.uint8)
    return Image.fromarray(rgb)


def inpaint_black_holes(frame_bgr: np.ndarray, radius: int = 5) -> np.ndarray:
    """Optional: inpaint black holes introduced by warping."""
    mask = cv2.inRange(frame_bgr, (0, 0, 0), (0, 0, 0))
    return cv2.inpaint(frame_bgr, mask, inpaintRadius=radius, flags=cv2.INPAINT_TELEA)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SD img2img + ControlNet(Depth) on warped frames.")
    p.add_argument("--run_name", type=str, default="demo", help="Run name under outputs/<run_name>/")
    p.add_argument("--outputs_root", type=str, default="outputs", help="Root output directory.")
    p.add_argument("--direction", type=str, choices=["left", "right"], default="right", help="Which warp folder to use.")
    p.add_argument("--prompt", type=str, default="a realistic street scene, daytime", help="Text prompt.")
    p.add_argument("--num_steps", type=int, default=30, help="Diffusion inference steps.")
    p.add_argument("--guidance_scale", type=float, default=7.5, help="CFG guidance scale.")
    p.add_argument("--strength", type=float, default=0.6, help="img2img strength (0..1).")
    p.add_argument("--limit", type=int, default=100, help="Max number of frames. <=0 for all.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument("--controlnet_scale", type=float, default=0.9, help="ControlNet conditioning scale.")
    p.add_argument("--enable_inpainting", action="store_true", help="Inpaint warp holes before SD.")
    p.add_argument("--save_video", action="store_true", help="Compile outputs into a video.")
    p.add_argument("--video_fps", type=float, default=8.0, help="FPS for output video.")
    return p


def main() -> None:
    args = build_argparser().parse_args()

    base = Path(args.outputs_root) / args.run_name
    warped_dir = base / f"02_warp_{args.direction}"
    frames_dir = warped_dir / "warped_frames"
    depth_dir = warped_dir / "warped_depth_vis"

    out_dir = ensure_dir(base / "03_sd_results")
    sd_out_dir = ensure_dir(out_dir / "sd_outputs")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[sd] Device: {device}")

    print("[sd] Loading ControlNet(Depth) and SD1.5...")
    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/sd-controlnet-depth",
        torch_dtype=torch.float16,
    ).to(device)

    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        controlnet=controlnet,
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to(device)

    # CPU offload helps if you have limited VRAM.
    pipe.enable_model_cpu_offload()

    frame_paths = list_images(frames_dir)
    if not frame_paths:
        raise RuntimeError(f"No images found in: {frames_dir}")
    if args.limit > 0:
        frame_paths = frame_paths[: args.limit]

    sample = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    if sample is None:
        raise RuntimeError(f"Failed to read: {frame_paths[0]}")
    orig_h, orig_w = sample.shape[:2]
    sd_w = max(8, (orig_w // 8) * 8)
    sd_h = max(8, (orig_h // 8) * 8)
    print(f"[sd] Input size=(W={orig_w},H={orig_h}) -> SD size=(W={sd_w},H={sd_h})")

    negative_prompt = (
        "cartoon, painting, illustration, anime, 3d render, "
        "(deformed, distorted, disfigured:1.3), poorly drawn, bad quality, "
        "low resolution, blurry, noisy, ugly, text, watermark, signature"
    )

    autocast_ctx = torch.autocast("cuda") if device.type == "cuda" else nullcontext()

    for i, frame_path in enumerate(frame_paths, 1):
        stem = frame_path.stem
        depth_path = depth_dir / f"{stem}.png"
        if not depth_path.exists():
            print(f"[sd][WARN] Missing depth for {stem}, skipping.")
            continue

        frame_bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if frame_bgr is None:
            continue

        if args.enable_inpainting:
            frame_bgr = inpaint_black_holes(frame_bgr, radius=5)

        init_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        init = Image.fromarray(init_rgb).resize((sd_w, sd_h), Image.BILINEAR)

        control = load_depth_gray_as_rgb(depth_path, target_size=(sd_w, sd_h))

        with autocast_ctx:
            gen = torch.Generator(device=device).manual_seed(args.seed)
            out = pipe(
                prompt=args.prompt,
                negative_prompt=negative_prompt,
                image=init,
                control_image=control,
                num_inference_steps=args.num_steps,
                guidance_scale=args.guidance_scale,
                strength=args.strength,
                controlnet_conditioning_scale=args.controlnet_scale,
                generator=gen,
            )

        img = out.images[0].resize((orig_w, orig_h), Image.BILINEAR)
        img.save(sd_out_dir / f"{stem}_sd.png")

        if i % 10 == 0 or i == len(frame_paths):
            print(f"[sd] processed {i}/{len(frame_paths)}")

    print(f"[sd] Done. Outputs: {sd_out_dir}")

    if args.save_video:
        frames_to_video(sd_out_dir, out_dir / "sd_outputs_video.mp4", fps=args.video_fps)


if __name__ == "__main__":
    main()
