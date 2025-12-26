"""01_extract_depth.py

Step 1: Extract keyframes from a video and estimate monocular depth for each keyframe.

Model:
- Depth Anything V2 Small (HuggingFace)

Outputs (default):
outputs/<run_name>/01_depth_keyframes/
    frames/       RGB keyframes (PNG)
    depth_vis/    per-frame depth visualization (PNG, normalized 0..255 per frame)
    depth_npy/    raw depth arrays (float32 .npy)

Example:
python scripts/01_extract_depth.py --video_path input.mp4 --run_name demo --interval 1.0
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def estimate_depth(frame_bgr: np.ndarray, image_processor, model, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate depth for a single BGR frame.

    Returns:
        depth_raw: float32 (H, W)
        depth_vis: uint8   (H, W) 0..255 normalized per-frame for visualization
    """
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(frame_rgb)

    inputs = image_processor(images=pil_image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        predicted_depth = outputs.predicted_depth  # (B, H', W')

    # Resize back to original frame size
    prediction = torch.nn.functional.interpolate(
        predicted_depth.unsqueeze(1),
        size=pil_image.size[::-1],  # (H, W)
        mode="bicubic",
        align_corners=False,
    )

    depth = prediction.squeeze().cpu().numpy().astype("float32")

    # Per-frame normalization for visualization only (NOT metric depth).
    d_min = float(depth.min())
    d_max = float(depth.max())
    if d_max - d_min < 1e-8:
        depth_vis = np.zeros_like(depth, dtype=np.uint8)
    else:
        depth_norm = (depth - d_min) / (d_max - d_min + 1e-8)
        depth_vis = (depth_norm * 255.0).clip(0, 255).astype("uint8")

    return depth, depth_vis


def process_video(video_path: str, out_dir: Path, interval_sec: float) -> None:
    frames_dir = ensure_dir(out_dir / "frames")
    depth_vis_dir = ensure_dir(out_dir / "depth_vis")
    depth_npy_dir = ensure_dir(out_dir / "depth_npy")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[depth] Device: {device}")
    print(f"[depth] Loading model: {MODEL_ID}")
    image_processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).to(device)
    model.eval()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0
        print("[video][WARN] FPS not found. Assume 30 FPS.")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(fps * interval_sec)))
    print(f"[video] total_frames={total}, fps={fps:.2f}, step={step} (~{interval_sec:.2f}s)")

    idx = 0
    saved = 0
    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        if idx % step == 0:
            t = idx / fps
            stem = f"frame_{idx:06d}_t{t:.2f}"

            cv2.imwrite(str(frames_dir / f"{stem}.png"), frame_bgr)

            depth_raw, depth_vis = estimate_depth(frame_bgr, image_processor, model, device)
            cv2.imwrite(str(depth_vis_dir / f"{stem}.png"), depth_vis)
            np.save(str(depth_npy_dir / f"{stem}.npy"), depth_raw)

            saved += 1
            if saved % 5 == 0:
                print(f"[video] saved_keyframes={saved} (last={stem})")

        idx += 1

    cap.release()
    print(f"[done] Saved keyframes: {saved}")
    print(f"[done] Output: {out_dir}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Extract keyframes and estimate monocular depth.")
    p.add_argument("--video_path", type=str, required=True, help="Input video path.")
    p.add_argument("--run_name", type=str, default="demo", help="Run name under outputs/<run_name>/")
    p.add_argument("--outputs_root", type=str, default="outputs", help="Root output directory.")
    p.add_argument("--interval", type=float, default=1.0, help="Keyframe interval in seconds.")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    out_dir = Path(args.outputs_root) / args.run_name / "01_depth_keyframes"
    ensure_dir(out_dir)
    process_video(args.video_path, out_dir, interval_sec=args.interval)


if __name__ == "__main__":
    main()
