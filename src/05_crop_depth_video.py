"""05_crop_depth_video.py

Optional utility: center-crop depth visualization frames and export to a video.

Example:
python scripts/05_crop_depth_video.py --frames_dir outputs/demo/01_depth_keyframes/depth_vis --output_path outputs/demo/depth_cropped.mp4 --crop_ratio 0.8 --fps 8
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def list_images(folder: Path):
    paths = []
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        paths += list(folder.glob(ext))
    return sorted(paths)


def center_crop(img: np.ndarray, crop_ratio: float) -> np.ndarray:
    if crop_ratio <= 0 or crop_ratio > 1:
        raise ValueError("crop_ratio must be within (0, 1].")
    h, w = img.shape[:2]
    nh = int(round(h * crop_ratio))
    nw = int(round(w * crop_ratio))
    y0 = max(0, (h - nh) // 2)
    x0 = max(0, (w - nw) // 2)
    return img[y0:y0 + nh, x0:x0 + nw]


def open_writer(output_path: str, fps: float, size, is_color: bool):
    out_dir = str(Path(output_path).parent)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for code in ("mp4v", "avc1", "XVID", "MJPG"):
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*code), fps, size, isColor=is_color)
        if writer.isOpened():
            print(f"[video] Using FOURCC: {code}")
            return writer
        writer.release()
    raise RuntimeError("Failed to open VideoWriter. Try different extension/codecs.")


def main() -> None:
    p = argparse.ArgumentParser(description="Crop depth frames and export to MP4.")
    p.add_argument("--frames_dir", type=str, required=True)
    p.add_argument("--output_path", type=str, required=True)
    p.add_argument("--crop_ratio", type=float, default=0.8)
    p.add_argument("--fps", type=float, default=8.0)
    args = p.parse_args()

    frames_dir = Path(args.frames_dir)
    paths = list_images(frames_dir)
    if not paths:
        raise RuntimeError(f"No images found in: {frames_dir}")

    img0 = cv2.imread(str(paths[0]), cv2.IMREAD_UNCHANGED)
    img0 = center_crop(img0, args.crop_ratio)
    is_color = img0.ndim == 3
    h, w = img0.shape[:2]

    writer = open_writer(args.output_path, args.fps, (w, h), is_color=is_color)

    for i, fp in enumerate(paths, 1):
        img = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        img = center_crop(img, args.crop_ratio)
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

        if is_color and img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if (not is_color) and img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        writer.write(img)

        if i % 25 == 0 or i == len(paths):
            print(f"[video] written {i}/{len(paths)}")

    writer.release()
    print(f"[done] Saved: {args.output_path}")


if __name__ == "__main__":
    main()
