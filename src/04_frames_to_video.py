"""04_frames_to_video.py

Utility: Stitch image frames into an MP4 video.

Example:
python scripts/04_frames_to_video.py --frames_dir outputs/demo/03_sd_results/sd_outputs --output_path outputs/demo/final_demo.mp4 --fps 8
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
from typing import List, Tuple

import cv2


def list_images(folder: str) -> List[str]:
    paths: List[str] = []
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        paths.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(paths)


def open_writer(output_path: str, fps: float, size: Tuple[int, int]) -> cv2.VideoWriter:
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    for code in ("mp4v", "avc1", "XVID", "MJPG"):
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*code), fps, size)
        if writer.isOpened():
            print(f"[video] Using FOURCC: {code}")
            return writer
        writer.release()
    raise RuntimeError("Failed to open VideoWriter. Try different extension/codecs.")


def main() -> None:
    p = argparse.ArgumentParser(description="Frames to video.")
    p.add_argument("--frames_dir", type=str, required=True, help="Directory containing frames.")
    p.add_argument("--output_path", type=str, required=True, help="Output video path.")
    p.add_argument("--fps", type=float, default=8.0, help="FPS.")
    args = p.parse_args()

    frame_paths = list_images(args.frames_dir)
    if not frame_paths:
        raise RuntimeError(f"No frames found in: {args.frames_dir}")

    first = cv2.imread(frame_paths[0], cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"Failed to read: {frame_paths[0]}")
    h, w = first.shape[:2]

    writer = open_writer(args.output_path, fps=args.fps, size=(w, h))

    written = 0
    for fp in frame_paths:
        fr = cv2.imread(fp, cv2.IMREAD_COLOR)
        if fr is None:
            continue
        if fr.shape[:2] != (h, w):
            fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
        writer.write(fr)
        written += 1

    writer.release()
    print(f"[video] Saved: {args.output_path} (frames={written})")


if __name__ == "__main__":
    main()
