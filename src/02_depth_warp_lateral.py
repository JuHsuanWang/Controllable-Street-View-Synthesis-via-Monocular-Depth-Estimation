"""02_depth_warp_lateral.py

Step 2: Depth-based lateral warping to simulate a small left/right camera translation.

Inputs:
outputs/<run_name>/01_depth_keyframes/depth_npy/   (required)
outputs/<run_name>/01_depth_keyframes/frames/      (optional, for warping RGB)

Outputs:
outputs/<run_name>/02_warp_<direction>/
    warped_depth_npy/
    warped_depth_vis/
    warped_frames/   (only if RGB frames are provided)

Example:
python scripts/02_depth_warp_lateral.py --run_name demo --direction right --max_shift 40 --invert_depth
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def normalize_01(x: np.ndarray) -> np.ndarray:
    x_min = float(x.min())
    x_max = float(x.max())
    if x_max - x_min < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - x_min) / (x_max - x_min + 1e-8)).astype(np.float32)


def compute_shift_map(depth: np.ndarray, max_shift_px: float, invert_depth: bool) -> np.ndarray:
    """Compute per-pixel shift magnitude from normalized depth."""
    d = normalize_01(depth)
    weight = (1.0 - d) if invert_depth else d
    return (weight * float(max_shift_px)).astype(np.float32)


def build_remap(depth: np.ndarray, shift_x: np.ndarray, direction: str) -> Tuple[np.ndarray, np.ndarray]:
    h, w = depth.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    if direction == "right":
        map_x = xs - shift_x  # sample from left to move content right
    elif direction == "left":
        map_x = xs + shift_x  # sample from right to move content left
    else:
        raise ValueError("direction must be 'left' or 'right'")

    map_y = ys
    return map_x, map_y


def warp_float_map(x: np.ndarray, map_x: np.ndarray, map_y: np.ndarray, border_value: float = 0.0) -> np.ndarray:
    return cv2.remap(
        x.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    ).astype(np.float32)


def warp_rgb(frame_bgr: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    return cv2.remap(
        frame_bgr,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def depth_to_vis(depth: np.ndarray) -> np.ndarray:
    d = normalize_01(depth)
    return (d * 255.0).clip(0, 255).astype(np.uint8)


def find_image_by_stem(folder: Path, stem: str) -> Optional[Path]:
    for ext in (".png", ".jpg", ".jpeg"):
        p = folder / (stem + ext)
        if p.exists():
            return p
    return None


def process(depth_npy_dir: Path, frames_dir: Optional[Path], out_dir: Path,
            direction: str, max_shift: float, invert_depth: bool) -> None:
    out_depth_npy = ensure_dir(out_dir / "warped_depth_npy")
    out_depth_vis = ensure_dir(out_dir / "warped_depth_vis")
    out_frames = ensure_dir(out_dir / "warped_frames") if frames_dir else None

    depth_paths = sorted(glob.glob(str(depth_npy_dir / "*.npy")))
    if not depth_paths:
        raise RuntimeError(f"No depth npy files found in: {depth_npy_dir}")

    print(f"[warp] depth_files={len(depth_paths)} direction={direction} max_shift={max_shift}")

    for i, dp in enumerate(depth_paths, 1):
        stem = Path(dp).stem
        depth = np.load(dp).astype(np.float32)

        shift_x = compute_shift_map(depth, max_shift_px=max_shift, invert_depth=invert_depth)
        map_x, map_y = build_remap(depth, shift_x, direction)

        warped_depth = warp_float_map(depth, map_x, map_y, border_value=0.0)
        np.save(str(out_depth_npy / f"{stem}.npy"), warped_depth)
        cv2.imwrite(str(out_depth_vis / f"{stem}.png"), depth_to_vis(warped_depth))

        if frames_dir and out_frames is not None:
            rgb_path = find_image_by_stem(frames_dir, stem)
            if rgb_path:
                fr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
                if fr is not None:
                    cv2.imwrite(str(out_frames / f"{stem}.png"), warp_rgb(fr, map_x, map_y))

        if i % 10 == 0 or i == len(depth_paths):
            print(f"[warp] processed {i}/{len(depth_paths)}")

    print(f"[warp] Done. Output: {out_dir}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Depth-based lateral warping (demo)." )
    p.add_argument("--run_name", type=str, default="demo", help="Run name under outputs/<run_name>/")
    p.add_argument("--outputs_root", type=str, default="outputs", help="Root output directory.")
    p.add_argument("--direction", type=str, choices=["left", "right"], default="right", help="Warp direction.")
    p.add_argument("--max_shift", type=float, default=40.0, help="Max pixel shift for near objects.")
    p.add_argument(
        "--invert_depth",
        action="store_true",
        help="If set, assume 'far = larger' (common for monocular depth). Near pixels shift more using (1 - norm)." ,
    )
    p.add_argument(
        "--no_rgb",
        action="store_true",
        help="If set, only warp depth (skip RGB warping). Useful if you only need depth conditions.",
    )
    return p


def main() -> None:
    args = build_argparser().parse_args()

    base = Path(args.outputs_root) / args.run_name
    depth_npy_dir = base / "01_depth_keyframes" / "depth_npy"
    frames_dir = None if args.no_rgb else (base / "01_depth_keyframes" / "frames")
    out_dir = base / f"02_warp_{args.direction}"

    process(
        depth_npy_dir=depth_npy_dir,
        frames_dir=frames_dir if (frames_dir and frames_dir.exists()) else None,
        out_dir=out_dir,
        direction=args.direction,
        max_shift=args.max_shift,
        invert_depth=args.invert_depth,
    )


if __name__ == "__main__":
    main()
