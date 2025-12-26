# LiDAR-free StreetCrafter Lite (Simplified)
**Depth-Guided Novel View Synthesis without LiDAR**

This repo contains a small, demo-friendly pipeline inspired by StreetCrafter.
It **does not require LiDAR**. We estimate monocular depth from RGB video (Depth Anything V2 Small),
simulate a small lateral camera motion via depth warping, and generate controlled outputs with
**Stable Diffusion img2img + ControlNet(Depth)**.

## What’s Included
- A cleaned, consistent set of scripts (English comments)
- A single output convention: `outputs/<run_name>/...`
- `requirements.txt`

## Folder Structure
```text
.
├── scripts/
│   ├── 01_extract_depth.py
│   ├── 02_depth_warp_lateral.py
│   ├── 03_sd_controlnet_depth_img2img.py
│   ├── 04_frames_to_video.py
│   └── 05_crop_depth_video.py
├── outputs/                 # generated results (safe to gitignore)
├── requirements.txt
└── README.md
```

## Install
```bash
pip install -r requirements.txt
```

> If you use CUDA, install the PyTorch build matching your CUDA version.

## Quickstart (3 steps)

### 1) Extract keyframes + depth
```bash
python scripts/01_extract_depth.py --video_path input_video.mp4 --run_name demo --interval 1.0
```

Outputs:
```text
outputs/demo/01_depth_keyframes/
├── frames/
├── depth_vis/
└── depth_npy/
```

### 2) Warp depth (and RGB) to simulate lateral motion
```bash
python scripts/02_depth_warp_lateral.py --run_name demo --direction right --max_shift 40 --invert_depth
```

Outputs:
```text
outputs/demo/02_warp_right/
├── warped_depth_npy/
├── warped_depth_vis/
└── warped_frames/
```

### 3) Generate controlled outputs with SD + ControlNet(Depth)
```bash
python scripts/03_sd_controlnet_depth_img2img.py --run_name demo --direction right --prompt "a realistic street scene, daytime" --strength 0.6 --save_video
```

Outputs:
```text
outputs/demo/03_sd_results/
├── sd_outputs/
└── sd_outputs_video.mp4
```

## Notes
- `depth_vis/` is normalized per-frame (for visualization). Use `depth_npy/` for warping.
- The warp is a **demo approximation** (not full 3D reprojection).
- For fewer artifacts, try smaller `--max_shift` and enable `--enable_inpainting` in Step 3.

