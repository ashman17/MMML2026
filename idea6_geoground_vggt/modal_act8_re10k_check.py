"""Quick 5-second CPU check of Hualingchu/RealEstate10K_test `.torch` chunk structure & yaw distribution."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import modal

APP_NAME = "mmml-idea6-act8-re10k-check"
VOLUME_NAME = "mmml-idea6-geoground-vggt"
VOLUME_MOUNT = "/vol"

check_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "huggingface_hub>=0.26.0", "pillow>=10.0.0", "numpy>=1.26.0,<2.3.0")
    .env({"HF_HOME": f"{VOLUME_MOUNT}/hf_cache"})
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(image=check_image, cpu=2, memory=8192, volumes={VOLUME_MOUNT: vol}, timeout=300)
def inspect_re10k_chunk() -> dict[str, Any]:
    import io
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from PIL import Image

    p = hf_hub_download("Hualingchu/RealEstate10K_test", "test/000000.torch", repo_type="dataset")
    chunk = torch.load(p, map_location="cpu", weights_only=False)
    sample = chunk[0]
    info: dict[str, Any] = {
        "file_mb": round(Path(p).stat().st_size / 1e6, 2),
        "n_scenes_in_chunk": len(chunk),
        "keys": list(sample.keys()) if isinstance(sample, dict) else str(type(sample)),
    }
    if isinstance(sample, dict):
        info["key_shapes"] = {
            k: (
                tuple(v.shape)
                if hasattr(v, "shape")
                else (f"list[{len(v)}]" if isinstance(v, list) else str(type(v)))
            )
            for k, v in sample.items()
        }
        # Decode first image
        imgs = sample.get("images", [])
        if imgs:
            im0 = Image.open(io.BytesIO(imgs[0].numpy().tobytes()))
            info["first_img_size"] = im0.size

        # Inspect max pairwise yaw across all scenes in chunk 0
        # PixelSplat cameras format: (N, 18) where cols [0:4]=fx,fy,cx,cy, cols [6:18]=w2c 3x4 row-major
        max_yaws = []
        n_frames_list = []
        for sc in chunk:
            cams = sc["cameras"].float().numpy()
            n_frames_list.append(len(cams))
            w2c = cams[:, 6:18].reshape(-1, 3, 4)
            R0 = w2c[0, :, :3]
            # Forward vector in world frame is row 2 of w2c (OpenCV camera +z)
            fwd = w2c[:, 2, :3]  # (N, 3)
            # Pairwise angle between first and all other frames (or max across subsampled frames)
            sub = fwd[:: max(1, len(fwd) // 20)]
            dots = np.clip(sub @ sub.T, -1.0, 1.0)
            angles = np.degrees(np.arccos(dots))
            max_yaws.append(float(angles.max()))
        arr = np.array(max_yaws)
        info["n_frames_min_med_max"] = [int(min(n_frames_list)), int(np.median(n_frames_list)), int(max(n_frames_list))]
        info["max_rot_deg_percentiles_10_50_75_90_max"] = [
            round(float(x), 1) for x in np.percentile(arr, [10, 50, 75, 90, 100])
        ]
        info["frac_scenes_gt_45deg"] = round(float((arr >= 45.0).mean()), 3)
        info["frac_scenes_gt_75deg"] = round(float((arr >= 75.0).mean()), 3)
        info["frac_scenes_gt_90deg"] = round(float((arr >= 90.0).mean()), 3)
        info["frac_scenes_gt_120deg"] = round(float((arr >= 120.0).mean()), 3)
    return info


@app.local_entrypoint()
def main():
    res = inspect_re10k_chunk.remote()
    print(json.dumps(res, indent=2))
