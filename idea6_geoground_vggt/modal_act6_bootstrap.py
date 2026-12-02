"""Act 6 Step 1: VLM x VGGT Self-Supervised 3D Object-Camera & Object-Object Grounding Bootstrap.

Strictly outside MMSI-Bench (runs ONLY on static 2-view `SAT_train` indoor pairs):
  1. Frozen `Qwen/Qwen3-VL-8B-Instruct` (vLLM on L40S) detects 2-3 prominent named objects + 2D
     bounding boxes `[x1, y1, x2, y2]` (0..1000) on square-padded Image 1 of 2,500 static
     `SAT_train` camera-motion pairs.
  2. Each VLM-detected 2D box is analytically lifted into 3D coordinates in BOTH Camera 1 and
     Camera 2 frames using VGGT-1B's cached aligned 8x8 3D point maps (`pts_cam1`, `pts_cam2`,
     `pts_conf`), producing clean, unambiguous 3D `Cam.–Obj.` and `Obj.–Obj.` spatial grounding
     QA pairs with zero human annotation and zero MMSI leakage.
"""

from __future__ import annotations

import base64
import collections
import io
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "mmml-idea6-act6-bootstrap"
VOLUME_NAME = "mmml-idea6-geoground-vggt"
VOLUME_MOUNT = "/vol"

QWEN3_REPO = "Qwen/Qwen3-VL-8B-Instruct"
QWEN3_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
GRID_SIZE = 8

LOCAL_PKG_DIR = Path(__file__).resolve().parent

vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm>=0.11.0",
        "pyarrow>=18.0.0",
        "pillow>=10.0.0",
        "qwen-vl-utils>=0.0.10",
        "numpy>=1.26.0",
    )
    .env({"HF_HOME": f"{VOLUME_MOUNT}/hf_cache", "VLLM_USE_V1": "1", "PYTHONPATH": "/root"})
    .add_local_dir(str(LOCAL_PKG_DIR), remote_path="/root/idea6_geoground_vggt")
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

DETECT_PROMPT = (
    "Identify 2 to 3 prominent, visually distinct objects in this indoor image (such as chair, "
    "table, sofa, lamp, bed, tv, plant, sink, toilet, fridge, cabinet, pillow, door, microwave). "
    "Output ONLY a valid JSON array with exact keys \"label\" (short 1-4 word name) and "
    "\"bbox_2d\" ([x1, y1, x2, y2] integer coordinates in 0..1000). No explanation."
)


def _pad_square_png_b64(raw: Any, size: int = 512) -> str:
    from PIL import Image, ImageOps

    if isinstance(raw, dict) and "bytes" in raw:
        raw = raw["bytes"]
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(bytes(raw)))).convert("RGB")
    w, h = im.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(im, ((side - w) // 2, (side - h) // 2))
    canvas = canvas.resize((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_detections(text: str) -> list[dict[str, Any]]:
    """Robustly parse JSON array of {label, bbox_2d} from Qwen3-VL output."""
    s = text.strip()
    m = re.search(r"\[.*\]", s, re.DOTALL)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
    except Exception:
        return []
    if not isinstance(arr, list):
        return []
    cleaned = []
    seen_labels = set()
    for obj in arr:
        if not isinstance(obj, dict):
            continue
        lbl = re.sub(r"\s+", " ", str(obj.get("label", "")).strip().lower())
        box = obj.get("bbox_2d")
        if not lbl or len(lbl) > 40 or lbl in seen_labels:
            continue
        if not isinstance(box, list) or len(box) != 4:
            continue
        try:
            x1, y1, x2, y2 = [float(v) for v in box]
        except Exception:
            continue
        if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
            continue
        area = ((x2 - x1) / 1000.0) * ((y2 - y1) / 1000.0)
        if area < 0.01 or area > 0.55:
            continue
        seen_labels.add(lbl)
        cleaned.append({"label": lbl, "bbox_2d": [x1, y1, x2, y2]})
    return cleaned[:3]


def _lift_box_to_3d(
    box: list[float],
    pts_cam1_view: Any,  # (64, 3) numpy
    pts_cam2_view: Any,  # (64, 3) numpy
    conf_view: Any,      # (64, 1) numpy
) -> tuple[Any, Any, float, tuple[int, int]] | None:
    """Lift a 2D [x1,y1,x2,y2] (0..1000) box on square-padded Image 1 to confidence-weighted 3D coords."""
    import numpy as np

    x1, y1, x2, y2 = box
    # Shrink to inner 65% of box to avoid background spill at edges
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    hw, hh = 0.325 * (x2 - x1), 0.325 * (y2 - y1)
    ix1, ix2 = max(0.0, cx - hw), min(999.9, cx + hw)
    iy1, iy2 = max(0.0, cy - hh), min(999.9, cy + hh)

    c_start = int(ix1 / 1000.0 * GRID_SIZE)
    c_end = min(GRID_SIZE - 1, int(ix2 / 1000.0 * GRID_SIZE))
    r_start = int(iy1 / 1000.0 * GRID_SIZE)
    r_end = min(GRID_SIZE - 1, int(iy2 / 1000.0 * GRID_SIZE))

    p1_grid = pts_cam1_view.reshape(GRID_SIZE, GRID_SIZE, 3).astype(np.float64)
    p2_grid = pts_cam2_view.reshape(GRID_SIZE, GRID_SIZE, 3).astype(np.float64)
    cf_grid = conf_view.reshape(GRID_SIZE, GRID_SIZE).astype(np.float64)

    sub_p1 = p1_grid[r_start : r_end + 1, c_start : c_end + 1].reshape(-1, 3)
    sub_p2 = p2_grid[r_start : r_end + 1, c_start : c_end + 1].reshape(-1, 3)
    sub_cf = np.clip(cf_grid[r_start : r_end + 1, c_start : c_end + 1].reshape(-1), 1e-4, 50.0)

    mean_conf = float(np.mean(sub_cf))
    if mean_conf < 0.8:
        return None
    w = sub_cf / np.sum(sub_cf)
    X1 = np.sum(sub_p1 * w[:, None], axis=0)
    X2 = np.sum(sub_p2 * w[:, None], axis=0)
    center_rc = (min(GRID_SIZE - 1, int(cy / 1000.0 * GRID_SIZE)), min(GRID_SIZE - 1, int(cx / 1000.0 * GRID_SIZE)))
    return X1, X2, mean_conf, center_rc


@app.function(
    image=vllm_image,
    gpu="L40S",
    volumes={VOLUME_MOUNT: vol},
    cpu=4,
    memory=32768,
    timeout=1800,
)
def bootstrap_sat_3d_objects(n_scenes: int = 2500) -> dict[str, Any]:
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from vllm import LLM, SamplingParams

    cache_dir = Path(VOLUME_MOUNT) / "feature_cache"
    sat_dir = Path(VOLUME_MOUNT) / "sat_parquet"
    out_dir = Path(VOLUME_MOUNT) / "act6_bootstrap"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_cache = torch.load(cache_dir / "sat_train.pt", map_location="cpu", weights_only=False)
    meta = train_cache["meta"]

    # Pick static 2-view camera-motion scenes (where static-scene rigid lifting X2 = R2 X1 + t2 is exact!)
    cam_pos_idxs = [i for i, m in enumerate(meta) if m["task_group"] == "cam_motion"]
    # Also include static obj_movement scenes ("no objects moved") for even more static rooms!
    static_obj_idxs = [i for i, m in enumerate(meta) if m["task_group"] == "obj_motion" and int(m["obj_moved"]) == 0]
    pool_idxs = cam_pos_idxs + static_obj_idxs
    sel_idxs = pool_idxs[:n_scenes]

    gidx_by_pos = {pos: int(meta[pos]["sample_id"].split("_")[-1]) for pos in sel_idxs}
    needed_gidxs = set(gidx_by_pos.values())
    print(f"Bootstrapping 3D object grounding on {len(sel_idxs)} static SAT_train 2-view scenes...")

    # Read Image 1 AND Image 2 bytes for selected static scenes (so we can lift objects from BOTH views!)
    pf = pq.ParquetFile(sat_dir / "SAT_train.parquet")
    imgs_b64_v1: dict[int, str] = {}
    imgs_b64_v2: dict[int, str] = {}
    row_idx = 0
    t0 = time.time()
    for batch in pf.iter_batches(batch_size=128, columns=["image_bytes"]):
        n = batch.num_rows
        hit = [i for i in range(n) if (row_idx + i) in needed_gidxs]
        if hit:
            col = batch.column("image_bytes").to_pylist()
            for i in hit:
                gidx = row_idx + i
                imgs_b64_v1[gidx] = _pad_square_png_b64(col[i][0], size=512)
                imgs_b64_v2[gidx] = _pad_square_png_b64(col[i][1], size=512)
        row_idx += n
        if len(imgs_b64_v1) == len(needed_gidxs):
            break
    print(f"Prepared {len(imgs_b64_v1)} image pairs in {time.time() - t0:.1f}s")

    # Run frozen Qwen3-VL-8B via vLLM to detect prominent objects + 2D bboxes on Image 1 (and Image 2 for half!)
    llm = LLM(
        model=QWEN3_REPO,
        revision=QWEN3_REV,
        dtype="bfloat16",
        max_model_len=4096,
        limit_mm_per_prompt={"image": 1},
        gpu_memory_utilization=0.90,
        seed=0,
    )
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=200, seed=0)

    # Detect on Image 1 for all n_scenes, plus Image 2 for first 1200 (doubles view diversity & back-quadrants!)
    jobs = [(pos, 0, imgs_b64_v1[gidx_by_pos[pos]]) for pos in sel_idxs]
    jobs += [(pos, 1, imgs_b64_v2[gidx_by_pos[pos]]) for pos in sel_idxs[:1200]]

    convs = [
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": b64}},
                    {"type": "text", "text": DETECT_PROMPT},
                ],
            }
        ]
        for _, _, b64 in jobs
    ]
    t1 = time.time()
    outputs = llm.chat(messages=convs, sampling_params=sp)
    print(f"VLM 2D object grounding finished {len(jobs)} images in {time.time() - t1:.1f}s")

    # Analytically lift detected 2D boxes into 3D Camera 1 & Camera 2 frames using cached VGGT 3D point maps!
    pts_c1_all = train_cache["pts_cam1"].numpy()  # (6000, 2, 64, 3)
    pts_c2_all = train_cache["pts_cam2"].numpy()  # (6000, 2, 64, 3)
    conf_all = train_cache["pts_conf"].numpy()    # (6000, 2, 64, 1)

    cam_obj_records: list[dict[str, Any]] = []
    obj_obj_records: list[dict[str, Any]] = []
    cam_obj_quad_counts = collections.Counter()
    obj_obj_quad_counts = collections.Counter()
    n_parsed_imgs = 0

    for (pos, view_idx, _), out in zip(jobs, outputs):
        txt = out.outputs[0].text if out.outputs else ""
        dets = _parse_detections(txt)
        if not dets:
            continue
        n_parsed_imgs += 1

        lifted = []
        for det in dets:
            res = _lift_box_to_3d(
                det["bbox_2d"],
                pts_c1_all[pos, view_idx],
                pts_c2_all[pos, view_idx],
                conf_all[pos, view_idx],
            )
            if res is None:
                continue
            X1, X2, mconf, center_rc = res
            lifted.append(
                {
                    "label": det["label"],
                    "bbox_2d": det["bbox_2d"],
                    "center_rc": list(center_rc),
                    "X1": X1.tolist(),
                    "X2": X2.tolist(),
                    "conf": round(mconf, 3),
                }
            )

        # 1. Build Cam.–Obj. 3D grounding targets: query object detected in `view_idx` relative to the OTHER camera!
        #    - If detected in Image 1 (view_idx=0), query relative to Camera 2 (use X2!)
        #    - If detected in Image 2 (view_idx=1), query relative to Camera 1 (use X1!)
        for obj in lifted:
            if view_idx == 0:
                X_q = obj["X2"]
                query_cam = 2
            else:
                X_q = obj["X1"]
                query_cam = 1
            xq, yq, zq = float(X_q[0]), float(X_q[1]), float(X_q[2])
            horiz_r = math.hypot(xq, zq)
            if horiz_r < 0.08:
                continue
            # Require clear angular separation from x=0 and z=0 axes (>= ~11 deg margin)
            if abs(xq) < 0.18 * horiz_r or abs(zq) < 0.18 * horiz_r:
                continue
            fb = "front" if zq > 0 else "back"
            lr = "right" if xq > 0 else "left"
            quad = f"{fb} {lr}"
            cam_obj_quad_counts[quad] += 1
            cam_obj_records.append(
                {
                    "cache_pos": int(pos),
                    "gidx": int(gidx_by_pos[pos]),
                    "source_view": int(view_idx + 1),
                    "query_cam": int(query_cam),
                    "label": obj["label"],
                    "center_rc": obj["center_rc"],
                    "X_in_query_cam": [round(xq, 4), round(yq, 4), round(zq, 4)],
                    "quadrant": quad,
                    "conf": obj["conf"],
                }
            )

        # 2. Build Obj.–Obj. 3D grounding targets for pairs of distinct objects in the same view!
        if len(lifted) >= 2:
            for a_i in range(len(lifted)):
                for b_i in range(a_i + 1, len(lifted)):
                    oa, ob = lifted[a_i], lifted[b_i]
                    if oa["label"] == ob["label"]:
                        continue
                    # Use Camera 1 frame (world frame of the scene)
                    dx = float(oa["X1"][0]) - float(ob["X1"][0])
                    dz = float(oa["X1"][2]) - float(ob["X1"][2])
                    sep = math.hypot(dx, dz)
                    if sep < 0.12:
                        continue
                    if abs(dx) < 0.20 * sep or abs(dz) < 0.20 * sep:
                        continue
                    # With Image 1 forward (+z) = North, right (+x) = East:
                    ns = "north" if dz > 0 else "south"
                    ew = "east" if dx > 0 else "west"
                    cardinal = f"{ns}{ew}"  # northeast, northwest, southeast, southwest
                    obj_obj_quad_counts[cardinal] += 1
                    obj_obj_records.append(
                        {
                            "cache_pos": int(pos),
                            "gidx": int(gidx_by_pos[pos]),
                            "source_view": int(view_idx + 1),
                            "target_label": oa["label"],
                            "anchor_label": ob["label"],
                            "target_rc": oa["center_rc"],
                            "anchor_rc": ob["center_rc"],
                            "delta_xz": [round(dx, 4), round(dz, 4)],
                            "cardinal": cardinal,
                        }
                    )

    payload = {
        "n_scenes": len(sel_idxs),
        "n_images_queried": len(jobs),
        "n_images_parsed": n_parsed_imgs,
        "n_cam_obj": len(cam_obj_records),
        "cam_obj_quad_counts": dict(cam_obj_quad_counts),
        "n_obj_obj": len(obj_obj_records),
        "obj_obj_quad_counts": dict(obj_obj_quad_counts),
        "sample_cam_obj": cam_obj_records[:5],
        "sample_obj_obj": obj_obj_records[:5],
    }

    (out_dir / "cam_obj_bootstrapped.jsonl").write_text(
        "\n".join(json.dumps(r) for r in cam_obj_records) + "\n", encoding="utf-8"
    )
    (out_dir / "obj_obj_bootstrapped.jsonl").write_text(
        "\n".join(json.dumps(r) for r in obj_obj_records) + "\n", encoding="utf-8"
    )
    (out_dir / "bootstrap_stats.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    vol.commit()
    return payload


@app.local_entrypoint()
def main(n_scenes: int = 2500):
    stats = bootstrap_sat_3d_objects.remote(n_scenes=n_scenes)
    out_dir = LOCAL_PKG_DIR / "outputs" / "act6_bootstrap"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bootstrap_stats.json").write_text(json.dumps(stats, indent=2))
    print("\n=== ACT 6 VLM x VGGT BOOTSTRAP STATS ===")
    print(json.dumps(stats, indent=2))
