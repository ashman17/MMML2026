"""Verbatim copies from idea6_geoground_vggt/modal_act6_bootstrap.py (read-only source; SHA-256 in lock.json).

DETECT_PROMPT, _pad_square_png (body of _pad_square_png_b64 without the base64 step), _parse_detections and
_lift_box_to_3d are unchanged apart from returning a PIL image instead of a data URL. GRID_SIZE = 8.
"""
from __future__ import annotations

import io
import json
import re
from typing import Any

GRID_SIZE = 8

DETECT_PROMPT = (
    "Identify 2 to 3 prominent, visually distinct objects in this indoor image (such as chair, "
    "table, sofa, lamp, bed, tv, plant, sink, toilet, fridge, cabinet, pillow, door, microwave). "
    "Output ONLY a valid JSON array with exact keys \"label\" (short 1-4 word name) and "
    "\"bbox_2d\" ([x1, y1, x2, y2] integer coordinates in 0..1000). No explanation."
)


def pad_square_pil(raw: bytes, size: int = 512):
    from PIL import Image, ImageOps

    im = ImageOps.exif_transpose(Image.open(io.BytesIO(bytes(raw)))).convert("RGB")
    w, h = im.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(im, ((side - w) // 2, (side - h) // 2))
    return canvas.resize((size, size), Image.Resampling.LANCZOS)


def parse_detections(text: str) -> list[dict[str, Any]]:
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


def lift_box_to_3d(box, pts_cam1_view, pts_cam2_view, conf_view):
    """Lift a 2D [x1,y1,x2,y2] (0..1000) box on the square-padded image to confidence-weighted 3D coords."""
    import numpy as np

    x1, y1, x2, y2 = box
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
