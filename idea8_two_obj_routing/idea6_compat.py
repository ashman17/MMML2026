"""Verbatim copies of the Idea 6 helpers needed for fallback F2 (Act 8 `re10k_wb_lora_pose_text`).

Copied (not imported) so the Modal container never receives the idea6 folder, whose outputs/
contains MMSI-Bench input bundles. tests/test_compat.py asserts these match the originals.
Sources: idea6_geoground_vggt/labels.py, mmsi_eval_utils.py, modal_pivot_c_continuous.py,
modal_act8_train.py (`_make_clean_messages`, option string format).
"""
from __future__ import annotations

import io
import math
import re
from typing import Any

POST_PROMPT = (
    "\nAnswer with the option's letter from the given choices directly. "
    "Enclose the option's letter within ``."
)
ANSWER_PATTERNS = (
    r"``([A-D])``",
    r"`([A-D])`",
    r"\{([A-D])\}",
    r"\b([A-D])\b(?!\s[a-zA-Z])",
)


def parse_answer_letter(text: str | None) -> tuple[str | None, int | None]:
    haystack = text or ""
    for idx, pat in enumerate(ANSWER_PATTERNS):
        m = re.search(pat, haystack)
        if m:
            return m.group(1), idx
    return None, None


def vggt_pose_to_summary(R2: list[list[float]] | Any, t2: list[float] | Any) -> dict[str, float]:
    import numpy as np

    R = np.asarray(R2, dtype=np.float64).reshape(3, 3)
    t = np.asarray(t2, dtype=np.float64).reshape(3)
    c2 = -(R.T @ t)
    d2 = R.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = float(c2[0])
    up = float(-c2[1])
    forward = float(c2[2])
    yaw_deg = float(math.degrees(math.atan2(d2[0], d2[2])))
    pitch_deg = float(math.degrees(math.atan2(-d2[1], math.hypot(d2[0], d2[2]))))
    dist = float(np.linalg.norm(c2))
    return {"right": right, "up": up, "forward": forward, "yaw_deg": yaw_deg, "pitch_deg": pitch_deg, "dist": dist}


def format_vggt_heuristic_hint(R2: Any, t2: Any) -> str:
    s = vggt_pose_to_summary(R2, t2)
    lr = f"{abs(s['right']):.2f} {'right' if s['right'] >= 0 else 'left'}"
    fb = f"{abs(s['forward']):.2f} {'forward' if s['forward'] >= 0 else 'backward'}"
    ud = f"{abs(s['up']):.2f} {'up' if s['up'] >= 0 else 'down'}"
    yaw = f"turned {abs(s['yaw_deg']):.0f}° {'right' if s['yaw_deg'] >= 0 else 'left'}"
    pitch = f"tilted {abs(s['pitch_deg']):.0f}° {'up' if s['pitch_deg'] >= 0 else 'down'}"
    return (
        "Estimated camera geometry from a 3D reconstruction model (may be inaccurate). "
        "Directions are in Image 1's camera frame (right/up/forward as seen in Image 1); "
        "distances are in arbitrary units:\n"
        f"Image 2 camera relative to Image 1 camera: moved {lr}, {fb}, {ud}; {yaw}, {pitch}."
    )


def resize_pil(raw: Any, max_side: int = 512) -> Any:
    from PIL import Image, ImageOps

    if isinstance(raw, Image.Image):
        im = raw
    else:
        if isinstance(raw, dict) and "bytes" in raw:
            raw = raw["bytes"]
        im = Image.open(io.BytesIO(bytes(raw)))
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        s = max_side / float(max(w, h))
        im = im.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.Resampling.LANCZOS)
    return im


def make_clean_messages(imgs: list[Any], question_text: str, pose_text: str | None, suffix: str) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for k, im in enumerate(imgs, start=1):
        parts.append({"type": "text", "text": f"Image {k}:"})
        parts.append({"type": "image", "image": im})
    if pose_text is not None:
        parts.append({"type": "text", "text": f"\n{pose_text}"})
    parts.append({"type": "text", "text": f"\n{question_text}{suffix}"})
    return [{"role": "user", "content": parts}]


def mc_question(stem: str, options: dict[str, str]) -> str:
    """Act 8 / MMSI option-string format: '<stem>\\nOptions: A: x, B: y, C: z, D: w'."""
    opt_str = ", ".join(f"{k}: {v}" for k, v in sorted(options.items()))
    return f"{stem}\nOptions: {opt_str}"
