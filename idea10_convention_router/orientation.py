"""Object-facing estimator for facing premises ("the sofa faces west") and object-facing observers (idea10 P1).

Two routes (rule fixed before any dev run):
  flat objects   lifted mask points are planar: thin horizontal extent <= 0.35 x the wide horizontal extent.
                 facing = thin horizontal PCA axis, signed toward the centre of the camera that sees the object
                 (a visible flat object shows its front). Matches the GT definition of idea10_proxy_bench.
  other objects  Qwen3-VL-8B on a zoom crop answers one of 8 camera-relative facings; mapped into the common frame
                 with that camera's ground basis; snapped to the nearest horizontal principal axis of the object's
                 lifted points if within SNAP_DEG (furniture is usually box-aligned).
All vectors are in camera-1 coordinates (the evidence frame). Pure NumPy except the prompt text.
"""
from __future__ import annotations

import math
import re

import numpy as np

import frames_v3 as F

FLAT_RATIO = 0.35
SNAP_DEG = 30.0

FACING_PROMPT = (
    'Look at the {obj} outlined in red in this zoomed crop. Which way does the FRONT of the {obj} face, as seen in this '
    "photo? Answer with one letter.\n"
    "A. toward the camera\nB. toward the camera and to the right side of the photo\nC. to the right side of the photo\n"
    "D. away from the camera and to the right\nE. away from the camera\nF. away from the camera and to the left\n"
    "G. to the left side of the photo\nH. toward the camera and to the left side of the photo"
)
# clockwise bearing (from above) of each answer, relative to the camera's ground forward direction
LETTER_BEARING = {"A": 180.0, "B": 135.0, "C": 90.0, "D": 45.0, "E": 0.0, "F": 315.0, "G": 270.0, "H": 225.0}


def horizontal_pca(pts: np.ndarray, up: np.ndarray):
    """Returns (wide_axis, thin_axis, wide_extent, thin_extent) of the ground-projected points (robust 5-95% extents)."""
    up = F.unit(up)
    P = np.asarray(pts, float)
    P = P - P.mean(0)
    G = P - np.outer(P @ up, up)
    _, _, vt = np.linalg.svd(G, full_matrices=False)
    a1 = F.unit(F.ground(vt[0], up))
    a2 = np.cross(up, a1)
    e1 = np.subtract(*np.percentile(G @ a1, [95, 5]))
    e2 = np.subtract(*np.percentile(G @ a2, [95, 5]))
    if e2 > e1:
        a1, a2, e1, e2 = a2, a1, e2, e1
    return a1, a2, float(e1), float(e2)


def is_flat(pts, up) -> bool:
    _, _, e1, e2 = horizontal_pca(pts, up)
    return e1 > 1e-6 and e2 <= FLAT_RATIO * e1


def flat_facing(pts, up, cam_center) -> np.ndarray:
    _, thin, _, _ = horizontal_pca(pts, up)
    to_cam = F.ground(np.asarray(cam_center, float) - np.asarray(pts, float).mean(0), up)
    return thin if thin @ to_cam > 0 else -thin


def parse_letter(text: str) -> str | None:
    m = re.search(r"\b([A-H])\b", (text or "").strip().upper())
    return m.group(1) if m else None


def vlm_facing(letter: str, cam_forward, up) -> np.ndarray:
    f, _ = F.basis(cam_forward, up)
    return F.unit(F.rot(f, LETTER_BEARING[letter], F.unit(up)))


def snap(v, pts, up) -> tuple[np.ndarray, bool]:
    a1, a2, _, _ = horizontal_pca(pts, up)
    best = max((a1, -a1, a2, -a2), key=lambda a: float(a @ v))
    ang = math.degrees(math.acos(float(np.clip(best @ F.unit(v), -1, 1))))
    return (best, True) if ang <= SNAP_DEG else (F.unit(v), False)


def estimate(pts, up, cam_center, cam_forward, letter: str | None) -> dict:
    """pts: lifted object points (common frame) from the view that sees it; letter: VLM answer (other objects)."""
    up = F.unit(np.asarray(up, float))
    if is_flat(pts, up):
        return {"route": "flat", "facing": flat_facing(pts, up, cam_center)}
    if letter is None or letter not in LETTER_BEARING:
        return {"route": "vlm", "facing": None}
    v, snapped = snap(vlm_facing(letter, cam_forward, up), pts, up)
    return {"route": "vlm", "facing": v, "snapped": snapped, "letter": letter}
