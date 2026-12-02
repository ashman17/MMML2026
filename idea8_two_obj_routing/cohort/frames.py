"""Shared, pure-NumPy reference-frame math for gold labels AND the deterministic readout.

All frames are 2D on the ground plane (gravity removed). Inputs are 3D points in any common
metric frame plus an `up` unit vector in that frame.

frame types
  ego      : camera k's viewpoint.  forward = ground-proj(camera k optical axis), right = forward x up
             label = (left|right, nearer|farther) of B relative to A.
  cardinal : premise "C is (directly) north of A".  north = ground-proj(C - A), east = north x up
             label = 8-way compass bearing of B from A.
  observer : "standing at A facing C".  forward = ground-proj(C - A), right = forward x up
             label = (front|back, left|right) of B from the observer.
"""
from __future__ import annotations

import math

import numpy as np

COMPASS = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"]
EGO = ["left and nearer", "left and farther", "right and nearer", "right and farther"]
OBS = ["front-left", "front-right", "back-left", "back-right"]


def ground(v: np.ndarray, up: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    return v - (v @ up) * up


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v * 0.0


def basis_from_forward(forward: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f = unit(ground(forward, up))
    r = unit(np.cross(f, up))  # right-handed, up = +z: forward=+y -> right=+x
    return f, r


def planar(d: np.ndarray, f: np.ndarray, r: np.ndarray) -> tuple[float, float]:
    return float(d @ f), float(d @ r)


def ego_label(A, B, cam_forward, up):
    f, r = basis_from_forward(cam_forward, up)
    fw, rt = planar(ground(np.asarray(B) - np.asarray(A), up), f, r)
    lab = ("right" if rt > 0 else "left") + " and " + ("farther" if fw > 0 else "nearer")
    return lab, axis_margin_deg(fw, rt), math.hypot(fw, rt)


def observer_label(A, B, C, up):
    f, r = basis_from_forward(np.asarray(C) - np.asarray(A), up)
    fw, rt = planar(ground(np.asarray(B) - np.asarray(A), up), f, r)
    lab = ("front" if fw > 0 else "back") + "-" + ("right" if rt > 0 else "left")
    return lab, axis_margin_deg(fw, rt), math.hypot(fw, rt)


def bearing_deg(A, B, C, up) -> float:
    n, e = basis_from_forward(np.asarray(C) - np.asarray(A), up)
    fw, rt = planar(ground(np.asarray(B) - np.asarray(A), up), n, e)
    return math.degrees(math.atan2(rt, fw)) % 360.0  # clockwise from north (seen from above)


def cardinal_label(A, B, C, up):
    b = bearing_deg(A, B, C, up)
    idx = int(((b + 22.5) % 360) // 45)
    margin = 22.5 - abs(((b + 22.5) % 45) - 22.5)
    dist = float(np.linalg.norm(ground(np.asarray(B) - np.asarray(A), up)))
    return COMPASS[idx], margin, dist


def axis_margin_deg(fw: float, rt: float) -> float:
    """Angular distance of the planar vector to the nearest quadrant boundary (the axes)."""
    a = abs(math.degrees(math.atan2(rt, fw))) % 90.0
    return min(a, 90.0 - a)


def cardinal_options(gold: str) -> list[str]:
    i = COMPASS.index(gold)
    return [COMPASS[(i + 2 * k) % 8] for k in range(4)]  # 90-degree-spaced family containing gold


def nearest_compass_option(bearing: float, options: list[str]) -> str:
    def dist(o):
        c = COMPASS.index(o) * 45.0
        return abs(((bearing - c) + 180.0) % 360.0 - 180.0)
    return min(options, key=dist)


def readout(frame_type: str, A, B, C, cam_forward, up, options: list[str]) -> str:
    """Deterministic readout used by the pipeline (and, with GT inputs, by G0)."""
    if frame_type == "ego":
        return ego_label(A, B, cam_forward, up)[0]
    if frame_type == "observer":
        return observer_label(A, B, C, up)[0]
    if frame_type == "cardinal":
        return nearest_compass_option(bearing_deg(A, B, C, up), options)
    raise ValueError(frame_type)
