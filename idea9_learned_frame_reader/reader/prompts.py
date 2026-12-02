"""Shared MOVi single-object prompt/evidence construction for every arm (train and eval).

Pure Python + numpy, so it runs locally and inside Modal containers.
Intro follows idea7 eval_24 (thresholds are stated in the prompt; deviation D2). The evidence block is
UNCLAMPED and lists BOTH frames, so the reader must pick the frame and apply the deadband itself.
"""
from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

LABELS = ("left", "right", "still")
IMAGE_EPS, SCENE_EPS = 0.02, 0.05


def direction(delta: float, eps: float) -> str:
    if abs(float(delta)) <= eps:
        return "still"
    return "right" if float(delta) > 0 else "left"


def fixed_x(obj: dict, cam: dict) -> list[float]:
    p1, p2 = np.asarray(obj["xyz_camera"], float)
    R, t = np.asarray(cam["R_21"], float), np.asarray(cam["t_21"], float)
    return [float(p1[0]), float((R.T @ (p2 - t))[0])]


def deltas(obj: dict, cam: dict) -> tuple[float, float]:
    u = [float(p[0]) for p in obj["uv"]]
    x = fixed_x(obj, cam)
    return u[1] - u[0], x[1] - x[0]


def symbolic(obj: dict, cam: dict, frame: str, image_eps=IMAGE_EPS, scene_eps=SCENE_EPS) -> str:
    du, dx = deltas(obj, cam)
    return direction(du, image_eps) if frame == "image" else direction(dx, scene_eps)


def s5(v: float) -> str:
    r = round(float(v), 5)
    return "+0.00000" if abs(r) < 0.5e-5 else f"{r:+.5f}"


def intro(target: str, image_eps=IMAGE_EPS, scene_eps=SCENE_EPS) -> str:
    return (f"The images are in time order. Track the center of the {target}. "
            "Consider horizontal displacement only. In image coordinates u increases to the right. "
            "The fixed scene axes coincide with camera 1 at view 1 (+x right, +y down, +z forward) "
            f"and stay fixed. Count absolute shifts up to {image_eps:g} of image width or {scene_eps:g} scene units "
            "as still in the corresponding frame.")


def camera_numbers(cam: dict) -> dict:
    R, t = np.asarray(cam["R_21"], float), np.asarray(cam["t_21"], float)
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))
    return dict(cam_t=float(np.linalg.norm(t)), cam_rot=float(ang),
                static=bool(np.linalg.norm(t) < 1e-6 and ang < 1e-3))


def camera_summary(cam: dict) -> str:
    c = camera_numbers(cam)
    t, ang = c["cam_t"], c["cam_rot"]
    if c["static"]:
        return "estimated camera motion between views: none (static camera detected)."
    return f"estimated camera motion between views: translation {t:.3f} scene units, rotation {ang:.2f} degrees."


def evidence_block(obj: dict, cam: dict) -> str:
    """Unclamped both-frame evidence + image points (Qwen 0-1000 grid) so the claimed target is checkable."""
    (u1, v1), (u2, v2) = obj["uv"]
    du, dx = deltas(obj, cam)
    x1, x2 = fixed_x(obj, cam)
    pt = lambda u, v: f"({round(1000 * u)}, {round(1000 * v)})"
    return ("Automatic 3D grounder output (may be noisy or wrong):\n"
            f"- tracked point: image 1 {pt(u1, v1)}, image 2 {pt(u2, v2)} on a 0-1000 grid\n"
            f"- image u at views 1,2: [{u1:.5f}, {u2:.5f}]; image shift u2 - u1 = {s5(du)}\n"
            f"- fixed-scene x at views 1,2: [{x1:.5f}, {x2:.5f}]; scene shift x2 - x1 = {s5(dx)}\n"
            f"- {camera_summary(cam)}")


def clamped_line(obj: dict, cam: dict, frame: str, image_eps=IMAGE_EPS, scene_eps=SCENE_EPS) -> str:
    """Arm (c): idea7 cond4_routed_clamped evidence line for the routed frame."""
    du, dx = deltas(obj, cam)
    if frame == "image":
        v = "+0.00000" if abs(du) <= image_eps else s5(du)
        return f"Horizontal shift from view 1 to view 2 (view 2 minus view 1): image u2 - u1 = {v}."
    v = "+0.00000" if abs(dx) <= scene_eps else s5(dx)
    return f"Horizontal shift from view 1 to view 2 (view 2 minus view 1): fixed-scene x2 - x1 = {v}."


# ---- training wordings (blind eval wordings are written separately and never enter training) ----
TRAIN_Q = {
    "image": [
        "From view 1 to view 2, which way did its center shift across the two images?",
        "Between the first and second picture, does the {t} move left or right within the frame, or stay put?",
        "Looking only at where the {t} appears in each photo, which way did it shift?",
        "On screen, which direction did the {t} move from image 1 to image 2?",
        "In terms of pixel position, did the {t} go left, go right, or stay in place?",
        "Relative to the picture borders, how did the {t}'s horizontal position change?",
        "As seen in the frames themselves, where did the {t} drift between the two shots?",
        "Which way did the {t} travel in the image plane from the first view to the second?",
    ],
    "scene": [
        "From view 1 to view 2, which way did its center shift in the fixed scene?",
        "Ignoring any camera motion, did the {t} actually move left or right in the world, or stay put?",
        "In the room itself (axes fixed to the first camera), which way did the {t} move?",
        "Discounting how the camera moved, which direction did the {t} really travel?",
        "Relative to the static environment, did the {t} shift left, shift right, or remain where it was?",
        "Using the first camera's fixed left-right axis, how did the {t} move in 3D?",
        "Did the {t} physically move between the shots, and if so toward the first camera's left or right?",
        "In world terms, measured along view 1's horizontal axis, where did the {t} go?",
    ],
}
ANSWER_SUFFIX = ["Answer with exactly one word: left, right, or still.",
                 "Reply with one word: left, right, or still.",
                 "Respond using only left, right, or still."]


def question(frame: str, target: str, rng: random.Random | None = None, k: int | None = None) -> str:
    qs = TRAIN_Q[frame]
    q = qs[k if k is not None else (rng.randrange(len(qs)) if rng else 0)].format(t=target)
    suf = ANSWER_SUFFIX[rng.randrange(len(ANSWER_SUFFIX)) if rng else 0]
    return f"{q} {suf}"


def build(arm: str, target: str, frame_q: str, obj: dict | None, cam: dict | None,
          image_eps=IMAGE_EPS, scene_eps=SCENE_EPS, routed_frame: str | None = None) -> str:
    """Text part of the prompt for an arm. arm in {images_only, evidence, clamped}."""
    head = intro(target, image_eps, scene_eps)
    if arm == "images_only":
        return f"{head}\n{frame_q}"
    if arm == "evidence":
        return f"{head}\n{evidence_block(obj, cam)}\n{frame_q}"
    if arm == "clamped":
        return f"{head}\n{clamped_line(obj, cam, routed_frame, image_eps, scene_eps)}\n{frame_q}"
    raise ValueError(arm)


def parse(raw: str) -> str | None:
    w = str(raw).strip().lower().strip(".`'\" ").split()
    return w[0] if w and w[0] in LABELS else None
