"""Shared P3 helpers: N-view pose text, N-image prompt, VGGT-pseudo-labelled multi-view questions.

Pose text: for N = 2 the string is byte-identical to idea6 labels.format_vggt_heuristic_hint, so the
existing adapter (a) sees exactly its training format on 2-image items. For N > 2 one line per view
k = 2..N is appended, every pose relative to Image 1 (VGGT handles N views natively).
"""
from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

HEADER = ("Estimated camera geometry from a 3D reconstruction model (may be inaccurate). "
          "Directions are in Image 1's camera frame (right/up/forward as seen in Image 1); "
          "distances are in arbitrary units:\n")
POST_PROMPT = ("\nAnswer with the option's letter from the given choices directly. "
               "Enclose the option's letter within ``.")  # = idea6 mmsi_eval_utils.POST_PROMPT
LETTERS = "ABCD"
ANSWER_PATTERNS = (r"``([A-D])``", r"`([A-D])`", r"\{([A-D])\}", r"\b([A-D])\b(?!\s[a-zA-Z])")  # = idea6 mmsi_eval_utils


def parse_answer_letter(text: str | None) -> tuple[str | None, int | None]:
    """= idea6 mmsi_eval_utils.parse_answer_letter (copied; that module is excluded from the image)."""
    import re
    for idx, pat in enumerate(ANSWER_PATTERNS):
        m = re.search(pat, text or "")
        if m:
            return m.group(1), idx
    return None, None


def pose_summary(R: Any, t: Any) -> dict[str, float]:
    """= idea6 labels.vggt_pose_to_summary: camera B (X_B = R X_A + t) expressed in camera A."""
    R = np.asarray(R, np.float64).reshape(3, 3)
    t = np.asarray(t, np.float64).reshape(3)
    c = -(R.T @ t)
    d = R.T @ np.array([0.0, 0.0, 1.0])
    return {"right": float(c[0]), "up": float(-c[1]), "forward": float(c[2]),
            "yaw_deg": float(math.degrees(math.atan2(d[0], d[2]))),
            "pitch_deg": float(math.degrees(math.atan2(-d[1], math.hypot(d[0], d[2])))),
            "dist": float(np.linalg.norm(c))}


def _pose_line(k: int, R: Any, t: Any) -> str:
    s = pose_summary(R, t)
    lr = f"{abs(s['right']):.2f} {'right' if s['right'] >= 0 else 'left'}"
    fb = f"{abs(s['forward']):.2f} {'forward' if s['forward'] >= 0 else 'backward'}"
    ud = f"{abs(s['up']):.2f} {'up' if s['up'] >= 0 else 'down'}"
    yaw = f"turned {abs(s['yaw_deg']):.0f}° {'right' if s['yaw_deg'] >= 0 else 'left'}"
    pitch = f"tilted {abs(s['pitch_deg']):.0f}° {'up' if s['pitch_deg'] >= 0 else 'down'}"
    return f"Image {k} camera relative to Image 1 camera: moved {lr}, {fb}, {ud}; {yaw}, {pitch}."


def format_pose_text(Rs: Any, ts: Any) -> str:
    """Rs, ts: (N,3,3), (N,3) cam1 -> camk (index 0 = Image 1, ~identity)."""
    return HEADER + "\n".join(_pose_line(k + 1, Rs[k], ts[k]) for k in range(1, len(Rs)))


def make_messages(imgs: list[Any], question: str, geo_placeholder: str | None, pose_text: str | None) -> list[dict]:
    """= idea6 act7a _make_multi_messages (and act5 _make_dual_messages for N = 2)."""
    parts: list[dict] = []
    for k, im in enumerate(imgs, start=1):
        parts += [{"type": "text", "text": f"Image {k}:"}, {"type": "image", "image": im}]
    if pose_text is not None:
        parts.append({"type": "text", "text": f"\n{pose_text}"})
    if geo_placeholder is not None:
        parts.append({"type": "text", "text": f"\n3D scene geometry tokens: {geo_placeholder}\n{question}{POST_PROMPT}"})
    else:
        parts.append({"type": "text", "text": f"\n{question}{POST_PROMPT}"})
    return [{"role": "user", "content": parts}]


# ------------------------------------------------------------------ geometry between arbitrary views
def rel(Rs, ts, i, j):
    """cam_i -> cam_j transform from cam1 -> cam_k transforms."""
    Rij = Rs[j] @ Rs[i].T
    return Rij, ts[j] - Rij @ ts[i]


def centre(Rs, ts, k):
    return -(Rs[k].T @ ts[k])


def to_cam(Rs, ts, k, X1):
    return Rs[k] @ np.asarray(X1) + ts[k]


def lift_box(box, pts_v, conf_v, grid=16, min_conf=0.8):
    """idea6 _lift_box_to_3d on a GRIDxGRID map: inner 65% of the box, confidence-weighted mean."""
    x1, y1, x2, y2 = box
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    hw, hh = 0.325 * (x2 - x1), 0.325 * (y2 - y1)
    c0, c1 = int(max(0, cx - hw) / 1000 * grid), min(grid - 1, int(min(999.9, cx + hw) / 1000 * grid))
    r0, r1 = int(max(0, cy - hh) / 1000 * grid), min(grid - 1, int(min(999.9, cy + hh) / 1000 * grid))
    P = pts_v[r0:r1 + 1, c0:c1 + 1].reshape(-1, 3)
    C = np.clip(conf_v[r0:r1 + 1, c0:c1 + 1].reshape(-1), 1e-4, 50.0)
    if float(C.mean()) < min_conf:
        return None
    return (P * (C / C.sum())[:, None]).sum(0)


# ------------------------------------------------------------------ question families
def _opts(gold: str, pool: list[str], rng: random.Random) -> tuple[str, str]:
    opts = [gold] + [p for p in pool if p != gold]
    opts = opts[:4]
    rng.shuffle(opts)
    return ", ".join(f"{LETTERS[i]}: {o}" for i, o in enumerate(opts)), LETTERS[opts.index(gold)]


def _pair(n, rng, p_non1=0.7):
    """ordered pair (i, j), i != j; with prob p_non1 neither is Image 1 (forces chaining) when N >= 3."""
    while True:
        i, j = rng.sample(range(n), 2)
        if n >= 3 and rng.random() < p_non1 and 0 in (i, j):
            continue
        return i, j


ROT_T = ["Between Image {i} and Image {j}, which way did the camera turn?",
         "From Image {i} to Image {j}, in which direction did the camera rotate?",
         "How did the camera's viewing direction change going from Image {i} to Image {j}?"]
TRA_T = ["Relative to the camera's orientation in Image {i}, in which direction did the camera move to take Image {j}?",
         "Going from Image {i} to Image {j}, which way did the camera travel, as seen from Image {i}'s viewpoint?",
         "Taking Image {i}'s view as the reference, where was the camera of Image {j} placed?"]
CO_T = ["The {L} appears in Image {a}. When Image {b} was taken, where was the {L} relative to the camera?",
        "Consider the {L} shown in Image {a}. From the position and facing direction of the camera in Image {b}, where is the {L}?",
        "If you stood where Image {b} was taken, facing the same way, where would the {L} seen in Image {a} be?"]
OO_T = ["Assume the viewing direction of Image {k} is north. In which direction is the {T} (seen in Image {a}) from the {A} (seen in Image {b})?",
        "Treating the direction the camera faces in Image {k} as north, where is the {T} from Image {a} relative to the {A} from Image {b}?",
        "If Image {k}'s camera faces north, which compass direction leads from the {A} in Image {b} to the {T} in Image {a}?"]
NEAR_T = ["Which image was taken from the position closest to where Image {i} was taken?",
          "Among the other images, which one has its camera nearest to the camera of Image {i}?"]
LEFT_T = ["Compared with Image {i}, in which image is the camera turned furthest to the {side}?",
          "Which image's camera faces the most toward the {side} relative to the facing direction in Image {i}?"]


def q_rotation(Rs, ts, rng):
    n = len(Rs)
    for _ in range(10):
        i, j = _pair(n, rng)
        s = pose_summary(*rel(Rs, ts, i, j))
        if 15 <= abs(s["yaw_deg"]) <= 150 and abs(s["pitch_deg"]) < abs(s["yaw_deg"]):
            gold = "turned right" if s["yaw_deg"] > 0 else "turned left"
            o, g = _opts(gold, ["turned left", "turned right", "did not rotate noticeably", "turned around completely"], rng)
            return {"family": "rotation", "views": [i + 1, j + 1], "q": rng.choice(ROT_T).format(i=i + 1, j=j + 1) + f"\nOptions: {o}", "gold": g, "gold_text": gold}
    return None


def q_translation(Rs, ts, rng):
    n = len(Rs)
    for _ in range(10):
        i, j = _pair(n, rng)
        s = pose_summary(*rel(Rs, ts, i, j))
        comps = {"right": s["right"], "forward": s["forward"]}
        ax = max(comps, key=lambda k: abs(comps[k]))
        other = abs(comps["forward" if ax == "right" else "right"])
        if abs(comps[ax]) >= 1.5 * max(other, abs(s["up"])) and abs(comps[ax]) > 0.05:
            gold = {("right", True): "right", ("right", False): "left", ("forward", True): "forward", ("forward", False): "backward"}[(ax, comps[ax] > 0)]
            o, g = _opts(gold, ["left", "right", "forward", "backward"], rng)
            return {"family": "translation", "views": [i + 1, j + 1], "q": rng.choice(TRA_T).format(i=i + 1, j=j + 1) + f"\nOptions: {o}", "gold": g, "gold_text": gold}
    return None


def q_cam_obj(Rs, ts, objs, rng):
    n = len(Rs)
    cands = [o for o in objs if o["unique"]]
    rng.shuffle(cands)
    for o in cands:
        bs = [b for b in range(n) if b != o["view"]]
        rng.shuffle(bs)
        for b in bs:
            x, _, z = to_cam(Rs, ts, b, o["X1"])
            r = math.hypot(x, z)
            if r < 0.08 or abs(x) < 0.18 * r or abs(z) < 0.18 * r:
                continue
            gold = f"{'front' if z > 0 else 'back'} {'right' if x > 0 else 'left'}"
            o_str, g = _opts(gold, ["front left", "front right", "back left", "back right"], rng)
            return {"family": "cam_obj", "views": [o["view"] + 1, b + 1],
                    "q": rng.choice(CO_T).format(L=o["label"], a=o["view"] + 1, b=b + 1) + f"\nOptions: {o_str}", "gold": g, "gold_text": gold}
    return None


def q_obj_obj(Rs, ts, objs, rng):
    n = len(Rs)
    u = [o for o in objs if o["unique"]]
    pairs = [(p, q) for p in u for q in u if p["view"] != q["view"] and p["label"] != q["label"]]
    rng.shuffle(pairs)
    for T, A in pairs:
        k = rng.randrange(n)
        d = Rs[k] @ (np.asarray(T["X1"]) - np.asarray(A["X1"]))  # direction vector in cam_k axes
        dx, dz = float(d[0]), float(d[2])
        sep = math.hypot(dx, dz)
        if sep < 0.12 or abs(dx) < 0.2 * sep or abs(dz) < 0.2 * sep:
            continue
        gold = f"{'north' if dz > 0 else 'south'}{'east' if dx > 0 else 'west'}"
        o_str, g = _opts(gold.capitalize(), ["Northeast", "Northwest", "Southeast", "Southwest"], rng)
        return {"family": "obj_obj", "views": [T["view"] + 1, A["view"] + 1, k + 1],
                "q": rng.choice(OO_T).format(k=k + 1, T=T["label"], a=T["view"] + 1, A=A["label"], b=A["view"] + 1) + f"\nOptions: {o_str}",
                "gold": g, "gold_text": gold}
    return None


def q_aggregate(Rs, ts, rng):
    n = len(Rs)
    if n < 3:
        return None
    i = rng.randrange(n)
    others = [k for k in range(n) if k != i]
    if rng.random() < 0.5:
        d = {k: float(np.linalg.norm(centre(Rs, ts, k) - centre(Rs, ts, i))) for k in others}
        srt = sorted(others, key=d.get)
        if d[srt[1]] < 1.3 * d[srt[0]]:
            return None
        gold, tmpl, fam = srt[0], rng.choice(NEAR_T).format(i=i + 1), "nearest"
    else:
        side = rng.choice(["left", "right"])
        yaw = {k: pose_summary(*rel(Rs, ts, i, k))["yaw_deg"] for k in others}
        srt = sorted(others, key=lambda k: yaw[k], reverse=(side == "right"))
        if abs(yaw[srt[0]] - yaw[srt[1]]) < 10 or (yaw[srt[0]] > 0) != (side == "right"):
            return None
        gold, tmpl, fam = srt[0], rng.choice(LEFT_T).format(i=i + 1, side=side), "extreme_turn"
    pool = [f"Image {k + 1}" for k in others]
    rng.shuffle(pool)
    o_str, g = _opts(f"Image {gold + 1}", pool, rng)
    return {"family": fam, "views": [i + 1], "q": tmpl + f"\nOptions: {o_str}", "gold": g, "gold_text": f"Image {gold + 1}"}
