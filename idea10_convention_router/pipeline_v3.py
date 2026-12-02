"""Evidence -> answer for a frames_v3 spec (idea10 P1). Locked idea8/idea9 grounding pieces are imported unchanged:
identity selector (d_rel 0.15, occ_tol 0.10, tau_lo -2), locked candidate subset {qwen, qwen640, gdino2, qtile} x all 3
SAM masks, up-vector RANSAC (analyze.fit_up), variant dp, stability s4 / identity s1 (gate s4 >= 0.8 and s1 >= -2).

Generalizations over idea8 analyze.item_readout:
  * any number of named objects (target, anchor, premise subject/reference, standing object, facing object);
  * camera forwards for every view k from the evidence pose chain (2 views in the cached evidence: k in {1, 2});
  * facing vectors for objects (from orientation.py, passed in `facings`), perturbed by +-10 deg in the stability test;
  * readout and the 50-draw stability test use frames_v3.

`phrase_role` maps each spec phrase to an evidence role key (the extractor grounds one candidate list per role).
"""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I8 = HERE.parent / "idea8_two_obj_routing"
sys.path[:0] = [str(HERE), str(I8), str(I8 / "cohort"), str(I8 / "recall")]
import analyze as A8  # noqa: E402  (fit_up only)
import identity as ID  # noqa: E402
import analyze_recall as AR  # noqa: E402  (keep)
import frames_v3 as F  # noqa: E402

SRCS = {"qwen", "qwen640", "gdino2", "qtile"}
SELECT = ID.make_selector(0.15, 0.10)
T4, T1 = 0.8, -2.0
N_PERTURB = 50
VARIANT = "dp"


def _rot(ax, ang):
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def cams_from_pose(g) -> dict:
    R21 = np.asarray(g["pose"]["R21"], float)
    return {1: np.array([0.0, 0.0, 1.0]), 2: R21.T @ np.array([0.0, 0.0, 1.0])}


def locked_cands(cl):
    return [c for c in cl if AR.keep(c, SRCS, True)]


def readout(spec: dict, g: dict, options: list[str], phrase_role: dict, iid: str, arm: str = "pred",
            facings: dict | None = None) -> dict:
    """arm 'pred': selected candidates; arm 'oracle': GT-mask lifts (g['oracle'][role])."""
    names = F.required_objects(spec)
    X, info = {}, {}
    for ph in names:
        role = phrase_role.get(ph)
        if role is None:
            return {"abstain": f"unbound:{ph}", "letter_text": None}
        if arm == "oracle":
            o = g["oracle"].get(role)
            if o is None:
                return {"abstain": f"no_oracle_{role}", "letter_text": None}
            X[ph] = np.asarray(o[f"rep_{VARIANT}"], float)
            info[ph] = {"pts": [np.asarray(o[f"pts_{VARIANT}"], float)], "views": [o["view"]], "s1": None}
        else:
            pos, inf = SELECT(locked_cands(g["cands"].get(role, [])), VARIANT, g)
            if pos is None:
                return {"abstain": f"no_{role}", "letter_text": None}
            X[ph], info[ph] = pos, inf
    rng = np.random.default_rng(int(hashlib.sha256((iid + arm).encode()).hexdigest()[:8], 16))
    cloud = np.concatenate([g["clouds"][1][VARIANT], g["clouds"][2][VARIANT]], 0).astype(float)
    up, s5 = A8.fit_up(cloud, rng)
    geo = {"up": up, "X": X, "cams": cams_from_pose(g), "facing": dict(facings or {})}
    try:
        ans = F.readout(spec, geo, options)
    except F.FrameError as e:
        return {"abstain": f"frame_error:{e}", "letter_text": None}
    R21, t21 = np.asarray(g["pose"]["R21"]), np.asarray(g["pose"]["t21"])
    c2 = -R21.T @ t21
    agree = 0
    for _ in range(N_PERTURB):
        Xp = {}
        for ph in names:
            reps = []
            for pts, view in zip(info[ph]["pts"], info[ph]["views"]):
                b = np.median(pts[rng.integers(0, len(pts), len(pts))], 0)
                if view == 2:
                    ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
                    b = _rot(ax, math.radians(rng.uniform(-1.5, 1.5))) @ (b - c2) + c2
                reps.append(b)
            Xp[ph] = np.mean(reps, 0)
        ax = rng.normal(size=3); ax -= (ax @ up) * up; ax /= np.linalg.norm(ax)
        upj = _rot(ax, math.radians(rng.uniform(-3, 3))) @ up
        fp = {k: _rot(upj, math.radians(rng.uniform(-10, 10))) @ np.asarray(v, float) for k, v in geo["facing"].items()}
        try:
            agree += int(F.readout(spec, {"up": upj, "X": Xp, "cams": geo["cams"], "facing": fp}, options) == ans)
        except F.FrameError:
            pass
    s1s = [info[ph]["s1"] for ph in names if info[ph].get("s1") is not None]
    return {"abstain": None, "letter_text": ans, "s4": agree / N_PERTURB, "s1": min(s1s) if s1s else None, "s5": s5,
            "views": {ph: info[ph]["views"] for ph in names}}


def stability_accept(r: dict) -> bool:
    return r.get("abstain") is None and r["s4"] >= T4 and (r["s1"] if r["s1"] is not None else -1e9) >= T1
