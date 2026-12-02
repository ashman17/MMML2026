"""Geometric cross-view identity check (PLAN_identity.md). Drop-in object selector for analyze.item_readout.

A candidate detection is *consistent* if another-view candidate of the same role agrees in 3D (matched),
or if its lifted position is outside / occluded in the other view (its absence there is explained).
Selection: highest log-odds among consistent candidates with log-odds >= TAU_LO; matched -> mean of pair.
No consistent candidate -> role unresolved (item falls back).
"""
from __future__ import annotations

import numpy as np

TAU_LO = -2.0


def other_view_status(X: np.ndarray, view_other: int, geo: dict, occ_tol: float) -> str:
    """X in camera-1 coords (dp variant). Returns 'outside' | 'occluded' | 'visible' w.r.t. view_other."""
    R21, t21 = np.asarray(geo["R21"]), np.asarray(geo["t21"])
    p = X if view_other == 1 else R21 @ X + t21
    if p[2] <= 1e-4:
        return "outside"
    K = np.asarray(geo["intr"][view_other - 1])
    uvw = K @ p
    u, v = uvw[0] / uvw[2], uvw[1] / uvw[2]
    x0, y0, x1, y1 = [float(a) for a in geo["rect"][view_other - 1]]
    if not (x0 <= u < x1 and y0 <= v < y1):
        return "outside"
    d = float(np.asarray(geo["depth"][view_other - 1], dtype=np.float32)[int(v), int(u)])
    if np.isfinite(d) and d > 1e-4 and d < p[2] * (1.0 - occ_tol):
        return "occluded"
    return "visible"


def make_selector(d_rel: float, occ_tol: float, variant: str = "dp"):
    def select(cands: list[dict], var: str, g: dict):
        geo = g["vggt"]
        good = [c for c in cands if c["lift"] is not None and c["logodds"] >= TAU_LO]
        info_fail = {"s1": -10.0, "views": [], "disagree": None, "pts": [], "resolved": False}
        if not good:
            return None, info_fail
        best = None
        for c in good:
            X = np.asarray(c["lift"]["rep_dp"], float)
            other = 2 if c["view"] == 1 else 1
            mates = [m for m in good if m["view"] == other
                     and np.linalg.norm(np.asarray(m["lift"]["rep_dp"], float) - X) <= d_rel * np.linalg.norm(X)]
            status = other_view_status(X, other, geo, occ_tol)
            if not mates and status == "visible":
                continue  # absence in the other view is unexplained -> inconsistent
            mate = max(mates, key=lambda m: m["logodds"]) if mates else None
            if best is None or c["logodds"] > best[0]["logodds"]:
                best = (c, mate, status)
        if best is None:
            return None, info_fail
        c, mate, status = best
        use = [c] + ([mate] if mate is not None else [])
        pos = np.mean([np.asarray(u["lift"][f"rep_{var}"], float) for u in use], 0)
        return pos, {"s1": c["logodds"], "views": [u["view"] for u in use], "disagree": None,
                     "pts": [np.asarray(u["lift"][f"pts_{var}"], float) for u in use], "iqr": max(u["lift"]["iqr_rel"] for u in use),
                     "resolved": True, "matched": mate is not None, "status": status}
    return select
