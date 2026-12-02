"""P5 local labeling: tuples, both labelers' readouts, the locked stability gate, and Hypersim GT scoring.

Readout = idea10 P1 frames_v3 (read-only import). Up = idea8 analyze.fit_up on the VGGT camera-1 'dp' cloud
(same up for both labelers). s4 = idea8 analyze.item_readout perturbation (50 draws: bootstrap medians of the
lifted points, +-1.5 deg rotation of view-2 points about camera 2, +-3 deg up jitter), re-expressed with
frames_v3. Gate: s4 >= 0.8 and s1 >= -2 (idea8 lock.json["recall"]["gate"]).
"""
from __future__ import annotations

import hashlib
import math
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MMML = HERE.parent
sys.path[:0] = [str(MMML / "idea10_convention_router"), str(MMML / "idea8_two_obj_routing"),
                str(MMML / "idea8_two_obj_routing" / "cohort")]
import frames_v3 as FV  # noqa: E402

T4, T1 = 0.8, -2.0
N_PERTURB = 50
MIN_MARGIN = 11.5  # idea6 bootstrap: |dx|,|dz| >= 0.20*sep  <=>  >= 11.54 deg from the axes
MIN_SEP_REL = 0.12
EGO_OPTS = ["left and nearer", "left and farther", "right and nearer", "right and farther"]
OBS_OPTS = ["front-left", "front-right", "back-left", "back-right"]
CARD = ["north", "east", "south", "west"]
INTER = ["northeast", "southeast", "southwest", "northwest"]
CONVENTIONS = ("ego", "rel_premise", "cam_premise", "observer")


def fit_up(cloud, rng):
    import analyze  # idea8, read-only

    return analyze.fit_up(cloud, rng)


def hseed(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


# ----------------------------------------------------------------------------- tuple specs
def compass_family(spec, geo):
    """Pick the 4-option family (cardinal or intercardinal) with the larger margin."""
    best = None
    for fam in (CARD, INTER):
        ans, m = FV.choose(FV.query_bearing(spec, geo), fam)
        if best is None or m > best[2]:
            best = (fam, ans, m)
    return best[0]


def enumerate_specs(names, rng_key):
    """All candidate specs over ordered (anchor A, target B) and optional third object C. Deterministic."""
    rng = np.random.default_rng(hseed(rng_key))
    specs = []
    for A, B in permutations(names, 2):
        for k in (1, 2):
            specs.append({"conv": "ego", "spec": {"frame": "ego", "target": B, "anchor": A, "ego_view": k}, "objs": [A, B]})
            d = FV.COMPASS[rng.integers(8)]
            specs.append({"conv": "cam_premise", "objs": [A, B],
                          "spec": {"frame": "cardinal", "target": B, "anchor": A, "north": {"kind": "camera", "view": k, "direction": d}}})
        for C in names:
            if C in (A, B):
                continue
            d = FV.COMPASS[rng.integers(8)]
            specs.append({"conv": "rel_premise", "objs": [A, B, C],
                          "spec": {"frame": "cardinal", "target": B, "anchor": A,
                                   "north": {"kind": "relation", "subject": C, "reference": A, "direction": d}}})
            turn = int(rng.choice([0, 180]))
            specs.append({"conv": "observer", "objs": [A, B, C],
                          "spec": {"frame": "observer", "target": B, "anchor": None, "north": None,
                                   "observer": {"at": A, "facing": {"kind": "toward", "object": C}, "turn": turn}}})
    return specs


def options_for(item, geo):
    c = item["conv"]
    if c == "ego":
        return EGO_OPTS
    if c == "observer":
        return OBS_OPTS
    return compass_family(item["spec"], geo)


def readout(item, geo, opts):
    th = FV.query_bearing(item["spec"], geo)
    ans, m = FV.choose(th, opts)
    return ans, m, th


def planar_ok(item, geo, min_sep):
    up = np.asarray(geo["up"], float)
    X = geo["X"]
    A, B = item["objs"][0], item["objs"][1]
    if np.linalg.norm(FV.ground(X[B] - X[A], up)) < min_sep:
        return False
    if len(item["objs"]) == 3 and np.linalg.norm(FV.ground(X[item["objs"][2]] - X[A], up)) < min_sep:
        return False
    return True


# ----------------------------------------------------------------------------- per-pair evidence -> labels
def visibility(g):
    """Views in which the grounder 'sees' the name; None if unresolved."""
    if g["pos"] is None:
        return None
    vs = sorted(set(g["info"].get("views", [])))
    return vs


def stratum(objs, vis):
    sets = [set(vis[o]) for o in objs[:2]]
    return "covis" if sets[0] & sets[1] else "cross"


def s4_stability(item, rec, geo, opts, ans, rng):
    """idea8 analyze.item_readout perturbation, frames_v3 readout."""
    R21, t21 = np.asarray(rec["pose"]["R21"]), np.asarray(rec["pose"]["t21"])
    c2 = -R21.T @ t21
    up = np.asarray(geo["up"], float)
    agree = 0
    for _ in range(N_PERTURB):
        X = {}
        for o in item["objs"]:
            gi = rec["ground"][o]
            reps = []
            for pts, view in zip(gi["pts"], gi["info"]["views"]):
                b = np.median(pts[rng.integers(0, len(pts), len(pts))], 0)
                if view == 2:
                    ax = rng.normal(size=3)
                    ax /= np.linalg.norm(ax)
                    ang = math.radians(rng.uniform(-1.5, 1.5))
                    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                    Rj = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
                    b = Rj @ (b - c2) + c2
                reps.append(b)
            X[o] = np.mean(reps, 0)
        ax = rng.normal(size=3)
        ax -= (ax @ up) * up
        ax /= np.linalg.norm(ax)
        ang = math.radians(rng.uniform(-3, 3))
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        upj = (np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K) @ up
        gp = {**geo, "X": {**geo["X"], **X}, "up": upj}
        try:
            agree += int(readout(item, gp, opts)[0] == ans)
        except FV.FrameError:
            pass
    return agree / N_PERTURB


def label_pair(rec):
    """Return candidate tuples with G and O labels (no GT). One row per spec where G resolves every object."""
    pid = rec["pair_id"]
    rng = np.random.default_rng(hseed("up|" + pid))
    cloud = np.concatenate([rec["clouds"][1], rec["clouds"][2]], 0).astype(float)
    up, s5 = fit_up(cloud, rng)
    R21 = np.asarray(rec["pose"]["R21"])
    cams = {1: np.array([0.0, 0.0, 1.0]), 2: R21.T @ np.array([0.0, 0.0, 1.0])}
    med = rec["pose"]["med_depth1"]
    vis = {n: visibility(rec["ground"][n]) for n in rec["names"] if n in rec["ground"]}
    resolved = [n for n in rec["names"] if vis.get(n)]
    gX = {n: np.asarray(rec["ground"][n]["pos"], float) for n in resolved}
    oX = {n: np.asarray(rec["onepass"][n][0]["X1"], float) for n in rec["names"] if rec["onepass"].get(n)}
    geoG = {"X": gX, "cams": cams, "up": up}
    geoO = {"X": oX, "cams": cams, "up": up}
    rows = []
    prng = np.random.default_rng(hseed("s4|" + pid))
    for it in enumerate_specs(resolved, "specs|" + pid):
        try:
            opts = options_for(it, geoG)
            g_ans, g_m, g_th = readout(it, geoG, opts)
        except FV.FrameError:
            continue
        row = {"pair_id": pid, "conv": it["conv"], "spec": it["spec"], "objs": it["objs"], "options": opts,
               "stratum": stratum(it["objs"], vis), "vis": {o: vis[o] for o in it["objs"]},
               "G": {"ans": g_ans, "margin": round(g_m, 2), "bearing": round(g_th, 2),
                     "sep_ok": planar_ok(it, geoG, MIN_SEP_REL * med),
                     "s1": min(rec["ground"][o]["info"].get("s1", -10.0) for o in it["objs"])}}
        row["G"]["margin_ok"] = row["G"]["margin"] >= MIN_MARGIN and row["G"]["sep_ok"]
        row["G"]["s4"] = s4_stability(it, rec, geoG, opts, g_ans, prng) if row["G"]["margin_ok"] else None
        row["G"]["accepted"] = bool(row["G"]["margin_ok"] and row["G"]["s4"] >= T4 and row["G"]["s1"] >= T1)
        if all(o in oX for o in it["objs"]):
            try:
                o_ans, o_m, o_th = readout(it, geoO, opts)
                row["O"] = {"ans": o_ans, "margin": round(o_m, 2), "bearing": round(o_th, 2),
                            "margin_ok": o_m >= MIN_MARGIN and planar_ok(it, geoO, MIN_SEP_REL * med)}
            except FV.FrameError:
                row["O"] = None
        else:
            row["O"] = None
        rows.append(row)
    return rows, {"up": up.tolist(), "s5": s5, "n_names": len(rec["names"]), "n_resolved": len(resolved)}


def original_replay(rec):
    """idea6 Act 6 bootstrap obj-obj labels on this pair, exactly: same-view detection pairs, camera-1 x/z plane,
    'Image 1 faces north' quadrant, sep >= 0.12, |dx|,|dz| >= 0.2 sep."""
    out = []
    for view in (1, 2):
        lifted = [(d["label"], e) for d in rec["dets"][view] for e in rec["onepass"].get(d["label"], []) if e["view"] == view]
        for i in range(len(lifted)):
            for j in range(i + 1, len(lifted)):
                (la, ea), (lb, eb) = lifted[i], lifted[j]
                if la == lb:
                    continue
                dx = float(ea["X1"][0] - eb["X1"][0])
                dz = float(ea["X1"][2] - eb["X1"][2])
                sep = math.hypot(dx, dz)
                if sep < 0.12 or abs(dx) < 0.20 * sep or abs(dz) < 0.20 * sep:
                    continue
                out.append({"pair_id": rec["pair_id"], "view": view, "target": la, "anchor": lb,
                            "box_t": ea["box"], "box_a": eb["box"],
                            "label": ("north" if dz > 0 else "south") + ("east" if dx > 0 else "west")})
    return out
