"""Hypersim GT for label scoring (Stage 1). Pure local; never sent to any model.

Matching: the instance map (768x1024) is black-padded to a square and nearest-resized to the 518 grid the
labelers work on (the same padding as VGGT/SAM input). A grounder mask -> majority instance among its pixels;
a one-pass box (0..1000 on the padded square) -> majority instance in its inner 65% (the idea6 lift region).
GT positions: mesh OBB centres (world, metres). Up = world +z. Camera k forward = -R[:, 2] (OpenGL).
Name validity: the matched instance's NYU40 class must be compatible with the name's head noun (table below,
written from the noun list before any label was scored); names with no rule are 'unmapped'.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MMML = HERE.parent
sys.path[:0] = [str(MMML / "idea8_two_obj_routing" / "cohort"), str(MMML / "idea10_convention_router")]
import candidates as HC  # noqa: E402
import frames_v3 as FV  # noqa: E402

GRID = 518
UP = np.array([0.0, 0.0, 1.0])
AMBIG_PX = 100
NAME_RULES = [  # (regex on the name, compatible NYU40 classes); first match wins
    (r"night ?stand|bedside", {"nightstand", "cabinet", "dresser", "table"}),
    (r"bookshel|bookcase", {"bookshelf", "shelves"}),
    (r"shel", {"shelves", "bookshelf", "cabinet"}),
    (r"cabinet|cupboard|drawer|wardrobe|closet|sideboard|credenza|buffet", {"cabinet", "dresser", "nightstand", "otherfurniture"}),
    (r"dresser|chest", {"dresser", "cabinet"}),
    (r"desk", {"desk", "table"}),
    (r"table", {"table", "desk", "nightstand", "counter"}),
    (r"counter|island", {"counter", "cabinet", "table"}),
    (r"sofa|couch|loveseat|sectional", {"sofa"}),
    (r"armchair|stool|bench|ottoman", {"chair", "sofa", "otherfurniture"}),
    (r"chair", {"chair"}),
    (r"bed\b|bed$|headboard", {"bed"}),
    (r"pillow|cushion", {"pillow", "sofa"}),
    (r"lamp|light|chandelier|sconce", {"lamp"}),
    (r"tv|television|monitor|screen", {"television"}),
    (r"picture|painting|frame|art|poster|photo|print|canvas", {"picture"}),
    (r"mirror", {"mirror"}),
    (r"door", {"door"}),
    (r"window", {"window", "blinds", "curtain"}),
    (r"curtain|drape", {"curtain", "showercurtain", "blinds"}),
    (r"blind", {"blinds"}),
    (r"fridge|refrigerator", {"refrigerator"}),
    (r"toilet", {"toilet"}),
    (r"sink|basin", {"sink", "counter"}),
    (r"bathtub|tub", {"bathtub"}),
    (r"towel", {"towel"}),
    (r"rug|carpet|mat", {"floormat"}),
    (r"box", {"box"}),
    (r"bag", {"bag"}),
    (r"book", {"books", "bookshelf"}),
    (r"whiteboard|board", {"whiteboard"}),
    (r"plant|vase|bowl|clock|microwave|oven|stove|kettle|fan|speaker|basket|bottle|cup|bin|trash", {"otherprop", "otherfurniture", "otherstructure"}),
    (r"fireplace|radiator", {"otherstructure", "otherfurniture"}),
]
_NYU = None


def nyu():
    global _NYU
    if _NYU is None:
        _NYU = {k: v.strip().lower() for k, v in HC.nyu40().items()}
    return _NYU


def compatible(name: str):
    n = name.lower()
    for pat, cl in NAME_RULES:
        if re.search(pat, n):
            return cl
    return None


def to_grid(I: np.ndarray) -> np.ndarray:
    h, w = I.shape
    side = max(h, w)
    canvas = np.full((side, side), -1, dtype=I.dtype)
    y0, x0 = (side - h) // 2, (side - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = I
    idx = np.floor((np.arange(GRID) + 0.5) * side / GRID).astype(int)
    return canvas[np.ix_(idx, idx)]


def majority(ids: np.ndarray):
    ids = ids[ids >= 0]
    if len(ids) == 0:
        return None, 0.0
    u, c = np.unique(ids, return_counts=True)
    k = int(np.argmax(c))
    return int(u[k]), float(c[k] / len(ids))


def match_mask(mask_bits, Ig):
    m = np.unpackbits(mask_bits)[: GRID * GRID].reshape(GRID, GRID).astype(bool)
    return majority(Ig[m])


def match_box(box1000, Ig):
    x1, y1, x2, y2 = box1000
    cx, cy, hw, hh = 0.5 * (x1 + x2), 0.5 * (y1 + y2), 0.325 * (x2 - x1), 0.325 * (y2 - y1)
    c0, c1 = int(max(0, cx - hw) / 1000 * GRID), int(min(999.9, cx + hw) / 1000 * GRID)
    r0, r1 = int(max(0, cy - hh) / 1000 * GRID), int(min(999.9, cy + hh) / 1000 * GRID)
    return majority(Ig[r0:r1 + 1, c0:c1 + 1].reshape(-1))


class PairGT:
    def __init__(self, scene: str, frames: list[int]):
        self.scene, self.frames = scene, list(frames)
        cams, bb, vis, cls = HC.load_scene(scene, self.frames)
        self.cams = {k + 1: cams[f] for k, f in enumerate(self.frames)}
        self.bb, self.vis, self.cls = bb, vis, cls
        g = HC.RAW / scene / "images/scene_cam_00_geometry_hdf5"
        self.Ig = {k + 1: to_grid(HC.h5(g / f"frame.{f:04d}.semantic_instance.hdf5")) for k, f in enumerate(self.frames)}

    def cls_name(self, iid):
        return nyu().get(self.cls.get(iid), "unknown")

    def ambiguous(self, iid) -> bool:
        c = self.cls.get(iid)
        for f in self.frames:
            for j, st in self.vis.get(f, {}).items():
                if j != iid and self.cls.get(j) == c and st["px"] >= AMBIG_PX:
                    return True
        return False

    def name_valid(self, name, iid):
        cl = compatible(name)
        if cl is None:
            return None
        return self.cls_name(iid) in cl

    def geo(self, X: dict):
        return {"X": {k: np.asarray(v, float) for k, v in X.items()},
                "cams": {k: -np.asarray(c[0])[:, 2] for k, c in self.cams.items()}, "up": UP}

    def center(self, iid):
        return np.asarray(self.bb[iid], float)

    def cam1_cv(self, Xw):
        """World point -> camera-1 OpenCV coordinates (for the original-convention replay)."""
        R, c = self.cams[1]
        return np.diag([1.0, -1.0, -1.0]) @ (np.asarray(R).T @ (np.asarray(Xw) - c))
