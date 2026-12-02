"""Unified scene view over the reduced Hypersim / ARKitScenes caches.

Scene.frames[j]  : dict(key, R (cam->world, OpenCV axes), c (centre, m), roll_deg, fwd (ground unit), src frame id)
Scene.objects[o] : dict(label, name, group, center (OBB centre, m), axes (rows), extents)
Scene.vis[j][o]  : dict(px, touch, center_in, cen (visible-surface centroid or None))
Scene.overlap(a, b): fraction of frame a's scene points re-observed in frame b (both directions taken by callers)
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np

import arkit as AK
from geom import UP, ground

P0 = Path(__file__).resolve().parents[1]
ROOT = P0.parent
HS_CACHE = P0 / "data" / "hypersim" / "cache"
HS_RAW = P0 / "data" / "hypersim" / "raw"
GL2CV = np.diag([1.0, -1.0, -1.0])
HW, HH = 1024, 768

# ---- naming ------------------------------------------------------------------------------------------
HS_NAMES = {"cabinet": "cabinet", "bed": "bed", "chair": "chair", "sofa": "sofa", "table": "table", "bookshelf": "bookshelf",
            "picture": "picture", "counter": "counter", "desk": "desk", "shelves": "shelf", "dresser": "dresser",
            "refrigerator": "refrigerator", "television": "TV", "whiteboard": "whiteboard", "night stand": "nightstand",
            "toilet": "toilet", "sink": "sink", "lamp": "lamp", "bathtub": "bathtub", "door": "door"}
HS_GROUPS = [{"cabinet", "dresser", "night stand", "counter"}, {"bookshelf", "shelves"}, {"table", "desk"}]
AK_NAMES = {"cabinet": "cabinet", "refrigerator": "refrigerator", "shelf": "shelf", "stove": "stove", "bed": "bed", "sink": "sink",
            "washer": "washing machine", "toilet": "toilet", "bathtub": "bathtub", "oven": "oven", "dishwasher": "dishwasher",
            "fireplace": "fireplace", "stool": "stool", "chair": "chair", "table": "table", "tv_monitor": "TV", "sofa": "sofa"}
AK_GROUPS = [{"cabinet", "shelf"}, {"stove", "oven"}, {"washer", "dishwasher"}, {"chair", "stool"}]
FACING_HS = {"picture", "television", "whiteboard"}
FACING_AK = {"tv_monitor"}


def group_of(label, groups):
    for g in groups:
        if label in g:
            return "+".join(sorted(g))
    return label


def nyu40():
    out = {}
    for line in (ROOT / "idea8_two_obj_routing/data/hypersim_meta/semantic_label_descs.csv").read_text().splitlines()[1:]:
        p = [x.strip() for x in line.split(",")]
        out[int(p[0])] = p[1]
    return out


def h5(p):
    with h5py.File(p) as f:
        return f["dataset"][()]


def roll_deg(R):
    u = R.T @ UP  # world up in camera (OpenCV): upright camera -> ~[0, -1, 0]
    return abs(math.degrees(math.atan2(u[0], -u[1])))


class Scene:
    def __init__(self):
        self.frames, self.objects, self.vis = [], {}, []

    # ------------------------------------------------------------------ helpers shared by both sources
    def _finish(self):
        for fr in self.frames:
            f = ground(fr["R"][:, 2])
            fr["fwd"] = f / max(np.linalg.norm(f), 1e-9)
            fr["roll_deg"] = roll_deg(fr["R"])
            fr["pitch_deg"] = math.degrees(math.asin(np.clip(fr["R"][:, 2] @ UP, -1, 1)))
        self._ov = {}

    def overlap2(self, a, b):
        k = (min(a, b), max(a, b))
        if k not in self._ov:
            self._ov[k] = min(self._overlap(a, b), self._overlap(b, a))
        return self._ov[k]

    def group_px(self, j, group, exclude):
        """max px over instances of `group` in frame j other than `exclude`"""
        return max([v["px"] for o, v in self.vis[j].items() if o != exclude and self.inst_group.get(o) == group] + [0])

    def seen(self, o, j):
        v = self.vis[j].get(o)
        return bool(v and v["px"] >= 4000 and not v["touch"] and v["center_in"])

    def invisible(self, o, j):
        v = self.vis[j].get(o)
        return (v is None) or v["px"] < 20


class HypersimScene(Scene):
    def __init__(self, s, pool):
        super().__init__()
        self.source, self.raw_id, self.sid = "hypersim", s, "hs_" + s
        self.split = pool["split"][s]
        rec = json.loads((HS_CACHE / f"{s}.json").read_text())
        subP = np.load(HS_CACHE / f"{s}.npz")
        mpu = rec["mpu"]
        self.M = np.array(pool["M_cam_from_uv"][s])
        self.Minv = np.linalg.inv(self.M)
        d = HS_RAW / s / "_detail"
        pos = h5(d / "mesh/metadata_semantic_instance_bounding_box_object_aligned_2d_positions.hdf5") * mpu
        ext = h5(d / "mesh/metadata_semantic_instance_bounding_box_object_aligned_2d_extents.hdf5") * mpu
        ori = h5(d / "mesh/metadata_semantic_instance_bounding_box_object_aligned_2d_orientations.hdf5")
        cams = {}
        for c in sorted({k.split(":")[0] for k in rec["frames"]}):
            idx = h5(d / c / "camera_keyframe_frame_indices.hdf5")
            Rw = h5(d / c / "camera_keyframe_orientations.hdf5")
            Cw = h5(d / c / "camera_keyframe_positions.hdf5") * mpu
            for k, i in enumerate(idx):
                cams[f"{c}:{int(i)}"] = (Rw[k] @ GL2CV, Cw[k])
        names = nyu40()
        cls_votes = {}
        keys = [k for k in sorted(rec["frames"], key=lambda k: (k.split(":")[0], int(k.split(":")[1]))) if k in cams]
        for k in keys:
            for i, v in rec["frames"][k].items():
                cls_votes.setdefault(int(i), {}).setdefault(v["cls"], 0)
                cls_votes[int(i)][v["cls"]] += v["px"]
        lab = {i: names.get(max(cv, key=cv.get), "?") for i, cv in cls_votes.items()}
        self.inst_group = {i: group_of(l, HS_GROUPS) for i, l in lab.items()}
        for i, l in lab.items():
            if l in HS_NAMES and i < len(pos) and np.all(np.isfinite(pos[i])) and np.all(np.isfinite(ext[i])):
                self.objects[i] = {"label": l, "name": HS_NAMES[l], "group": self.inst_group[i], "center": pos[i],
                                   "axes": ori[i].T, "extents": ext[i], "facing_ok": l in FACING_HS}
        self.subP = {}
        for k in keys:
            R, c = cams[k]
            self.frames.append({"key": k, "R": R, "c": c, "W": HW, "H": HH})
            self.subP[len(self.frames) - 1] = subP[k.replace(":", "__")].astype(np.float64)
            vj = {}
            for i, v in rec["frames"][k].items():
                i = int(i)
                cin = False
                if i in self.objects:
                    col, row, z = self.project(self.objects[i]["center"], len(self.frames) - 1)
                    cin = bool(z > 0.05 and 0 <= col < HW and 0 <= row < HH)
                vj[i] = {"px": v["px"], "touch": v["touch"], "center_in": cin, "cen": None if v["cen"] is None else np.array(v["cen"]),
                         "bbox": v["bbox"]}
            self.vis.append(vj)
        self._finish()

    def project(self, X, j):
        fr = self.frames[j]
        x_gl = GL2CV @ (fr["R"].T @ (np.asarray(X, float) - fr["c"]))
        q = self.Minv @ x_gl.T if x_gl.ndim == 1 else (self.Minv @ x_gl.T)
        z = -x_gl[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v = q[0] / q[2], q[1] / q[2]
        return (u + 1) * 0.5 * HW, (1 - v) * 0.5 * HH, z

    def _overlap(self, a, b):
        P = self.subP[a].reshape(-1, 3)
        P = P[np.isfinite(P).all(-1)]
        if len(P) == 0:
            return 0.0
        fr = self.frames[b]
        x_gl = (GL2CV @ (fr["R"].T @ (P - fr["c"]).T)).T
        q = (self.Minv @ x_gl.T).T
        z = -x_gl[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            col, row = (q[:, 0] / q[:, 2] + 1) * 0.5 * HW, (1 - q[:, 1] / q[:, 2]) * 0.5 * HH
        ok = (z > 0.05) & (col >= 0) & (col < HW) & (row >= 0) & (row < HH)
        if not ok.any():
            return 0.0
        Pb = self.subP[b]
        ri = np.clip((row[ok] // 8).astype(int), 0, Pb.shape[0] - 1)
        ci = np.clip((col[ok] // 8).astype(int), 0, Pb.shape[1] - 1)
        tgt = Pb[ri, ci]
        dz = np.linalg.norm(tgt - fr["c"], axis=-1)
        dp = np.linalg.norm(P[ok] - fr["c"], axis=-1)
        good = np.isfinite(dz) & (np.abs(dz - dp) < 0.08 * dp)
        return float(good.sum() / len(P))


class ArkitScene(Scene):
    def __init__(self, vid, pool):
        super().__init__()
        self.source, self.raw_id, self.sid = "arkit", vid, "ak_" + vid
        self.split = pool["split"][vid]
        z = np.load(AK.CACHE / f"{vid}.npz")
        self.ts = list(z["ts"])
        self.D = z["depth"].astype(np.float32)
        self.K = z["K"]
        boxes = AK.load_boxes(vid)
        self.inst_group = {o: group_of(b["label"], AK_GROUPS) for o, b in boxes.items()}
        for o, b in boxes.items():
            if b["label"] in AK_NAMES:
                self.objects[o] = {"label": b["label"], "name": AK_NAMES[b["label"]], "group": self.inst_group[o], "center": b["c"],
                                   "axes": b["R"], "extents": b["L"], "facing_ok": b["label"] in FACING_AK, "box": b}
        self._boxes = boxes
        for j, t in enumerate(self.ts):
            R, c = z["R"][j], z["c"][j]
            self.frames.append({"key": str(t), "R": R, "c": c, "W": AK.VGA_W, "H": AK.VGA_H})
            Kv, cam = self.K[j], (R, c)
            Pw = AK.backproject(self.D[j], AK.Klow(Kv), cam)
            valid = self.D[j] > 0.05
            vj = {}
            for o, b in boxes.items():
                u, v, zz = AK.project(AK.corners(b), Kv, cam)
                if np.all(zz <= 0.05) or u.max() < 0 or u.min() >= AK.VGA_W or v.max() < 0 or v.min() >= AK.VGA_H:
                    continue
                ins = AK.inside(Pw, b) & valid
                n = int(ins.sum())
                if n == 0:
                    continue
                uc, vc, zc = AK.project(b["c"], Kv, cam)
                touch = bool(ins[0].any() or ins[-1].any() or ins[:, 0].any() or ins[:, -1].any())
                vj[o] = {"px": n * AK.SC * AK.SC, "touch": touch,
                         "center_in": bool(zc > 0.05 and 0 <= uc < AK.VGA_W and 0 <= vc < AK.VGA_H),
                         "cen": np.median(Pw[ins], axis=0) if n >= 5 else None}
            self.vis.append(vj)
        self._P = {}
        self._finish()

    def _overlap(self, a, b):
        if a not in self._P:
            D = self.D[a]
            P = AK.backproject(D, AK.Klow(self.K[a]), (self.frames[a]["R"], self.frames[a]["c"]))[::4, ::4].reshape(-1, 3)
            self._P[a] = P[(D[::4, ::4] > 0.05).reshape(-1)]
        Pw = self._P[a]
        if len(Pw) == 0:
            return 0.0
        Kb = AK.Klow(self.K[b])
        u, v, z = AK.project(Pw, Kb, (self.frames[b]["R"], self.frames[b]["c"]))
        ok = (z > 0.05) & (u >= 0) & (u < AK.LOW_W) & (v >= 0) & (v < AK.LOW_H)
        if not ok.any():
            return 0.0
        Db = self.D[b][v[ok].astype(int), u[ok].astype(int)]
        return float(((Db > 0.05) & (np.abs(Db - z[ok]) < 0.05 * z[ok])).sum() / len(Pw))


def load_all():
    hp = json.loads((P0 / "data" / "hypersim_pool.json").read_text())
    ap = json.loads((P0 / "data" / "arkit_pool.json").read_text())
    out = []
    for s in hp["scenes"]:
        if (HS_CACHE / f"{s}.json").exists():
            out.append(("hypersim", s, hp))
    for v in ap["scenes"]:
        if (AK.CACHE / f"{v}.npz").exists():
            out.append(("arkit", v, ap))
    return out


def open_scene(src, sid, pool):
    return HypersimScene(sid, pool) if src == "hypersim" else ArkitScene(sid, pool)
