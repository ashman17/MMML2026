"""Stage-1 candidate enumeration from instance maps + GT camera poses + GT 3D bbox centers.

Emits cohort/candidates.jsonl. Labels here use bbox centers; stage 2 re-labels with visible-surface
centroids from per-pixel world positions and keeps only items where both agree.
"""
from __future__ import annotations

import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import frames as F  # noqa: E402

RAW = ROOT / "data" / "hypersim"
UP = np.array([0.0, 0.0, 1.0])
H, W = 768, 1024
VIS_PX, INVIS_PX = 1500, 20
MIN_DIST_M = 0.5
MIN_AXIS_MARGIN = 15.0   # ego / observer
MIN_CARD_MARGIN = 10.0   # 8-way compass
OBJECT_CLASSES = {
    "cabinet", "bed", "chair", "sofa", "table", "bookshelf", "picture", "counter", "desk", "shelves",
    "curtain", "dresser", "pillow", "refrigerator", "television", "towel", "box", "whiteboard",
    "night stand", "toilet", "sink", "lamp", "bathtub", "bag", "door", "window",
}  # mirror excluded (virtual depth); structural/other* classes excluded


def nyu40() -> dict[int, str]:
    out = {}
    for line in (ROOT / "data/hypersim_meta/semantic_label_descs.csv").read_text().splitlines()[1:]:
        p = [x.strip() for x in line.split(",")]
        out[int(p[0])] = p[1]
    return out


def h5(p: Path):
    with h5py.File(p) as f:
        return f["dataset"][()]


def load_scene(scene: str, frame_ids: list[int]):
    d = RAW / scene / "_detail"
    mpu = float((d / "metadata_scene.csv").read_text().splitlines()[1].split(",")[1])
    idx = h5(d / "cam_00/camera_keyframe_frame_indices.hdf5")
    Rw = h5(d / "cam_00/camera_keyframe_orientations.hdf5")
    Cw = h5(d / "cam_00/camera_keyframe_positions.hdf5") * mpu
    cams = {int(i): (Rw[k], Cw[k]) for k, i in enumerate(idx)}
    bb = h5(d / "mesh/metadata_semantic_instance_bounding_box_object_aligned_2d_positions.hdf5") * mpu
    g = RAW / scene / "images/scene_cam_00_geometry_hdf5"
    vis, cls_votes = {}, {}
    for f in frame_ids:
        p = g / f"frame.{f:04d}.semantic_instance.hdf5"
        if not p.exists():
            continue
        I, S = h5(p), h5(g / f"frame.{f:04d}.semantic.hdf5")
        ids, cnt = np.unique(I[I >= 0], return_counts=True)
        info = {}
        for i, c in zip(ids.tolist(), cnt.tolist()):
            ys, xs = np.nonzero(I == i)
            touches = ys.min() <= 1 or xs.min() <= 1 or ys.max() >= H - 2 or xs.max() >= W - 2
            cu, cv = (xs.mean() + 0.5) / W, (ys.mean() + 0.5) / H
            info[i] = {"px": c, "touch": bool(touches), "uv": [cu, cv]}
            s = S[I == i]
            s = s[s > 0]
            if len(s):
                cls_votes.setdefault(i, Counter()).update({int(np.bincount(s).argmax()): c})
        vis[f] = info
    cls = {i: v.most_common(1)[0][0] for i, v in cls_votes.items()}
    return cams, bb, vis, cls


def to_cam(X, cam):
    R, c = cam
    return R.T @ (np.asarray(X) - c)  # OpenGL camera coords (x right, y up, -z forward)


def from_cam_as(Xc, cam):
    R, c = cam
    return R @ Xc + c


def gold_and_shortcut(ft, A, B, C, cams_of, k_view, cams):
    """Gold label from world centers; shortcut = identity-pose: each object kept in its own view's
    camera coordinates and interpreted as if it were in camera 1."""
    f_k = -cams[k_view][0][:, 2]
    opts = None
    if ft == "ego":
        gold, m, dist = F.ego_label(A, B, f_k, UP)
        opts = F.EGO
    elif ft == "observer":
        gold, m, dist = F.observer_label(A, B, C, UP)
        opts = F.OBS
    else:
        gold, m, dist = F.cardinal_label(A, B, C, UP)
        opts = F.cardinal_options(gold)
    c1 = cams[cams_of["A"]]
    As = from_cam_as(to_cam(A, cams[cams_of["A"]]), c1)
    Bs = from_cam_as(to_cam(B, cams[cams_of["B"]]), c1)
    Cs = None if C is None else from_cam_as(to_cam(C, cams[cams_of["C"]]), c1)
    up_s = c1[0][:, 1]  # identity-pose shortcut also inherits camera-1 up
    fk_s = -c1[0][:, 2]
    short = F.readout(ft, As, Bs, Cs, fk_s, up_s, opts)
    return gold, m, dist, opts, short


def main():
    sel = json.loads((HERE / "scene_selection.json").read_text())
    names = nyu40()
    out = []
    stats = Counter()
    for split in ("calib", "test"):
        for scene in sel[split]:
            fids = sel["frames"][scene][::5]
            cams, bb, vis, cls = load_scene(scene, fids)
            fids = [f for f in fids if f in vis and f in cams]
            label = {i: names.get(c, "?") for i, c in cls.items()}
            for f1, f2 in itertools.combinations(fids, 2):
                v1, v2 = vis[f1], vis[f2]
                yaw = float(np.degrees(np.arccos(np.clip(F.unit(F.ground(-cams[f1][0][:, 2], UP)) @ F.unit(F.ground(-cams[f2][0][:, 2], UP)), -1, 1))))
                if yaw < 15.0:
                    continue
                present = {i for i in set(v1) | set(v2) if max(v1.get(i, {"px": 0})["px"], v2.get(i, {"px": 0})["px"]) >= INVIS_PX}
                cc = Counter(label.get(i, "?") for i in present)

                def ok_obj(i):
                    return label.get(i) in OBJECT_CLASSES and cc[label[i]] == 1 and np.all(np.isfinite(bb[i]))

                def good(i, v):
                    return i in v and v[i]["px"] >= VIS_PX and not v[i]["touch"]

                def gone(i, v):
                    return v.get(i, {"px": 0})["px"] < INVIS_PX

                objs = [i for i in present if ok_obj(i)]
                for a, b in itertools.permutations(objs, 2):
                    if good(a, v1) and gone(a, v2) and good(b, v2) and gone(b, v1):
                        stratum, vA, vB = "cross", f1, f2
                    elif good(a, v1) and good(b, v1) and good(a, v2) and good(b, v2):
                        stratum, vA, vB = "covis", f1, f1
                    else:
                        continue
                    stats[stratum] += 1
                    for ft in ("ego", "cardinal", "observer"):
                        cands_c = [None] if ft == "ego" else [c for c in objs if c not in (a, b) and (good(c, v1) or good(c, v2))]
                        for c in cands_c:
                            vC = None if c is None else (f1 if good(c, v1) else f2)
                            C = None if c is None else bb[c]
                            if C is not None and np.linalg.norm(F.ground(C - bb[a], UP)) < MIN_DIST_M:
                                continue
                            for k in ((f1, f2) if ft == "ego" else (f1,)):
                                gold, m, dist, opts, short = gold_and_shortcut(
                                    ft, bb[a], bb[b], C, {"A": vA, "B": vB, "C": vC or vA}, k, cams)
                                need = MIN_CARD_MARGIN if ft == "cardinal" else MIN_AXIS_MARGIN
                                if m < need or dist < MIN_DIST_M:
                                    continue
                                out.append({
                                    "split": split, "scene": scene, "stratum": stratum, "frame_type": ft,
                                    "views": [f1, f2], "ego_view": (1 if k == f1 else 2) if ft == "ego" else None,
                                    "A": {"id": int(a), "name": label[a], "view": vA},
                                    "B": {"id": int(b), "name": label[b], "view": vB},
                                    "C": None if c is None else {"id": int(c), "name": label[c], "view": vC},
                                    "gold_bbox": gold, "margin_deg": round(m, 2), "dist_m": round(dist, 3),
                                    "options": opts, "shortcut": short, "divergent": short != gold,
                                    "yaw_deg": round(yaw, 1),
                                })
                                stats[f"lab_{stratum}_{ft}"] += 1
                                stats[f"div_{stratum}_{ft}"] += int(short != gold)
    (HERE / "candidates.jsonl").write_text("\n".join(json.dumps(r) for r in out) + "\n")
    print(dict(sorted(stats.items())))
    sc = Counter((r["split"], r["stratum"]) for r in out)
    scenes = {(r["split"], r["stratum"]): set() for r in out}
    for r in out:
        scenes[(r["split"], r["stratum"])].add(r["scene"])
    print({f"{k[0]}/{k[1]}": (v, len(scenes[k])) for k, v in sorted(sc.items())})


if __name__ == "__main__":
    main()
