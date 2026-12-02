"""Stage 3: verify candidates with per-pixel world positions, select balanced items, export cohort.

Selection is random among valid candidates (seeded hash order), NOT ranked by any quality score.
Outputs:
  cohort/items.jsonl          one record per item (spec, gold, options, GT evidence in camera-1 OpenCV)
  cohort/images/<id>/view{1,2}.jpg, mask_{A,B,C}.png  (masks are for the oracle-mask arm only)
  cohort/build_report.json
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import frames as F  # noqa: E402
from candidates import UP, load_scene, h5  # noqa: E402

RAW = ROOT / "data" / "hypersim"
OUT = HERE / "images"
SEED = "idea8-cohort-v1"
H, W = 768, 1024
TANX, TANY = 0.5773502886169104, 0.4330127164626828
MIN_OVERLAP = 0.15
MIN_OBJ_PX = 4000  # >= 0.5% of the image for every named object (QA rule added after audit of tiny objects)
QA_FILE = HERE / "qa_exclusions.json"  # object-level exclusions from the pre-inference recognizability audit
GL2CV = np.diag([1.0, -1.0, -1.0])

QUOTA = {
    "test": {"cross": {"ego": (4, 4), "cardinal": (4, 4), "observer": (4, 4)},  # (divergent, non-divergent)
             "covis": {"ego": 3, "cardinal": 3, "observer": 2}},
    "calib": {"cross": {"ego": (3, 3), "cardinal": (3, 3), "observer": (3, 3)},
              "covis": {"ego": 2, "cardinal": 2, "observer": 2}},
}
CAP_CROSS_PER_SCENE = {"test": 3, "calib": 3}  # test cap raised 2->3 after the scene pool was exhausted
CAP_COVIS_PER_SCENE = 1


def hkey(s: str) -> str:
    return hashlib.sha256((SEED + s).encode()).hexdigest()


class SceneCache:
    def __init__(self):
        self.pos, self.inst, self.meta = {}, {}, {}

    def scene(self, scene, frame_ids):
        if scene not in self.meta:
            self.meta[scene] = load_scene(scene, frame_ids)
            d = RAW / scene / "_detail/metadata_scene.csv"
            self.meta[scene] = (*self.meta[scene], float(d.read_text().splitlines()[1].split(",")[1]))
        return self.meta[scene]

    def P(self, scene, f, mpu):
        k = (scene, f)
        if k not in self.pos:
            p = h5(RAW / scene / f"images/scene_cam_00_geometry_hdf5/frame.{f:04d}.position.hdf5").astype(np.float64) * mpu
            self.pos[k] = p
        return self.pos[k]

    def I(self, scene, f):
        k = (scene, f)
        if k not in self.inst:
            self.inst[k] = h5(RAW / scene / f"images/scene_cam_00_geometry_hdf5/frame.{f:04d}.semantic_instance.hdf5")
        return self.inst[k]


def visible_centroid(P, I, iid):
    m = (I == iid) & np.isfinite(P).all(-1)
    return np.median(P[m], axis=0), int(m.sum())


def project(Xw, cam):
    R, c = cam
    x = (np.asarray(Xw) - c) @ R  # OpenGL cam coords
    z = -x[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        un = x[..., 0] / z / TANX
        vn = x[..., 1] / z / TANY
    col = (un + 1) * 0.5 * W
    row = (1 - vn) * 0.5 * H
    return col, row, z


def overlap(Pa, cam_b, Pb):
    pts = Pa[::8, ::8].reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(-1)]
    col, row, z = project(pts, cam_b)
    ok = (z > 1e-3) & (col >= 0) & (col < W) & (row >= 0) & (row < H)
    if ok.sum() == 0:
        return 0.0
    ci, ri = col[ok].astype(int), row[ok].astype(int)
    tgt = Pb[ri, ci]
    d = np.linalg.norm(tgt - pts[ok], axis=-1)
    depth = np.linalg.norm(pts[ok] - cam_b[1], axis=-1)
    covis = np.isfinite(d) & (d < 0.05 * depth)
    return float(covis.sum() / len(pts))


def label_with(ft, A, B, C, cam_fwd, opts):
    if ft == "ego":
        return F.ego_label(A, B, cam_fwd, UP)
    if ft == "observer":
        return F.observer_label(A, B, C, UP)
    g, m, d = F.cardinal_label(A, B, C, UP)
    return g, m, d


def canonical_question(r):
    A, B = r["A"]["name"], r["B"]["name"]
    if r["frame_type"] == "ego":
        return f"From the viewpoint of the camera that took image {r['ego_view']}, where is the {B} relative to the {A}?"
    C = r["C"]["name"]
    if r["frame_type"] == "cardinal":
        return f"The {C} is directly north of the {A}. In which direction is the {B} from the {A}?"
    return f"Suppose you stand at the {A}, facing the {C}. Where is the {B} relative to you?"


def to_cv1(X, cam1):
    R, c = cam1
    return GL2CV @ (R.T @ (np.asarray(X) - c))


def main():
    sel = json.loads((HERE / "scene_selection.json").read_text())
    cands = [json.loads(l) for l in (HERE / "candidates.jsonl").read_text().splitlines()]
    cands.sort(key=lambda r: hkey(json.dumps(r, sort_keys=True)))
    cache = SceneCache()
    qa_excl = [[e["scene"], e["instance_id"]] for e in json.loads(QA_FILE.read_text())["excluded_objects"]] if QA_FILE.exists() else []
    reasons = Counter()
    chosen = []
    filled = defaultdict(int)
    per_scene_cross, per_scene_covis = Counter(), Counter()
    used_pairs = set()

    def slot_key(r):
        if r["stratum"] == "cross":
            return (r["split"], "cross", r["frame_type"], "div" if r["divergent"] else "nondiv")
        return (r["split"], "covis", r["frame_type"])

    def quota(k):
        q = QUOTA[k[0]][k[1]][k[2]]
        return (q[0] if k[3] == "div" else q[1]) if k[1] == "cross" else q

    for r in cands:
        k = slot_key(r)
        if filled[k] >= quota(k):
            continue
        sp, sc = r["split"], r["scene"]
        if r["stratum"] == "cross" and per_scene_cross[(sp, sc)] >= CAP_CROSS_PER_SCENE[sp]:
            continue
        if r["stratum"] == "covis" and per_scene_covis[(sp, sc)] >= CAP_COVIS_PER_SCENE:
            continue
        pk = (sc, frozenset((r["A"]["id"], r["B"]["id"])))
        if pk in used_pairs:
            reasons["dup_pair"] += 1
            continue
        cams, bb, vis, cls, mpu = cache.scene(sc, sel["frames"][sc][::5])
        f1, f2 = r["views"]
        P = {f: cache.P(sc, f, mpu) for f in (f1, f2)}
        Iv = {f: cache.I(sc, f) for f in (f1, f2)}
        ov12, ov21 = overlap(P[f1], cams[f2], P[f2]), overlap(P[f2], cams[f1], P[f1])
        if min(ov12, ov21) < MIN_OVERLAP:
            reasons["low_overlap"] += 1
            continue
        X, npx = {}, {}
        for role in ("A", "B", "C"):
            o = r[role]
            if o is None:
                continue
            X[role], npx[role] = visible_centroid(P[o["view"]], Iv[o["view"]], o["id"])
        if min(npx.values()) < MIN_OBJ_PX:
            reasons["object_too_small"] += 1
            continue
        if any([sc, r[role]["id"]] in qa_excl for role in ("A", "B", "C") if r[role] is not None):
            reasons["qa_excluded_object"] += 1
            continue
        k_cam = cams[f1 if r.get("ego_view") in (None, 1) else f2]
        g2, m2, d2 = label_with(r["frame_type"], X["A"], X["B"], X.get("C"), -k_cam[0][:, 2], r["options"])
        if g2 != r["gold_bbox"]:
            reasons["centroid_vs_bbox_disagree"] += 1
            continue
        # recompute shortcut with visible centroids (identity pose)
        c1 = cams[r["A"]["view"]]
        def own(role):
            o = r[role]
            return c1[0] @ (cams[o["view"]][0].T @ (X[role] - cams[o["view"]][1])) + c1[1]
        short = F.readout(r["frame_type"], own("A"), own("B"), own("C") if "C" in X else None,
                          -c1[0][:, 2], c1[0][:, 1], r["options"])
        if (short != g2) != r["divergent"]:
            reasons["shortcut_flip_under_centroid"] += 1
            continue
        filled[k] += 1
        (per_scene_cross if r["stratum"] == "cross" else per_scene_covis)[(sp, sc)] += 1
        used_pairs.add(pk)
        r = dict(r)
        r.update(overlap=[round(ov12, 3), round(ov21, 3)], margin_centroid_deg=round(m2, 2), dist_centroid_m=round(d2, 3),
                 npx={k2: v for k2, v in npx.items()})
        r["_X"] = X
        r["_cams"] = (cams[f1], cams[f2])
        chosen.append(r)

    # ---- export ----
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    letters = "ABCD"
    items = []
    # Gold-letter balance (controls VLM letter priors): within each split, gold positions cycle A-D over a
    # seeded permutation of that split's items; distractor order stays seeded per item.
    ordered = sorted(chosen, key=lambda r: (r["split"], r["stratum"], r["frame_type"], r["scene"]))
    gold_pos = {}
    for sp in ("calib", "test"):
        idx = [i for i, r in enumerate(ordered) if r["split"] == sp]
        perm = sorted(idx, key=lambda i: hkey(f"letter-{sp}-{i}"))
        for j, i in enumerate(perm):
            gold_pos[i] = j % 4
    for n, r in enumerate(ordered):
        iid = f"h8-{r['split']}-{n:03d}"
        sc, (f1, f2) = r["scene"], r["views"]
        d = OUT / iid
        d.mkdir()
        img_meta = []
        for j, f in enumerate((f1, f2), 1):
            src = RAW / sc / f"images/scene_cam_00_final_preview/frame.{f:04d}.tonemap.jpg"
            dst = d / f"view{j}.jpg"
            shutil.copyfile(src, dst)
            img_meta.append({"image": f"images/{iid}/view{j}.jpg", "size": [W, H], "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()})
        for role in ("A", "B", "C"):
            o = r[role]
            if o is None:
                continue
            I = cache.I(sc, o["view"])
            Image.fromarray(((I == o["id"]) * 255).astype(np.uint8)).save(d / f"mask_{role}.png")
        rng = np.random.default_rng(int(hkey(iid)[:8], 16))
        others = [o for o in r["options"] if o != r["gold_bbox"]]
        rng.shuffle(others)
        opts = others[: gold_pos[n]] + [r["gold_bbox"]] + others[gold_pos[n]:]
        cam1, cam2 = r["_cams"]
        R21 = GL2CV @ cam2[0].T @ cam1[0] @ GL2CV
        t21 = GL2CV @ cam2[0].T @ (cam1[1] - cam2[1])
        view_idx = {f1: 1, f2: 2}
        rec = {
            "id": iid, "split": r["split"], "stratum": r["stratum"], "frame_type": r["frame_type"],
            "spec": {
                "target": r["B"]["name"], "anchor": r["A"]["name"],
                "premise": None if r["C"] is None else r["C"]["name"],
                "frame_type": r["frame_type"], "ego_view": r["ego_view"],
                "axis": {"ego": "lr+depth", "cardinal": "compass8", "observer": "fb+lr"}[r["frame_type"]],
            },
            "question_canonical": canonical_question(r),
            "options": {letters[i]: o for i, o in enumerate(opts)},
            "gold": r["gold_bbox"], "gold_letter": letters[opts.index(r["gold_bbox"])],
            "shortcut_answer": r["shortcut"], "divergent": r["divergent"],
            "views": img_meta,
            "gt_evidence": {
                "frame": "camera1_opencv",
                "X": {k2: to_cv1(v, cam1).round(5).tolist() for k2, v in r["_X"].items()},
                "object_view": {role: view_idx[r[role]["view"]] for role in ("A", "B", "C") if r[role] is not None},
                "up": (GL2CV @ cam1[0].T @ UP).round(6).tolist(),
                "R_21": R21.round(8).tolist(), "t_21": t21.round(6).tolist(),
            },
            "diagnostics": {"margin_bbox_deg": r["margin_deg"], "margin_centroid_deg": r["margin_centroid_deg"],
                            "dist_m": r["dist_centroid_m"], "yaw_deg": r["yaw_deg"], "overlap": r["overlap"],
                            "mask_px": r["npx"]},
            "source": {"dataset": "Hypersim", "scene": sc, "camera": "cam_00", "frames": [f1, f2],
                       "instance_ids": {role: r[role]["id"] for role in ("A", "B", "C") if r[role] is not None}},
        }
        items.append(rec)
    (HERE / "items.jsonl").write_text("\n".join(json.dumps(x) for x in items) + "\n")
    rep = {
        "n_items": len(items),
        "filled": {"/".join(k): v for k, v in sorted(filled.items())},
        "quota_short": {"/".join(k): quota(k) - v for k, v in sorted(filled.items()) if v < quota(k)},
        "rejections": dict(reasons),
        "scenes": {sp: len({x["source"]["scene"] for x in items if x["split"] == sp}) for sp in ("calib", "test")},
    }
    missing = [k for k in [(sp, st, ft, dv) for sp in QUOTA for st in ("cross",) for ft in ("ego", "cardinal", "observer") for dv in ("div", "nondiv")] + \
               [(sp, "covis", ft) for sp in QUOTA for ft in ("ego", "cardinal", "observer")] if filled[k] < quota(k)]
    rep["unfilled_slots"] = {"/".join(k): quota(k) - filled[k] for k in missing}
    (HERE / "build_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
