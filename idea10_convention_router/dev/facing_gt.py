"""GT facings for the dev facing variants (PLAN Addendum D1).

  conda run -n ai_dev python -I idea10_convention_router/dev/facing_gt.py fetch    # Hypersim OBB + camera metadata (range reads)
  conda run -n ai_dev python -I idea10_convention_router/dev/facing_gt.py render   # candidate axes -> audit sheets
  conda run -n ai_dev python -I idea10_convention_router/dev/facing_gt.py finalize # labels.json -> facing_gt.json

Candidate fronts are the horizontal OBB axes, both signs (4 arrows). Hypersim uses the instance OBB
(metadata_semantic_instance_bounding_box_object_aligned_2d_*). ARKitScenes uses the annotation obbAligned box, from the
local idea9 cache. Arrows are drawn on the view where the object is visible, and the front is chosen by hand in
dev/facing_labels.json ("1".."4" or "none" when the object has no defined front). The chosen axis is stored in camera-1
OpenCV coordinates, the frame of gt_evidence. Sanity check: the OBB centre maps near gt_evidence X[C].
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P1 = HERE.parent
ROOT = P1.parent
sys.path.insert(0, str(ROOT / "idea8_two_obj_routing" / "cohort"))
OUT = P1 / "data" / "hypersim_dev"
AUD = HERE / "facing_audit"
COH = {"i8c": ROOT / "idea8_two_obj_routing/cohort", "i8v2": ROOT / "idea8_two_obj_routing/cohort_v2",
       "i9v3": ROOT / "idea9_two_obj_transfer/cohort_v3", "i9b": ROOT / "idea9_two_obj_transfer/cohort_b"}
ARK = ROOT / "idea9_two_obj_transfer/data_arkit"
GL2CV = np.diag([1.0, -1.0, -1.0])
UPW_H = np.array([0.0, 0.0, 1.0])
TANX = 0.5773502886169104


def needed():
    sel = [json.loads(l) for l in (HERE / "selected.jsonl").read_text().splitlines()]
    rows = {}
    for r in sel:
        if r["convention"] in ("card_facing", "obs_object_facing"):
            rows[(r["cohort"], r["item"])] = r
    items = {}
    for (coh, iid) in rows:
        for l in (COH[coh] / "items.jsonl").read_text().splitlines():
            it = json.loads(l)
            if it["id"] == iid:
                items[(coh, iid)] = it
    return items


def cams_of(it):
    s = it["source"]
    cams = s.get("cameras") or [s["camera"], s["camera"]]
    return list(zip(cams, s["frames"]))


def h5(p):
    import h5py
    with h5py.File(p) as f:
        return f["dataset"][()]


def fetch():
    import requests
    from hypersim_remote import RemoteScene, append_ledger  # idea8, read-only import
    items = needed()
    by = {}
    for (coh, iid), it in items.items():
        if it["source"]["dataset"] == "Hypersim":
            by.setdefault(it["source"]["scene"], set()).update(c for c, _ in cams_of(it))
    s = requests.Session()
    for sc, cams in sorted(by.items()):
        mem = [f"{sc}/_detail/metadata_scene.csv"] + \
              [f"{sc}/_detail/mesh/metadata_semantic_instance_bounding_box_object_aligned_2d_{k}.hdf5" for k in ("positions", "extents", "orientations")] + \
              [f"{sc}/_detail/{c}/camera_keyframe_{k}.hdf5" for c in sorted(cams) for k in ("frame_indices", "orientations", "positions")]
        led = RemoteScene(sc, s).fetch(mem, OUT)
        append_ledger(OUT / "fetch_ledger.jsonl", sc, led)
        print(sc, sum(r.get("bytes", 0) for r in led), "bytes", [r["member"] for r in led if r.get("missing")])


def hs_cam(sc, cam, frame):
    d = OUT / sc / "_detail"
    mpu = float((d / "metadata_scene.csv").read_text().splitlines()[1].split(",")[1])
    idx = h5(d / f"{cam}/camera_keyframe_frame_indices.hdf5")
    k = list(idx).index(frame)
    return h5(d / f"{cam}/camera_keyframe_orientations.hdf5")[k], h5(d / f"{cam}/camera_keyframe_positions.hdf5")[k] * mpu, mpu


def candidates(coh, it):
    """Returns (center_cv1, [4 unit axes in cv1], extents, per-view projection fn)."""
    if it["source"]["dataset"] == "Hypersim":
        sc = it["source"]["scene"]
        (c1, f1), (c2, f2) = cams_of(it)
        R1, C1, mpu = hs_cam(sc, c1, f1)
        R2, C2, _ = hs_cam(sc, c2, f2)
        d = OUT / sc / "_detail/mesh"
        i = it["source"]["instance_ids"]["C"]
        cen = h5(d / "metadata_semantic_instance_bounding_box_object_aligned_2d_positions.hdf5")[i] * mpu
        Rb = h5(d / "metadata_semantic_instance_bounding_box_object_aligned_2d_orientations.hdf5")[i]   # columns = box axes
        ext = h5(d / "metadata_semantic_instance_bounding_box_object_aligned_2d_extents.hdf5")[i] * mpu
        axes_w = [Rb[:, j] for j in range(3)]
        to1 = lambda X: GL2CV @ (R1.T @ (np.asarray(X) - C1))          # noqa: E731
        dir1 = lambda v: GL2CV @ (R1.T @ np.asarray(v))                 # noqa: E731
        up_w = UPW_H
        f = 1024 / 2 / TANX
        K = np.array([[f, 0, 512], [0, f, 384], [0, 0, 1.0]])
    else:
        sc = it["source"]["scene"]
        a = json.loads((ARK / "raw" / sc / f"{sc}_3dod_annotation.json").read_text())
        o = a["data"][it["source"]["object_ids"]["C"]]["segments"]["obbAligned"]
        cen, Rb, ext = np.array(o["centroid"]), np.array(o["normalizedAxes"]).reshape(3, 3), np.array(o["axesLengths"])
        axes_w = [Rb[j] for j in range(3)]                                 # rows = box axes
        z = np.load(ARK / "cache" / f"{sc}.npz")
        ts = [f"{float(t):.3f}" for t in z["ts"]]
        k1 = ts.index(it["source"]["frames"][0])
        R1, C1 = z["R"][k1], z["c"][k1]                                   # cam->world (OpenCV), centre
        to1 = lambda X: R1.T @ (np.asarray(X) - C1)                        # noqa: E731
        dir1 = lambda v: R1.T @ np.asarray(v)                              # noqa: E731
        up_w = np.array([0.0, 0.0, 1.0])
        K = z["K"][k1] * np.array([[2.5, 1, 2.5], [1, 2.5, 2.5], [1, 1, 1]])
    horiz = [(j, v) for j, v in enumerate(axes_w) if abs(float(v @ up_w)) < 0.5]
    cands = []
    for j, v in horiz[:2]:
        for sgn in (1, -1):
            cands.append({"axis": j, "sign": sgn, "extent": float(ext[j]), "v_cv1": (dir1(sgn * v) / np.linalg.norm(v)).tolist()})
    return np.asarray(to1(cen)), cands, K


def render():
    from PIL import Image, ImageDraw
    AUD.mkdir(exist_ok=True)
    items = needed()
    rep = {}
    for (coh, iid), it in sorted(items.items()):
        cen, cands, K = candidates(coh, it)
        g = it["gt_evidence"]
        Xc = np.asarray(g["X"]["C"])
        view = g["object_view"]["C"]
        R21, t21 = np.asarray(g["R_21"]), np.asarray(g["t_21"])
        tov = (lambda p: p) if view == 1 else (lambda p: R21 @ p + t21)
        rv = (lambda v: v) if view == 1 else (lambda v: R21 @ v)
        im = Image.open(COH[coh] / it["views"][view - 1]["image"]).convert("RGB")
        dr = ImageDraw.Draw(im)
        def px(p):
            return (K[0, 0] * p[0] / p[2] + K[0, 2], K[1, 1] * p[1] / p[2] + K[1, 2])
        c_v = tov(cen)
        L = 0.6 * max(c["extent"] for c in cands) if cands else 0.5
        cols = ["red", "lime", "cyan", "yellow"]
        for n, c in enumerate(cands, 1):
            e_v = c_v + rv(np.asarray(c["v_cv1"])) * max(L, 0.4)
            if c_v[2] > 0.05 and e_v[2] > 0.05:
                a, b = px(c_v), px(e_v)
                dr.line([a, b], fill=cols[n - 1], width=5)
                dr.ellipse([b[0] - 14, b[1] - 14, b[0] + 14, b[1] + 14], fill="black")
                dr.text((b[0] - 4, b[1] - 6), str(n), fill="white")
        dr.text((8, 8), f"{coh}:{iid} C={it['spec']['premise']} view{view}", fill="white")
        im.save(AUD / f"{coh}_{iid}.jpg", quality=88)
        rep[f"{coh}:{iid}"] = {"object": it["spec"]["premise"], "dataset": it["source"]["dataset"],
                               "center_err_rel": float(np.linalg.norm(cen - Xc) / max(1e-6, np.linalg.norm(Xc))),
                               "cands": cands}
    (HERE / "facing_candidates.json").write_text(json.dumps(rep, indent=1))
    for k, v in rep.items():
        print(k, v["object"], f"center_err_rel={v['center_err_rel']:.3f}", len(v["cands"]))


def finalize():
    cands = json.loads((HERE / "facing_candidates.json").read_text())
    labels = json.loads((HERE / "facing_labels.json").read_text())
    out = {}
    for k, v in cands.items():
        lab = labels.get(k)
        out[k] = {"object": v["object"], "label": lab,
                  "facing_cv1": v["cands"][int(lab) - 1]["v_cv1"] if lab not in (None, "none") else None}
    (HERE / "facing_gt.json").write_text(json.dumps(out, indent=1))
    print(sum(x["facing_cv1"] is not None for x in out.values()), "of", len(out), "objects have a GT front")


if __name__ == "__main__":
    {"fetch": fetch, "render": render, "finalize": finalize}[sys.argv[1]]()
