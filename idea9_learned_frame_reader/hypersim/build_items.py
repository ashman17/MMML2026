"""Build Hypersim two-object items for one scene role (train / dev / fresh_test) of hypersim/scene_split.json.

  python -B idea9_learned_frame_reader/hypersim/build_items.py pool                 # supply per role (no files)
  python -B idea9_learned_frame_reader/hypersim/build_items.py build ROLE [--n-scale 1.0]

Candidates: idea8 cohort/candidates.jsonl (cam_00) + cohort_v2/candidates.jsonl (cam_01+), read-only.
Verification is identical to idea9 cohort_v3/build_v3.py (overlap >= 0.15, every object >= 4000 px,
visible-centroid label == bbox label, shortcut/divergence agreement), using idea8's helpers unchanged.
Excluded: any (scene, {A,B}) object pair or frame pair used in idea8 cohort / cohort_v2 / idea9 cohort_v3, and
every object excluded by an earlier recognizability audit. Output schema = cohort_v3 items, so idea8's
locked extractor and readout run on it unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path.cwd()
assert ROOT.name == "MMML2026"
HERE = ROOT / "idea9_learned_frame_reader/hypersim"
I8, I9 = ROOT / "idea8_two_obj_routing", ROOT / "idea9_two_obj_transfer"
sys.path[:0] = [str(I8 / "cohort"), str(I8 / "cohort_v2")]
import frames as F  # noqa: E402
import build_v2 as B2  # noqa: E402  (read-only import)
from build_cohort import GL2CV, MIN_OBJ_PX, MIN_OVERLAP, canonical_question, visible_centroid, to_cv1  # noqa: E402
from build_cohort import H as IMG_H, W as IMG_W  # noqa: E402
from candidates import UP, h5  # noqa: E402

RAW = I8 / "data" / "hypersim"
SEED = "idea9-lfr-hypersim"
FTS = ("ego", "cardinal", "observer")
# role -> (cross per (frame_type, div|nondiv), covis per frame_type, cap cross / scene, cap covis / scene)
QUOTA = {"train": (20, 10, 4, 2), "dev": (4, 2, 4, 2), "fresh_test": (5, 3, 2, 1)}


def hkey(s):
    return hashlib.sha256((SEED + s).encode()).hexdigest()


def norm_views(r):
    """cam_00 candidates store bare frame ints; make every view a (camera, frame) pair."""
    fix = lambda v: ("cam_00", int(v)) if isinstance(v, int) else (v[0], int(v[1]))  # noqa: E731
    r = dict(r)
    r["views"] = [list(fix(v)) for v in r["views"]]
    for x in ("A", "B", "C"):
        if r[x]:
            r[x] = dict(r[x], view=list(fix(r[x]["view"])))
    return r


def prior_use():
    pairs, fpairs = set(), set()
    for p in (I8 / "cohort/items.jsonl", I8 / "cohort_v2/items.jsonl", I9 / "cohort_v3/items.jsonl"):
        for l in p.read_text().splitlines():
            s = json.loads(l)["source"]
            ids = s["instance_ids"]
            pairs.add((s["scene"], frozenset((ids["A"], ids["B"]))))
            cams = s.get("cameras") or [s["camera"]] * 2
            fpairs.add((s["scene"], frozenset(zip(cams, s["frames"]))))
    ex = set()
    for p in (I8 / "cohort/qa_exclusions.json", I8 / "cohort_v2/qa_exclusions_v2.json", I9 / "cohort_v3/qa_exclusions_v3.json",
              HERE / "qa_exclusions_fresh.json"):
        if p.exists():
            ex |= {(e["scene"], e["instance_id"]) for e in json.loads(p.read_text())["excluded_objects"]}
    return pairs, fpairs, ex


SPLIT_FILE = HERE / "scene_split.json"
MIN_OV = MIN_OVERLAP  # cohort value 0.15; --min-overlap relaxes it for TRAINING items only (deviation D5)


def candidates(role):
    split = json.loads(SPLIT_FILE.read_text())
    scenes = set(split[role])
    pairs, fpairs, ex = prior_use()
    out, c = [], Counter()
    for p in (I8 / "cohort/candidates.jsonl", I8 / "cohort_v2/candidates.jsonl"):
        for l in p.read_text().splitlines():
            r = json.loads(l)
            if r["scene"] not in scenes:
                continue
            r = norm_views(r)
            sc = r["scene"]
            if (sc, frozenset((r["A"]["id"], r["B"]["id"]))) in pairs:
                c["used_obj_pair"] += 1; continue
            if (sc, frozenset(tuple(v) for v in r["views"])) in fpairs:
                c["used_frame_pair"] += 1; continue
            if any((sc, r[x]["id"]) in ex for x in ("A", "B", "C") if r[x]):
                c["qa_excluded"] += 1; continue
            out.append(r)
    return out, c


def slot(r):
    return ("cross", r["frame_type"], "div" if r["divergent"] else "nondiv") if r["stratum"] == "cross" else ("covis", r["frame_type"])


def pool():
    for role in ("train", "dev", "fresh_test"):
        cands, c = candidates(role)
        sl = Counter("/".join(slot(r)) for r in cands)
        print(role, len(cands), dict(c), "scenes", len({r["scene"] for r in cands}), dict(sorted(sl.items())))


def camera_frames(sc):
    cf = json.loads((I8 / "cohort_v2/camera_frames.json").read_text())
    if sc in cf:
        return cf[sc]
    return {"cam_00": json.loads((I8 / "cohort/scene_selection.json").read_text())["frames"][sc]}


def build(role, scale):
    qc, qv, cap_c, cap_v = QUOTA[role]
    qc, qv = round(qc * scale), round(qv * scale)
    quota = lambda s: (qc if s[0] == "cross" else qv)  # noqa: E731
    cands, _ = candidates(role)
    cands.sort(key=lambda r: hkey(json.dumps(r, sort_keys=True)))
    scene_cache, P_cache, I_cache = {}, {}, {}

    def P(sc, k, mpu):
        if (sc, k) not in P_cache:
            P_cache[(sc, k)] = h5(RAW / sc / f"images/scene_{k[0]}_geometry_hdf5/frame.{k[1]:04d}.position.hdf5").astype(np.float64) * mpu
        return P_cache[(sc, k)]

    def I(sc, k):
        if (sc, k) not in I_cache:
            I_cache[(sc, k)] = h5(RAW / sc / f"images/scene_{k[0]}_geometry_hdf5/frame.{k[1]:04d}.semantic_instance.hdf5")
        return I_cache[(sc, k)]

    filled, pc, pv, used, reasons, chosen = Counter(), Counter(), Counter(), set(), Counter(), []
    for r in cands:
        s = slot(r)
        if filled[s] >= quota(s):
            continue
        sc = r["scene"]
        if (r["stratum"] == "cross" and pc[sc] >= cap_c) or (r["stratum"] == "covis" and pv[sc] >= cap_v):
            continue
        pk = (sc, frozenset((r["A"]["id"], r["B"]["id"])))
        if pk in used:
            continue
        try:
            if sc not in scene_cache:
                scene_cache[sc] = B2.load_scene(sc, {sc: camera_frames(sc)})
            cams, bb, vis, cls, mpu = scene_cache[sc]
            k1, k2 = tuple(r["views"][0]), tuple(r["views"][1])
            if min(B2.overlap(P(sc, k1, mpu), cams[k2], P(sc, k2, mpu)), B2.overlap(P(sc, k2, mpu), cams[k1], P(sc, k1, mpu))) < MIN_OV:
                reasons["low_overlap"] += 1; continue
            X, npx = {}, {}
            for x in ("A", "B", "C"):
                if r[x]:
                    kv = tuple(r[x]["view"])
                    X[x], npx[x] = visible_centroid(P(sc, kv, mpu), I(sc, kv), r[x]["id"])
        except (FileNotFoundError, OSError, KeyError) as e:
            reasons[f"missing_{type(e).__name__}"] += 1; continue
        if min(npx.values()) < MIN_OBJ_PX:
            reasons["object_too_small"] += 1; continue
        kc = cams[k1 if r["ego_view"] in (None, 1) else k2]
        ft = r["frame_type"]
        if ft == "ego":
            g2, m2, d2 = F.ego_label(X["A"], X["B"], -kc[0][:, 2], UP)
        elif ft == "observer":
            g2, m2, d2 = F.observer_label(X["A"], X["B"], X["C"], UP)
        else:
            g2, m2, d2 = F.cardinal_label(X["A"], X["B"], X["C"], UP)
        if g2 != r["gold_bbox"]:
            reasons["centroid_vs_bbox"] += 1; continue
        c1 = cams[tuple(r["A"]["view"])]
        short = F.readout(ft, *(B2.own_as_c1(X[x], cams[tuple(r[x]["view"])], c1) if x in X else None for x in ("A", "B", "C")),
                          -c1[0][:, 2], c1[0][:, 1], r["options"])
        if (short != g2) != r["divergent"]:
            reasons["shortcut_flip"] += 1; continue
        filled[s] += 1
        (pc if r["stratum"] == "cross" else pv)[sc] += 1
        used.add(pk)
        chosen.append(dict(r, _X=X, _cams=(cams[k1], cams[k2]), npx=npx, margin_centroid=round(m2, 2), dist_centroid=round(d2, 3)))

    out = HERE / "items" / role
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    ordered = sorted(chosen, key=lambda r: (r["stratum"], r["frame_type"], r["scene"], hkey(json.dumps(r["views"]))))
    perm = sorted(range(len(ordered)), key=lambda i: hkey(f"letter-{role}-{i}"))
    gold_pos = {i: j % 4 for j, i in enumerate(perm)}
    letters, items = "ABCD", []
    for n, r in enumerate(ordered):
        iid = f"lfr-{role}-{n:03d}"
        sc = r["scene"]
        k1, k2 = tuple(r["views"][0]), tuple(r["views"][1])
        d = out / "images" / iid
        d.mkdir()
        views = []
        for j, k in enumerate((k1, k2), 1):
            dst = d / f"view{j}.jpg"
            shutil.copyfile(RAW / sc / f"images/scene_{k[0]}_final_preview/frame.{k[1]:04d}.tonemap.jpg", dst)
            views.append({"image": f"images/{iid}/view{j}.jpg", "size": [IMG_W, IMG_H], "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()})
        vidx = {k1: 1, k2: 2}
        for x in ("A", "B", "C"):
            if r[x]:
                Iv = I(sc, tuple(r[x]["view"]))
                Image.fromarray(((Iv == r[x]["id"]) * 255).astype(np.uint8)).save(d / f"mask_{x}.png")
        rng = np.random.default_rng(int(hkey(iid)[:8], 16))
        others = [o for o in r["options"] if o != r["gold_bbox"]]
        rng.shuffle(others)
        opts = others[:gold_pos[n]] + [r["gold_bbox"]] + others[gold_pos[n]:]
        cam1, cam2 = r["_cams"]
        items.append({
            "id": iid, "split": "test", "role": role, "stratum": r["stratum"], "frame_type": r["frame_type"],
            "spec": {"target": r["B"]["name"], "anchor": r["A"]["name"], "premise": r["C"]["name"] if r["C"] else None,
                     "frame_type": r["frame_type"], "ego_view": r["ego_view"],
                     "axis": {"ego": "lr+depth", "cardinal": "compass8", "observer": "fb+lr"}[r["frame_type"]]},
            "question_canonical": canonical_question(r),
            "options": {letters[i]: o for i, o in enumerate(opts)},
            "gold": r["gold_bbox"], "gold_letter": letters[opts.index(r["gold_bbox"])],
            "shortcut_answer": r["shortcut"], "divergent": r["divergent"], "views": views,
            "gt_evidence": {"frame": "camera1_opencv", "X": {k: to_cv1(v, cam1).round(5).tolist() for k, v in r["_X"].items()},
                            "object_view": {x: vidx[tuple(r[x]["view"])] for x in ("A", "B", "C") if r[x]},
                            "up": (GL2CV @ cam1[0].T @ UP).round(6).tolist(),
                            "R_21": (GL2CV @ cam2[0].T @ cam1[0] @ GL2CV).round(8).tolist(),
                            "t_21": (GL2CV @ cam2[0].T @ (cam1[1] - cam2[1])).round(6).tolist()},
            "diagnostics": {"margin_bbox_deg": r["margin_deg"], "margin_centroid_deg": r["margin_centroid"], "yaw_deg": r.get("yaw_deg"),
                            "mask_px": r["npx"]},
            "source": {"dataset": "Hypersim", "scene": sc, "cameras": [k1[0], k2[0]], "frames": [k1[1], k2[1]],
                       "instance_ids": {x: r[x]["id"] for x in ("A", "B", "C") if r[x]}},
        })
    (out / "items.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
    rep = {"role": role, "split_file": SPLIT_FILE.name, "min_overlap": MIN_OV, "n_items": len(items), "quota": {"cross": qc, "covis": qv, "cap_cross": cap_c, "cap_covis": cap_v},
           "by_slot": dict(Counter("/".join(slot(r)) for r in chosen)), "rejections": dict(reasons),
           "scenes": len({i["source"]["scene"] for i in items}),
           "items_sha256": hashlib.sha256((out / "items.jsonl").read_bytes()).hexdigest()}
    (out / "build_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pool", "build"])
    ap.add_argument("role", nargs="?")
    ap.add_argument("--n-scale", type=float, default=1.0)
    ap.add_argument("--split", default="scene_split.json")
    ap.add_argument("--min-overlap", type=float, default=None)
    a = ap.parse_args()
    SPLIT_FILE = HERE / a.split
    if a.min_overlap is not None:
        assert a.role in ("train", "dev"), "relaxed overlap is for training/dev items only"
        MIN_OV = a.min_overlap
    pool() if a.cmd == "pool" else build(a.role, a.n_scale)
