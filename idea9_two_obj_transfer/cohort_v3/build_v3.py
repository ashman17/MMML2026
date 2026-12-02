"""Idea 9 Stage A: fresh cohort_v3 (PLAN_identity.md cohort protocol; idea9 PLAN.md).

Draws from the unspent cam_01+ candidate pool built in idea8 (cohort_v2/candidates.jsonl), read-only.
Filters, thresholds, frame math, quotas and caps are imported unchanged from idea8 (cohort/, cohort_v2/build_v2.py).
Exclusions: every frame pair and every (scene, {A, B}) object pair used in cohort or cohort_v2; every object excluded
by the pilot or re-test recognizability audit.

  python build_v3.py pool    # supply report only (no files written except pool_report.json)
  python build_v3.py build   # verify, select (seeded, capped, no cap raising), export, list unaudited objects
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
I8 = HERE.parents[1] / "idea8_two_obj_routing"
sys.path.insert(0, str(I8 / "cohort"))
sys.path.insert(0, str(I8 / "cohort_v2"))
import frames as F  # noqa: E402
import build_v2 as B2  # noqa: E402  (read-only import; its HERE points at idea8/cohort_v2)
from build_cohort import GL2CV, MIN_OBJ_PX, MIN_OVERLAP, canonical_question, visible_centroid, to_cv1  # noqa: E402
from build_cohort import H as IMG_H, W as IMG_W  # noqa: E402
from candidates import UP, h5  # noqa: E402

RAW = I8 / "data" / "hypersim"
SEED = "idea9-cohort-v3"
QUOTA = B2.QUOTA            # cross 8/type (4 div + 4 nondiv); covis 3/3/2
CAP_CROSS, CAP_COVIS = B2.CAP_CROSS, B2.CAP_COVIS  # 2 / 1 per scene


def hkey(s):
    return hashlib.sha256((SEED + s).encode()).hexdigest()


def used_sets():
    pairs, fpairs, scenes = set(), set(), {}
    for coh in ("cohort", "cohort_v2"):
        for l in (I8 / coh / "items.jsonl").read_text().splitlines():
            it = json.loads(l)
            s = it["source"]
            ids = s["instance_ids"]
            pairs.add((s["scene"], frozenset((ids["A"], ids["B"]))))
            cams = s.get("cameras") or [s["camera"]] * 2
            fpairs.add((s["scene"], frozenset(zip(cams, s["frames"]))))
            scenes.setdefault(s["scene"], set()).add(f"{coh}:{it['split']}")
    return pairs, fpairs, scenes


def exclusions():
    ex, audited = set(), set()
    for p in (I8 / "cohort/qa_exclusions.json", I8 / "cohort_v2/qa_exclusions_v2.json", HERE / "qa_exclusions_v3.json"):
        if p.exists():
            q = json.loads(p.read_text())
            ex |= {(e["scene"], e["instance_id"]) for e in q["excluded_objects"]}
            audited |= {tuple(x) for x in q.get("audited_objects", [])}
    return ex, audited


def pool():
    pairs, fpairs, _ = used_sets()
    ex, _ = exclusions()
    cands = [json.loads(l) for l in (I8 / "cohort_v2/candidates.jsonl").read_text().splitlines()]
    c = Counter()
    keep = []
    for r in cands:
        sc = r["scene"]
        fp = (sc, frozenset(tuple(v) for v in r["views"]))
        if (sc, frozenset((r["A"]["id"], r["B"]["id"]))) in pairs:
            c["used_obj_pair"] += 1; continue
        if fp in fpairs:
            c["used_frame_pair"] += 1; continue
        if any((sc, r[x]["id"]) in ex for x in ("A", "B", "C") if r[x]):
            c["qa_excluded"] += 1; continue
        keep.append(r)
    slots = Counter(("cross", r["frame_type"], "div" if r["divergent"] else "nondiv") if r["stratum"] == "cross"
                    else ("covis", r["frame_type"]) for r in keep)
    sc_per_slot = {"/".join(s): len({r["scene"] for r in keep if
                                     (("cross", r["frame_type"], "div" if r["divergent"] else "nondiv") if r["stratum"] == "cross"
                                      else ("covis", r["frame_type"])) == s}) for s in slots}
    rep = {"pool_total": len(cands), "removed": dict(c), "remaining": len(keep),
           "per_slot": {"/".join(k): v for k, v in sorted(slots.items())}, "scenes_per_slot": sc_per_slot,
           "scenes": len({r["scene"] for r in keep})}
    (HERE / "pool_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return keep


def build():
    cf = json.loads((I8 / "cohort_v2/camera_frames.json").read_text())
    excl, audited = exclusions()
    pairs_used, fpairs_used, scenes_used = used_sets()
    cands = pool()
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

    def slot(r):
        return ("cross", r["frame_type"], "div" if r["divergent"] else "nondiv") if r["stratum"] == "cross" else ("covis", r["frame_type"])

    def quota(s):
        q = QUOTA[s[0]][s[1]]
        return (q[0] if s[2] == "div" else q[1]) if s[0] == "cross" else q

    for r in cands:  # identical verification to build_v2.build
        s = slot(r)
        if filled[s] >= quota(s):
            continue
        sc = r["scene"]
        if (r["stratum"] == "cross" and pc[sc] >= CAP_CROSS) or (r["stratum"] == "covis" and pv[sc] >= CAP_COVIS):
            continue
        pk = (sc, frozenset((r["A"]["id"], r["B"]["id"])))
        if pk in used:
            continue
        if sc not in scene_cache:
            scene_cache[sc] = B2.load_scene(sc, cf)
        cams, bb, vis, cls, mpu = scene_cache[sc]
        k1, k2 = tuple(r["views"][0]), tuple(r["views"][1])
        if min(B2.overlap(P(sc, k1, mpu), cams[k2], P(sc, k2, mpu)), B2.overlap(P(sc, k2, mpu), cams[k1], P(sc, k1, mpu))) < MIN_OVERLAP:
            reasons["low_overlap"] += 1
            continue
        X, npx = {}, {}
        for role in ("A", "B", "C"):
            if r[role]:
                kv = tuple(r[role]["view"])
                X[role], npx[role] = visible_centroid(P(sc, kv, mpu), I(sc, kv), r[role]["id"])
        if min(npx.values()) < MIN_OBJ_PX:
            reasons["object_too_small"] += 1
            continue
        kc = cams[k1 if r["ego_view"] in (None, 1) else k2]
        ft = r["frame_type"]
        if ft == "ego":
            g2, m2, d2 = F.ego_label(X["A"], X["B"], -kc[0][:, 2], UP)
        elif ft == "observer":
            g2, m2, d2 = F.observer_label(X["A"], X["B"], X["C"], UP)
        else:
            g2, m2, d2 = F.cardinal_label(X["A"], X["B"], X["C"], UP)
        if g2 != r["gold_bbox"]:
            reasons["centroid_vs_bbox"] += 1
            continue
        c1 = cams[tuple(r["A"]["view"])]
        short = F.readout(ft, *(B2.own_as_c1(X[x], cams[tuple(r[x]["view"])], c1) if x in X else None for x in ("A", "B", "C")),
                          -c1[0][:, 2], c1[0][:, 1], r["options"])
        if (short != g2) != r["divergent"]:
            reasons["shortcut_flip"] += 1
            continue
        filled[s] += 1
        (pc if r["stratum"] == "cross" else pv)[sc] += 1
        used.add(pk)
        chosen.append(dict(r, _X=X, _cams=(cams[k1], cams[k2]), npx=npx, margin_centroid=round(m2, 2), dist_centroid=round(d2, 3)))

    out_img = HERE / "images"
    if out_img.exists():
        shutil.rmtree(out_img)
    out_img.mkdir()
    ordered = sorted(chosen, key=lambda r: (r["stratum"], r["frame_type"], r["scene"]))
    perm = sorted(range(len(ordered)), key=lambda i: hkey(f"letter-{i}"))
    gold_pos = {i: j % 4 for j, i in enumerate(perm)}
    letters, items = "ABCD", []
    for n, r in enumerate(ordered):
        iid = f"h9-test-{n:03d}"
        sc = r["scene"]
        k1, k2 = tuple(r["views"][0]), tuple(r["views"][1])
        d = out_img / iid
        d.mkdir()
        views = []
        for j, k in enumerate((k1, k2), 1):
            dst = d / f"view{j}.jpg"
            shutil.copyfile(RAW / sc / f"images/scene_{k[0]}_final_preview/frame.{k[1]:04d}.tonemap.jpg", dst)
            views.append({"image": f"images/{iid}/view{j}.jpg", "size": [IMG_W, IMG_H], "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()})
        vidx = {k1: 1, k2: 2}
        for role in ("A", "B", "C"):
            if r[role]:
                Iv = I(sc, tuple(r[role]["view"]))
                Image.fromarray(((Iv == r[role]["id"]) * 255).astype(np.uint8)).save(d / f"mask_{role}.png")
        rng = np.random.default_rng(int(hkey(iid)[:8], 16))
        others = [o for o in r["options"] if o != r["gold_bbox"]]
        rng.shuffle(others)
        opts = others[:gold_pos[n]] + [r["gold_bbox"]] + others[gold_pos[n]:]
        cam1, cam2 = r["_cams"]
        items.append({
            "id": iid, "split": "test", "stratum": r["stratum"], "frame_type": r["frame_type"],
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
            "diagnostics": {"margin_bbox_deg": r["margin_deg"], "margin_centroid_deg": r["margin_centroid"], "yaw_deg": r["yaw_deg"],
                            "mask_px": r["npx"], "scene_prior_use": sorted(scenes_used.get(sc, []))},
            "source": {"dataset": "Hypersim", "scene": sc, "cameras": [k1[0], k2[0]], "frames": [k1[1], k2[1]],
                       "instance_ids": {x: r[x]["id"] for x in ("A", "B", "C") if r[x]}},
        })
    (HERE / "items.jsonl").write_text("\n".join(json.dumps(x) for x in items) + "\n")
    unfilled = {"/".join(s): quota(s) - filled[s] for s in [("cross", f, d) for f in QUOTA["cross"] for d in ("div", "nondiv")]
                + [("covis", f) for f in QUOTA["covis"]] if filled[s] < quota(s)}
    new_objs = sorted({(it["source"]["scene"], it["source"]["instance_ids"][x]) for it in items for x in it["source"]["instance_ids"]} - audited)
    # integrity: nothing reused
    for it in items:
        s = it["source"]
        assert (s["scene"], frozenset((s["instance_ids"]["A"], s["instance_ids"]["B"]))) not in pairs_used
        assert (s["scene"], frozenset(zip(s["cameras"], s["frames"]))) not in fpairs_used
    rep = {"n_items": len(items), "by_stratum": dict(Counter(f"{i['stratum']}/{i['frame_type']}" + ("/div" if i["divergent"] else "") for i in items)),
           "unfilled": unfilled, "rejections": dict(reasons), "scenes": len({i["source"]["scene"] for i in items}),
           "scenes_never_in_items_before": len({i["source"]["scene"] for i in items} - set(scenes_used)),
           "unaudited_objects": len(new_objs)}
    (HERE / "build_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    {"pool": pool, "build": build}[sys.argv[1]]()
