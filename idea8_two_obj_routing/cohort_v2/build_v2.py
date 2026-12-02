"""Fresh re-test cohort (PLAN_retest.md). Phases:

  python build_v2.py fetch1      # cam_01+ keyframes + stride-5 instance/semantic maps (range reads)
  python build_v2.py candidates  # enumerate cross/covis candidates (>=1 frame from cam_01+), old pairs excluded
  python build_v2.py fetch2      # positions + RGB for candidate frames
  python build_v2.py build       # verify, select (random, capped, no cap raising), export, audit list

Filters, thresholds and frame math are imported unchanged from the pilot (cohort/).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "cohort"))
import frames as F  # noqa: E402
from build_cohort import GL2CV, MIN_OBJ_PX, MIN_OVERLAP, canonical_question, visible_centroid, to_cv1  # noqa: E402
from build_cohort import H as IMG_H, W as IMG_W, TANX, TANY  # noqa: E402
from candidates import (INVIS_PX, MIN_AXIS_MARGIN, MIN_CARD_MARGIN, MIN_DIST_M, OBJECT_CLASSES, UP, VIS_PX,  # noqa: E402
                        h5, nyu40)
from hypersim_remote import RemoteScene, append_ledger  # noqa: E402

RAW = ROOT / "data" / "hypersim"
META = ROOT / "data" / "hypersim_meta"
SEED = "idea8-retest-v1"
QUOTA = {"cross": {"ego": (4, 4), "cardinal": (4, 4), "observer": (4, 4)}, "covis": {"ego": 3, "cardinal": 3, "observer": 2}}
CAP_CROSS, CAP_COVIS = 2, 1


def hkey(s):
    return hashlib.sha256((SEED + s).encode()).hexdigest()


def camera_frames() -> dict[str, dict[str, list[int]]]:
    sel = json.loads((ROOT / "cohort/scene_selection.json").read_text())
    scenes = set(sel["calib"]) | set(sel["test"])
    s = pd.read_csv(META / "metadata_images_split_scene_v1.csv")
    s = s[s.included_in_public_release & s.scene_name.isin(scenes)]
    out: dict[str, dict[str, list[int]]] = defaultdict(dict)
    for (sc, cam), g in s.groupby(["scene_name", "camera_name"]):
        fr = sorted(int(x) for x in g.frame_id)
        if cam == "cam_00" or len(fr) >= 30:
            out[sc][cam] = fr
    return {sc: cams for sc, cams in out.items() if any(c != "cam_00" for c in cams)}


def stride(fr):
    return fr[::5]


# ------------------------------------------------------------------ fetch
def fetch1():
    cf = camera_frames()
    (HERE / "camera_frames.json").write_text(json.dumps(cf, indent=0))
    ledger = ROOT / "data" / "fetch_ledger.jsonl"

    def job(sc):
        try:
            rs = RemoteScene(sc)
            m = []
            for cam, fr in cf[sc].items():
                if cam == "cam_00":
                    continue  # already fetched in the pilot
                m += [f"{sc}/_detail/{cam}/camera_keyframe_{k}.hdf5" for k in ("frame_indices", "orientations", "positions")]
                g = f"{sc}/images/scene_{cam}_geometry_hdf5"
                for f in stride(fr):
                    m += [f"{g}/frame.{f:04d}.semantic_instance.hdf5", f"{g}/frame.{f:04d}.semantic.hdf5"]
            rows = rs.fetch(m, RAW)
            append_ledger(ledger, sc, rows)
            return sc, rs.raw.n_bytes, sum(r.get("missing", False) for r in rows)
        except Exception as e:
            return sc, -1, repr(e)

    tot = 0
    with ThreadPoolExecutor(8) as ex:
        for sc, nb, miss in ex.map(job, sorted(cf)):
            tot += max(nb, 0)
            if nb < 0 or miss:
                print(sc, nb, miss)
    print(f"scenes {len(cf)}, network {tot/1e9:.2f} GB")


def fetch2():
    need = defaultdict(set)
    for l in (HERE / "candidates.jsonl").read_text().splitlines():
        r = json.loads(l)
        for cam, f in r["views"]:
            need[r["scene"]].add((cam, f))
    ledger = ROOT / "data" / "fetch_ledger.jsonl"

    def job(sc):
        try:
            rs = RemoteScene(sc)
            m = []
            for cam, f in sorted(need[sc]):
                m += [f"{sc}/images/scene_{cam}_geometry_hdf5/frame.{f:04d}.position.hdf5",
                      f"{sc}/images/scene_{cam}_final_preview/frame.{f:04d}.tonemap.jpg"]
            rows = rs.fetch(m, RAW)
            append_ledger(ledger, sc, rows)
            return sc, rs.raw.n_bytes, sum(r.get("missing", False) for r in rows)
        except Exception as e:
            return sc, -1, repr(e)

    tot = 0
    with ThreadPoolExecutor(8) as ex:
        for sc, nb, miss in ex.map(job, sorted(need)):
            tot += max(nb, 0)
            if nb < 0 or miss:
                print(sc, nb, miss)
    print(f"frames {sum(map(len, need.values()))}, network {tot/1e9:.2f} GB")


# ------------------------------------------------------------------ scene loading
def load_scene(sc, cf):
    d = RAW / sc / "_detail"
    mpu = float((d / "metadata_scene.csv").read_text().splitlines()[1].split(",")[1])
    cams, vis, votes = {}, {}, {}
    for cam, fr in cf[sc].items():
        idx = h5(d / f"{cam}/camera_keyframe_frame_indices.hdf5")
        Rw = h5(d / f"{cam}/camera_keyframe_orientations.hdf5")
        Cw = h5(d / f"{cam}/camera_keyframe_positions.hdf5") * mpu
        pose = {int(i): (Rw[k], Cw[k]) for k, i in enumerate(idx)}
        g = RAW / sc / f"images/scene_{cam}_geometry_hdf5"
        for f in stride(fr):
            p = g / f"frame.{f:04d}.semantic_instance.hdf5"
            if not p.exists() or f not in pose:
                continue
            I, S = h5(p), h5(g / f"frame.{f:04d}.semantic.hdf5")
            ids, cnt = np.unique(I[I >= 0], return_counts=True)
            info = {}
            for i, c in zip(ids.tolist(), cnt.tolist()):
                ys, xs = np.nonzero(I == i)
                touch = ys.min() <= 1 or xs.min() <= 1 or ys.max() >= IMG_H - 2 or xs.max() >= IMG_W - 2
                info[i] = {"px": c, "touch": bool(touch)}
                s = S[I == i]
                s = s[s > 0]
                if len(s):
                    votes.setdefault(i, Counter()).update({int(np.bincount(s).argmax()): c})
            vis[(cam, f)] = info
            cams[(cam, f)] = pose[f]
    bb = h5(d / "mesh/metadata_semantic_instance_bounding_box_object_aligned_2d_positions.hdf5") * mpu
    cls = {i: v.most_common(1)[0][0] for i, v in votes.items()}
    return cams, bb, vis, cls, mpu


def old_pairs():
    out = set()
    for l in (ROOT / "cohort/items.jsonl").read_text().splitlines():
        it = json.loads(l)
        ids = it["source"]["instance_ids"]
        out.add((it["source"]["scene"], frozenset((ids["A"], ids["B"]))))
    return out


def own_as_c1(X, cam_own, c1):
    return c1[0] @ (cam_own[0].T @ (np.asarray(X) - cam_own[1])) + c1[1]


# ------------------------------------------------------------------ candidates
def candidates():
    cf = json.loads((HERE / "camera_frames.json").read_text())
    names = nyu40()
    used = old_pairs()
    qa = json.loads((ROOT / "cohort/qa_exclusions.json").read_text())
    excl = {(e["scene"], e["instance_id"]) for e in qa["excluded_objects"]}
    out, stats = [], Counter()
    for sc in sorted(cf):
        cams, bb, vis, cls, _ = load_scene(sc, cf)
        label = {i: names.get(c, "?") for i, c in cls.items()}
        keys = sorted(vis)
        for k1, k2 in itertools.combinations(keys, 2):
            if k1[0] == "cam_00" and k2[0] == "cam_00":
                continue
            fw1 = F.unit(F.ground(-cams[k1][0][:, 2], UP))
            fw2 = F.unit(F.ground(-cams[k2][0][:, 2], UP))
            yaw = float(np.degrees(np.arccos(np.clip(fw1 @ fw2, -1, 1))))
            if yaw < 15.0:
                continue
            v1, v2 = vis[k1], vis[k2]
            present = {i for i in set(v1) | set(v2) if max(v1.get(i, {"px": 0})["px"], v2.get(i, {"px": 0})["px"]) >= INVIS_PX}
            cc = Counter(label.get(i, "?") for i in present)
            objs = [i for i in present if label.get(i) in OBJECT_CLASSES and cc[label[i]] == 1
                    and np.all(np.isfinite(bb[i])) and (sc, i) not in excl]
            good = lambda i, v: i in v and v[i]["px"] >= VIS_PX and not v[i]["touch"]  # noqa: E731
            gone = lambda i, v: v.get(i, {"px": 0})["px"] < INVIS_PX  # noqa: E731
            for a, b in itertools.permutations(objs, 2):
                if (sc, frozenset((a, b))) in used:
                    continue
                if good(a, v1) and gone(a, v2) and good(b, v2) and gone(b, v1):
                    stratum, vA, vB = "cross", k1, k2
                elif all(good(o, v) for o in (a, b) for v in (v1, v2)):
                    stratum, vA, vB = "covis", k1, k1
                else:
                    continue
                for ft in ("ego", "cardinal", "observer"):
                    cs = [None] if ft == "ego" else [c for c in objs if c not in (a, b) and (good(c, v1) or good(c, v2))]
                    for c in cs:
                        vC = None if c is None else (k1 if good(c, v1) else k2)
                        C = None if c is None else bb[c]
                        if C is not None and np.linalg.norm(F.ground(C - bb[a], UP)) < MIN_DIST_M:
                            continue
                        for kv in ((k1, k2) if ft == "ego" else (k1,)):
                            fk = -cams[kv][0][:, 2]
                            if ft == "ego":
                                gold, m, dist = F.ego_label(bb[a], bb[b], fk, UP)
                                opts = F.EGO
                            elif ft == "observer":
                                gold, m, dist = F.observer_label(bb[a], bb[b], C, UP)
                                opts = F.OBS
                            else:
                                gold, m, dist = F.cardinal_label(bb[a], bb[b], C, UP)
                                opts = F.cardinal_options(gold)
                            if m < (MIN_CARD_MARGIN if ft == "cardinal" else MIN_AXIS_MARGIN) or dist < MIN_DIST_M:
                                continue
                            c1 = cams[vA]
                            short = F.readout(ft, own_as_c1(bb[a], cams[vA], c1), own_as_c1(bb[b], cams[vB], c1),
                                              None if C is None else own_as_c1(C, cams[vC], c1), -c1[0][:, 2], c1[0][:, 1], opts)
                            out.append({"split": "test", "scene": sc, "stratum": stratum, "frame_type": ft,
                                        "views": [list(k1), list(k2)], "ego_view": (1 if kv == k1 else 2) if ft == "ego" else None,
                                        "A": {"id": int(a), "name": label[a], "view": list(vA)},
                                        "B": {"id": int(b), "name": label[b], "view": list(vB)},
                                        "C": None if c is None else {"id": int(c), "name": label[c], "view": list(vC)},
                                        "gold_bbox": gold, "margin_deg": round(m, 2), "dist_m": round(dist, 3),
                                        "options": opts, "shortcut": short, "divergent": short != gold, "yaw_deg": round(yaw, 1)})
                            stats[f"{stratum}_{ft}"] += 1
    (HERE / "candidates.jsonl").write_text("\n".join(json.dumps(r) for r in out) + "\n")
    print(dict(stats), "scenes with candidates:", len({r["scene"] for r in out}))


# ------------------------------------------------------------------ build
def project(Xw, cam):
    R, c = cam
    x = (np.asarray(Xw) - c) @ R
    z = -x[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        un, vn = x[..., 0] / z / TANX, x[..., 1] / z / TANY
    return (un + 1) * 0.5 * IMG_W, (1 - vn) * 0.5 * IMG_H, z


def overlap(Pa, cam_b, Pb):
    pts = Pa[::8, ::8].reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(-1)]
    col, row, z = project(pts, cam_b)
    ok = (z > 1e-3) & (col >= 0) & (col < IMG_W) & (row >= 0) & (row < IMG_H)
    if not ok.any():
        return 0.0
    tgt = Pb[row[ok].astype(int), col[ok].astype(int)]
    d = np.linalg.norm(tgt - pts[ok], axis=-1)
    depth = np.linalg.norm(pts[ok] - cam_b[1], axis=-1)
    return float((np.isfinite(d) & (d < 0.05 * depth)).sum() / len(pts))


def build():
    cf = json.loads((HERE / "camera_frames.json").read_text())
    qa = json.loads((ROOT / "cohort/qa_exclusions.json").read_text())
    excl = {(e["scene"], e["instance_id"]) for e in qa["excluded_objects"]}
    qa2p = HERE / "qa_exclusions_v2.json"
    qa2 = json.loads(qa2p.read_text()) if qa2p.exists() else {"excluded_objects": [], "audited_objects": []}
    excl |= {(e["scene"], e["instance_id"]) for e in qa2["excluded_objects"]}
    cands = [json.loads(l) for l in (HERE / "candidates.jsonl").read_text().splitlines()]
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

    for r in cands:
        s = slot(r)
        if filled[s] >= quota(s):
            continue
        sc = r["scene"]
        if (r["stratum"] == "cross" and pc[sc] >= CAP_CROSS) or (r["stratum"] == "covis" and pv[sc] >= CAP_COVIS):
            continue
        if any((sc, r[x]["id"]) in excl for x in ("A", "B", "C") if r[x]):
            reasons["qa_excluded"] += 1
            continue
        pk = (sc, frozenset((r["A"]["id"], r["B"]["id"])))
        if pk in used:
            continue
        if sc not in scene_cache:
            scene_cache[sc] = load_scene(sc, cf)
        cams, bb, vis, cls, mpu = scene_cache[sc]
        k1, k2 = tuple(r["views"][0]), tuple(r["views"][1])
        if min(overlap(P(sc, k1, mpu), cams[k2], P(sc, k2, mpu)), overlap(P(sc, k2, mpu), cams[k1], P(sc, k1, mpu))) < MIN_OVERLAP:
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
        short = F.readout(ft, *(own_as_c1(X[x], cams[tuple(r[x]["view"])], c1) if x in X else None for x in ("A", "B", "C")),
                          -c1[0][:, 2], c1[0][:, 1], r["options"])
        if (short != g2) != r["divergent"]:
            reasons["shortcut_flip"] += 1
            continue
        filled[s] += 1
        (pc if r["stratum"] == "cross" else pv)[sc] += 1
        used.add(pk)
        r = dict(r, _X=X, _cams=(cams[k1], cams[k2]), npx=npx, margin_centroid=round(m2, 2), dist_centroid=round(d2, 3))
        chosen.append(r)

    out_img = HERE / "images"
    if out_img.exists():
        shutil.rmtree(out_img)
    out_img.mkdir()
    ordered = sorted(chosen, key=lambda r: (r["stratum"], r["frame_type"], r["scene"]))
    perm = sorted(range(len(ordered)), key=lambda i: hkey(f"letter-{i}"))
    gold_pos = {i: j % 4 for j, i in enumerate(perm)}
    letters, items = "ABCD", []
    for n, r in enumerate(ordered):
        iid = f"h8r-test-{n:03d}"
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
            "diagnostics": {"margin_bbox_deg": r["margin_deg"], "margin_centroid_deg": r["margin_centroid"], "yaw_deg": r["yaw_deg"], "mask_px": r["npx"]},
            "source": {"dataset": "Hypersim", "scene": sc, "cameras": [k1[0], k2[0]], "frames": [k1[1], k2[1]],
                       "instance_ids": {x: r[x]["id"] for x in ("A", "B", "C") if r[x]}},
        })
    (HERE / "items.jsonl").write_text("\n".join(json.dumps(x) for x in items) + "\n")
    unfilled = {"/".join(s): quota(s) - filled[s] for s in [("cross", f, d) for f in QUOTA["cross"] for d in ("div", "nondiv")] + [("covis", f) for f in QUOTA["covis"]] if filled[s] < quota(s)}
    audited = {tuple(x) for x in qa["audited_objects"]} | {tuple(x) for x in qa2.get("audited_objects", [])}
    new_objs = sorted({(it["source"]["scene"], it["source"]["instance_ids"][x]) for it in items for x in it["source"]["instance_ids"]} - audited)
    rep = {"n_items": len(items), "unfilled": unfilled, "rejections": dict(reasons), "scenes": len({i["source"]["scene"] for i in items}),
           "unaudited_objects": len(new_objs)}
    (HERE / "build_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    {"fetch1": fetch1, "candidates": candidates, "fetch2": fetch2, "build": build}[sys.argv[1]]()
