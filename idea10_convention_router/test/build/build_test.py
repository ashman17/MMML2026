"""idea10 P1 held-out test cohort (fresh Hypersim scenes; PLAN.md "Test" + Addendum D1). Phases:

  conda run -n ai_dev python -I idea10_convention_router/test/build/build_test.py fetch1      # keyframes, OBBs, stride-10 instance maps
  conda run -n ai_dev python -I idea10_convention_router/test/build/build_test.py candidates  # enumerate (A, B, C, view pair) candidates
  conda run -n ai_dev python -I idea10_convention_router/test/build/build_test.py fetch2      # positions + RGB for shortlisted frames
  conda run -n ai_dev python -I idea10_convention_router/test/build/build_test.py build       # gold, quotas, caps, export, audit sheets

Rules imported unchanged from idea8 (cohort/candidates.py, cohort/build_cohort.py): VIS_PX 1500, INVIS_PX 20,
MIN_OBJ_PX 4000, MIN_OVERLAP 0.15, yaw >= 15 deg, ground distance >= 0.5 m, class uniqueness across both views
(extended to confusable groups as in idea10_proxy_bench), visible-centroid positions. New: per-scene M_cam_from_uv
projection; gold by frames_v3 for the convention set below, margin >= 15 deg to every option boundary (visible
centroids) AND the same answer with OBB centres; facing GT = thinner horizontal OBB axis signed toward the viewing
camera, hand-verified before freezing. Selection order is a seeded hash; never a model output.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P1 = HERE.parents[1]
ROOT = P1.parent
I8C = ROOT / "idea8_two_obj_routing/cohort"
sys.path[:0] = [str(P1), str(I8C)]
import frames_v3 as F  # noqa: E402
from candidates import INVIS_PX, OBJECT_CLASSES, VIS_PX, nyu40  # noqa: E402  (idea8, read-only)
from build_cohort import MIN_OBJ_PX, MIN_OVERLAP, GL2CV  # noqa: E402
from hypersim_remote import RemoteScene, append_ledger  # noqa: E402

RAW = P1 / "data" / "hypersim_test"
META = ROOT / "idea8_two_obj_routing/data/hypersim_meta"
OUT = P1 / "test"
SEED = "idea10-p1-test-v1"
UPW = np.array([0.0, 0.0, 1.0])
H, W = 768, 1024
STRIDE = 5
MIN_YAW, MIN_DIST, MIN_MARGIN = 15.0, 0.5, 15.0
GROUPS = [{"cabinet", "dresser", "night stand", "shelves", "bookshelf"}, {"table", "desk", "counter"}]
FACING_OK = {"sofa", "chair", "television", "picture", "cabinet", "dresser", "refrigerator", "bookshelf", "toilet", "sink",
             "desk", "night stand", "whiteboard", "shelves"}
C8, EGO, OBS = F.COMPASS, ["left and nearer", "left and farther", "right and nearer", "right and farther"], \
    ["front-left", "front-right", "back-left", "back-right"]
# convention -> quota (PLAN "Test"); total 66
QUOTA = {"ego": 10, "card_rel_north": 5, "card_rel_other": 9, "card_rel_reversed": 3, "card_rel_query_from_premise": 3,
         "card_camera": 6, "card_facing": 8, "obs_toward_turn0": 4, "obs_turn": 10, "obs_compass": 5, "obs_object_facing": 3}
CAP_SCENE, MIN_CROSS_FRAC = 3, 0.5


def hkey(s):
    return hashlib.sha256((SEED + "|" + s).encode()).hexdigest()


def h5(p):
    import h5py
    with h5py.File(p) as f:
        return f["dataset"][()]


def group_of(lbl):
    for g in GROUPS:
        if lbl in g:
            return frozenset(g)
    return frozenset([lbl])


def scenes():
    return json.loads((HERE / "scenes.json").read_text())


def camera_frames():
    sel = set(scenes()["scenes"])
    s = pd.read_csv(META / "metadata_images_split_scene_v1.csv")
    s = s[s.included_in_public_release & s.scene_name.isin(sel)]
    out = defaultdict(dict)
    for (sc, cam), g in s.groupby(["scene_name", "camera_name"]):
        out[sc][cam] = sorted(int(x) for x in g.frame_id)[::STRIDE]
    return out


# ------------------------------------------------------------------ fetch
def _fetch(jobs, tag):
    ledger = RAW / "fetch_ledger.jsonl"
    RAW.mkdir(parents=True, exist_ok=True)

    def job(item):
        sc, mem = item
        try:
            rs = RemoteScene(sc)
            rows = rs.fetch(mem, RAW)
            append_ledger(ledger, sc, rows)
            return sc, rs.raw.n_bytes, sum(r.get("missing", False) for r in rows)
        except Exception as e:  # noqa: BLE001
            return sc, -1, repr(e)
    tot = 0
    with ThreadPoolExecutor(8) as ex:
        for sc, nb, miss in ex.map(job, sorted(jobs.items())):
            tot += max(nb, 0)
            if nb < 0 or miss:
                print(tag, sc, nb, miss)
    print(f"{tag}: scenes {len(jobs)}, network {tot / 1e9:.2f} GB")


def fetch1():
    cf = camera_frames()
    (HERE / "camera_frames.json").write_text(json.dumps(cf, indent=0))
    jobs = {}
    for sc, cams in cf.items():
        m = [f"{sc}/_detail/metadata_scene.csv"] + \
            [f"{sc}/_detail/mesh/metadata_semantic_instance_bounding_box_object_aligned_2d_{k}.hdf5" for k in ("positions", "extents", "orientations")]
        for cam, fr in cams.items():
            m += [f"{sc}/_detail/{cam}/camera_keyframe_{k}.hdf5" for k in ("frame_indices", "orientations", "positions")]
            g = f"{sc}/images/scene_{cam}_geometry_hdf5"
            for f in fr:
                m += [f"{g}/frame.{f:04d}.semantic_instance.hdf5", f"{g}/frame.{f:04d}.semantic.hdf5"]
        jobs[sc] = m
    _fetch(jobs, "fetch1")


def fetch2():
    need = defaultdict(set)
    for l in (HERE / "shortlist.jsonl").read_text().splitlines():
        r = json.loads(l)
        for cam, f in r["views"]:
            need[r["scene"]].add((cam, f))
    jobs = {sc: [m for cam, f in sorted(v) for m in (f"{sc}/images/scene_{cam}_geometry_hdf5/frame.{f:04d}.position.hdf5",
                                                     f"{sc}/images/scene_{cam}_final_preview/frame.{f:04d}.tonemap.jpg")]
            for sc, v in need.items()}
    _fetch(jobs, "fetch2")


# ------------------------------------------------------------------ geometry
def load_scene(sc, cf):
    d = RAW / sc / "_detail"
    if not (d / "metadata_scene.csv").exists():
        return None
    mpu = float((d / "metadata_scene.csv").read_text().splitlines()[1].split(",")[1])
    cams, vis, votes = {}, {}, {}
    for cam, fr in cf[sc].items():
        try:
            idx = h5(d / f"{cam}/camera_keyframe_frame_indices.hdf5")
        except OSError:
            continue
        Rw = h5(d / f"{cam}/camera_keyframe_orientations.hdf5")
        Cw = h5(d / f"{cam}/camera_keyframe_positions.hdf5") * mpu
        pose = {int(i): (Rw[k], Cw[k]) for k, i in enumerate(idx)}
        g = RAW / sc / f"images/scene_{cam}_geometry_hdf5"
        for f in fr:
            p = g / f"frame.{f:04d}.semantic_instance.hdf5"
            if not p.exists() or f not in pose:
                continue
            I, S = h5(p), h5(g / f"frame.{f:04d}.semantic.hdf5")
            ids, cnt = np.unique(I[I >= 0], return_counts=True)
            info = {}
            for i, c in zip(ids.tolist(), cnt.tolist()):
                ys, xs = np.nonzero(I == i)
                info[i] = {"px": c, "touch": bool(ys.min() <= 1 or xs.min() <= 1 or ys.max() >= H - 2 or xs.max() >= W - 2)}
                s = S[I == i]
                s = s[s > 0]
                if len(s):
                    votes.setdefault(i, Counter()).update({int(np.bincount(s).argmax()): c})
            vis[(cam, f)] = info
            cams[(cam, f)] = pose[f]
    mesh = d / "mesh"
    obb = {"c": h5(mesh / "metadata_semantic_instance_bounding_box_object_aligned_2d_positions.hdf5") * mpu,
           "R": h5(mesh / "metadata_semantic_instance_bounding_box_object_aligned_2d_orientations.hdf5"),
           "L": h5(mesh / "metadata_semantic_instance_bounding_box_object_aligned_2d_extents.hdf5") * mpu}
    return cams, vis, {i: v.most_common(1)[0][0] for i, v in votes.items()}, obb


def fwd_world(cam):
    return -cam[0][:, 2]  # OpenGL camera looks down -z


def to_cv(X, cam):
    return GL2CV @ (cam[0].T @ (np.asarray(X) - cam[1]))


def project(Xw, cam, Minv):
    x = (np.asarray(Xw) - cam[1]) @ cam[0]          # OpenGL camera coords
    q = x @ Minv.T
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = q[..., 0] / q[..., 2], q[..., 1] / q[..., 2]
    return (u + 1) * 0.5 * W, (1 - v) * 0.5 * H, q[..., 2]


def overlap(Pa, cam_b, Pb, Minv):
    pts = Pa[::8, ::8].reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(-1)]
    col, row, z = project(pts, cam_b, Minv)
    ok = (z > 1e-6) & (col >= 0) & (col < W) & (row >= 0) & (row < H)
    if not ok.any():
        return 0.0
    tgt = Pb[row[ok].astype(int), col[ok].astype(int)]
    d = np.linalg.norm(tgt - pts[ok], axis=-1)
    depth = np.linalg.norm(pts[ok] - cam_b[1], axis=-1)
    return float((np.isfinite(d) & (d < 0.05 * depth)).sum() / len(pts))


def obb_front(obb, i, cam):
    """Thinner horizontal OBB axis signed toward the camera (world coords) + both horizontal extents."""
    R, L, c = obb["R"][i], obb["L"][i], obb["c"][i]
    hz = [(j, R[:, j]) for j in range(3) if abs(float(R[:, j] @ UPW)) < 0.5]
    if len(hz) < 2:
        return None
    (j1, a1), (j2, a2) = sorted(hz, key=lambda t: L[t[0]])[:2]
    v = a1 if a1 @ (cam[1] - c) > 0 else -a1
    return {"v": v, "thin": float(L[j1]), "wide": float(L[j2]), "axis": int(j1)}


# ------------------------------------------------------------------ conventions
def spec_for(conv, h):
    """Spec (roles A anchor, B target, C third) for a convention; h = per-candidate hash int for random choices."""
    d = C8[h % 8]
    if conv == "ego":
        return {"frame": "ego", "target": "B", "anchor": "A", "ego_view": 1 + h % 2}
    if conv == "card_rel_north":
        return {"frame": "cardinal", "target": "B", "anchor": "A", "north": {"kind": "relation", "subject": "C", "reference": "A", "direction": "north"}}
    if conv == "card_rel_other":
        d = [x for x in C8 if x != "north"][h % 7]
        return {"frame": "cardinal", "target": "B", "anchor": "A", "north": {"kind": "relation", "subject": "C", "reference": "A", "direction": d}}
    if conv == "card_rel_reversed":
        return {"frame": "cardinal", "target": "B", "anchor": "A", "north": {"kind": "relation", "subject": "A", "reference": "C", "direction": d}}
    if conv == "card_rel_query_from_premise":
        return {"frame": "cardinal", "target": "B", "anchor": "C", "north": {"kind": "relation", "subject": "C", "reference": "A", "direction": d}}
    if conv == "card_camera":
        return {"frame": "cardinal", "target": "B", "anchor": "A", "north": {"kind": "camera", "view": 1 + (h >> 3) % 2, "direction": d}}
    if conv == "card_facing":
        return {"frame": "cardinal", "target": "B", "anchor": "A", "north": {"kind": "facing", "subject": "C", "direction": d}}
    if conv == "obs_toward_turn0":
        return {"frame": "observer", "target": "B", "anchor": None, "north": None,
                "observer": {"at": "A", "facing": {"kind": "toward", "object": "C"}, "turn": 0}}
    if conv == "obs_turn":
        return {"frame": "observer", "target": "B", "anchor": None, "north": None,
                "observer": {"at": "A", "facing": {"kind": "toward", "object": "C"}, "turn": [90, 180, 270][h % 3]}}
    if conv == "obs_compass":
        return {"frame": "observer", "target": "B", "anchor": None,
                "north": {"kind": "relation", "subject": "C", "reference": "A", "direction": d},
                "observer": {"at": "A", "facing": {"kind": "compass", "direction": C8[(h >> 3) % 4 * 2]}, "turn": 0}}
    if conv == "obs_object_facing":
        return {"frame": "observer", "target": "B", "anchor": None, "north": None,
                "observer": {"at": "A", "facing": {"kind": "object_facing", "object": "C"}, "turn": 0}}
    raise ValueError(conv)


def gold_for(spec, geo):
    th = F.query_bearing(spec, geo)
    if spec["frame"] == "cardinal":
        best = None
        for fam in (C8[0::2], C8[1::2]):
            a, m = F.choose(th, fam)
            if best is None or m > best[2]:
                best = (fam, a, m)
        return best
    opts = EGO if spec["frame"] == "ego" else OBS
    a, m = F.choose(th, opts)
    return opts, a, m


def premise_len(spec, geo):
    up = geo["up"]
    N, O = spec.get("north"), spec.get("observer")
    out = [np.inf]
    if N and N["kind"] == "relation":
        out.append(float(np.linalg.norm(F.ground(geo["X"][N["subject"]] - geo["X"][N["reference"]], up))))
    if O and O["facing"]["kind"] == "toward":
        out.append(float(np.linalg.norm(F.ground(geo["X"][O["facing"]["object"]] - geo["X"][O["at"]], up))))
    return min(out)


# ------------------------------------------------------------------ candidates
def candidates():
    cf = json.loads((HERE / "camera_frames.json").read_text())
    names = nyu40()
    out, st = [], Counter()
    for sc in sorted(cf):
        L = load_scene(sc, cf)
        if L is None:
            st["no_scene"] += 1
            continue
        cams, vis, cls, obb = L
        label = {i: names.get(c, "?") for i, c in cls.items()}
        for k1, k2 in itertools.combinations(sorted(vis), 2):
            try:
                fw1, fw2 = F.unit(F.ground(fwd_world(cams[k1]), UPW)), F.unit(F.ground(fwd_world(cams[k2]), UPW))
            except F.FrameError:
                st["vertical_camera"] += 1
                continue
            if max(abs(float(F.unit(fwd_world(cams[k]))[2])) for k in (k1, k2)) > 0.8:   # pitch > ~53 deg: not a room view
                st["steep_camera"] += 1
                continue
            if np.degrees(np.arccos(np.clip(fw1 @ fw2, -1, 1))) < MIN_YAW:
                continue
            v1, v2 = vis[k1], vis[k2]
            present = {i for i in set(v1) | set(v2) if max(v1.get(i, {"px": 0})["px"], v2.get(i, {"px": 0})["px"]) >= 100}
            gc = Counter(group_of(label.get(i, "?")) for i in present)
            objs = [i for i in present if label.get(i) in OBJECT_CLASSES and gc[group_of(label[i])] == 1 and np.all(np.isfinite(obb["c"][i]))]
            good = lambda i, v: i in v and v[i]["px"] >= max(VIS_PX, MIN_OBJ_PX) and not v[i]["touch"]  # noqa: E731
            gone = lambda i, v: v.get(i, {"px": 0})["px"] < INVIS_PX  # noqa: E731
            for a, b in itertools.permutations(objs, 2):
                if good(a, v1) and gone(a, v2) and good(b, v2) and gone(b, v1):
                    strat, va, vb = "cross", 1, 2
                elif good(a, v2) and gone(a, v1) and good(b, v1) and gone(b, v2):
                    strat, va, vb = "cross", 2, 1
                elif good(a, v1) and good(b, v1):
                    strat, va, vb = "covis", 1, 1
                else:
                    continue
                for c in objs:
                    if c in (a, b):
                        continue
                    vc = 1 if good(c, v1) else (2 if good(c, v2) else None)
                    if vc is None:
                        continue
                    out.append({"scene": sc, "views": [list(k1), list(k2)], "ids": {"A": a, "B": b, "C": c},
                                "labels": {"A": label[a], "B": label[b], "C": label[c]}, "stratum": strat,
                                "object_view": {"A": va, "B": vb, "C": vc}})
                    st[strat] += 1
    out.sort(key=lambda r: hkey(json.dumps(r, sort_keys=True)))
    (HERE / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    # shortlist: at most 40 per scene (hash order), one per (scene, A, B) pair, so fetch2 stays small
    per, seen, short = Counter(), set(), []
    for r in sorted(out, key=lambda r: r["stratum"] != "cross"):   # cross first (stable: hash order within stratum)
        k = (r["scene"], r["ids"]["A"], r["ids"]["B"])
        if k in seen or per[r["scene"]] >= 40:
            continue
        seen.add(k)
        per[r["scene"]] += 1
        short.append(r)
    (HERE / "shortlist.jsonl").write_text("".join(json.dumps(r) + "\n" for r in short))
    print(dict(st), "candidates", len(out), "shortlist", len(short), "scenes", len(per))


# ------------------------------------------------------------------ build
def build():
    from PIL import Image
    cf = json.loads((HERE / "camera_frames.json").read_text())
    Ms = scenes()["M_cam_from_uv"]
    qa = json.loads((HERE / "qa_exclusions.json").read_text()) if (HERE / "qa_exclusions.json").exists() else {"excluded_objects": []}
    excl = {(e["scene"], e["instance_id"]) for e in qa["excluded_objects"]}
    fq = json.loads((HERE / "facing_review.json").read_text()) if (HERE / "facing_review.json").exists() else {}
    short = [json.loads(l) for l in (HERE / "shortlist.jsonl").read_text().splitlines()]
    cache, posc, instc = {}, {}, {}
    rows, st = [], Counter()
    for r in short:
        sc = r["scene"]
        if sc in {e["scene"] for e in qa.get("excluded_scenes", [])} or any(
                (sc, v[0]) in {(e["scene"], e["camera"]) for e in qa.get("excluded_cameras", [])} for v in r["views"]):
            st["qa_excluded_view"] += 1
            continue
        if any((sc, i) in excl for i in r["ids"].values()):
            st["qa_excluded"] += 1
            continue
        if sc not in cache:
            cache[sc] = load_scene(sc, cf)
        cams, vis, cls, obb = cache[sc]
        Minv = np.linalg.inv(np.asarray(Ms[sc], float))
        keys = [tuple(v) for v in r["views"]]
        P, I = [], []
        try:
            for cam, f in keys:
                g = RAW / sc / f"images/scene_{cam}_geometry_hdf5"
                if (sc, cam, f) not in posc:
                    mpu = float((RAW / sc / "_detail/metadata_scene.csv").read_text().splitlines()[1].split(",")[1])
                    posc[(sc, cam, f)] = h5(g / f"frame.{f:04d}.position.hdf5").astype(np.float64) * mpu
                    instc[(sc, cam, f)] = h5(g / f"frame.{f:04d}.semantic_instance.hdf5")
                P.append(posc[(sc, cam, f)]); I.append(instc[(sc, cam, f)])
        except OSError:
            st["no_positions"] += 1
            continue
        ov = overlap(P[0], cams[keys[1]], P[1], Minv)
        if ov < MIN_OVERLAP:
            st["overlap"] += 1
            continue
        Xw, Xobb = {}, {}
        for role, i in r["ids"].items():
            pts = np.concatenate([P[j][(I[j] == i) & np.isfinite(P[j]).all(-1)] for j in range(2)], 0)
            Xw[role] = np.median(pts, 0)
            Xobb[role] = obb["c"][i]
        cam1 = cams[keys[0]]
        cams_w = {1: fwd_world(cams[keys[0]]), 2: fwd_world(cams[keys[1]])}
        front = obb_front(obb, r["ids"]["C"], cams[keys[r["object_view"]["C"] - 1]])
        fkey = f"{sc}:{r['ids']['C']}"
        verdict = fq.get(fkey, {}).get("verdict", "pending")
        if front is not None and verdict == "flip":
            front["v"] = -front["v"]
        elif front is not None and verdict == "other_axis":
            R_, cc_ = obb["R"][r["ids"]["C"]], obb["c"][r["ids"]["C"]]
            ax = [R_[:, j] for j in range(3) if abs(float(R_[:, j] @ UPW)) < 0.5 and j != front["axis"]][0]
            camc = cams[keys[r["object_view"]["C"] - 1]][1]
            front["v"] = ax if ax @ (camc - cc_) > 0 else -ax
        facing_ok = (r["labels"]["C"] in FACING_OK and front is not None and verdict != "none")
        rows.append({**r, "overlap": round(ov, 3), "Xw": {k: v.tolist() for k, v in Xw.items()},
                     "Xobb": {k: v.tolist() for k, v in Xobb.items()}, "cams_w": {k: v.tolist() for k, v in cams_w.items()},
                     "cam1": [cam1[0].tolist(), cam1[1].tolist()], "cam2": [cams[keys[1]][0].tolist(), cams[keys[1]][1].tolist()],
                     "front_w": None if front is None else front["v"].tolist(), "facing_ok": bool(facing_ok),
                     "facing_key": fkey, "facing_verdict": fq.get(fkey, {}).get("verdict", "pending")})
    # ---- assign conventions (hash order, quotas, caps)
    need = dict(QUOTA)
    per_scene, used_pairs, items = Counter(), set(), []
    n_total = sum(QUOTA.values())
    tier = {sc: (0 if sc in set(scenes().get("tier1", [])) else 1) for sc in {r["scene"] for r in rows}}
    for r in sorted(rows, key=lambda r: (r["stratum"] != "cross", tier[r["scene"]], hkey("assign" + json.dumps(r["ids"]) + r["scene"]))):
        if per_scene[r["scene"]] >= CAP_SCENE or (r["scene"], r["ids"]["A"], r["ids"]["B"]) in used_pairs:
            continue
        n_cross = sum(it["stratum"] == "cross" for it in items)
        if r["stratum"] == "covis" and (len(items) - n_cross) >= n_total * (1 - MIN_CROSS_FRAC):
            continue
        hint = int(hkey("h" + json.dumps(r["ids"]) + r["scene"])[:12], 16)
        geo = {"up": UPW, "X": {k: np.asarray(v) for k, v in r["Xw"].items()},
               "cams": {k: np.asarray(v) for k, v in r["cams_w"].items()},
               "facing": {"C": np.asarray(r["front_w"])} if r["front_w"] else {}}
        geo_obb = dict(geo, X={k: np.asarray(v) for k, v in r["Xobb"].items()})
        order = sorted([c for c, n in need.items() if n > 0], key=lambda c: (-need[c], hkey(c + str(hint))))
        for conv in order:
            if conv in ("card_facing", "obs_object_facing") and not r["facing_ok"]:
                continue
            spec = spec_for(conv, hint)
            try:
                opts, ans, m = gold_for(spec, geo)
                _, ans_obb, _ = gold_for(spec, geo_obb)
                qd = float(np.linalg.norm(F.query_vector(spec, geo)))
            except F.FrameError:
                continue
            if m < MIN_MARGIN or ans_obb != ans or qd < MIN_DIST or premise_len(spec, geo) < MIN_DIST:
                continue
            need[conv] -= 1
            per_scene[r["scene"]] += 1
            used_pairs.add((r["scene"], r["ids"]["A"], r["ids"]["B"]))
            items.append({**r, "convention": conv, "spec": spec, "options": list(opts), "gold": ans, "margin": round(m, 2)})
            break
        if not any(n > 0 for n in need.values()):
            break
    # enforce >= 50% cross-view: drop covis items in reverse assignment order until covis <= cross (Addendum T3)
    while sum(it["stratum"] == "covis" for it in items) > sum(it["stratum"] == "cross" for it in items):
        k = max(i for i, it in enumerate(items) if it["stratum"] == "covis")
        need[items[k]["convention"]] += 1
        st["trimmed_covis"] += 1
        items.pop(k)
    st["shortfall"] = {c: n for c, n in need.items() if n > 0}
    # ---- export
    out_img = OUT / "images"
    out_img.mkdir(parents=True, exist_ok=True)
    final = []
    for n, it in enumerate(items):
        iid = f"p1t-{n:03d}"
        sc = it["scene"]
        cams, vis, cls, obb = cache[sc]
        keys = [tuple(v) for v in it["views"]]
        c1, c2 = cams[keys[0]], cams[keys[1]]
        d = out_img / iid
        d.mkdir(exist_ok=True)
        views = []
        for j, (cam, f) in enumerate(keys, 1):
            src = RAW / sc / f"images/scene_{cam}_final_preview/frame.{f:04d}.tonemap.jpg"
            Image.open(src).convert("RGB").save(d / f"view{j}.jpg", quality=95)
            views.append({"image": f"images/{iid}/view{j}.jpg", "size": [W, H], "sha256": hashlib.sha256((d / f"view{j}.jpg").read_bytes()).hexdigest()})
        for role, i in it["ids"].items():
            v = it["object_view"][role]
            m = (instc[(sc, *keys[v - 1])] == i).astype(np.uint8) * 255
            Image.fromarray(m).save(d / f"mask_{role}.png")
        rng = np.random.default_rng(int(hkey("opt" + iid)[:8], 16))
        order = list(rng.permutation(4))
        opts = {L: it["options"][k] for L, k in zip("ABCD", order)}
        gl = next(L for L, o in opts.items() if o == it["gold"])
        R21 = GL2CV @ c2[0].T @ c1[0] @ GL2CV
        t21 = GL2CV @ c2[0].T @ (c1[1] - c2[1])
        ge = {"frame": "camera1_opencv", "X": {k: to_cv(v, c1).round(5).tolist() for k, v in it["Xw"].items()},
              "object_view": it["object_view"], "up": (GL2CV @ c1[0].T @ UPW).round(6).tolist(),
              "R_21": R21.round(8).tolist(), "t_21": t21.round(6).tolist()}
        if it["convention"] in ("card_facing", "obs_object_facing"):
            ge["facing"] = {"C": (GL2CV @ c1[0].T @ np.asarray(it["front_w"])).round(6).tolist()}
        final.append({"id": iid, "split": "test", "stratum": it["stratum"], "convention": it["convention"],
                      "frame_type": it["spec"]["frame"], "spec_roles": it["spec"], "names": it["labels"],
                      "options": opts, "gold": it["gold"], "gold_letter": gl, "margin_deg": it["margin"], "views": views,
                      "gt_evidence": ge, "diagnostics": {"overlap": it["overlap"], "facing_verdict": it["facing_verdict"]},
                      "source": {"dataset": "Hypersim", "scene": sc, "views": it["views"], "instance_ids": it["ids"]}})
    (OUT / "items.jsonl").write_text("".join(json.dumps(x) + "\n" for x in final))
    rep = {"stats": {k: v for k, v in st.items()}, "n_items": len(final), "by_convention": dict(Counter(x["convention"] for x in final)),
           "by_stratum": dict(Counter(x["stratum"] for x in final)), "scenes": sorted({x["source"]["scene"] for x in final}),
           "gold_letters": dict(Counter(x["gold_letter"] for x in final))}
    (HERE / "build_report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != "scenes"}, indent=1, default=str), "scenes", len(rep["scenes"]))


if __name__ == "__main__":
    {"fetch1": fetch1, "candidates": candidates, "fetch2": fetch2, "build": build}[sys.argv[1]]()
