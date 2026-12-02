"""P5 scene pools and view pairs (CPU only, no model is run).

  python data_build/pools.py            -> data/pools.json, data/pairs.jsonl, data/scenes_used.json (partial)

Hypersim pool = the 176 local scenes (idea8 data/hypersim, all in P0's exclusion list) minus every earlier
evaluation scene (idea8 cohort, cohort_v2, idea9 cohort_v3) minus idea9 learned-reader dev + held-out scenes.
ARKit pool = the 300 cached idea9 videos minus cohort_b videos and every video of the same visit.
Split: sha256("p5-split|"+id) mod 100 < 25 -> internal dev ("idev"), else "train".
Pairs: GT-visibility proxies only (instance maps / depth+boxes); selection order is a seeded hash, never a model.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P5 = HERE.parent
MMML = P5.parent
I8 = MMML / "idea8_two_obj_routing"
I9 = MMML / "idea9_two_obj_transfer"
sys.path[:0] = [str(I8 / "cohort"), str(I9 / "stageB")]
import candidates as HC  # noqa: E402  (idea8, read-only import)
import build_b as BB  # noqa: E402  (idea9, read-only import)

DATA = P5 / "data"
SEED = "p5-pairs-v1"
HS_RAW = I8 / "data" / "hypersim"
VIS_PX, INVIS_PX, OBJ_PX = 1500, 20, 4000
MIN_TRANS, MIN_YAW, MAX_ROLL = 0.5, 15.0, 30.0
MAX_YAW = 120.0
PAIRS_PER_SCENE = {"hypersim": 3, "arkit": 2}


def hkey(s: str) -> str:
    return hashlib.sha256(f"{SEED}|{s}".encode()).hexdigest()


def split_of(sid: str) -> str:
    return "idev" if int(hashlib.sha256(f"p5-split|{sid}".encode()).hexdigest(), 16) % 100 < 25 else "train"


def jl(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


# ----------------------------------------------------------------------------- exclusions
def excluded() -> dict:
    hs = set()
    for f in (I8 / "cohort/items.jsonl", I8 / "cohort_v2/items.jsonl", I9 / "cohort_v3/items.jsonl"):
        hs |= {it["source"]["scene"] for it in jl(f)}
    rs = json.loads((MMML / "idea9_learned_frame_reader/hypersim/scene_split_v2.json").read_text())
    hs |= set(rs["dev"]) | set(rs["held_out_v3"])
    meta = list(csv.DictReader((I9 / "data_arkit/raw/metadata.csv").open()))
    visit = {m["video_id"]: m["visit_id"] for m in meta}
    ak_eval = {it["source"]["scene"] for it in jl(I9 / "cohort_b/items.jsonl")}
    bad_visits = {visit[v] for v in ak_eval if visit.get(v) not in (None, "", "NA")}
    ak = set(ak_eval) | {v for v, vi in visit.items() if vi in bad_visits}
    return {"hypersim": sorted(hs), "arkit": sorted(ak), "arkit_eval_videos": sorted(ak_eval)}


# ----------------------------------------------------------------------------- geometry helpers
def yaw_roll_hs(R):
    """Hypersim camera (OpenGL, R = cam->world). Returns ground heading (deg) and roll (deg)."""
    f = -R[:, 2]
    yaw = math.degrees(math.atan2(f[1], f[0]))
    up_c = R.T @ np.array([0.0, 0.0, 1.0])  # world up in camera coords (x right, y up)
    roll = math.degrees(math.atan2(up_c[0], up_c[1]))
    return yaw, roll


def yaw_roll_cv(R):
    """OpenCV camera (R = cam->world, y down, z forward), world up = +z."""
    f = R[:, 2]
    yaw = math.degrees(math.atan2(f[1], f[0]))
    up_c = R.T @ np.array([0.0, 0.0, 1.0])  # expect ~ (0, -1, 0)
    roll = math.degrees(math.atan2(up_c[0], -up_c[1]))
    return yaw, roll


def dyaw(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


# ----------------------------------------------------------------------------- Hypersim
def hs_frames(scene):
    g = HS_RAW / scene / "images/scene_cam_00_geometry_hdf5"
    return sorted(int(p.name.split(".")[1]) for p in g.glob("frame.*.semantic_instance.hdf5"))


def hs_pairs(scene, names):
    fids = hs_frames(scene)
    cams, bb, vis, cls = HC.load_scene(scene, fids)
    named = {i for i, c in cls.items() if names.get(c) in HC.OBJECT_CLASSES}
    out = []
    fids = [f for f in fids if f in vis and f in cams]
    for a_i, fa in enumerate(fids):
        ya, ra = yaw_roll_hs(cams[fa][0])
        if abs(ra) > MAX_ROLL:
            continue
        for fb in fids[a_i + 1:]:
            yb, rb = yaw_roll_hs(cams[fb][0])
            if abs(rb) > MAX_ROLL:
                continue
            trans = float(np.linalg.norm(cams[fb][1] - cams[fa][1]))
            yw = dyaw(ya, yb)
            if not ((trans >= MIN_TRANS or yw >= MIN_YAW) and yw <= MAX_YAW):
                continue
            va, vb = vis[fa], vis[fb]
            link = [i for i in va if i in vb and va[i]["px"] >= VIS_PX and vb[i]["px"] >= VIS_PX]
            if len(link) < 2:
                continue
            seen = lambda v, i: i in v and v[i]["px"] >= OBJ_PX and not v[i]["touch"]  # noqa: E731
            absent = lambda v, i: i not in v or v[i]["px"] < INVIS_PX  # noqa: E731
            objs_a = {i for i in named if seen(va, i)}
            objs_b = {i for i in named if seen(vb, i)}
            only_a = {i for i in objs_a if absent(vb, i)}
            only_b = {i for i in objs_b if absent(va, i)}
            if len(objs_a | objs_b) < 3:
                continue
            out.append({"source": "hypersim", "scene": scene, "camera": "cam_00", "frames": [fa, fb],
                        "trans_m": round(trans, 3), "yaw_deg": round(yw, 1), "n_link": len(link),
                        "n_obj": len(objs_a | objs_b), "cross_potential": bool(only_a and only_b)})
    return out


# ----------------------------------------------------------------------------- ARKit
def ak_pairs(sid):
    kc = BB.load_cache(sid)
    boxes = BB.load_boxes(sid)
    vis, _ = BB.vis_table(sid, kc, boxes)
    out = []
    n = len(kc["ts"])
    yr = [yaw_roll_cv(c[0]) for c in kc["cams"]]
    for ja in range(n):
        if abs(yr[ja][1]) > MAX_ROLL:
            continue
        for jb in range(ja + 1, n):
            if abs(yr[jb][1]) > MAX_ROLL:
                continue
            trans = float(np.linalg.norm(kc["cams"][jb][1] - kc["cams"][ja][1]))
            yw = dyaw(yr[ja][0], yr[jb][0])
            if not ((trans >= MIN_TRANS or yw >= MIN_YAW) and yw <= MAX_YAW):
                continue
            va, vb = vis[ja], vis[jb]
            seen = lambda v, o: o in v and v[o]["px"] >= OBJ_PX and not v[o]["touch"] and v[o]["center_in"]  # noqa: E731
            objs = {o for o in boxes if boxes[o]["label"] in BB.CLASSES and (seen(va, o) or seen(vb, o))}
            if len(objs) < 3:
                continue
            ov = min(BB.overlap(kc, ja, jb), BB.overlap(kc, jb, ja))
            if ov < 0.15:
                continue
            only_a = {o for o in objs if seen(va, o) and (o not in vb or vb[o]["px"] < INVIS_PX)}
            only_b = {o for o in objs if seen(vb, o) and (o not in va or va[o]["px"] < INVIS_PX)}
            out.append({"source": "arkit", "scene": sid, "frames": [kc["ts"][ja], kc["ts"][jb]],
                        "trans_m": round(trans, 3), "yaw_deg": round(yw, 1), "overlap": round(ov, 3),
                        "n_obj": len(objs), "cross_potential": bool(only_a and only_b)})
    return out


AK_MAX_VIDEOS = 140


def _hs_job(s):
    return pick(hs_pairs(s, HC.nyu40()), PAIRS_PER_SCENE["hypersim"])


def _ak_job(args):
    v, fold = args
    BB.FOLD[v] = fold
    try:
        return pick(ak_pairs(v), PAIRS_PER_SCENE["arkit"])
    except Exception as e:  # missing cache pieces -> skip, logged
        return repr(e)


def pick(pairs, k):
    """Seeded order; cross-potential first; at most k pairs per scene, no frame reused within a scene."""
    pairs = sorted(pairs, key=lambda p: (not p["cross_potential"], hkey(f"{p['scene']}|{p['frames']}")))
    used, chosen = set(), []
    for p in pairs:
        if any(f in used for f in p["frames"]):
            continue
        chosen.append(p)
        used.update(p["frames"])
        if len(chosen) >= k:
            break
    return chosen


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    ex = excluded()
    names = HC.nyu40()
    hs_all = sorted(p.name for p in HS_RAW.iterdir() if p.is_dir())
    hs_pool = [s for s in hs_all if s not in set(ex["hypersim"])]
    meta = {m["video_id"]: m for m in csv.DictReader((I9 / "data_arkit/raw/metadata.csv").open())}
    ak_cached = sorted(p.name[:-4] for p in (I9 / "data_arkit/cache").glob("*.npz"))
    ak_pool, seen_visit = [], set()
    for v in sorted(ak_cached, key=hkey):  # one video per visit
        vi = meta.get(v, {}).get("visit_id", "NA")
        if v in set(ex["arkit"]) or (vi not in ("", "NA") and vi in seen_visit):
            continue
        seen_visit.add(vi)
        ak_pool.append(v)
    BB.FOLD.update({v: meta[v]["fold"] for v in ak_pool if v in meta})
    pools = {"hypersim": {s: split_of(s) for s in hs_pool}, "arkit": {v: split_of(v) for v in ak_pool},
             "excluded": ex, "seed": SEED}
    print("hypersim pool", len(hs_pool), Counter(pools["hypersim"].values()))
    print("arkit pool", len(ak_pool), Counter(pools["arkit"].values()))
    rows = []
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(8) as ex:
        for s, ps in zip(hs_pool, ex.map(_hs_job, hs_pool)):
            rows += [{**p, "split": pools["hypersim"][s]} for p in ps]
            print(s, len(ps), flush=True)
        ak_use = ak_pool[:AK_MAX_VIDEOS]  # seeded order; enough for ~150 train + ~60 idev pairs
        for v, ps in zip(ak_use, ex.map(_ak_job, [(v, meta[v]["fold"]) for v in ak_use])):
            if isinstance(ps, str):
                print(v, "ERR", ps)
                continue
            rows += [{**p, "split": pools["arkit"][v], "fold": meta[v]["fold"]} for p in ps]
            print(v, len(ps), flush=True)
    for r in rows:
        r["pair_id"] = f"{r['source'][:2]}-{r['scene']}-{r['frames'][0]}-{r['frames'][1]}"
    rows.sort(key=lambda r: hkey(r["pair_id"]))
    (DATA / "pools.json").write_text(json.dumps(pools, indent=1))
    (DATA / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(Counter((r["source"], r["split"], r["cross_potential"]) for r in rows))


if __name__ == "__main__":
    main()
