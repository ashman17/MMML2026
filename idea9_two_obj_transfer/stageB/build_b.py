"""Stage B cohort (PLAN.md "Stage B", Addendum B1): ARKitScenes real-photo two-object items.

  python -I build_b.py scenes      # pick validation scenes (one video per visit), fetch traj + 3DOD annotation
  python -I build_b.py verify SID  # sanity: project boxes on one keyframe (pose / up-axis convention check)
  python -I build_b.py keyframes   # keyframes (2 s stride) -> depth + vga intrinsics via HTTP range reads
  python -I build_b.py candidates  # enumerate cross / covis candidates with idea8 frame math (unchanged)
  python -I build_b.py build       # verify overlap, select (hashed order, quotas, caps), fetch vga frames, export
  python -I build_b.py audit       # contact sheets of every named object for the recognizability audit

Gold comes from 3D box centers (obbAligned, metres, z-up world = lowres_wide.traj world).
Object "masks" = vga-upsampled low-res depth pixels whose back-projection falls inside the box (coarse; oracle arm only).
Raw downloads live in ../data_arkit/raw (untrusted data; nothing there is executed).
"""
from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import math
import shutil
import struct
import sys
import urllib.request
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
I9 = HERE.parent
I8 = I9.parent / "idea8_two_obj_routing"
sys.path[:0] = [str(I8 / "cohort"), str(HERE)]
import frames as F  # noqa: E402  (idea8 frame math, read-only import)
import rangezip as RZ  # noqa: E402

RAW = I9 / "data_arkit" / "raw"
CACHE = I9 / "data_arkit" / "cache"
SEED = "idea9-stageB-v1"
N_SCENES = 36                       # B1 value; B2 pool is set with `scenes N`
KF_STRIDE = 10                      # B2: traj is 10 fps -> one keyframe every 1 s
UP = np.array([0.0, 0.0, 1.0])
MIN_DIST_M, MIN_AXIS_MARGIN, MIN_CARD_MARGIN = 0.5, 15.0, 10.0   # = idea8 candidates.py
VIS_PX, INVIS_PX, MIN_OBJ_PX, MIN_OVERLAP = 1500, 20, 4000, 0.15  # = idea8 (px in 640x480 vga pixels)
MIN_YAW = 15.0
MAX_ROLL = 30.0                     # B3: |camera roll| w.r.t. gravity, degrees
QUOTA = {"cross": {"ego": (3, 3), "cardinal": (3, 3), "observer": (2, 2)}, "covis": {"ego": 2, "cardinal": 1, "observer": 1}}
CAP_CROSS, CAP_COVIS = 2, 1
NAME = {"tv_monitor": "TV", "washer": "washing machine", "shelf": "shelf"}
CLASSES = {"cabinet", "refrigerator", "shelf", "stove", "bed", "sink", "washer", "toilet", "bathtub", "oven", "dishwasher",
           "fireplace", "stool", "chair", "table", "tv_monitor", "sofa"}
LOW_W, LOW_H, VGA_W, VGA_H = 256, 192, 640, 480
SC = VGA_W / LOW_W  # 2.5


def hkey(s):
    return hashlib.sha256(f"{SEED}|{s}".encode()).hexdigest()


FOLD = {}


def url(sid, f):
    if not FOLD and (HERE / "scenes.json").exists():
        FOLD.update(json.loads((HERE / "scenes.json").read_text()).get("fold", {}))
    return f"{RZ.BASE}/{FOLD.get(sid, 'Validation')}/{sid}/{f}"


# ------------------------------------------------------------------ remote zip members (thread-safe single range reads)
def zip_index(u):
    z = zipfile.ZipFile(RZ.HTTPRangeFile(u))
    return {n.split("/")[-1]: (i.header_offset, i.compress_size, i.compress_type, len(i.filename)) for n, i in
            ((i.filename, i) for i in z.infolist()) if not n.endswith("/")}


def fetch_member(u, ent):
    off, csize, ctype, nlen = ent
    req = urllib.request.Request(u, headers={"Range": f"bytes={off}-{off + 30 + nlen + 1024 + csize}"})
    for t in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                buf = r.read()
            break
        except Exception:
            if t == 4:
                raise
    n, e = struct.unpack("<HH", buf[26:30])
    data = buf[30 + n + e: 30 + n + e + csize]
    assert len(data) == csize
    return data if ctype == 0 else zlib.decompress(data, -15)


# ------------------------------------------------------------------ geometry
def rodrigues(aa):
    th = float(np.linalg.norm(aa))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(aa) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def load_traj(sid):
    out = {}
    for l in (RAW / sid / "lowres_wide.traj").read_text().splitlines():
        t = l.split()
        Rw2c = rodrigues([float(x) for x in t[1:4]])
        tw2c = np.array([float(x) for x in t[4:7]])
        out[f"{float(t[0]):.3f}"] = (Rw2c.T, -Rw2c.T @ tw2c)  # (R cam->world, OpenCV axes), camera center
    return out


def load_boxes(sid):
    a = json.loads((RAW / sid / f"{sid}_3dod_annotation.json").read_text())
    out = {}
    for k, d in enumerate(a["data"]):  # objectId is not unique in ARKitScenes annotations -> list index is the object id
        o = d["segments"]["obbAligned"]
        out[k] = {"uid": d["uid"], "label": d["label"], "c": np.array(o["centroid"], float),
                                   "R": np.array(o["normalizedAxes"], float).reshape(3, 3), "L": np.array(o["axesLengths"], float)}
    return out


def corners(b):
    s = np.array(list(itertools.product((-.5, .5), repeat=3))) * b["L"]
    return b["c"] + s @ b["R"]  # rows of R are the box axes (ARKitScenes compute_box_3d)


def inside(Pw, b, pad=0.02):
    loc = (Pw - b["c"]) @ b["R"].T
    h = b["L"] / 2 + pad
    ok = np.all(np.abs(loc) <= h, -1)
    zmin = (corners(b) @ UP).min()
    return ok & ((Pw @ UP) > zmin + 0.03)  # drop floor contact


def backproject(D, K, cam):
    v, u = np.mgrid[0:D.shape[0], 0:D.shape[1]]
    z = D
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * z
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * z
    Pc = np.stack([x, y, z], -1)
    return Pc @ cam[0].T + cam[1]


def project(Pw, K, cam, W, H):
    Pc = (np.asarray(Pw) - cam[1]) @ cam[0]
    z = Pc[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * Pc[..., 0] / z + K[0, 2]
        v = K[1, 1] * Pc[..., 1] / z + K[1, 2]
    return u, v, z


def Klow(Kv):
    return Kv * np.array([[1 / SC, 1, 1 / SC], [1, 1 / SC, 1 / SC], [1, 1, 1]])


# ------------------------------------------------------------------ phases
def scenes(n=None):
    """B2 order: Validation visits (sha order) then Training visits (sha order); one upright 3DOD video per visit."""
    n = int(n or N_SCENES)
    meta = list(csv.DictReader((RAW / "metadata.csv").open()))
    order, fold_of = [], {}
    for fold in ("Validation", "Training"):
        val = [m for m in meta if m["fold"] == fold and m["is_in_threedod"] == "True" and m["sky_direction"] == "Up"]
        by_visit = {}
        for m in sorted(val, key=lambda m: hkey(m["video_id"])):
            by_visit.setdefault(m["visit_id"], m["video_id"])
        vids = sorted(by_visit.values(), key=hkey)
        order += vids
        fold_of.update({v: fold for v in vids})
    pick = order[:n]
    val = order

    def job(sid):
        d = RAW / sid
        d.mkdir(parents=True, exist_ok=True)
        for f in ("lowres_wide.traj", f"{sid}_3dod_annotation.json"):
            if not (d / f).exists():
                urllib.request.urlretrieve(url(sid, f).replace("/Validation/", f"/{fold_of[sid]}/"), d / f)
        return sid
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(job, pick))
    (HERE / "scenes.json").write_text(json.dumps({"seed": SEED, "order_len": len(order), "scenes": pick,
                                                  "fold": {v: fold_of[v] for v in pick}}, indent=1))
    print(len(order), "visits in order; picked", len(pick), Counter(fold_of[v] for v in pick))


def keyframes(shard="0/1"):
    k, m = map(int, shard.split("/"))
    sel = json.loads((HERE / "scenes.json").read_text())["scenes"][k::m]
    CACHE.mkdir(parents=True, exist_ok=True)
    for sid in sel:
        out = CACHE / f"{sid}.npz"
        if out.exists():
            continue
        traj = load_traj(sid)
        iv = zip_index(url(sid, "vga_wide.zip"))
        idp = zip_index(url(sid, "lowres_depth.zip"))
        ii = zip_index(url(sid, "vga_wide_intrinsics.zip"))
        def near(index):
            keys = sorted(index, key=lambda n: float(n.rsplit("_", 1)[1][:-len(n.rsplit(".", 1)[1]) - 1]))
            tv = np.array([float(n.rsplit("_", 1)[1][:-len(n.rsplit(".", 1)[1]) - 1]) for n in keys])

            def f(t):
                i = int(np.argmin(np.abs(tv - float(t))))
                return keys[i] if abs(tv[i] - float(t)) < 0.020 else None
            return f
        nv, nd, ni = near(iv), near(idp), near(ii)
        ts = sorted(traj, key=float)[::KF_STRIDE]
        names = {t: (nv(t), nd(t), ni(t)) for t in ts}
        ts = [t for t in ts if all(names[t])]

        def job(t):
            D = np.asarray(Image.open(io.BytesIO(fetch_member(url(sid, "lowres_depth.zip"), idp[names[t][1]])))).astype(np.float32) / 1000.0
            w, h, fx, fy, cx, cy = map(float, fetch_member(url(sid, "vga_wide_intrinsics.zip"), ii[names[t][2]]).decode().split())
            assert (w, h) == (VGA_W, VGA_H) and D.shape == (LOW_H, LOW_W)
            return D, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        with ThreadPoolExecutor(16) as ex:
            res = list(ex.map(job, ts))
        np.savez_compressed(out, ts=np.array(ts), depth=np.stack([r[0] for r in res]).astype(np.float16), K=np.stack([r[1] for r in res]),
                            R=np.stack([traj[t][0] for t in ts]), c=np.stack([traj[t][1] for t in ts]))
        (CACHE / f"{sid}_vga_index.json").write_text(json.dumps({t: iv[names[t][0]] for t in ts}))
        print(sid, len(ts), "keyframes", flush=True)


def load_cache(sid):
    z = np.load(CACHE / f"{sid}.npz")
    return {"ts": list(z["ts"]), "D": z["depth"].astype(np.float32), "K": z["K"], "cams": list(zip(z["R"], z["c"]))}


def vis_table(sid, kc, boxes):
    """per keyframe: {obj: {px (vga px), touch, center_in}} and per-keyframe low-res inside-masks."""
    vis, masks = [], []
    for j in range(len(kc["ts"])):
        D, Kv, cam = kc["D"][j], kc["K"][j], kc["cams"][j]
        Pw = backproject(D, Klow(Kv), cam)
        valid = D > 0.05
        v, m = {}, {}
        for oid, b in boxes.items():
            u, vv, z = project(corners(b), Kv, cam, VGA_W, VGA_H)
            if np.all(z <= 0.05) or u.max() < 0 or u.min() >= VGA_W or vv.max() < 0 or vv.min() >= VGA_H:
                continue
            ins = inside(Pw, b) & valid
            n = int(ins.sum())
            if n == 0:
                continue
            uc, vc, zc = project(b["c"], Kv, cam, VGA_W, VGA_H)
            touch = bool(ins[0].any() or ins[-1].any() or ins[:, 0].any() or ins[:, -1].any())
            v[oid] = {"px": n * SC * SC, "touch": touch, "center_in": bool(zc > 0.05 and 0 <= uc < VGA_W and 0 <= vc < VGA_H)}
            m[oid] = ins
        vis.append(v)
        masks.append(m)
    return vis, masks


def overlap(kc, ja, jb):
    if "Psub" not in kc:
        kc["Psub"] = {}
    if ja not in kc["Psub"]:
        D = kc["D"][ja]
        P = backproject(D, Klow(kc["K"][ja]), kc["cams"][ja])[::4, ::4].reshape(-1, 3)
        kc["Psub"][ja] = P[(D[::4, ::4] > 0.05).reshape(-1)]
    Pw = kc["Psub"][ja]
    Kb = Klow(kc["K"][jb])
    u, v, z = project(Pw, Kb, kc["cams"][jb], LOW_W, LOW_H)
    ok = (z > 0.05) & (u >= 0) & (u < LOW_W) & (v >= 0) & (v < LOW_H)
    if not ok.any():
        return 0.0
    Db = kc["D"][jb][v[ok].astype(int), u[ok].astype(int)]
    return float(((Db > 0.05) & (np.abs(Db - z[ok]) < 0.05 * z[ok])).sum() / len(Pw))


def verify(sid):
    kc = load_cache(sid) if (CACHE / f"{sid}.npz").exists() else None
    assert kc is not None, "run keyframes first"
    boxes = load_boxes(sid)
    vis, _ = vis_table(sid, kc, boxes)
    j = int(np.argmax([len(v) for v in vis]))
    iv = json.loads((CACHE / f"{sid}_vga_index.json").read_text())
    img = Image.open(io.BytesIO(fetch_member(url(sid, "vga_wide.zip"), iv[kc["ts"][j]]))).convert("RGB")
    dr = ImageDraw.Draw(img)
    for oid, st in vis[j].items():
        b = boxes[oid]
        u, v, z = project(corners(b), kc["K"][j], kc["cams"][j], VGA_W, VGA_H)
        for a, c in itertools.combinations(range(8), 2):
            if bin(a ^ c).count("1") == 1 and z[a] > 0.05 and z[c] > 0.05:
                dr.line([(u[a], v[a]), (u[c], v[c])], fill=(255, 0, 0), width=1)
        uc, vc, _ = project(b["c"], kc["K"][j], kc["cams"][j], VGA_W, VGA_H)
        dr.text((uc, vc), f"{b['label']}:{int(st['px'])}", fill=(255, 255, 0))
    cam = kc["cams"][j]
    print("keyframe", kc["ts"][j], "world-up in camera (OpenCV, expect ~[0,-1,0]):", np.round(cam[0].T @ UP, 3))
    img.save(HERE / f"verify_{sid}.png")
    print("saved", HERE / f"verify_{sid}.png", {boxes[o]["label"]: int(s["px"]) for o, s in vis[j].items()})


def candidates():
    sel = json.loads((HERE / "scenes.json").read_text())["scenes"]
    excl = set()
    qp = HERE / "qa_exclusions_b.json"
    if qp.exists():
        excl = {(e["scene"], e["object_id"]) for e in json.loads(qp.read_text())["excluded_objects"]}
    out, stats = [], Counter()
    for sid in sel:
        kc, boxes = load_cache(sid), load_boxes(sid)
        boxes = {o: b for o, b in boxes.items() if b["label"] in CLASSES}
        vis, _ = vis_table(sid, kc, boxes)
        n = len(kc["ts"])
        fwd = [F.unit(F.ground(c[0][:, 2], UP)) for c in kc["cams"]]
        upc = [c[0].T @ UP for c in kc["cams"]]
        upright = [abs(math.degrees(math.atan2(u[0], -u[1]))) <= MAX_ROLL for u in upc]  # B3: image must be upright
        for j1, j2 in itertools.combinations(range(n), 2):
            if not (upright[j1] and upright[j2]):
                continue
            yaw = float(np.degrees(np.arccos(np.clip(fwd[j1] @ fwd[j2], -1, 1))))
            if yaw < MIN_YAW:
                continue
            v1, v2 = vis[j1], vis[j2]
            if not any(o["px"] >= VIS_PX for o in v1.values()) or not any(o["px"] >= VIS_PX for o in v2.values()):
                continue
            if min(overlap(kc, j1, j2), overlap(kc, j2, j1)) < MIN_OVERLAP:
                continue
            present = {i for i in set(v1) | set(v2) if max(v1.get(i, {"px": 0})["px"], v2.get(i, {"px": 0})["px"]) >= INVIS_PX}
            cc = Counter(boxes[i]["label"] for i in present)
            objs = [i for i in present if cc[boxes[i]["label"]] == 1 and (sid, i) not in excl]
            good = lambda i, v: i in v and v[i]["px"] >= VIS_PX and not v[i]["touch"] and v[i]["center_in"]  # noqa: E731
            gone = lambda i, v: v.get(i, {"px": 0})["px"] < INVIS_PX  # noqa: E731
            X = {i: boxes[i]["c"] for i in objs}
            for a, b in itertools.permutations(objs, 2):
                if good(a, v1) and gone(a, v2) and good(b, v2) and gone(b, v1):
                    stratum, jA, jB = "cross", j1, j2
                elif all(good(o, v) for o in (a, b) for v in (v1, v2)):
                    stratum, jA, jB = "covis", j1, j1
                else:
                    continue
                for ft in ("ego", "cardinal", "observer"):
                    cs = [None] if ft == "ego" else [c for c in objs if c not in (a, b) and (good(c, v1) or good(c, v2))]
                    for c in cs:
                        jC = None if c is None else (j1 if good(c, v1) else j2)
                        C = None if c is None else X[c]
                        if C is not None and np.linalg.norm(F.ground(C - X[a], UP)) < MIN_DIST_M:
                            continue
                        for kv in ((j1, j2) if ft == "ego" else (j1,)):
                            if ft == "ego":
                                gold, m, dist = F.ego_label(X[a], X[b], kc["cams"][kv][0][:, 2], UP)
                                opts = F.EGO
                            elif ft == "observer":
                                gold, m, dist = F.observer_label(X[a], X[b], C, UP)
                                opts = F.OBS
                            else:
                                gold, m, dist = F.cardinal_label(X[a], X[b], C, UP)
                                opts = F.cardinal_options(gold)
                            if m < (MIN_CARD_MARGIN if ft == "cardinal" else MIN_AXIS_MARGIN) or dist < MIN_DIST_M:
                                continue
                            c1 = kc["cams"][jA]
                            own = lambda o, jo: c1[0] @ (kc["cams"][jo][0].T @ (X[o] - kc["cams"][jo][1])) + c1[1]  # noqa: E731
                            short = F.readout(ft, own(a, jA), own(b, jB), None if c is None else own(c, jC),
                                              c1[0][:, 2], -c1[0][:, 1], opts)
                            out.append({"split": "test", "scene": sid, "stratum": stratum, "frame_type": ft,
                                        "views": [int(j1), int(j2)], "ego_view": (1 if kv == j1 else 2) if ft == "ego" else None,
                                        "A": {"id": int(a), "name": boxes[a]["label"], "view": int(jA)},
                                        "B": {"id": int(b), "name": boxes[b]["label"], "view": int(jB)},
                                        "C": None if c is None else {"id": int(c), "name": boxes[c]["label"], "view": int(jC)},
                                        "gold": gold, "margin_deg": round(m, 2), "dist_m": round(dist, 3), "options": opts,
                                        "shortcut": short, "divergent": short != gold, "yaw_deg": round(yaw, 1),
                                        "px": {r: vis[{"A": jA, "B": jB, "C": jC}[r]][o]["px"] for r, o in (("A", a), ("B", b), ("C", c)) if o is not None}})
                            stats[f"{stratum}_{ft}_{'div' if short != gold else 'nondiv'}"] += 1
        print(sid, len(out), flush=True)
    (HERE / "candidates.jsonl").write_text("\n".join(json.dumps(r) for r in out) + "\n")
    print(dict(stats), "scenes with candidates:", len({r["scene"] for r in out}))


def canonical_question(r):
    A, B = NAME.get(r["A"]["name"], r["A"]["name"]), NAME.get(r["B"]["name"], r["B"]["name"])
    if r["frame_type"] == "ego":
        return f"From the viewpoint of the camera that took image {r['ego_view']}, where is the {B} relative to the {A}?"
    C = NAME.get(r["C"]["name"], r["C"]["name"])
    if r["frame_type"] == "cardinal":
        return f"The {C} is directly north of the {A}. In which direction is the {B} from the {A}?"
    return f"Suppose you stand at the {A}, facing the {C}. Where is the {B} relative to you?"


def build():
    qp = HERE / "qa_exclusions_b.json"
    qa = json.loads(qp.read_text()) if qp.exists() else {"excluded_objects": [], "audited_objects": []}
    excl = {(e["scene"], e["object_id"]) for e in qa["excluded_objects"]}
    cands = [json.loads(l) for l in (HERE / "candidates.jsonl").read_text().splitlines()]
    cands.sort(key=lambda r: hkey(json.dumps(r, sort_keys=True)))
    caches, boxes_c = {}, {}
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
        if min(r["px"].values()) < MIN_OBJ_PX:
            reasons["object_too_small"] += 1
            continue
        if sc not in caches:
            caches[sc], boxes_c[sc] = load_cache(sc), load_boxes(sc)
        kc = caches[sc]
        j1, j2 = r["views"]
        if min(overlap(kc, j1, j2), overlap(kc, j2, j1)) < MIN_OVERLAP:
            reasons["low_overlap"] += 1
            continue
        filled[s] += 1
        (pc if r["stratum"] == "cross" else pv)[sc] += 1
        used.add(pk)
        chosen.append(r)

    root = I9 / "cohort_b"
    out_img = root / "images"
    if out_img.exists():
        shutil.rmtree(out_img)
    out_img.mkdir(parents=True)
    ordered = sorted(chosen, key=lambda r: (r["stratum"], r["frame_type"], r["scene"]))
    perm = sorted(range(len(ordered)), key=lambda i: hkey(f"letter-{i}"))
    gold_pos = {i: j % 4 for j, i in enumerate(perm)}
    letters, items = "ABCD", []
    for n, r in enumerate(ordered):
        iid = f"h9b-test-{n:03d}"
        sc, kc, boxes = r["scene"], caches[r["scene"]], boxes_c[r["scene"]]
        _, masks = vis_table(sc, {k: [v[j] for j in r["views"]] for k, v in kc.items() if k != "Psub"},
                             {r[x]["id"]: boxes[r[x]["id"]] for x in ("A", "B", "C") if r[x]})
        iv = json.loads((CACHE / f"{sc}_vga_index.json").read_text())
        d = out_img / iid
        d.mkdir()
        views = []
        for j, kf in enumerate(r["views"], 1):
            dst = d / f"view{j}.jpg"
            Image.open(io.BytesIO(fetch_member(url(sc, "vga_wide.zip"), iv[kc["ts"][kf]]))).convert("RGB").save(dst, quality=95)
            views.append({"image": f"images/{iid}/view{j}.jpg", "size": [VGA_W, VGA_H], "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()})
        vidx = {r["views"][0]: 1, r["views"][1]: 2}
        for role in ("A", "B", "C"):
            if r[role]:
                lm = masks[r["views"].index(r[role]["view"])][r[role]["id"]]
                Image.fromarray((lm * 255).astype(np.uint8)).resize((VGA_W, VGA_H), Image.Resampling.NEAREST).save(d / f"mask_{role}.png")
        rng = np.random.default_rng(int(hkey(iid)[:8], 16))
        others = [o for o in r["options"] if o != r["gold"]]
        rng.shuffle(others)
        opts = others[:gold_pos[n]] + [r["gold"]] + others[gold_pos[n]:]
        cam1, cam2 = kc["cams"][r["views"][0]], kc["cams"][r["views"][1]]
        nm = lambda x: NAME.get(r[x]["name"], r[x]["name"]) if r[x] else None  # noqa: E731
        items.append({
            "id": iid, "split": "test", "stratum": r["stratum"], "frame_type": r["frame_type"],
            "spec": {"target": nm("B"), "anchor": nm("A"), "premise": nm("C"), "frame_type": r["frame_type"], "ego_view": r["ego_view"],
                     "axis": {"ego": "lr+depth", "cardinal": "compass8", "observer": "fb+lr"}[r["frame_type"]]},
            "question_canonical": canonical_question(r),
            "options": {letters[i]: o for i, o in enumerate(opts)},
            "gold": r["gold"], "gold_letter": letters[opts.index(r["gold"])],
            "shortcut_answer": r["shortcut"], "divergent": r["divergent"], "views": views,
            "gt_evidence": {"frame": "camera1_opencv",
                            "X": {x: (cam1[0].T @ (boxes[r[x]["id"]]["c"] - cam1[1])).round(5).tolist() for x in ("A", "B", "C") if r[x]},
                            "object_view": {x: vidx[r[x]["view"]] for x in ("A", "B", "C") if r[x]},
                            "up": (cam1[0].T @ UP).round(6).tolist(),
                            "R_21": (cam2[0].T @ cam1[0]).round(8).tolist(),
                            "t_21": (cam2[0].T @ (cam1[1] - cam2[1])).round(6).tolist(),
                            "mask_note": "oracle masks = depth pixels inside the GT box (256x192, nearest-upsampled)"},
            "diagnostics": {"margin_box_center_deg": r["margin_deg"], "dist_m": r["dist_m"], "yaw_deg": r["yaw_deg"],
                            "px": {k: int(v) for k, v in r["px"].items()}},
            "source": {"dataset": "ARKitScenes", "fold": "Validation", "scene": sc, "frames": [kc["ts"][j] for j in r["views"]],
                       "object_ids": {x: r[x]["id"] for x in ("A", "B", "C") if r[x]},
                       "labels": {x: r[x]["name"] for x in ("A", "B", "C") if r[x]}},
        })
    (root / "items.jsonl").write_text("\n".join(json.dumps(x) for x in items) + "\n")
    unfilled = {"/".join(s): quota(s) - filled[s] for s in [("cross", f, dd) for f in QUOTA["cross"] for dd in ("div", "nondiv")]
                + [("covis", f) for f in QUOTA["covis"]] if filled[s] < quota(s)}
    audited = {tuple(x) for x in qa["audited_objects"]}
    new_objs = sorted({(it["source"]["scene"], o) for it in items for o in it["source"]["object_ids"].values()} - audited)
    rep = {"n_items": len(items), "unfilled": unfilled, "rejections": dict(reasons), "scenes": len({i["source"]["scene"] for i in items}),
           "unaudited_objects": len(new_objs), "unaudited": new_objs}
    (root / "build_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def audit():
    root = I9 / "cohort_b"
    items = [json.loads(l) for l in (root / "items.jsonl").read_text().splitlines()]
    qp = HERE / "qa_exclusions_b.json"
    qa = json.loads(qp.read_text()) if qp.exists() else {"excluded_objects": [], "audited_objects": []}
    done = {tuple(x) for x in qa["audited_objects"]}
    seen, tiles = set(), []
    for it in items:
        for role, oid in it["source"]["object_ids"].items():
            key = (it["source"]["scene"], oid)
            if key in done or key in seen:
                continue
            seen.add(key)
            v = it["gt_evidence"]["object_view"][role]
            img = Image.open(root / it["views"][v - 1]["image"]).convert("RGB")
            m = np.asarray(Image.open(root / f"images/{it['id']}/mask_{role}.png")) > 127
            ys, xs = np.nonzero(m)
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
            pad = 30
            dr = ImageDraw.Draw(img)
            dr.rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=3)
            crop = img.crop((max(0, x0 - pad * 3), max(0, y0 - pad * 3), min(VGA_W, x1 + pad * 3), min(VGA_H, y1 + pad * 3)))
            crop.thumbnail((300, 300))
            tile = Image.new("RGB", (300, 330), (0, 0, 0))
            tile.paste(crop, (0, 0))
            ImageDraw.Draw(tile).text((4, 308), f"{key[0]}:{oid} {it['source']['labels'][role]}", fill=(255, 255, 0))
            tiles.append(tile)
    ad = root / "audit"
    ad.mkdir(exist_ok=True)
    for p in range(0, len(tiles), 12):
        sheet = Image.new("RGB", (1200, 990), (40, 40, 40))
        for k, t in enumerate(tiles[p:p + 12]):
            sheet.paste(t, ((k % 4) * 300, (k // 4) * 330))
        sheet.save(ad / f"sheet_{p // 12:02d}.jpg", quality=90)
    print(len(tiles), "objects to audit ->", ad)


if __name__ == "__main__":
    ph = sys.argv[1]
    if ph == "verify":
        verify(sys.argv[2])
    elif ph == "keyframes":
        keyframes(sys.argv[2] if len(sys.argv) > 2 else "0/1")
    elif ph == "scenes":
        scenes(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        { "keyframes": keyframes, "candidates": candidates, "build": build, "audit": audit}[ph]()
