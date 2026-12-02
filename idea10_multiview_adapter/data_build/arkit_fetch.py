"""P3 multi-view training data, step 1 (local CPU): pick ARKitScenes Training-fold videos and fetch
3-6-frame view sets with HTTP range reads.

  python -I arkit_fetch.py scenes      # pick videos (hash order), fetch lowres_wide.traj
  python -I arkit_fetch.py viewsets    # choose 3 view sets per video from the ARKit trajectory
  python -I arkit_fetch.py frames      # fetch the vga_wide frames of every chosen view set

The ARKit trajectory is used only to *select* frames with enough baseline and to *audit* the VGGT
pseudo-labels afterwards; every training answer comes from VGGT (+ Qwen boxes), as in idea6 Act 6.
Raw downloads live in ../data/arkit_raw (untrusted data; nothing there is executed).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import struct
import sys
import urllib.request
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P3 = HERE.parent
ROOT = P3.parent
RAW = P3 / "data" / "arkit_raw"
FRAMES = P3 / "data" / "frames"
SEED = "idea10-p3-multiview-v2"
BASE0 = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw"
FOLD: dict[str, str] = {}


def base(sid):
    if not FOLD:
        FOLD.update({m["video_id"]: m["fold"] for m in csv.DictReader(META_CSV.open())})
    return f"{BASE0}/{FOLD[sid]}/{sid}"
META_CSV = ROOT / "idea9_two_obj_transfer" / "data_arkit" / "raw" / "metadata.csv"  # read-only
N_TRAIN_SCENES, N_DEV_SCENES = 240, 20
SETS_PER_SCENE = 3
KF_STRIDE = 10            # traj is 10 Hz -> 1 s keyframes
MIN_YAW_STEP, MIN_T_STEP = 15.0, 0.5   # deg / m between consecutive selected views
MAX_YAW_STEP = 75.0       # keep consecutive views overlapping
MAX_SPAN_S = 40.0
MAX_ROLL = 30.0


def hkey(s: str) -> str:
    return hashlib.sha256(f"{SEED}|{s}".encode()).hexdigest()


# ------------------------------------------------------------------ remote zip members
class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        for t in range(4):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                break
            except Exception:
                if t == 3:
                    raise
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def zip_index(u):
    z = zipfile.ZipFile(HTTPRangeFile(u))
    return {i.filename.split("/")[-1]: (i.header_offset, i.compress_size, i.compress_type, len(i.filename))
            for i in z.infolist() if not i.filename.endswith("/")}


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


# ------------------------------------------------------------------ geometry (ARKit traj: world z-up)
def rodrigues(aa):
    th = float(np.linalg.norm(aa))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(aa) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def load_traj(sid):
    out = []
    for l in (RAW / sid / "lowres_wide.traj").read_text().splitlines():
        t = l.split()
        Rw2c = rodrigues([float(x) for x in t[1:4]])
        tw2c = np.array([float(x) for x in t[4:7]])
        out.append((float(t[0]), Rw2c.T, -Rw2c.T @ tw2c))  # (ts, R cam->world (OpenCV axes), centre)
    return out


def heading(Rc2w):
    f = Rc2w[:, 2]  # camera forward in world
    return math.degrees(math.atan2(f[1], f[0]))


def roll(Rc2w):
    # angle between camera "down" (+y) and world down, measured in the image plane
    up_c = Rc2w.T @ np.array([0, 0, 1.0])
    return math.degrees(math.atan2(up_c[0], -up_c[1]))


def ang(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


# ------------------------------------------------------------------ phases
def exclusions():
    ids = set()
    # every 8-digit ARKit-like id found in earlier idea folders' json/jsonl/csv/md/py files (over-inclusive)
    ids |= set((P3 / "data" / "earlier_folder_arkit_ids.txt").read_text().split())
    p0 = ROOT / "idea10_proxy_bench" / "data" / "exclusions.json"
    if p0.exists():
        ids |= set(json.loads(p0.read_text()).get("arkitscenes", {}))
    raw9 = ROOT / "idea9_two_obj_transfer" / "data_arkit" / "raw"
    ids |= {p.name for p in raw9.iterdir() if p.is_dir()}
    return ids


def scenes():
    """v2 (2026-12-01): P0 (idea10_proxy_bench) took every fresh upright ARKit room, and 150 of the v1
    picks shared a room (visit) with P0's pool. v2 draws only from rooms that earlier idea folders already
    used (idea9 Stage B pool), which P0 excluded by construction, minus any visit in P0's pool."""
    meta = {m["video_id"]: m for m in csv.DictReader(META_CSV.open())}
    vis = lambda s: meta[s]["visit_id"] if meta[s]["visit_id"] != "NA" else f"NA-{s}"  # noqa: E731
    p0 = json.loads((ROOT / "idea10_proxy_bench" / "data" / "arkit_pool.json").read_text())["scenes"]
    p0v = {vis(s) for s in p0}
    earlier = json.loads((ROOT / "idea9_two_obj_transfer" / "stageB" / "scenes.json").read_text())["scenes"]
    cand = [s for s in earlier if s in meta and meta[s]["sky_direction"] == "Up" and vis(s) not in p0v]
    by_visit = {}
    for s in sorted(cand, key=hkey):
        by_visit.setdefault(vis(s), s)
    vids = sorted(by_visit.values(), key=hkey)

    def job(sid):
        d = RAW / sid
        d.mkdir(parents=True, exist_ok=True)
        f = d / "lowres_wide.traj"
        if not f.exists():
            try:
                urllib.request.urlretrieve(f"{base(sid)}/lowres_wide.traj", f)
            except Exception as e:  # noqa: BLE001
                return sid, f"fail {e}"
        return sid, "ok"
    with ThreadPoolExecutor(8) as ex:
        res = dict(ex.map(job, vids))
    ok = [v for v in vids if res[v] == "ok"]
    (P3 / "data" / "scene_pool.json").write_text(json.dumps(
        {"seed": SEED, "version": 2, "source": "idea9_two_obj_transfer/stageB/scenes.json minus P0 visits",
         "n_p0_visits": len(p0v), "pool_visits": len(by_visit), "candidates": ok,
         "folds": {v: meta[v]["fold"] for v in ok}, "failed": [v for v in vids if res[v] != "ok"]}, indent=1))
    print(len(p0v), "P0 visits excluded;", len(by_visit), "earlier-folder visits;", len(ok), "candidates fetched")


def choose_sets(traj, rng):
    kf = traj[::KF_STRIDE]
    kf = [k for k in kf if abs(roll(k[1])) <= MAX_ROLL]
    sets, used_until = [], -1.0
    starts = list(range(len(kf)))
    rng.shuffle(starts)
    for s in starts:
        if len(sets) >= SETS_PER_SCENE * 3:
            break
        n_target = int(rng.integers(3, 7))
        sel = [s]
        for j in range(s + 1, len(kf)):
            if kf[j][0] - kf[s][0] > MAX_SPAN_S:
                break
            last = kf[sel[-1]]
            dyaw = abs(ang(heading(kf[j][1]), heading(last[1])))
            dt = float(np.linalg.norm(kf[j][2] - last[2]))
            if dyaw > MAX_YAW_STEP:
                break
            if dyaw >= MIN_YAW_STEP or dt >= MIN_T_STEP:
                sel.append(j)
                if len(sel) == n_target:
                    break
        if len(sel) == n_target:
            sets.append([f"{kf[i][0]:.3f}" for i in sel])
    # keep up to SETS_PER_SCENE sets with disjoint time ranges
    out = []
    for st in sets:
        lo, hi = float(st[0]), float(st[-1])
        if all(hi < float(o[0]) or lo > float(o[-1]) for o in out):
            out.append(st)
        if len(out) == SETS_PER_SCENE:
            break
    return out


def viewsets():
    pool = json.loads((P3 / "data" / "scene_pool.json").read_text())["candidates"]
    rows, n_scenes = [], 0
    for sid in pool:
        if n_scenes >= N_TRAIN_SCENES + N_DEV_SCENES:
            break
        rng = np.random.default_rng(int(hkey(sid)[:8], 16))
        sets = choose_sets(load_traj(sid), rng)
        if not sets:
            continue
        split = "dev" if n_scenes < N_DEV_SCENES else "train"
        for k, st in enumerate(sets):
            rows.append({"set_id": f"{sid}_{k}", "scene": sid, "split": split, "ts": st, "n_views": len(st)})
        n_scenes += 1
    (P3 / "data" / "viewsets.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(n_scenes, "scenes;", len(rows), "view sets;", Counter(r["n_views"] for r in rows), Counter(r["split"] for r in rows))


def frames(shard="0/1"):
    k, m = map(int, shard.split("/"))
    rows = [json.loads(l) for l in (P3 / "data" / "viewsets.jsonl").read_text().splitlines()]
    by_scene = {}
    for r in rows:
        by_scene.setdefault(r["scene"], set()).update(r["ts"])
    sids = sorted(by_scene)[k::m]
    for sid in sids:
        d = FRAMES / sid
        need = sorted(by_scene[sid], key=float)
        if all((d / f"{t}.png").exists() for t in need):
            continue
        d.mkdir(parents=True, exist_ok=True)
        u = f"{base(sid)}/vga_wide.zip"
        try:
            idx = zip_index(u)
        except Exception as e:  # noqa: BLE001
            print(sid, "zip index failed", e, flush=True)
            continue
        names = sorted(idx)
        tv = np.array([float(n.rsplit("_", 1)[1].rsplit(".", 1)[0]) for n in names])

        def job(t):
            i = int(np.argmin(np.abs(tv - float(t))))
            if abs(tv[i] - float(t)) > 0.020:
                return t, None
            data = fetch_member(u, idx[names[i]])
            (d / f"{t}.png").write_bytes(data)
            return t, names[i]
        with ThreadPoolExecutor(8) as ex:
            got = dict(ex.map(job, need))
        (d / "members.json").write_text(json.dumps(got))
        print(sid, sum(v is not None for v in got.values()), "/", len(need), "frames", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "scenes":
        scenes()
    elif cmd == "viewsets":
        viewsets()
    elif cmd == "frames":
        frames(*(sys.argv[2:3] or ["0/1"]))
