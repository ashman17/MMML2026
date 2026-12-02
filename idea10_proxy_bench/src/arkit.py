"""ARKitScenes pool selection + light fetch for idea10_proxy_bench (code copied from idea9 stageB/build_b.py and adapted).

  python -I src/arkit.py pool N        # pick N fresh upright 3DOD videos (one per visit, excluded visits removed)
  python -I src/arkit.py fetch SHARD   # traj + 3DOD annotation + keyframes (1 s stride): low-res depth + vga intrinsics
  python -I src/arkit.py index         # build unified scene records (data/scenes/ak_<vid>.npz/.json)

Raw downloads live in data/arkit/raw (untrusted data; nothing there is executed).
World frame: lowres_wide.traj world, z up (gravity), metres. Cameras stored as (R cam->world OpenCV, centre).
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
from PIL import Image

HERE = Path(__file__).resolve().parent
P0 = HERE.parent
ROOT = P0.parent
RAW = P0 / "data" / "arkit" / "raw"
CACHE = P0 / "data" / "arkit" / "cache"
SCENES = P0 / "data" / "scenes"
BASE = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw"
SEED = "idea10-arkit-pool"
KF_STRIDE = 10  # traj is 10 fps -> one keyframe per second
UP = np.array([0.0, 0.0, 1.0])
LOW_W, LOW_H, VGA_W, VGA_H = 256, 192, 640, 480
SC = VGA_W / LOW_W


def hkey(s):
    return hashlib.sha256(f"{SEED}|{s}".encode()).hexdigest()


def split_of(scene_id: str) -> str:
    return "dev" if int(hashlib.sha256(f"idea10-split|{scene_id}".encode()).hexdigest(), 16) % 100 < 25 else "test"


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
        for a in range(4):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                break
            except Exception:
                if a == 3:
                    raise
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def zip_index(u):
    z = zipfile.ZipFile(HTTPRangeFile(u))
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


def pool_meta():
    return json.loads((P0 / "data" / "arkit_pool.json").read_text())


def url(sid, f):
    return f"{BASE}/{pool_meta()['fold'][sid]}/{sid}/{f}"


# ------------------------------------------------------------------ geometry (copied from idea9 build_b.py)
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
        out[f"{float(t[0]):.3f}"] = (Rw2c.T, -Rw2c.T @ tw2c)
    return out


def load_boxes(sid):
    a = json.loads((RAW / sid / f"{sid}_3dod_annotation.json").read_text())
    out = {}
    for k, d in enumerate(a["data"]):
        o = d["segments"]["obbAligned"]
        out[k] = {"uid": d["uid"], "label": d["label"], "c": np.array(o["centroid"], float),
                  "R": np.array(o["normalizedAxes"], float).reshape(3, 3), "L": np.array(o["axesLengths"], float)}
    return out


def corners(b):
    s = np.array(list(itertools.product((-.5, .5), repeat=3))) * b["L"]
    return b["c"] + s @ b["R"]


def inside(Pw, b, pad=0.02):
    loc = (Pw - b["c"]) @ b["R"].T
    ok = np.all(np.abs(loc) <= b["L"] / 2 + pad, -1)
    zmin = (corners(b) @ UP).min()
    return ok & ((Pw @ UP) > zmin + 0.03)


def backproject(D, K, cam):
    v, u = np.mgrid[0:D.shape[0], 0:D.shape[1]]
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * D
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * D
    return np.stack([x, y, D], -1) @ cam[0].T + cam[1]


def project(Pw, K, cam):
    Pc = (np.asarray(Pw) - cam[1]) @ cam[0]
    z = Pc[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return K[0, 0] * Pc[..., 0] / z + K[0, 2], K[1, 1] * Pc[..., 1] / z + K[1, 2], z


def Klow(Kv):
    return Kv * np.array([[1 / SC, 1, 1 / SC], [1, 1 / SC, 1 / SC], [1, 1, 1]])


# ------------------------------------------------------------------ phases
def pool(n):
    n = int(n)
    src = ROOT / "idea9_two_obj_transfer" / "data_arkit" / "raw" / "metadata.csv"  # public ARKitScenes index (read-only)
    RAW.mkdir(parents=True, exist_ok=True)
    if not (RAW / "metadata.csv").exists():
        shutil.copy(src, RAW / "metadata.csv")
    meta = list(csv.DictReader((RAW / "metadata.csv").open()))
    excl = set(json.loads((P0 / "data" / "exclusions.json").read_text())["arkitscenes"])
    visit_of = {m["video_id"]: m["visit_id"] for m in meta}
    bad_visits = {visit_of[v] for v in excl if v in visit_of and visit_of[v] not in ("", "NA")}
    ok = [m for m in meta if m["is_in_threedod"] == "True" and m["sky_direction"] == "Up" and m["video_id"] not in excl
          and (m["visit_id"] in ("", "NA") or m["visit_id"] not in bad_visits)]
    by_visit = {}
    for m in sorted(ok, key=lambda m: hkey(m["video_id"])):
        key = m["visit_id"] if m["visit_id"] not in ("", "NA") else "v" + m["video_id"]
        by_visit.setdefault(key, m)
    order = sorted(by_visit.values(), key=lambda m: hkey(m["video_id"]))
    pick = order[:n]
    out = {"seed": SEED, "n_eligible_visits": len(order), "excluded_videos": len(excl), "excluded_visits": len(bad_visits),
           "scenes": [m["video_id"] for m in pick], "fold": {m["video_id"]: m["fold"] for m in pick},
           "visit": {m["video_id"]: m["visit_id"] for m in pick}, "split": {m["video_id"]: split_of("ak_" + m["video_id"]) for m in pick}}
    (P0 / "data" / "arkit_pool.json").write_text(json.dumps(out, indent=1))
    print(len(order), "eligible visits; picked", len(pick), Counter(out["split"].values()), Counter(out["fold"].values()))


def fetch(shard="0/1"):
    k, m = map(int, shard.split("/"))
    pm = pool_meta()
    CACHE.mkdir(parents=True, exist_ok=True)
    for sid in pm["scenes"][k::m]:
        out = CACHE / f"{sid}.npz"
        if out.exists():
            continue
        try:
            d = RAW / sid
            d.mkdir(parents=True, exist_ok=True)
            for f in ("lowres_wide.traj", f"{sid}_3dod_annotation.json"):
                if not (d / f).exists():
                    urllib.request.urlretrieve(url(sid, f), d / f)
            traj = load_traj(sid)
            iv, idp, ii = (zip_index(url(sid, z)) for z in ("vga_wide.zip", "lowres_depth.zip", "vga_wide_intrinsics.zip"))

            def near(index):
                keys = sorted(index, key=lambda n: float(n.rsplit("_", 1)[1].rsplit(".", 1)[0]))
                tv = np.array([float(n.rsplit("_", 1)[1].rsplit(".", 1)[0]) for n in keys])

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
            np.savez_compressed(out, ts=np.array(ts), depth=np.stack([r[0] for r in res]).astype(np.float16),
                                K=np.stack([r[1] for r in res]), R=np.stack([traj[t][0] for t in ts]), c=np.stack([traj[t][1] for t in ts]))
            (CACHE / f"{sid}_vga_index.json").write_text(json.dumps({t: iv[names[t][0]] for t in ts}))
            print(sid, len(ts), "keyframes", flush=True)
        except Exception as e:  # noqa: BLE001  (a broken remote scene is skipped and logged)
            print(sid, "FAILED", repr(e)[:200], flush=True)
            (CACHE / f"{sid}.failed").write_text(repr(e))


if __name__ == "__main__":
    {"pool": pool, "fetch": fetch}[sys.argv[1]](*sys.argv[2:])
