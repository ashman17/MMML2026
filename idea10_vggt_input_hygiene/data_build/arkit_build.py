"""P4 pose-sweep data, ARKitScenes (local CPU, HTTP range reads). Run from MMML2026/:

  python -I idea10_vggt_input_hygiene/data_build/arkit_build.py pool      # pick visits, split dev/test (hash only)
  python -I idea10_vggt_input_hygiene/data_build/arkit_build.py fetch     # traj -> view set -> 5 vga frames + intrinsics
  python -I idea10_vggt_input_hygiene/data_build/arkit_build.py fixrot    # re-orient from GT gravity (sky_direction is wrong for some videos)
  python -I idea10_vggt_input_hygiene/data_build/arkit_build.py check     # upright check (in-plane roll)

Range-read helpers are copied from idea10_proxy_bench/src/arkit.py (itself from idea9 stageB/build_b.py).
The Validation fold is used first (Training-fold visits only top up an orientation); every video of a visit seen in any earlier folder, in P0's pool, or in P3's pool
is excluded. Portrait videos (sky_direction Left/Right) are rotated upright, so the set mixes 4:3 and 3:4 frames.
Raw downloads live in ../data/arkit/raw (untrusted data; nothing there is executed).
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
P4 = HERE.parent
ROOT = P4.parent
DATA = P4 / "data" / "arkit"
RAW = DATA / "raw"
SETS = DATA / "sets"
BASE = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw"
META_CSV = ROOT / "idea9_two_obj_transfer" / "data_arkit" / "raw" / "metadata.csv"  # read-only
SEED = "idea10-p4-arkit"
N_PORTRAIT, N_LANDSCAPE = 60, 60          # visits; dev = 1/3 by hash
N_VIEWS = 5
DT_CHOICES = [x / 2 for x in range(10, 0, -1)]   # 5.0 .. 0.5 s, largest first
MAX_STEP_ROT, MAX_SPAN_ROT, MAX_SPAN_T = 30.0, 60.0, 3.0
MIN_SPAN_ROT, MIN_SPAN_T = 10.0, 0.4
MIN_STEP_ROT, MIN_STEP_T = 3.0, 0.10
VGA_W, VGA_H = 640, 480


def hkey(s: str) -> str:
    return hashlib.sha256(f"{SEED}|{s}".encode()).hexdigest()


def split_of(unit: str) -> str:
    return "dev" if int(hashlib.sha256(f"idea10-p4-split|{unit}".encode()).hexdigest(), 16) % 3 == 0 else "test"


# ------------------------------------------------------------------ remote zip members (copied from P0)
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


def rodrigues(aa):
    th = float(np.linalg.norm(aa))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(aa) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def load_traj(path):
    """-> sorted list of (t, R cam->world (OpenCV), centre)."""
    out = []
    for l in path.read_text().splitlines():
        t = l.split()
        Rw2c = rodrigues([float(x) for x in t[1:4]])
        tw2c = np.array([float(x) for x in t[4:7]])
        out.append((float(t[0]), Rw2c.T, -Rw2c.T @ tw2c))
    return sorted(out, key=lambda r: r[0])


def rot_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


# ------------------------------------------------------------------ upright rotation
# sky_direction says where the sky is in the raw frame. Q maps raw camera coords to upright camera coords.
ROT = {
    "Up": dict(pil=None, Q=np.eye(3)),
    "Left": dict(pil=Image.Transpose.ROTATE_270, Q=np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])),   # 90 deg clockwise
    "Right": dict(pil=Image.Transpose.ROTATE_90, Q=np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])),   # 90 deg counter-clockwise
    "Down": dict(pil=Image.Transpose.ROTATE_180, Q=np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1.0]])),
}


def upright_K(K, sky, w, h):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if sky == "Up":
        return np.array(K, float), (w, h)
    if sky == "Left":   # u' = (h-1) - v, v' = u
        return np.array([[fy, 0, (h - 1) - cy], [0, fx, cx], [0, 0, 1.0]]), (h, w)
    if sky == "Right":  # u' = v, v' = (w-1) - u
        return np.array([[fy, 0, cy], [0, fx, (w - 1) - cx], [0, 0, 1.0]]), (h, w)
    return np.array([[fx, 0, (w - 1) - cx], [0, fy, (h - 1) - cy], [0, 0, 1.0]]), (w, h)


# ------------------------------------------------------------------ pool
def exclusions():
    vids = set()
    ex = json.loads((ROOT / "idea10_proxy_bench" / "data" / "exclusions.json").read_text())
    vids |= {str(v) for v in ex["arkitscenes"]}
    pool0 = json.loads((ROOT / "idea10_proxy_bench" / "data" / "arkit_pool.json").read_text())
    vids |= {str(v) for v in pool0["scenes"]}
    vids |= {l.strip() for l in (ROOT / "idea10_multiview_adapter" / "data" / "earlier_folder_arkit_ids.txt").read_text().split() if l.strip()}
    p3 = json.loads((ROOT / "idea10_multiview_adapter" / "data" / "scene_pool.json").read_text())
    for c in p3.get("candidates", []):
        vids.add(str(c["video_id"] if isinstance(c, dict) else c))
    return vids


def pool():
    meta = list(csv.DictReader(META_CSV.open()))
    by_vid = {r["video_id"]: r for r in meta}
    ex_v = exclusions()
    ex_visits = {by_vid[v]["visit_id"] for v in ex_v if v in by_vid and by_vid[v]["visit_id"] not in ("", "NA")}
    # Validation fold first; the Training fold only tops up an orientation the Validation fold cannot fill
    cand = [r for r in meta if r["fold"] in ("Validation", "Training") and r["sky_direction"] in ROT
            and r["video_id"] not in ex_v and r["visit_id"] not in ex_visits]
    unit = lambda r: r["visit_id"] if r["visit_id"] not in ("", "NA") else f"v{r['video_id']}"
    per_visit = {}
    for r in sorted(cand, key=lambda r: (r["fold"] != "Validation", hkey(r["video_id"]))):
        per_visit.setdefault(unit(r), r)          # one video per visit, hash order
    vis = sorted(per_visit.values(), key=lambda r: (r["fold"] != "Validation", hkey(unit(r))))
    portrait = [r for r in vis if r["sky_direction"] in ("Left", "Right")]
    landscape = [r for r in vis if r["sky_direction"] in ("Up", "Down")]
    # keep a reserve (2x) so a failed fetch or no valid view set is refilled from the same hash queue
    chosen = portrait[:2 * N_PORTRAIT] + landscape[:2 * N_LANDSCAPE]
    out = dict(seed=SEED, n_excluded_videos=len(ex_v), n_excluded_visits=len(ex_visits),
               n_candidates=len(cand), n_visits=len(vis), n_portrait_visits=len(portrait), n_landscape_visits=len(landscape),
               queue=[dict(video_id=r["video_id"], visit_id=unit(r), sky=r["sky_direction"], fold=r["fold"],
                           orient="portrait" if r["sky_direction"] in ("Left", "Right") else "landscape",
                           split=split_of(unit(r))) for r in chosen])
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "pool.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "queue"}, "queue", len(out["queue"]))


# ------------------------------------------------------------------ view-set selection (GT trajectory only)
def select_views(traj, key):
    """Five frames evenly spaced in time: the largest spacing that keeps consecutive views overlapping."""
    ts = np.array([r[0] for r in traj])
    order = sorted(range(len(traj)), key=lambda i: hkey(f"{key}|{i}"))
    for i0 in order[:80]:
        for dt in DT_CHOICES:
            idx = []
            for k in range(N_VIEWS):
                j = int(np.argmin(np.abs(ts - (ts[i0] + k * dt))))
                if abs(ts[j] - (ts[i0] + k * dt)) > 0.06:
                    break
                idx.append(j)
            if len(idx) < N_VIEWS:
                continue
            R = [traj[j][1] for j in idx]
            c = [traj[j][2] for j in idx]
            steps = [(rot_deg(R[k], R[k + 1]), float(np.linalg.norm(c[k + 1] - c[k]))) for k in range(N_VIEWS - 1)]
            if any(r > MAX_STEP_ROT for r, _ in steps) or any(r < MIN_STEP_ROT and t < MIN_STEP_T for r, t in steps):
                continue
            span_r, span_t = rot_deg(R[0], R[-1]), float(np.linalg.norm(c[-1] - c[0]))
            if span_r > MAX_SPAN_ROT or span_t > MAX_SPAN_T or (span_r < MIN_SPAN_ROT and span_t < MIN_SPAN_T):
                continue
            return idx, dt
    return None, None


def fetch_one(q):
    vid, sky = q["video_id"], q["sky"]
    out = SETS / vid
    if (out / "set.json").exists():
        return "cached"
    d = RAW / vid
    d.mkdir(parents=True, exist_ok=True)
    u = lambda f: f"{BASE}/{q['fold']}/{vid}/{f}"
    if not (d / "lowres_wide.traj").exists():
        urllib.request.urlretrieve(u("lowres_wide.traj"), d / "lowres_wide.traj")
    traj = load_traj(d / "lowres_wide.traj")
    iv, ii = zip_index(u("vga_wide.zip")), zip_index(u("vga_wide_intrinsics.zip"))

    def near(index):
        keys = sorted(index, key=lambda n: float(n.rsplit("_", 1)[1].rsplit(".", 1)[0]))
        tv = np.array([float(n.rsplit("_", 1)[1].rsplit(".", 1)[0]) for n in keys])

        def f(t):
            i = int(np.argmin(np.abs(tv - t)))
            return keys[i] if abs(tv[i] - t) < 0.020 else None
        return f
    nv, ni = near(iv), near(ii)
    traj = [r for r in traj if nv(r[0]) and ni(r[0])]
    if len(traj) < 50:
        return "short"
    idx, dt = select_views(traj, vid)
    if idx is None:
        return "no_viewset"
    Q = ROT[sky]["Q"]
    views = []
    out.mkdir(parents=True, exist_ok=True)
    for k, j in enumerate(idx):
        t, R, c = traj[j]
        im = Image.open(io.BytesIO(fetch_member(u("vga_wide.zip"), iv[nv(t)]))).convert("RGB")
        w, h, fx, fy, cx, cy = map(float, fetch_member(u("vga_wide_intrinsics.zip"), ii[ni(t)]).decode().split())
        assert im.size == (int(w), int(h)) == (VGA_W, VGA_H), (im.size, w, h)
        K0 = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        K, size = upright_K(K0, sky, int(w), int(h))
        if ROT[sky]["pil"] is not None:
            im = im.transpose(ROT[sky]["pil"])
        assert im.size == size
        im.save(out / f"view{k + 1}.png")
        views.append(dict(image=f"view{k + 1}.png", t=t, size=list(size), K=K.tolist(),
                          R_c2w=(R @ Q.T).tolist(), centre=c.tolist()))
    rec = dict(id=f"ak-{vid}", domain="arkit", video_id=vid, visit_id=q["visit_id"], fold=q["fold"], sky=sky, orient=q["orient"],
               split=q["split"], dt=dt, world_up=[0, 0, 1], views=views)
    (out / "set.json").write_text(json.dumps(rec, indent=1))
    return "ok"


def fetch():
    q = json.loads((DATA / "pool.json").read_text())["queue"]
    SETS.mkdir(parents=True, exist_ok=True)
    want = {"portrait": N_PORTRAIT, "landscape": N_LANDSCAPE}
    log = {}
    for orient in want:
        qq = [x for x in q if x["orient"] == orient]
        n_ok, i = 0, 0
        while n_ok < want[orient] and i < len(qq):
            batch = qq[i:i + 8]
            i += len(batch)
            with ThreadPoolExecutor(8) as ex:
                res = list(ex.map(lambda x: (x["video_id"], _safe(fetch_one, x)), batch))
            for vid, r in res:
                log[vid] = r
                if r in ("ok", "cached") and n_ok < want[orient]:
                    n_ok += 1
            print(orient, n_ok, "/", want[orient], "tried", i, flush=True)
    used = [x for x in q if log.get(x["video_id"]) in ("ok", "cached")]
    # trim to the target per orientation in queue order (a batch can overshoot)
    keep = []
    for orient in want:
        keep += [x for x in used if x["orient"] == orient][:want[orient]]
    (DATA / "fetch_log.json").write_text(json.dumps(log, indent=1))
    (DATA / "sets_used.json").write_text(json.dumps(keep, indent=1))
    print("kept", len(keep), {s: sum(x["split"] == s for x in keep) for s in ("dev", "test")})


def _safe(f, x):
    try:
        return f(x)
    except Exception as e:  # noqa: BLE001  a broken remote scene is skipped and logged
        return f"FAILED {e!r}"[:200]


def roll_deg(R_c2w):
    """In-plane roll of world-up in the image: 0 = upright, +90 = up points to image-right, 180 = upside down."""
    up = np.asarray(R_c2w).T @ np.array([0, 0, 1.0])
    return float(np.degrees(np.arctan2(up[0], -up[1])))


# extra rotation applied to an already-saved set, keyed by its snapped median roll
FIX = {180: "Down", 90: "Right", -90: "Left"}


def fixrot():
    """sky_direction is wrong for some videos (found by `check`). Re-orient each saved set from the GT gravity
    of its own trajectory: snap the median roll of its five views to a multiple of 90 deg and undo it.
    Images, K and R_c2w are rewritten; the correction is recorded in set.json (rot_fix)."""
    from collections import Counter
    log = Counter()
    for x in json.loads((DATA / "sets_used.json").read_text()):
        d = SETS / x["video_id"]
        rec = json.loads((d / "set.json").read_text())
        if "rot_fix" in rec:
            log["already"] += 1
            continue
        r = float(np.median([roll_deg(v["R_c2w"]) for v in rec["views"]]))
        snap = int(round(r / 90.0)) * 90
        snap = 180 if abs(snap) == 180 else snap
        rec["rot_fix"] = dict(median_roll_before=round(r, 2), applied=FIX.get(snap, "none"))
        if snap in FIX:
            sky = FIX[snap]
            Q = ROT[sky]["Q"]
            for v in rec["views"]:
                im = Image.open(d / v["image"]).convert("RGB")
                w, h = im.size
                K, size = upright_K(np.asarray(v["K"]), sky, w, h)
                im = im.transpose(ROT[sky]["pil"])
                assert im.size == size
                im.save(d / v["image"])
                v["K"], v["size"] = K.tolist(), list(size)
                v["R_c2w"] = (np.asarray(v["R_c2w"]) @ Q.T).tolist()
            rec["orient"] = "portrait" if rec["views"][0]["size"][1] > rec["views"][0]["size"][0] else "landscape"
        (d / "set.json").write_text(json.dumps(rec, indent=1))
        x["orient"] = rec["orient"]
        log[rec["rot_fix"]["applied"]] += 1
    used = json.loads((DATA / "sets_used.json").read_text())
    for x in used:
        x["orient"] = json.loads((SETS / x["video_id"] / "set.json").read_text())["orient"]
    (DATA / "sets_used.json").write_text(json.dumps(used, indent=1))
    print(dict(log), Counter((x["orient"], x["split"]) for x in used))


def check():
    """Upright check: the in-plane roll of world-up must be within 45 deg of image-up in every view."""
    bad, rolls = [], []
    for x in json.loads((DATA / "sets_used.json").read_text()):
        rec = json.loads((SETS / x["video_id"] / "set.json").read_text())
        for v in rec["views"]:
            r = roll_deg(v["R_c2w"])
            rolls.append(abs(r))
            if abs(r) > 45:
                bad.append((rec["id"], v["image"], round(r, 1)))
    print("views", len(rolls), "median |roll|", round(float(np.median(rolls)), 1), "bad", len(bad), bad[:10])


if __name__ == "__main__":
    {"pool": pool, "fetch": fetch, "fixrot": fixrot, "check": check}[sys.argv[1]](*sys.argv[2:])
