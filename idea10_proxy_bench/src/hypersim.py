"""Hypersim pool selection + light fetch for idea10_proxy_bench.

  python -I src/hypersim.py pool N      # N fresh pinhole scenes (not in data/exclusions.json), seeded order
  python -I src/hypersim.py fetch SHARD # per scene: camera keyframes, OBBs, and per frame (stride 5, <= 2 cameras)
                                        # instance + semantic maps (kept) and position maps (reduced, then deleted)

Reduced per-frame record (data/hypersim/cache/<scene>.npz + .json):
  per instance: visible px, border touch, pixel bbox, median world position of its visible pixels (metres)
  subsampled world positions P[::8, ::8] (for overlap), class votes (NYU40).
Remote access: idea8 `hypersim_remote.RemoteScene` (imported read-only; HTTP range reads of public zips).
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P0 = HERE.parent
ROOT = P0.parent
sys.path.insert(0, str(ROOT / "idea8_two_obj_routing" / "cohort"))
from hypersim_remote import RemoteScene  # noqa: E402  (read-only import)

META = ROOT / "idea8_two_obj_routing" / "data" / "hypersim_meta"  # public Hypersim metadata CSVs (read-only)
RAW = P0 / "data" / "hypersim" / "raw"
CACHE = P0 / "data" / "hypersim" / "cache"
SEED = "idea10-hypersim-pool"
STRIDE = 5
MAX_CAMS = 2
H, W = 768, 1024


def hkey(s):
    return hashlib.sha256(f"{SEED}|{s}".encode()).hexdigest()


def split_of(scene_id: str) -> str:
    return "dev" if int(hashlib.sha256(f"idea10-split|{scene_id}".encode()).hexdigest(), 16) % 100 < 25 else "test"


def h5(p):
    with h5py.File(p) as f:
        return f["dataset"][()]


def pool(n):
    n = int(n)
    cam = pd.read_csv(META / "metadata_camera_parameters.csv")
    cols = [f"M_cam_from_uv_{i}{j}" for i in range(3) for j in range(3)]
    excl = set(json.loads((P0 / "data" / "exclusions.json").read_text())["hypersim"])
    split = pd.read_csv(META / "metadata_images_split_scene_v1.csv")
    pub = split[split.included_in_public_release]
    Ms = {r.scene_name: np.array([getattr(r, c) for c in cols]).reshape(3, 3) for r in cam.itertuples()}
    ok = []
    for s, M in Ms.items():
        if s in excl or abs(M[0, 2]) + abs(M[1, 2]) > 1e-6:
            continue  # used earlier, or tilt-shift (off-centre principal point)
        fr = pub[pub.scene_name == s]
        if len(fr) < 60:
            continue
        ok.append(s)
    order = sorted(ok, key=hkey)[:n]
    frames = {}
    for s in order:
        fr = pub[pub.scene_name == s]
        cams = sorted(fr.camera_name.unique())[:MAX_CAMS]
        frames[s] = {c: sorted(int(x) for x in fr[fr.camera_name == c].frame_id)[::STRIDE] for c in cams}
    out = {"seed": SEED, "n_eligible": len(ok), "scenes": order, "frames": frames,
           "M_cam_from_uv": {s: Ms[s].tolist() for s in order}, "split": {s: split_of(s) for s in order}}
    (P0 / "data" / "hypersim_pool.json").write_text(json.dumps(out, indent=1))
    print(len(ok), "eligible; picked", len(order), Counter(out["split"].values()),
          "frames", sum(len(v) for f in frames.values() for v in f.values()))


def members_light(s, frames):
    d = f"{s}/_detail"
    out = [f"{d}/metadata_scene.csv"] + [f"{d}/mesh/metadata_semantic_instance_bounding_box_object_aligned_2d_{k}.hdf5"
                                         for k in ("positions", "extents", "orientations")]
    for c, fids in frames.items():
        out += [f"{d}/{c}/camera_keyframe_{k}.hdf5" for k in ("frame_indices", "orientations", "positions")]
        g = f"{s}/images/scene_{c}_geometry_hdf5"
        for f in fids:
            out += [f"{g}/frame.{f:04d}.semantic_instance.hdf5", f"{g}/frame.{f:04d}.semantic.hdf5"]
    return out


def reduce_frame(I, S, P):
    """Per-instance stats from full-res maps. P in metres (H, W, 3)."""
    info = {}
    fin = np.isfinite(P).all(-1)
    ids, cnt = np.unique(I[I >= 0], return_counts=True)
    for i, c in zip(ids.tolist(), cnt.tolist()):
        m = I == i
        ys, xs = np.nonzero(m)
        mm = m & fin
        cen = np.median(P[mm], axis=0).tolist() if mm.sum() >= 10 else None
        s = S[m]
        s = s[s > 0]
        info[int(i)] = {"px": int(c), "touch": bool(ys.min() <= 1 or xs.min() <= 1 or ys.max() >= H - 2 or xs.max() >= W - 2),
                        "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                        "cen": cen, "cls": int(np.bincount(s).argmax()) if len(s) else 0}
    return info


def fetch(shard="0/1"):
    k, m = map(int, shard.split("/"))
    pm = json.loads((P0 / "data" / "hypersim_pool.json").read_text())
    CACHE.mkdir(parents=True, exist_ok=True)
    for s in pm["scenes"][k::m]:
        if (CACHE / f"{s}.json").exists():
            continue
        try:
            rs = RemoteScene(s)
            frames = pm["frames"][s]
            rs.fetch(members_light(s, frames), RAW)
            mpu = float((RAW / s / "_detail/metadata_scene.csv").read_text().splitlines()[1].split(",")[1])
            rec = {"scene": s, "mpu": mpu, "frames": {}}
            subP = {}
            for c, fids in frames.items():
                g = RAW / s / "images" / f"scene_{c}_geometry_hdf5"
                for f in fids:
                    pi = g / f"frame.{f:04d}.semantic_instance.hdf5"
                    if not pi.exists():
                        continue
                    mem = f"{s}/images/scene_{c}_geometry_hdf5/frame.{f:04d}.position.hdf5"
                    rs.fetch([mem], RAW)
                    pp = RAW / mem
                    if not pp.exists():
                        continue
                    P = h5(pp).astype(np.float64) * mpu
                    pp.unlink()  # position maps are reduced and dropped; recompute re-fetches what it needs
                    key = f"{c}:{f}"
                    rec["frames"][key] = reduce_frame(h5(pi), h5(g / f"frame.{f:04d}.semantic.hdf5"), P)
                    subP[key] = P[4::8, 4::8].astype(np.float32)
            np.savez_compressed(CACHE / f"{s}.npz", **{k.replace(":", "__"): v for k, v in subP.items()})
            (CACHE / f"{s}.json").write_text(json.dumps(rec))
            print(s, len(rec["frames"]), "frames", flush=True)
        except Exception as e:  # noqa: BLE001
            print(s, "FAILED", repr(e)[:200], flush=True)
            (CACHE / f"{s}.failed").write_text(repr(e))


if __name__ == "__main__":
    {"pool": pool, "fetch": fetch}[sys.argv[1]](*sys.argv[2:])
