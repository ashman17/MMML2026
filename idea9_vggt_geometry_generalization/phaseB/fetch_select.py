"""Phase B cohort: stream fresh MOVi 256x256 test shards, select 96 divergence-enriched pairs, freeze 256 + 128.

Usage (python -B):
  fetch_select.py fetch d 128 140      # stream shards [128,140) of movi_d 256x256 into phaseB/source256
  fetch_select.py select               # scan + Hungarian selection + freeze (PLAN.md Amendment 1)

Selection reads simulator metadata and segmentations only. Nothing is inferred here.
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
IDEA9 = HERE.parent
ROOT = IDEA9.parent
SRC = HERE / "source256"
sys.path.insert(0, str(ROOT / "idea7_ref_frame_reader"))
from fetch_movi import EXAMPLE  # read-only import

RES = 256
NSHARD = 256


def sha(b):
    return hashlib.sha256(b).hexdigest()


def fetch_shard(variant, shard):
    url = (f"https://storage.googleapis.com/kubric-public/tfds/movi_{variant}/256x256/1.0.0/"
           f"movi_{variant}-test.tfrecord-{shard:05d}-of-{NSHARD:05d}")
    marker = SRC / f"{variant}-{shard}.complete"
    if marker.exists():
        return variant, shard, -1
    with requests.get(url, stream=True, timeout=(15, 120)) as resp:
        resp.raise_for_status()
        offset = index = 0
        while header := resp.raw.read(12):
            size, = struct.unpack("<Q", header[:8])
            data = resp.raw.read(size)
            if len(data) != size or len(resp.raw.read(4)) != 4:
                raise IOError("Truncated TFRecord")
            dest = SRC / f"{variant}-{shard:03d}-{index:02d}"
            if not dest.exists():
                with tempfile.TemporaryDirectory(dir=SRC) as tmp:
                    stage = Path(tmp) / "scene"
                    stage.mkdir()
                    meta = {"url": url, "offset": offset, "record_sha256": sha(data)}
                    for e in EXAMPLE.FromString(data).features.entry:
                        if e.key in ("video", "segmentations"):
                            for i, b in enumerate(e.value.bytes_list.value):
                                (stage / f"{e.key}-{i}.png").write_bytes(b)
                        elif e.key.startswith(("camera/", "instances/", "metadata/")):
                            field, value = e.value.ListFields()[0]
                            meta[e.key] = ([s.decode() for s in value.value] if field.name == "bytes_list"
                                           else list(value.value))
                    (stage / "meta.json").write_text(json.dumps(meta))
                    os.rename(stage, dest)
            offset += size + 16
            index += 1
    marker.touch()
    return variant, shard, index


def excluded_scenes():
    """(variant, video_name) of every MOVi scene touched by Idea 7/8 or Phase A."""
    out = set()
    caches = [Path("/tmp/idea7-movi-eval24"), ROOT / "idea8_vggt_motion_bias/source_cache", HERE.parent / "phaseA/movi256"]
    for c in caches:
        for d in c.glob("[de]-*-*"):
            if (d / "meta.json").exists():
                out.add((d.name[0], json.loads((d / "meta.json").read_text())["metadata/video_name"][0]))
    for p in [*ROOT.glob("idea7_*/**/pairs.jsonl"), *ROOT.glob("idea8_*/**/pairs.jsonl")]:
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rid, src = r.get("id", ""), r.get("source", {})
            if rid.startswith("movi-") and "scene" in src:
                out.add((rid.split("-")[1], str(src["scene"])))
    return out


# ---- scan: Idea 7 prepare.scan() logic at 256 px with 128-equivalent thresholds ----
def direction(x, eps):
    return "still" if abs(x) <= eps else ("right" if x > 0 else "left")


def angle(q1, q2):
    return float(np.rad2deg(2 * np.arccos(np.clip(abs(np.dot(q1, q2)) / (np.linalg.norm(q1) * np.linalg.norm(q2)), 0, 1))))


def magnitude(x):
    return ("still", "small", "moderate", "large")[int(np.searchsorted([.05, .2, .5], abs(x), side="left"))]


def scan(folder, meta, aliases):
    names = meta["instances/asset_id"]
    n = len(names)
    world = np.reshape(meta["instances/positions"], (n, 24, 3))
    uv = np.reshape(meta["instances/image_positions"], (n, 24, 2))
    origin = np.reshape(meta["camera/positions"], (24, 3))
    quat = np.reshape(meta["camera/quaternions"], (24, 4))
    oq = np.reshape(meta["instances/quaternions"], (n, 24, 4))
    basis = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix() @ np.diag([1, -1, -1])
    xyz = np.einsum("fki,ofk->ofi", basis, world - origin)
    focal = meta["camera/focal_length"][0] / meta["camera/sensor_width"][0]
    assert np.max(abs(.5 + focal * xyz[:, :, :2] / xyz[:, :, 2:] - uv)) < 1e-4
    masks = [np.asarray(Image.open(folder / f"segmentations-{f}.png")).squeeze() for f in range(24)]
    assert masks[0].shape == (RES, RES)
    cands = []
    for i, name in enumerate(names):
        if names.count(name) != 1:
            continue
        vis = {}
        for f, m in enumerate(masks):
            y, x = np.where(m == i + 1)
            if len(x) < 100 * (RES / 128) ** 2 or np.min(uv[i, f]) < .05 or np.max(uv[i, f]) > .95:
                continue
            center = (np.array([x.mean(), y.mean()]) + .5) / RES
            if np.linalg.norm(center - uv[i, f]) < .075:
                vis[f] = (len(x) / (RES / 128) ** 2, center[0])
        for a in vis:
            for b in vis:
                if b - a < 8:
                    continue
                dx = float((world[i, b] - world[i, a]) @ basis[a, :, 0])
                du = float(uv[i, b, 0] - uv[i, a, 0])
                im, sc = direction(du, .02), direction(dx, .05)
                mask_du = vis[b][1] - vis[a][1]
                if direction(mask_du, .02) != im or abs(abs(du) - .02) < .005 or abs(abs(dx) - .05) < .005:
                    continue
                rot = angle(oq[i, a], oq[i, b])
                turn = angle(quat[a], quat[b])
                t = basis[b].T @ (origin[a] - origin[b])
                moving = bool(np.linalg.norm(t) > .15 or turn > 3)
                if not moving and (np.linalg.norm(t) > 1e-5 or turn > .001):
                    continue
                quality = np.sqrt(min(vis[a][0], vis[b][0])) + 3 * (name in aliases)
                R = basis[b].T @ basis[a]
                rec = dict(id=f"movi-{folder.name[0]}-{meta['metadata/video_name'][0]}",
                           target=aliases.get(name, name.replace("_", " ")), scene_frame="fixed_view1_opencv",
                           object=dict(uv=uv[i, [a, b]].tolist(), xyz_camera=xyz[i, [a, b]].tolist()),
                           camera=dict(R_21=R.tolist(), t_21=t.tolist()), gold=dict(image=im, scene=sc),
                           source=dict(scene=meta["metadata/video_name"][0], asset=name, instance=i, frames=[a, b],
                                       shard=meta["url"], record_offset=meta["offset"], record_sha256=meta["record_sha256"]),
                           verification=dict(world_dx=dx, source_du=du, mask_du=mask_du,
                                             mask_pixels_128eq=[vis[a][0], vis[b][0]], rotation_deg=rot,
                                             camera_turn_deg=turn, camera_moving=moving, focal_widths=focal,
                                             source_folder=folder.name, divergent=im != sc, band=magnitude(dx)))
                cands.append((quality, rec))
    return cands


def slots():
    out = []
    for cam, n_still, n_lr in (("static", 4, 6), ("moving", 8, 12)):
        for lab, k in (("still", n_still), ("left", n_lr), ("right", n_lr)):
            for div in (False, True):
                out += [(cam, lab, div)] * k
    assert len(out) == 96
    return out


def select():
    aliases = {}
    for p in (ROOT / "idea7_ref_frame_reader/target_names.json", ROOT / "idea7_ref_frame_reader/eval_24/target_names.json",
              ROOT / "idea7_displacement_audit/names.json"):
        aliases.update(json.loads(p.read_text()))
    excl = excluded_scenes()
    pool = []
    skipped = 0
    for folder in sorted(SRC.glob("[de]-???-??")):
        meta = json.loads((folder / "meta.json").read_text())
        if (folder.name[0], meta["metadata/video_name"][0]) in excl:
            skipped += 1
            continue
        pool.append((folder, scan(folder, meta, aliases)))
    S = slots()
    W = np.full((len(S), len(pool)), -1e8)
    choice = {}
    for j, (folder, cands) in enumerate(pool):
        want_cam = "static" if folder.name[0] == "d" else "moving"
        for q, rec in cands:
            cam = "moving" if rec["verification"]["camera_moving"] else "static"
            if cam != want_cam:
                continue
            for i, (scam, lab, div) in enumerate(S):
                if scam != cam or rec["gold"]["scene"] != lab:
                    continue
                v = q + 1000 * (rec["verification"]["divergent"] == div)
                if v > W[i, j]:
                    W[i, j] = v
                    choice[i, j] = rec
    ii, jj = linear_sum_assignment(W, maximize=True)
    ok = W[ii, jj] > 0
    picked = [choice[i, j] for i, j in zip(ii, jj) if W[i, j] > 0]
    n_div = sum(r["verification"]["divergent"] for r in picked)
    report = dict(pool_scenes=len(pool), excluded_seen=skipped, filled=int(ok.sum()), divergent=n_div,
                  stills=sum(r["gold"]["scene"] == "still" for r in picked),
                  static=sum(not r["verification"]["camera_moving"] for r in picked),
                  per_slot={f"{c}|{l}|{'div' if d else 'nondiv'}": sum(1 for i, j in zip(ii, jj) if W[i, j] > 0 and S[i] == (c, l, d)
                                                                       and choice[i, j]["verification"]["divergent"] == d)
                            for c, l, d in sorted(set(S))})
    print(json.dumps(report, indent=1))
    if report["filled"] < 96 or n_div < 24 or report["stills"] != 24 or report["static"] != 32:
        print("Hard minimums not met: stream more shards (in order) and rerun select.")
        return
    freeze(picked, report)


def freeze(picked, report):
    out = HERE / "cohort"
    man256, man128 = out / "pairs_256.jsonl", out / "pairs_128.jsonl"
    if man256.exists():
        print("Cohort already frozen:", sha(man256.read_bytes()), sha(man128.read_bytes()))
        return
    picked = sorted(picked, key=lambda r: r["id"])
    assert len({r["id"] for r in picked}) == 96
    rows256, rows128 = [], []
    for r in picked:
        folder = SRC / r["verification"]["source_folder"]
        v256, v128 = [], []
        for k, f in enumerate(r["source"]["frames"], 1):
            data = (folder / f"video-{f}.png").read_bytes()
            im = Image.open(folder / f"video-{f}.png").convert("RGB")
            assert im.size == (RES, RES)
            p256 = out / "images256" / f"{r['id']}-{k}.png"
            p128 = out / "images128" / f"{r['id']}-{k}.png"
            p256.parent.mkdir(parents=True, exist_ok=True)
            p128.parent.mkdir(parents=True, exist_ok=True)
            p256.write_bytes(data)
            im.resize((128, 128), Image.Resampling.BOX).save(p128)
            v256.append(dict(image=str(p256.relative_to(out)), size=[256, 256], sha256=sha(p256.read_bytes())))
            v128.append(dict(image=str(p128.relative_to(out)), size=[128, 128], sha256=sha(p128.read_bytes())))
        rows256.append({**r, "views": v256})
        rows128.append({**r, "views": v128})
    man256.write_text("".join(json.dumps(r) + "\n" for r in rows256))
    man128.write_text("".join(json.dumps(r) + "\n" for r in rows128))
    lock = dict(pairs_256=sha(man256.read_bytes()), pairs_128=sha(man128.read_bytes()),
                plan=sha((IDEA9 / "PLAN.md").read_bytes()), joint_dev=sha((IDEA9 / "joint_dev.py").read_bytes()),
                selector=sha(Path(__file__).read_bytes()), report=report)
    (out / "freeze.json").write_text(json.dumps(lock, indent=1) + "\n")
    print("Froze", json.dumps({k: v for k, v in lock.items() if k != "report"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "select"])
    ap.add_argument("variant", nargs="?")
    ap.add_argument("first", nargs="?", type=int)
    ap.add_argument("stop", nargs="?", type=int)
    a = ap.parse_args()
    if a.cmd == "fetch":
        SRC.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for v, s, n in pool.map(lambda s: fetch_shard(a.variant, s), range(a.first, a.stop)):
                print(v, s, n, flush=True)
    else:
        select()
