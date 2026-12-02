"""Select one target per MOVi train/validation scene with label-balanced (image x scene) cells.

Usage (run from MMML2026/, env 11777-project):
  python -B idea9_learned_frame_reader/movi/select_items.py train 900 [--tag smoke]
  python -B idea9_learned_frame_reader/movi/select_items.py validation 150

Visibility and boundary rules are copied from idea7_displacement_audit/prepare.py (unique asset,
>=100 px, projected centre inside [0.05, 0.95], mask centroid within 0.075 of the projection,
frame gap >= 8, |du| and |dx| not within 0.005 of the 0.02 / 0.05 thresholds, exact or clearly
moving camera). Labels come from simulator geometry only; nothing is inferred here.
Also records, per item, GT tracks of the other visible instances (used later for wrong-instance
corruptions) and a per-scene content hash for the G0 cross-split check.
"""
import argparse
import hashlib
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from idea7_ref_frame_grounder.geometry_utils import direction, read_geometry  # read-only

LABELS = ("left", "right", "still")
CELLS = [(i, s) for i in LABELS for s in LABELS]
SEED = 20261130


def sha(b):
    return hashlib.sha256(b).hexdigest()


def angle(q1, q2):
    return float(np.rad2deg(2 * np.arccos(np.clip(abs(np.dot(q1, q2)) /
                          (np.linalg.norm(q1) * np.linalg.norm(q2)), 0, 1))))


def content_hash(meta):
    n = len(meta["instances/asset_id"])
    pos = np.reshape(meta["instances/positions"], (n, 24, 3))[:, 0]
    key = sorted((a, *np.round(p, 2).tolist()) for a, p in zip(meta["instances/asset_id"], pos))
    return sha(json.dumps(key).encode())


def scan(folder):
    meta = json.loads((folder / "meta.json").read_text())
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
    vis_all = {}
    for i in range(n):
        vis = {}
        for f, m in enumerate(masks):
            y, x = np.where(m == i + 1)
            if len(x) < 100 or np.min(uv[i, f]) < .05 or np.max(uv[i, f]) > .95:
                continue
            center = (np.array([x.mean(), y.mean()]) + .5) / 128
            if np.linalg.norm(center - uv[i, f]) < .075:
                vis[f] = (len(x), float(center[0]))
        vis_all[i] = vis
    best = {}
    for i, name in enumerate(names):
        if names.count(name) != 1:
            continue
        vis = vis_all[i]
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
                turn = angle(quat[a], quat[b])
                t = basis[b].T @ (origin[a] - origin[b])
                moving = bool(np.linalg.norm(t) > .15 or turn > 3)
                if not moving and (np.linalg.norm(t) > 1e-5 or turn > .001):
                    continue
                quality = float(np.sqrt(min(vis[a][0], vis[b][0])))
                cell = (im, sc)
                if cell in best and best[cell][0] >= quality:
                    continue
                R = basis[b].T @ basis[a]
                others = [dict(instance=j, asset=names[j], uv=uv[j, [a, b]].tolist(), xyz_camera=xyz[j, [a, b]].tolist(),
                               mask_pixels=[vis_all[j][a][0], vis_all[j][b][0]])
                          for j in range(n) if j != i and a in vis_all[j] and b in vis_all[j]]
                rec = dict(target=None, scene_frame="fixed_view1_opencv",
                           object=dict(uv=uv[i, [a, b]].tolist(), xyz_camera=xyz[i, [a, b]].tolist()),
                           camera=dict(R_21=R.tolist(), t_21=t.tolist()), gold=dict(image=im, scene=sc),
                           source=dict(scene=meta["metadata/video_name"][0], asset=name, instance=i, frames=[a, b],
                                       shard=meta["url"], record_offset=meta["offset"], record_sha256=meta["record_sha256"]),
                           verification=dict(world_dx=dx, source_du=du, mask_du=mask_du,
                                             mask_pixels=[vis[a][0], vis[b][0]], rotation_deg=angle(oq[i, a], oq[i, b]),
                                             camera_turn_deg=turn, camera_moving=moving, focal_widths=focal,
                                             source_folder=folder.name),
                           distractors=others)
                best[cell] = (quality, rec)
    return meta, best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["train", "validation"])
    p.add_argument("n", type=int)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    cache = HERE / "cache" / a.split
    folders = sorted(f for f in cache.glob("[de]-????-??") if f.is_dir())
    pool, hashes = [], {}
    for f in folders:
        meta, best = scan(f)
        hashes[f.name] = dict(content=content_hash(meta), video=meta["metadata/video_name"][0],
                              url=meta["url"], frames=[sha((f / f"video-{k}.png").read_bytes()) for k in range(24)])
        if best:
            pool.append((f, best))
    n = min(a.n, len(pool))
    # Equal quota per (image, scene) cell; Hungarian over slots x scenes. Rare cells may be under-filled.
    slots = [CELLS[k % 9] for k in range(n)]
    cost = np.full((n, len(pool)), -1e6)
    for j, (_, best) in enumerate(pool):
        for i, cell in enumerate(slots):
            if cell in best:
                cost[i, j] = best[cell][0]
    rows, cols = linear_sum_assignment(cost, maximize=True)
    rng = random.Random(SEED)
    chosen = []
    used = set()
    for i, j in zip(rows, cols):
        if cost[i, j] > 0:
            chosen.append(pool[j][1][slots[i]][1])
            used.add(j)
    # Fill unfilled slots with leftover scenes, taking the cell currently least represented.
    counts = Counter((r["gold"]["image"], r["gold"]["scene"]) for r in chosen)
    leftover = [j for j in range(len(pool)) if j not in used]
    rng.shuffle(leftover)
    for j in leftover:
        if len(chosen) >= n:
            break
        cell = min(pool[j][1], key=lambda c: counts[c])
        chosen.append(pool[j][1][cell][1])
        counts[cell] += 1
    name = a.split + (f"_{a.tag}" if a.tag else "")
    out = HERE / "items" / name
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    records = []
    for r in chosen:
        folder = cache / r["verification"]["source_folder"]
        r["id"] = f"movi{a.split[0]}-{folder.name[0]}-{r['source']['scene']}"
        r["views"] = []
        for vi, f in enumerate(r["source"]["frames"], 1):
            data = (folder / f"video-{f}.png").read_bytes()
            path = out / "images" / f"{r['id']}-{vi}.png"
            path.write_bytes(data)
            r["views"].append(dict(image=f"images/{path.name}", size=[128, 128], sha256=sha(data)))
        assert read_geometry(r["object"], r["camera"]) == r["gold"]
        records.append(r)
    records.sort(key=lambda r: r["id"])
    assert len({r["id"] for r in records}) == len(records)
    (out / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (out / "scene_hashes.json").write_text(json.dumps(hashes))
    c = Counter((r["gold"]["image"], r["gold"]["scene"]) for r in records)
    mv = Counter(r["verification"]["camera_moving"] for r in records)
    print(f"{len(folders)} scenes, {len(pool)} eligible, {len(records)} selected -> {out}")
    print("cells:", {f"{k[0][0]}/{k[1][0]}": v for k, v in sorted(c.items())}, "moving cam:", dict(mv))


if __name__ == "__main__":
    main()
