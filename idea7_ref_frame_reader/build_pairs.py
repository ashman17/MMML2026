"""Select distinct MOVi scenes by a fixed design and publish their verified evidence."""
import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent / "idea7_ref_frame_pilot"
IMAGE_EPS = 0.02
SCENE_EPS = 0.05


def direction(delta, eps):
    return "right" if delta > eps else "left" if delta < -eps else "still"


def as_list(arr):
    return np.asarray(arr).round(8).tolist()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidates(folder):
    meta = json.loads((folder / "meta.json").read_text())
    names = meta["instances/asset_id"]
    world = np.array(meta["instances/positions"]).reshape(-1, 24, 3)
    uv = np.array(meta["instances/image_positions"]).reshape(-1, 24, 2)
    origin = np.array(meta["camera/positions"]).reshape(24, 3)
    quat = np.array(meta["camera/quaternions"]).reshape(24, 4)
    basis = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix() @ np.diag([1, -1, -1])
    xyz = np.einsum("fki,ofk->ofi", basis, world - origin)
    focal = meta["camera/focal_length"][0] / meta["camera/sensor_width"][0]
    reproj = 0.5 + focal * xyz[:, :, :2] / xyz[:, :, 2:]
    if np.max(abs(reproj - uv)) > 1e-4:
        raise ValueError(f"{folder} projection disagrees with source")
    frames = [0, 4, 8, 12, 16, 20, 23]
    visible = {}
    for f in frames:
        mask = np.array(Image.open(folder / f"segmentations-{f}.png")).squeeze()
        for o in range(len(names)):
            y, x = np.where(mask == o + 1)
            if len(x) < 75 or names.count(names[o]) != 1 or not (0.05 < uv[o, f].min() and uv[o, f].max() < 0.95):
                continue
            center = np.array([(x.mean()+0.5)/128, (y.mean()+0.5)/128])
            if np.linalg.norm(center - uv[o, f]) < 0.075:
                visible[o, f] = (len(x), center)
    best = {}
    for (o, a), (area1, c1) in visible.items():
        for b in frames:
            if b-a < 8 or (o, b) not in visible:
                continue
            area2, c2 = visible[o, b]
            dx_img = uv[o, b, 0] - uv[o, a, 0]
            dx_mask = c2[0] - c1[0]
            if abs(dx_img) < 0.04 or direction(dx_mask, 0.025) != direction(dx_img, IMAGE_EPS):
                continue
            track = world[o, a:b+1] - world[o, a]
            dx_world = track[-1] @ basis[a, :, 0]
            still = np.max(np.linalg.norm(track, axis=1)) <= 0.015
            if not still and abs(dx_world) < 0.12:
                continue
            R = basis[b].T @ basis[a]
            t = basis[b].T @ (origin[a] - origin[b])
            shift = np.linalg.norm(t)
            turn = Rotation.from_matrix(R).magnitude()
            if shift < 1e-5 and turn < 1e-5:
                if still:
                    continue
                regime = "object_only"
            elif shift > 0.15 or turn > np.deg2rad(3):
                regime = "camera_only" if still else "both"
            else:
                continue
            im, sc = direction(dx_img, IMAGE_EPS), direction(dx_world, SCENE_EPS)
            cell = (regime, im, sc)
            quality = min(area1, area2) ** 0.5 + 25 * min(abs(dx_img), 0.25)
            if cell in best and best[cell][0] >= quality:
                continue
            best[cell] = (quality, {
                "version": "1.0", "target": names[o].replace("_", " "),
                "scene_frame": "fixed_view1_opencv", "views": [],
                "object": {"uv": as_list(reproj[o, [a, b]]), "xyz_camera": as_list(xyz[o, [a, b]])},
                "camera": {"R_21": as_list(R), "t_21": as_list(t)},
                "gold": {"image": im, "scene": sc, "regime": regime},
                "source": {"dataset": "MOVi-" + folder.name[0].upper(), "split": "test",
                           "scene": meta["metadata/video_name"][0], "asset": names[o],
                           "instance": o, "frames": [a, b], "shard": meta["url"],
                           "record_offset": meta["offset"], "record_sha256": meta["record_sha256"]},
                "verification": {"source_du": float(dx_img), "world_dx": float(dx_world),
                                 "mask_du": float(dx_mask), "mask_pixels": [area1, area2],
                                 "max_world_excursion": float(np.max(np.linalg.norm(track, axis=1)))}})
    return best


def build(cache, out):
    # The two variants reuse numeric video IDs. Keep only one pair per ID
    # even across variants, in case they share a simulator seed.
    grouped = {}
    for folder in sorted(cache.glob("[de]-???-??")):
        for cell, (score, record) in candidates(folder).items():
            group = grouped.setdefault(record["source"]["scene"], {})
            if cell not in group or score > group[cell][0]:
                group[cell] = (score, record, folder)
    scenes = sorted(grouped)
    pool = [grouped[key] for key in scenes]
    slots = []
    for im, opposite in [("left", "right"), ("right", "left")]:
        slots.extend([("camera_only", im, "still")] * 4)
        slots.extend([("object_only", im, im)] * 4)
        slots.extend([("both", im, im)] * 2)
        slots.extend([("both", im, opposite)] * 2)
    scores = np.array([[entry[s][0] if s in entry else -1e5 for entry in pool] for s in slots])
    rows, cols = linear_sum_assignment(scores, maximize=True)
    if len(rows) != len(slots) or min(scores[rows, cols]) < 0:
        counts = Counter(s for entry in pool for s in entry)
        raise ValueError(f"Insufficient distinct scenes for design: {counts}")
    image_dir = out / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for row, col in sorted(zip(rows, cols), key=lambda rc: scenes[rc[1]]):
        _, r, folder = pool[col][slots[row]]
        r["id"] = f"movi-{folder.name[0]}-{r['source']['scene']}"
        for i, f in enumerate(r["source"]["frames"], 1):
            dest = image_dir / f"{r['id']}-{i}.png"
            shutil.copyfile(folder / f"video-{f}.png", dest)
            r["views"].append({"image": "images/" + dest.name, "size": [128, 128], "sha256": sha(dest)})
        records.append(r)
    names_file = ROOT / "target_names.json"
    aliases = json.loads(names_file.read_text()) if names_file.exists() else {}
    for r in records:
        r["target"] = aliases.get(r["source"]["asset"], r["target"])
    (out / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--out", type=Path, default=PILOT)
    a = p.parse_args()
    build(a.cache, a.out)
