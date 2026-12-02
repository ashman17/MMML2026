"""Freeze a scene-disjoint MOVi holdout and recover offline surface geometry."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import time

import numpy as np
from PIL import Image
import requests
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
AUDIT = ROOT / "idea7_displacement_audit"
CACHE = Path("/tmp/idea7-movi-eval24")
FRESH_SHARDS = HERE / "source_cache"

sys.path[:0] = [str(ROOT), str(AUDIT), str(ROOT / "idea7_ref_frame_reader")]
from prepare import scan
from fetch_movi import EXAMPLE


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    staging.replace(path)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def cohort_path(split):
    if split == "diagnosis":
        return AUDIT / "fresh" / "pairs.jsonl"
    return HERE / "holdout" / "pairs.jsonl"


def scene_data(split):
    path = cohort_path(split)
    return path.parent, read_rows(path)


def freeze_holdout():
    dest = cohort_path("holdout")
    if dest.exists():
        print(f"Using frozen holdout {sha(dest.read_bytes())}", flush=True)
        return
    pilot = ROOT / "idea7_ref_frame_pilot"
    old = (
        read_rows(pilot / "pairs.jsonl")
        + read_rows(pilot / "eval_24" / "pairs.jsonl")
        + read_rows(cohort_path("diagnosis"))
    )
    excluded = {row["source"]["scene"] for row in old}
    hashes = {v["sha256"] for row in old for v in row["views"]}
    reader = ROOT / "idea7_ref_frame_reader"
    aliases = {}
    for path in (reader / "target_names.json", reader / "eval_24" / "target_names.json",
                 AUDIT / "names.json"):
        aliases.update(json.loads(path.read_text()))
    options = {}
    folders = sorted([*CACHE.glob("[de]-???-??"), *FRESH_SHARDS.glob("d-00[34]-??")])
    for folder in folders:
        meta = json.loads((folder / "meta.json").read_text())
        scene = meta["metadata/video_name"][0]
        if scene in excluded:
            continue
        options.setdefault(scene, []).append((folder, scan(folder, meta, aliases)))
    slots = []
    for band in ("still", "small", "moderate", "large"):
        for i in range(12):
            sign = "still" if band == "still" else ("left", "right")[i % 2]
            slots.append((band, sign, i % 4 < 2, i % 8 < 4))
    weights = np.full((len(slots), len(options)), -1e8)
    choice = {}
    for i, slot in enumerate(slots):
        for j, variants in enumerate(options.values()):
            for folder, records in variants:
                for key, (visibility, row) in records.items():
                    if key[:2] != slot[:2]:
                        continue
                    value = visibility + 1000 * (key[2] == slot[2]) + 500 * (key[3] == slot[3])
                    if value > weights[i, j]:
                        weights[i, j] = value
                        choice[i, j] = (row, folder)
    ii, jj = linear_sum_assignment(weights, maximize=True)
    assert len(ii) == 48 and min(weights[ii, jj]) > 0
    picked = [choice[i, j] for i, j in zip(ii, jj)]
    selected = [row for row, _ in picked]
    assert len({r["source"]["scene"] for r in selected}) == len(selected)
    assert sum(not r["verification"]["camera_moving"] for r in selected) >= 16

    for row, folder in picked:
        row["views"] = []
        for i, frame in enumerate(row["source"]["frames"], 1):
            name = f"images/{row['id']}-{i}.png"
            data = (folder / f"video-{frame}.png").read_bytes()
            digest = sha(data)
            assert digest not in hashes
            hashes.add(digest)
            path = dest.parent / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            row["views"].append(dict(image=name, size=[128, 128], sha256=digest))
    selected.sort(key=lambda row: row["id"])
    stage = dest.with_suffix(".tmp")
    stage.write_text("".join(json.dumps(r) + "\n" for r in selected))
    stage.replace(dest)
    print(f"Froze {len(selected)} fresh scene IDs with manifest {sha(dest.read_bytes())}", flush=True)


def getrange(url, start, end):
    for attempt in range(4):
        try:
            keyed = f"{url}?range_start={start}&range_end={end}"
            response = requests.get(keyed, headers={"Range": f"bytes={start}-{end}"},
                                    timeout=(8, 60))
            response.raise_for_status()
            if response.status_code != 206 or len(response.content) != end - start + 1:
                raise ValueError(f"Unexpected response to byte range {start}-{end}")
            return response.content
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("Unreachable range-download state")


def extract_truth(row):
    path = HERE / "offline_truth" / f"{row['id']}.npz"
    if path.exists():
        with np.load(path) as saved:
            assert str(saved["record_sha256"]) == row["source"]["record_sha256"]
        return row["id"]
    src = row["source"]
    offset = src["record_offset"]
    url = src["shard"]
    size, = struct.unpack("<Q", getrange(url, offset, offset + 7))
    record = getrange(url, offset + 12, offset + 11 + size)
    assert sha(record) == src["record_sha256"]
    f = {entry.key: entry.value for entry in EXAMPLE.FromString(record).features.entry}
    focal = f["camera/focal_length"].float_list.value[0] / f["camera/sensor_width"].float_list.value[0]
    lo, hi = f["metadata/depth_range"].float_list.value
    depths, instances = [], []
    for frame, view in zip(src["frames"], row["views"]):
        assert sha(f["video"].bytes_list.value[frame]) == view["sha256"]
        ray = np.asarray(Image.open(io.BytesIO(f["depth"].bytes_list.value[frame])))
        ray = lo + (hi - lo) * ray.astype(float) / 65535
        y, x = np.indices(ray.shape)
        denominator = np.sqrt(1 + (((x + .5) / ray.shape[1] - .5) / focal) ** 2
                              + (((y + .5) / ray.shape[0] - .5) / focal) ** 2)
        depths.append(ray / denominator)
        img = Image.open(io.BytesIO(f["segmentations"].bytes_list.value[frame]))
        instances.append(np.asarray(img).squeeze())
    cam_q = np.asarray(f["camera/quaternions"].float_list.value).reshape(24, 4)
    obj_q = np.asarray(f["instances/quaternions"].float_list.value).reshape(-1, 24, 4)
    a, b = src["frames"]
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix(".tmp")
    with stage.open("wb") as stream:
        np.savez_compressed(stream, depth=depths, instances=instances,
                            focal=focal, camera_q=cam_q[[a, b]], object_q=obj_q[src["instance"], [a, b]],
                            record_sha256=src["record_sha256"])
    stage.replace(path)
    return row["id"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["freeze", "truth"])
    args = parser.parse_args()
    if args.command == "freeze":
        freeze_holdout()
    else:
        _, rows = scene_data("diagnosis")
        with ThreadPoolExecutor(max_workers=6) as pool:
            for i, rid in enumerate(pool.map(extract_truth, rows), 1):
                print(f"{i}/{len(rows)} {rid}", flush=True)
