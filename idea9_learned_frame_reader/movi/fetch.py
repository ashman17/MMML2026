"""Stream MOVi-D/E 128x128 TRAIN or VALIDATION shards into a compact local cache.

Usage (run from MMML2026/, env 11777-project):
  python -B idea9_learned_frame_reader/movi/fetch.py train d 0 2      # shards [0, 2)
  python -B idea9_learned_frame_reader/movi/fetch.py validation e 0 1

Only the `train` and `validation` splits are accepted: every held-out MOVi cohort in this
project comes from `test` (audit/scene_audit.json), so this fetcher cannot touch an eval scene.
Each scene keeps meta.json, 24 RGB frames and 24 segmentation PNGs (~1 MB). Raw records are not stored.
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

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "idea7_ref_frame_reader"))
from fetch_movi import EXAMPLE  # read-only import of the TFRecord proto subset

CACHE = HERE / "cache"
NSHARD = {"train": 1024, "validation": 16}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def unpack(record, directory, url, offset):
    meta = {"url": url, "offset": offset, "record_sha256": sha(record)}
    for entry in EXAMPLE.FromString(record).features.entry:
        key = entry.key
        if key in ("video", "segmentations"):
            for i, data in enumerate(entry.value.bytes_list.value):
                (directory / f"{key}-{i}.png").write_bytes(data)
        elif key.startswith(("camera/", "instances/", "metadata/")):
            field, value = entry.value.ListFields()[0]
            meta[key] = ([s.decode() for s in value.value] if field.name == "bytes_list"
                         else list(value.value))
    (directory / "meta.json").write_text(json.dumps(meta))


def fetch_shard(split, variant, shard):
    assert split in NSHARD, split
    url = (f"https://storage.googleapis.com/kubric-public/tfds/movi_{variant}/128x128/1.0.0/"
           f"movi_{variant}-{split}.tfrecord-{shard:05d}-of-{NSHARD[split]:05d}")
    out = CACHE / split
    out.mkdir(parents=True, exist_ok=True)
    marker = out / f"{variant}-{shard:04d}.complete"
    if marker.exists():
        return shard, -1
    with requests.get(url, stream=True, timeout=(15, 120)) as resp:
        resp.raise_for_status()
        offset = index = 0
        while header := resp.raw.read(12):
            size, = struct.unpack("<Q", header[:8])
            data = resp.raw.read(size)
            if len(data) != size or len(resp.raw.read(4)) != 4:
                raise IOError("Truncated TFRecord")
            dest = out / f"{variant}-{shard:04d}-{index:02d}"
            if not dest.exists():
                with tempfile.TemporaryDirectory(dir=out) as tmp:
                    stage = Path(tmp) / "scene"
                    stage.mkdir()
                    unpack(data, stage, url, offset)
                    os.rename(stage, dest)
            offset += size + 16
            index += 1
    marker.touch()
    return shard, index


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=sorted(NSHARD))
    p.add_argument("variant", choices=["d", "e"])
    p.add_argument("first", type=int)
    p.add_argument("stop", type=int)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    assert 0 <= a.first < a.stop <= NSHARD[a.split]
    with ThreadPoolExecutor(a.workers) as ex:
        for shard, n in ex.map(lambda s: fetch_shard(a.split, a.variant, s), range(a.first, a.stop)):
            print(a.split, a.variant, shard, n if n >= 0 else "cached", flush=True)
