"""Extract only the published MOVi features needed here, without TensorFlow.

Usage: python fetch_movi.py CACHE d 0 1   (first shard inclusive, last exclusive).
CACHE may be a temporary directory. Each output scene is committed atomically.
"""
import argparse
import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path

import requests
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory


def example_type():
    # Wire-compatible subset of TensorFlow's tensorflow/core/example/{feature,example}.proto
    file = descriptor_pb2.FileDescriptorProto(name="example.proto", syntax="proto3")
    def message(name, fields):
        msg = file.message_type.add(name=name)
        for n, (key, kind, repeated, ref) in enumerate(fields, 1):
            field = msg.field.add(name=key, number=n, type=kind, label=3 if repeated else 1)
            if ref:
                field.type_name = "." + ref
    for name, kind in [("BytesList", 12), ("FloatList", 2), ("Int64List", 3)]:
        message(name, [("value", kind, True, None)])
    message("Feature", [(k, 11, False, t) for k, t in [
        ("bytes_list", "BytesList"), ("float_list", "FloatList"), ("int64_list", "Int64List")]])
    message("Entry", [("key", 9, False, None), ("value", 11, False, "Feature")])
    message("Features", [("entry", 11, True, "Entry")])
    message("Example", [("features", 11, False, "Features")])
    pool = descriptor_pool.DescriptorPool()
    pool.Add(file)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("Example"))


EXAMPLE = example_type()


def unpack(record, directory, url, offset):
    meta = {"url": url, "offset": offset, "record_sha256": hashlib.sha256(record).hexdigest()}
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


def fetch(cache, variant, first, stop):
    base = f"https://storage.googleapis.com/kubric-public/tfds/movi_{variant}/128x128/1.0.0"
    cache.mkdir(parents=True, exist_ok=True)
    for shard in range(first, stop):
        url = f"{base}/movi_{variant}-test.tfrecord-{shard:05d}-of-00064"
        marker = cache / f"{variant}-{shard}.complete"
        if marker.exists():
            continue
        with requests.get(url, stream=True, timeout=(15, 90)) as resp:
            resp.raise_for_status()
            offset = index = 0
            while header := resp.raw.read(12):
                size, = struct.unpack("<Q", header[:8])
                data = resp.raw.read(size)
                if len(data) != size or len(resp.raw.read(4)) != 4:
                    raise IOError("Truncated TFRecord")
                dest = cache / f"{variant}-{shard:03d}-{index:02d}"
                if not dest.exists():
                    with tempfile.TemporaryDirectory(dir=cache) as tmp:
                        stage = Path(tmp) / "scene"
                        stage.mkdir()
                        unpack(data, stage, url, offset)
                        os.rename(stage, dest)
                offset += size + 16
                index += 1
            print(variant, shard, index, flush=True)
        marker.touch()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("variant", choices=["d", "e"])
    p.add_argument("first", type=int)
    p.add_argument("stop", type=int)
    a = p.parse_args()
    fetch(a.cache, a.variant, a.first, a.stop)
