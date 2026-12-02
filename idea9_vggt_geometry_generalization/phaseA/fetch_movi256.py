"""Stream MOVi 256x256 test shards; keep only frames 8 and 16 + camera/metadata (adapted from idea7 fetch_movi.py)."""
import hashlib, json, struct, sys
from pathlib import Path
import requests
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "idea7_ref_frame_reader"))
from fetch_movi import EXAMPLE  # read-only import (wire-compatible tf.Example parser)

KEEP = (8, 16)

def fetch(cache: Path, variant: str, shards):
    base = f"https://storage.googleapis.com/kubric-public/tfds/movi_{variant}/256x256/1.0.0"
    for shard in shards:
        url = f"{base}/movi_{variant}-test.tfrecord-{shard:05d}-of-00256"
        with requests.get(url, stream=True, timeout=(15, 120)) as resp:
            resp.raise_for_status()
            index = 0
            while header := resp.raw.read(12):
                size, = struct.unpack("<Q", header[:8])
                data = resp.raw.read(size)
                assert len(data) == size and len(resp.raw.read(4)) == 4, "truncated"
                dest = cache / f"{variant}-{shard:03d}-{index:02d}"
                dest.mkdir(parents=True, exist_ok=True)
                meta = {"url": url, "record_sha256": hashlib.sha256(data).hexdigest()}
                for e in EXAMPLE.FromString(data).features.entry:
                    if e.key == "video":
                        for i, b in enumerate(e.value.bytes_list.value):
                            if i in KEEP:
                                (dest / f"video-{i}.png").write_bytes(b)
                    elif e.key.startswith(("camera/", "metadata/")):
                        field, value = e.value.ListFields()[0]
                        meta[e.key] = [s.decode() for s in value.value] if field.name == "bytes_list" else list(value.value)
                (dest / "meta.json").write_text(json.dumps(meta))
                index += 1
            print(variant, shard, index, flush=True)

if __name__ == "__main__":
    cache = Path(__file__).resolve().parent / "movi256"
    for v in ("d", "e"):
        fetch(cache, v, range(0, 3))
