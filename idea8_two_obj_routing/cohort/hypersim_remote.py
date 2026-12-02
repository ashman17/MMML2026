"""Read selected members of public Hypersim scene zips with HTTP range requests (no full 2 GB download).

Source: https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/<scene>.zip
Every member is written atomically under OUT/<scene>/<member path inside zip>, plus a sha256 ledger.
"""
from __future__ import annotations

import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import requests

BASE = "https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes"
UA = {"User-Agent": "research-data-client/1.0"}


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str, session: requests.Session):
        self.url, self.s, self.pos = url, session, 0
        r = self.s.head(url, headers=UA, timeout=60)
        r.raise_for_status()
        self.size = int(r.headers["Content-Length"])
        self.n_requests = 0
        self.n_bytes = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        for attempt in range(5):
            try:
                r = self.s.get(self.url, headers={**UA, "Range": f"bytes={self.pos}-{self.pos + n - 1}"}, timeout=120)
                if r.status_code != 206:
                    raise IOError(f"range request returned {r.status_code}")
                data = r.content
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        b[: len(data)] = data
        self.pos += len(data)
        self.n_requests += 1
        self.n_bytes += len(data)
        return len(data)


class RemoteScene:
    def __init__(self, scene: str, session: requests.Session | None = None):
        self.scene = scene
        self.raw = HTTPRangeFile(f"{BASE}/{scene}.zip", session or requests.Session())
        self.zf = zipfile.ZipFile(io.BufferedReader(self.raw, buffer_size=1 << 16))  # 64 KB: a 1 MB buffer over-read ~45 MB/scene in stage 1
        self.names = set(self.zf.namelist())

    def fetch(self, members: list[str], out_root: Path) -> list[dict]:
        ledger = []
        for m in members:
            if m not in self.names:
                ledger.append({"member": m, "missing": True})
                continue
            dst = out_root / m
            if dst.exists():
                ledger.append({"member": m, "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(), "cached": True})
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            data = self.zf.read(m)
            tmp = dst.with_suffix(dst.suffix + ".part")
            tmp.write_bytes(data)
            tmp.rename(dst)
            ledger.append({"member": m, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
        return ledger


def append_ledger(path: Path, scene: str, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"scene": scene, **r}) + "\n")
