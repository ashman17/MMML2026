"""Stage 2: fetch per-pixel world positions + tonemapped RGB for every frame used by any candidate."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from hypersim_remote import RemoteScene, append_ledger  # noqa: E402

RAW = ROOT / "data" / "hypersim"


def main():
    need = defaultdict(set)
    for line in (HERE / "candidates.jsonl").read_text().splitlines():
        r = json.loads(line)
        need[r["scene"]].update(r["views"])
    ledger = ROOT / "data" / "fetch_ledger.jsonl"

    def job(scene):
        try:
            rs = RemoteScene(scene)
            m = []
            for f in sorted(need[scene]):
                m += [f"{scene}/images/scene_cam_00_geometry_hdf5/frame.{f:04d}.position.hdf5",
                      f"{scene}/images/scene_cam_00_final_preview/frame.{f:04d}.tonemap.jpg"]
            rows = rs.fetch(m, RAW)
            append_ledger(ledger, scene, rows)
            return scene, rs.raw.n_bytes, sum(r.get("missing", False) for r in rows)
        except Exception as e:
            return scene, -1, repr(e)

    total = 0
    with ThreadPoolExecutor(8) as ex:
        for scene, nb, miss in ex.map(job, sorted(need)):
            total += max(nb, 0)
            print(scene, f"{nb/1e6:.1f}MB" if nb >= 0 else "FAILED", "missing:", miss, flush=True)
    print(f"network bytes this stage: {total/1e9:.2f} GB")


if __name__ == "__main__":
    main()
