"""Append a locked section to lock.json:  python lock.py SECTION [extra files relative to MMML root ...]

Each section records SHA-256 of PLAN.md, every P5 code file, the read-only upstream sources P5 copies or imports,
the data manifests, and any extra files given. Existing sections are never overwritten.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MMML = HERE.parent
CODE = ["PLAN.md", "modal_label.py", "labels.py", "gt_hypersim.py", "score_stage1.py", "build_train.py", "build_idev.py",
        "modal_train.py", "idea6_copy.py", "p5stats.py", "modal_sat_export.py", "data_build/pools.py", "data_build/images.py", "lock.py",
        "build_gt_train.py", "data_build/pairs_gt.py", "build_p0dev.py", "score_eval.py"]
UPSTREAM = ["idea6_geoground_vggt/modal_act6_bootstrap.py", "idea6_geoground_vggt/modal_act6_train.py",
            "idea6_geoground_vggt/modal_act7a_full1000.py", "idea6_geoground_vggt/labels.py", "idea6_geoground_vggt/vggt_projector.py",
            "idea6_geoground_vggt/modal_extract_cache.py", "idea8_two_obj_routing/modal_recall.py", "idea8_two_obj_routing/modal_pilot.py",
            "idea8_two_obj_routing/identity.py", "idea8_two_obj_routing/analyze.py", "idea8_two_obj_routing/lock.json",
            "idea10_convention_router/frames_v3.py", "idea7_ref_frame_grounder/geometry_utils.py"]
DATA = ["data/pools.json", "data/pairs.jsonl", "data/sat_pairs.jsonl", "data/idev/items.jsonl", "data/idev/eval_items.jsonl",
        "data/pairs_gt.jsonl", "data/gt_train/poses.json", "data/train_items/objobj_GT900.jsonl",
        "data/train_items/objobj_GTSHUF900.jsonl", "data/gt_train/report.json", "data/p0dev/eval_items.jsonl", "data/p0dev/score_items.jsonl"]


def sha(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def main(section: str, *extra: str):
    lp = HERE / "lock.json"
    lock = json.loads(lp.read_text()) if lp.exists() else {}
    assert section not in lock, f"section {section} already locked"
    lock[section] = {
        "locked_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "p5": {f: sha(HERE / f) for f in CODE + DATA},
        "upstream_read_only": {f: sha(MMML / f) for f in UPSTREAM},
        "extra": {f: sha(MMML / f) for f in extra},
    }
    lp.write_text(json.dumps(lock, indent=1))
    print(json.dumps(lock[section], indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
