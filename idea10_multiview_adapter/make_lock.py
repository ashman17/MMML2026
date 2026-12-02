"""Write lock.json: SHA-256 of the plan, code, prompts, configs and item lists.

  python make_lock.py                 # initial lock (before full training / any held-out inference)
  python make_lock.py --e1 FILE       # addendum: add the E1 (P0 dev) item list hash before E1 inference
An existing lock entry is never overwritten; addenda are appended with a timestamp.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["PLAN.md", "mv_common.py", "modal_labelgen.py", "modal_train.py", "analyze.py",
         "data_build/arkit_fetch.py", "data_build/build_items.py", "tests/test_mv_common.py",
         "data/viewsets.jsonl", "data/train_scenes.txt", "data/dev_scenes.txt", "data/earlier_folder_arkit_ids.txt",
         "data/mv_items_train.jsonl", "data/mv_items_dev.jsonl"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", default=None)
    a = ap.parse_args()
    lock_p = HERE / "lock.json"
    lock = json.loads(lock_p.read_text()) if lock_p.exists() else {}
    now = datetime.datetime.now().isoformat(timespec="seconds")
    if "initial" not in lock:
        import mv_common as M
        lock["initial"] = {"time": now, "files": {f: sha(HERE / f) for f in FILES if (HERE / f).exists()},
                           "missing": [f for f in FILES if not (HERE / f).exists()],
                           "prompts_sha": {"POST_PROMPT": hashlib.sha256(M.POST_PROMPT.encode()).hexdigest(),
                                           "POSE_HEADER": hashlib.sha256(M.HEADER.encode()).hexdigest()},
                           "config": {"lora_r": 16, "alpha": 32, "dropout": 0.05, "lr": 5e-5, "prefix_lr": 2e-4,
                                      "accum": 8, "epochs": 1, "n_train": 3600, "b_mix": "1800 two-view + 1800 multi-view",
                                      "c_mix": "3600 multi-view", "seeds": [42, "winner:123"], "eval_max_side": 512,
                                      "gate_rule": "n_images == 2 -> a (idea6 boot_lora_pose_text s42), else raw"}}
    if a.e1:
        p = Path(a.e1)
        lock.setdefault("addenda", []).append({"time": now, "what": "E1 item list (P0 dev) before first E1 inference",
                                               "file": str(p), "sha256": sha(p)})
    lock_p.write_text(json.dumps(lock, indent=1))
    print(json.dumps(lock, indent=1)[:2000])


if __name__ == "__main__":
    main()
