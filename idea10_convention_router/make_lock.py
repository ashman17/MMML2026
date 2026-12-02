"""Write/extend lock.json (SHARED RULES 3). Stage 'system' locks code, prompts and dev-chosen parameters before the test
cohort is built. Stage 'test' adds the frozen test items, questions and mismatch pairs before any test inference.
Refuses to overwrite a locked stage.

  conda run -n 11777-project python -I idea10_convention_router/make_lock.py system --tau 0.5
  conda run -n 11777-project python -I idea10_convention_router/make_lock.py test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
I8 = HERE.parent / "idea8_two_obj_routing"
SYSTEM_FILES = ["PLAN.md", "SCHEMA.md", "frames_v3.py", "router_v3.py", "framefit.py", "pipeline_v3.py", "orientation.py",
                "mismatch.py", "stats.py", "modal_text.py", "modal_vlm.py", "dev/score_dev.py"]
LOCKED_UPSTREAM = [I8 / "router_v2.py", I8 / "identity.py", I8 / "analyze.py", I8 / "modal_recall.py", I8 / "modal_pilot.py",
                   I8 / "recall/analyze_recall.py", I8 / "cohort/frames.py"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["system", "test"])
    ap.add_argument("--tau", type=float)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    lp = HERE / "lock.json"
    lock = json.loads(lp.read_text()) if lp.exists() else {}
    if a.stage in lock:
        raise SystemExit(f"stage {a.stage!r} already locked")
    if a.stage == "system":
        if a.tau is None:
            raise SystemExit("--tau required")
        import sys; sys.path.insert(0, str(HERE)); import router_v3 as R  # noqa: E702
        lock["system"] = {
            "locked_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "files": {f: sha(HERE / f) for f in SYSTEM_FILES},
            "upstream_read_only": {str(p.relative_to(HERE.parent)): sha(p) for p in LOCKED_UPSTREAM},
            "router_v3_prompt_sha256": hashlib.sha256(R.ROUTER_PROMPT_V3.encode()).hexdigest(),
            "framefit_tau": a.tau,
            "stability_gate": {"t4": 0.8, "t1": -2.0},
            "qwen": {"repo": "Qwen/Qwen3-VL-8B-Instruct", "rev": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"},
            "note": a.note,
        }
    else:
        if "system" not in lock:
            raise SystemExit("lock the system first")
        t = HERE / "test"
        lock["test"] = {"locked_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "files": {str(p.relative_to(t)): sha(p) for p in sorted(t.rglob("*.jsonl")) + sorted(t.rglob("*.json"))
                                  if "results" not in p.parts},
                        "modal_extract_py_sha256": sha(HERE / "modal_extract.py"),
                        "run_test_py_sha256": sha(t / "run_test.py"),
                        "plan_md_sha256_at_test_lock": sha(HERE / "PLAN.md"),
                        "note": a.note}
    lp.write_text(json.dumps(lock, indent=1))
    print(json.dumps(lock[a.stage], indent=1)[:1500])


if __name__ == "__main__":
    main()
