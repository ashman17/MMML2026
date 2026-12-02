"""Pipeline smoke test: upload a small dataset, run a few LoRA steps, infer with frozen and adapted models.

Usage (run from MMML2026/, env 11777-project):
  python -B idea9_learned_frame_reader/reader/run_smoke.py train_smoke
This checks plumbing only; the numbers it prints are not results.
"""
import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prompts as P  # noqa: E402
from modal_reader import app, data_vol, infer, train  # noqa: E402


def main():
    ds = sys.argv[1]
    local = HERE / "data" / ds
    with data_vol.batch_upload(force=True) as b:
        b.put_directory(str(local), f"/{ds}")
    items = [json.loads(l) for l in (local / "items.jsonl").read_text().splitlines() if l]
    jobs = [dict(key=i["id"], ds=ds, images=i["images"], text=i["text"]) for i in items[:10]]
    t = time.monotonic()
    with modal.enable_output(), app.run():
        frozen = infer.remote(jobs)
        run = f"smoke_{ds}"
        stats = None if "--skip-train" in sys.argv else train.remote([ds], run=run, condition="mm", epochs=2, max_steps=48)
        adapted = infer.remote(jobs, adapter_run=f"smoke_{ds}")
    res = dict(stats=stats, wall_seconds=round(time.monotonic() - t, 1),
               rows=[dict(key=j["key"], gold=i["answer"], frozen=f["raw"], adapted=a["raw"],
                          parsed_frozen=P.parse(f["raw"]), parsed_adapted=P.parse(a["raw"]))
                     for j, i, f, a in zip(jobs, items, frozen, adapted)])
    (local / "smoke_result.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
