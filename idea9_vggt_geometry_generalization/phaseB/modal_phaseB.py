"""Phase B: run the frozen Idea 8 instrumented worker once on the frozen cohort at 128 and at 256 px.

The worker sources are mounted read-only from idea8_vggt_motion_bias and must be byte-identical to the
hashes recorded in the Idea 8 holdout batch reports.
Usage: conda run -n 11777-project python -B phaseB/modal_phaseB.py [--smoke]
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MB = ROOT / "idea8_vggt_motion_bias"
sys.path.insert(0, str(ROOT))
from idea7_ref_frame_grounder.modal_movi_grounder import cache_vol, image  # read-only import

WORKER = ("motion_worker.py", "motion_features.py")
runtime = image.add_local_dir(MB, remote_path="/root/idea8", ignore=lambda p: Path(p).name not in set(WORKER))
app = modal.App("mmml-idea9-phaseB-motion")
BATCH = 24


def sha(b):
    return hashlib.sha256(b).hexdigest()


@app.function(image=runtime, gpu="L40S", cpu=4, memory=32768, timeout=1200,
              retries=0, max_containers=1, scaledown_window=30, volumes={"/cache": cache_vol})
def infer(items, modes):
    sys.path.insert(0, "/root/idea8")
    from motion_worker import run_instrumented
    return run_instrumented(items, modes)


def main():
    smoke = "--smoke" in sys.argv
    frozen = json.loads((MB / "runs/holdout/batch-00.json").read_text())["code"]
    code = {n: sha((MB / n).read_bytes()) for n in WORKER}
    assert all(code[n] == frozen[n] for n in WORKER), "Idea 8 worker changed"
    lock = json.loads((HERE / "cohort/freeze.json").read_text())
    jobs = []
    for res in (128, 256):
        man = HERE / "cohort" / f"pairs_{res}.jsonl"
        assert sha(man.read_bytes()) == lock[f"pairs_{res}"]
        rows = [json.loads(l) for l in man.read_text().splitlines() if l]
        if smoke:
            rows = rows[:1] + rows[-1:]
        jobs.append((res, rows, lock[f"pairs_{res}"]))
    with modal.enable_output(), app.run():
        for res, rows, manifest in jobs:
            run = HERE / "runs" / (f"smoke{res}" if smoke else f"r{res}")
            run.mkdir(parents=True, exist_ok=True)
            for start in range(0, len(rows), BATCH):
                report = run / f"batch-{start:02d}.json"
                chunk = rows[start:start + BATCH]
                if report.exists():
                    saved = json.loads(report.read_text())
                    assert saved["manifest"] == manifest and saved["code"] == code
                    continue
                items = []
                for index, row in enumerate(chunk, start):
                    rgb = [(HERE / "cohort" / v["image"]).read_bytes() for v in row["views"]]
                    assert [sha(b) for b in rgb] == [v["sha256"] for v in row["views"]]
                    items.append(dict(id=f"item-{index:03d}", target=row["target"], img1_bytes=rgb[0], img2_bytes=rgb[1]))
                t = time.monotonic()
                print(f"Launching {res}px batch {start} ({len(items)} pairs)", flush=True)
                out = infer.remote(items, ("solo",))
                assert set(out["cases"]) == {it["id"] for it in items} == set(out["predictions"])
                preds = {}
                for it, row in zip(items, chunk):
                    (run / f"{row['id']}.tmp").write_bytes(out["cases"][it["id"]])
                    os.replace(run / f"{row['id']}.tmp", run / f"{row['id']}.npz")
                    preds[row["id"]] = dict(out["predictions"][it["id"]], id=row["id"])
                report.write_text(json.dumps(dict(manifest=manifest, code=code, app_id=app.app_id, res=res,
                                                  worker_seconds=out["elapsed_seconds"],
                                                  request_seconds=time.monotonic() - t, predictions=preds), indent=1))
                print(f"Saved {report} worker {out['elapsed_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
