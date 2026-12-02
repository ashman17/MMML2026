"""Run the instrumented blinded grounder on one L40S and save recoverable batches."""
import argparse
import os
from pathlib import Path
import sys
import time

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

sys.path.insert(0, str(ROOT))
from idea7_ref_frame_grounder.modal_movi_grounder import cache_vol, image

runtime = image.add_local_dir(
    HERE, remote_path="/root/idea8",
    ignore=lambda path: Path(path).name not in {"motion_worker.py", "motion_features.py"},
)
app = modal.App("mmml-idea8-motion-bias")


@app.function(image=runtime, gpu="L40S", cpu=4, memory=32768, timeout=540,
              retries=0, max_containers=1, scaledown_window=15, volumes={"/cache": cache_vol})
def infer(items, modes):
    sys.path.insert(0, "/root/idea8")
    from motion_worker import run_instrumented
    return run_instrumented(items, modes)


def main():
    from cohort import cohort_path, scene_data, sha, write_json

    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["smoke", "diagnosis", "holdout"])
    args = parser.parse_args()
    split = "diagnosis" if args.split == "smoke" else args.split
    base, rows = scene_data(split)
    if args.split == "smoke":
        ids = {"movi-d-209", "movi-d-608", "movi-d-981", "movi-e-118"}
        rows = [row for row in rows if row["id"] in ids]
        assert len(rows) == len(ids)
    modes = {"smoke": ("solo", "duplicate"), "diagnosis": ("solo", "duplicate"),
             "holdout": ("solo",)}[args.split]
    run = HERE / "runs" / args.split
    run.mkdir(parents=True, exist_ok=True)
    manifest = sha(cohort_path(split).read_bytes())
    code = {name: sha((HERE / name).read_bytes())
            for name in ("motion_worker.py", "motion_features.py", "modal_run.py")}
    with modal.enable_output(), app.run():
        for start in range(0, len(rows), 12):
            report = run / f"batch-{start:02d}.json"
            chunk = rows[start:start + 12]
            if report.exists():
                import json
                saved = json.loads(report.read_text())
                assert saved["manifest"] == manifest and saved["code"] == code
                assert set(saved["predictions"]) == {row["id"] for row in chunk}
                assert all((run / f"{row['id']}.npz").exists() for row in chunk)
                continue
            items = []
            for index, row in enumerate(chunk, start):
                rgb = [(base / v["image"]).read_bytes() for v in row["views"]]
                assert [sha(b) for b in rgb] == [v["sha256"] for v in row["views"]]
                items.append(dict(id=f"item-{index:03d}", target=row["target"],
                                  img1_bytes=rgb[0], img2_bytes=rgb[1]))
            now = time.monotonic()
            print(f"Launching {args.split} batch {start} ({len(items)} pairs)", flush=True)
            out = infer.remote(items, modes)
            assert set(out["cases"]) == {it["id"] for it in items} == set(out["predictions"])
            preds = {}
            for it, row in zip(items, chunk):
                iid, rid = it["id"], row["id"]
                partial = run / f"{rid}.tmp"
                partial.write_bytes(out["cases"][iid])
                os.replace(partial, run / f"{rid}.npz")
                preds[rid] = dict(out["predictions"][iid], id=rid)
            write_json(report, dict(manifest=manifest, code=code, app_id=app.app_id,
                                    worker_seconds=out["elapsed_seconds"],
                                    request_seconds=time.monotonic() - now, predictions=preds))
            print(f"Saved {report}", flush=True)


if __name__ == "__main__":
    main()
