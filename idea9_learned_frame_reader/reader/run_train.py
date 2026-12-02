"""Upload datasets to the volume and train one reader adapter.

  python -B idea9_learned_frame_reader/reader/run_train.py --upload               # upload all local datasets
  python -B idea9_learned_frame_reader/reader/run_train.py --run d_mm_s42 --condition mm
  python -B idea9_learned_frame_reader/reader/run_train.py --run e_text_s42 --condition text
Training mixture (fixed): MOVi train (1,800) + Hypersim train (665) + SAT regularizer (500, sampled on the volume).
"""
import argparse, json, sys, time
from pathlib import Path
import modal
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from modal_reader import app, data_vol, train  # noqa: E402
MIX = ["train", "hs_train", "sat_reg"]
UPLOAD = ["train", "validation", "hs_train", "eval_movi", "heldout_cohort_v3", "heldout_cohort_b", "heldout_sat_test"]
ap = argparse.ArgumentParser()
ap.add_argument("--upload", action="store_true"); ap.add_argument("--run", default="")
ap.add_argument("--condition", choices=["mm", "text"], default="mm"); ap.add_argument("--epochs", type=float, default=2.0)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
if a.upload:
    with data_vol.batch_upload(force=True) as b:
        for ds in UPLOAD:
            b.put_directory(str(HERE / "data" / ds), f"/{ds}")
    print("uploaded", UPLOAD)
if a.run:
    t = time.monotonic()
    with modal.enable_output(), app.run():
        st = train.remote(MIX, run=a.run, condition=a.condition, epochs=a.epochs, seed=a.seed)
    st["request_seconds"] = round(time.monotonic() - t)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"train_{a.run}.json").write_text(json.dumps(st, indent=1))
    print(json.dumps(st, indent=1))
