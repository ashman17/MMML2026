"""Name targets, then run the unchanged idea7 grounder v2 on a selected MOVi train/validation item set.

Usage (run from MMML2026/, env 11777-project):
  python -B idea9_learned_frame_reader/movi/run_predict.py train_smoke [--batch 24]

Outputs under movi/items/<set>/: names.json (asset -> phrase) and predictions/batch-XXXX.json
(same variant layout as idea7_displacement_audit/predictions). Resumable per batch. The grounder only
receives (id, phrase, two RGB images); no labels, geometry or frame information.
"""
import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "idea7_ref_frame_reader/eval_24"))
VARIANTS = {"v2": "v2_full_sam2vid_raft_ransac", "v2b": "v2b_flow_consistent_sam2vid_ransac",
            "no_flow": "v2_no_flow_surface_only_ransac", "raw_pose": "v2_no_ransac_vggt_pose_raw"}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def png(im):
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def name_inputs(r, cache):
    """Boxed full frame (384 px) and zoomed crop (256 px) of the GT mask at the first frame."""
    folder = cache / r["verification"]["source_folder"]
    f = r["source"]["frames"][0]
    rgb = Image.open(folder / f"video-{f}.png").convert("RGB")
    seg = np.asarray(Image.open(folder / f"segmentations-{f}.png")).squeeze()
    y, x = np.where(seg == r["source"]["instance"] + 1)
    x0, x1, y0, y1 = x.min(), x.max() + 1, y.min(), y.max() + 1
    s = 3
    big = rgb.resize((128 * s, 128 * s), Image.Resampling.BICUBIC)
    ImageDraw.Draw(big).rectangle([x0 * s - 3, y0 * s - 3, x1 * s + 3, y1 * s + 3], outline=(255, 0, 0), width=3)
    pad = max(x1 - x0, y1 - y0) * 0.35 + 2
    crop = rgb.crop((max(0, x0 - pad), max(0, y0 - pad), min(128, x1 + pad), min(128, y1 + pad)))
    return png(big), png(crop.resize((256, 256), Image.Resampling.BICUBIC))


def main():
    import modal
    p = argparse.ArgumentParser()
    p.add_argument("set")
    p.add_argument("--batch", type=int, default=24)
    a = p.parse_args()
    d = HERE / "items" / a.set
    split = a.set.split("_")[0]
    cache = HERE / "cache" / split
    records = [json.loads(l) for l in (d / "pairs.jsonl").read_text().splitlines() if l]
    manifest = sha((d / "pairs.jsonl").read_bytes())

    names_path = d / "names.json"
    names = json.loads(names_path.read_text()) if names_path.exists() else {}
    todo = {}
    for r in records:
        if r["source"]["asset"] not in names and r["source"]["asset"] not in todo:
            boxed, crop = name_inputs(r, cache)
            todo[r["source"]["asset"]] = dict(asset=r["source"]["asset"], boxed_png=boxed, crop_png=crop)
    if todo:
        from modal_names import app as napp, name_assets
        t = time.monotonic()
        with modal.enable_output(), napp.run():
            names.update(name_assets.remote(list(todo.values())))
        print(f"named {len(todo)} assets in {time.monotonic() - t:.0f}s", flush=True)
        names_path.write_text(json.dumps(names, indent=1, sort_keys=True) + "\n")

    from modal_eval24_transfer import app, run_eval24_grounder_v2  # frozen idea7 grounder, read-only
    run = d / "predictions"
    run.mkdir(exist_ok=True)
    with modal.enable_output(), app.run():
        for start in range(0, len(records), a.batch):
            path = run / f"batch-{start:04d}.json"
            if path.exists():
                assert json.loads(path.read_text())["manifest"] == manifest
                continue
            chunk = records[start:start + a.batch]
            items = []
            for k, r in enumerate(chunk, start):
                ims = [(d / v["image"]).read_bytes() for v in r["views"]]
                assert [sha(b) for b in ims] == [v["sha256"] for v in r["views"]]
                items.append(dict(id=f"item-{k:04d}", target=names[r["source"]["asset"]], img1_bytes=ims[0], img2_bytes=ims[1]))
            t = time.monotonic()
            res = run_eval24_grounder_v2.remote(items, [])
            out = {}
            for key, var in VARIANTS.items():
                pred = res["v2_variants"][var]
                assert set(pred) == {it["id"] for it in items}
                out[key] = [dict(pred[it["id"]], id=r["id"], target_phrase=it["target"]) for it, r in zip(items, chunk)]
            (run / f"tracks-{start:04d}.png").write_bytes(res["audit_v2_png"])
            payload = dict(manifest=manifest, app_id=app.app_id, worker_seconds=res["elapsed_seconds"],
                           request_seconds=time.monotonic() - t, variants=out)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload) + "\n")
            tmp.replace(path)
            print(f"saved {path.name}: worker {res['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
