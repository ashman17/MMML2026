"""Fit one horizontal focal calibration factor from fresh static-camera RGB pairs."""
import json
from pathlib import Path
import sys
import time

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from idea7_ref_frame_grounder.modal_movi_grounder import cache_vol, image

app = modal.App("mmml-idea8-focal-calibration")


@app.function(image=image, gpu="L40S", cpu=2, memory=16384, timeout=300,
              retries=0, max_containers=1, scaledown_window=15, volumes={"/cache": cache_vol})
def predict_focals(rgb_pairs, compare_modes=False):
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from idea7_ref_frame_grounder.modal_movi_grounder import (
        VGGT_REPO, VGGT_REV, VGGT_SIZE, _pad_square_pil,
    )

    sys.path.insert(0, "/opt/vggt")
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    t0 = time.monotonic()
    snapshot = Path(f"/cache/hf_cache/hub/models--facebook--VGGT-1B/snapshots/{VGGT_REV}/model.safetensors")
    weights = str(snapshot) if snapshot.exists() else hf_hub_download(
        VGGT_REPO, "model.safetensors", revision=VGGT_REV)
    model = VGGT().eval()
    model.load_state_dict(load_file(weights))
    model.to("cuda")
    focals = {"joint": [], "solo": [], "duplicate": []}

    def focal_widths(inputs):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(inputs)
        _, K = pose_encoding_to_extri_intri(out["pose_enc"].float(), (VGGT_SIZE, VGGT_SIZE))
        return (K[0, :, 0, 0].detach().float().cpu().numpy() / VGGT_SIZE).tolist()

    for pair in rgb_pairs:
        arr = np.stack([np.asarray(_pad_square_pil(data, VGGT_SIZE)[0]) for data in pair])
        inputs = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).to("cuda").float() / 255
        focals["joint"].append(focal_widths(inputs))
        if compare_modes:
            frames = [inputs[:, i:i+1] for i in range(2)]
            focals["solo"].append([focal_widths(frame)[0] for frame in frames])
            focals["duplicate"].append([
                focal_widths(frame.repeat(1, 2, 1, 1, 1))[i] for i, frame in enumerate(frames)
            ])
    return focals, time.monotonic() - t0


def freeze_calibration():
    import numpy as np
    from cohort import CACHE, FRESH_SHARDS, read_rows, scene_data, sha, write_json
    pilot = ROOT / "idea7_ref_frame_pilot"
    all_existing = (
        scene_data("diagnosis")[1] + scene_data("holdout")[1]
        + read_rows(pilot / "pairs.jsonl") + read_rows(pilot / "eval_24" / "pairs.jsonl")
    )
    taken = {row["source"]["scene"] for row in all_existing}
    taken_images = {view["sha256"] for row in all_existing for view in row["views"]}
    # Fixed source order and frame indices. Camera positions and rotations determine eligibility.
    folders = sorted(FRESH_SHARDS.glob("d-00[3-7]-??")) + sorted(CACHE.glob("d-???-??"))
    rows = []
    rgb = []
    for folder in folders:
        meta = json.loads((folder / "meta.json").read_text())
        scene = meta["metadata/video_name"][0]
        if scene in taken:
            continue
        positions = np.asarray(meta["camera/positions"]).reshape(24, 3)
        orientations = np.asarray(meta["camera/quaternions"]).reshape(24, 4)
        a, b = 8, 16
        if np.linalg.norm(positions[a] - positions[b]) > 1e-5:
            continue
        if min(np.linalg.norm(orientations[a] - orientations[b]),
               np.linalg.norm(orientations[a] + orientations[b])) > 1e-5:
            continue
        pair = [(folder / f"video-{f}.png").read_bytes() for f in (a, b)]
        hashes = [sha(image) for image in pair]
        if any(h in taken_images for h in hashes):
            continue
        focal = meta["camera/focal_length"][0] / meta["camera/sensor_width"][0]
        rows.append(dict(scene=scene, record_sha256=meta["record_sha256"], frames=[a, b],
                         shard=meta["url"], source_folder=folder.name, rgb_hashes=hashes,
                         focal_widths=focal))
        rgb.append(pair)
        taken.add(scene)
        taken_images.update(hashes)
        if len(rows) == 12:
            break
    assert len(rows) == 12, f"Fewer than 12 clean static-camera calibration scenes: {len(rows)}"
    path = HERE / "results" / "focal_calibration_manifest.json"
    if path.exists():
        assert json.loads(path.read_text()) == rows
    else:
        write_json(path, rows)
    return rows, rgb


def compare_modes_on_static():
    import numpy as np
    from cohort import scene_data, sha, write_json

    base, rows = scene_data("diagnosis")
    static = [row for row in rows if not row["verification"]["camera_moving"]]
    rgb = []
    for row in static:
        pair = [(base / view["image"]).read_bytes() for view in row["views"]]
        assert [sha(data) for data in pair] == [view["sha256"] for view in row["views"]]
        rgb.append(pair)
    with modal.enable_output(), app.run():
        start = time.monotonic()
        outputs, worker_seconds = predict_focals.remote(rgb, True)
        request_seconds = time.monotonic() - start
        app_id = app.app_id
    truth = np.array([r["verification"]["focal_widths"] for r in static])[:, None]
    ratios = {}
    for mode, values in outputs.items():
        focal = np.asarray(values)
        assert focal.shape == (len(static), 2) and np.isfinite(focal).all() and (focal > 0).all()
        ratio = focal / truth
        ratios[mode] = dict(median=float(np.median(ratio)),
                            iqr=np.quantile(ratio, [.25, .75]).tolist(),
                            over=int((ratio > 1).sum()))
    write_json(HERE / "results" / "focal_modes.json",
               dict(n=len(static), app_id=app_id, worker_seconds=worker_seconds,
                    request_seconds=request_seconds, ids=[row["id"] for row in static],
                    ratios=ratios, outputs=outputs))
    print(json.dumps(ratios, indent=2))


def main():
    import argparse
    import numpy as np
    from cohort import sha, write_json

    parser = argparse.ArgumentParser()
    option = parser.add_mutually_exclusive_group()
    option.add_argument("--freeze-only", action="store_true")
    option.add_argument("--compare-modes", action="store_true")
    args = parser.parse_args()
    if args.compare_modes:
        compare_modes_on_static()
        return
    rows, rgb = freeze_calibration()
    if args.freeze_only:
        print(f"Froze {len(rows)} focal-only calibration scenes")
        return
    manifest = HERE / "results" / "focal_calibration_manifest.json"
    output = HERE / "results" / "focal_calibration.json"
    if output.exists():
        assert json.loads(output.read_text())["manifest"] == sha(manifest.read_bytes())
        return
    with modal.enable_output(), app.run():
        start = time.monotonic()
        outputs, worker_seconds = predict_focals.remote(rgb)
        focals = outputs["joint"]
        request_seconds = time.monotonic() - start
        app_id = app.app_id
    predicted = np.asarray(focals)
    assert predicted.shape == (12, 2) and np.isfinite(predicted).all() and (predicted > 0).all()
    factors = [row["focal_widths"] / np.sqrt(a*b) for (a, b), row in zip(predicted, rows)]
    fit = dict(manifest=sha(manifest.read_bytes()), n=len(rows), app_id=app_id,
               worker_seconds=worker_seconds, request_seconds=request_seconds,
               predicted_focals=focals, factor=float(np.median(factors)),
               factor_iqr=np.quantile(factors, [.25, .75]).tolist())
    write_json(output, fit)
    print(f"Focal z-free calibration factor {fit['factor']:.5f}", flush=True)


if __name__ == "__main__":
    main()
