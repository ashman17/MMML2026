"""Stage 1: pick scenes (seeded, before looking at any content) and fetch light metadata + instance maps.

Scene pool: Hypersim scenes whose camera uses the standard 60-degree pinhole (no tilt-shift) and have
public-release cam_00 frames. 60 scenes are drawn with a fixed seed and split by scene into calibration
(24) and test (36) BEFORE any per-frame content is read.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from hypersim_remote import RemoteScene, append_ledger  # noqa: E402

META = ROOT / "data" / "hypersim_meta"
RAW = ROOT / "data" / "hypersim"
SEED = 20261129
N_SCENES, N_CALIB = 60, 24
FRAME_STRIDE = 5
STD_M = np.array([0.5773502886169104, 0, 0, 0, 0.4330127164626828, 0, 0, 0, -1.0])


def select_scenes() -> dict:
    cam = pd.read_csv(META / "metadata_camera_parameters.csv")
    M = cam[[f"M_cam_from_uv_{i}{j}" for i in range(3) for j in range(3)]].values
    std = set(cam.scene_name[np.all(np.abs(M - STD_M) < 1e-6, axis=1)])
    split = pd.read_csv(META / "metadata_images_split_scene_v1.csv")
    pub = split[(split.included_in_public_release) & (split.camera_name == "cam_00")]
    frames = pub.groupby("scene_name").frame_id.apply(lambda s: sorted(int(x) for x in s)).to_dict()
    pool = sorted(s for s in std if s in frames and len(frames[s]) >= 60)
    rng = np.random.default_rng(SEED)
    chosen = list(rng.choice(pool, size=N_SCENES, replace=False))
    return {
        "seed": SEED,
        "pool_size": len(pool),
        "calib": sorted(chosen[:N_CALIB]),
        "test": sorted(chosen[N_CALIB:]),
        "frames": {s: frames[s] for s in chosen},
    }


def members(scene: str, frame_ids: list[int]) -> list[str]:
    d = f"{scene}/_detail"
    out = [
        f"{d}/metadata_scene.csv",
        f"{d}/cam_00/camera_keyframe_frame_indices.hdf5",
        f"{d}/cam_00/camera_keyframe_orientations.hdf5",
        f"{d}/cam_00/camera_keyframe_positions.hdf5",
    ] + [f"{d}/mesh/metadata_semantic_instance_bounding_box_object_aligned_2d_{k}.hdf5" for k in ("positions", "extents", "orientations")]
    g = f"{scene}/images/scene_cam_00_geometry_hdf5"
    for f in frame_ids[::FRAME_STRIDE]:
        out += [f"{g}/frame.{f:04d}.semantic_instance.hdf5", f"{g}/frame.{f:04d}.semantic.hdf5"]
    return out


def main() -> None:
    sel_path = ROOT / "cohort" / "scene_selection.json"
    if sel_path.exists():
        sel = json.loads(sel_path.read_text())
    else:
        sel = select_scenes()
        sel_path.write_text(json.dumps(sel, indent=1))
    for wave, seed_off, n_new in (("wave2", 1, 80), ("wave3", 2, None)):
        if f"--{wave}" not in sys.argv or wave in sel:
            continue
        # Wave 1 left cross-view slots unfilled (cross-view pairs with >=15% overlap are rare), so draw
        # more scenes from the remaining pool with a new seed; same 40/60 calib/test split rule.
        # wave3 (after the recognizability audit removed objects) takes ALL remaining standard scenes.
        cam = pd.read_csv(META / "metadata_camera_parameters.csv")
        M = cam[[f"M_cam_from_uv_{i}{j}" for i in range(3) for j in range(3)]].values
        std = set(cam.scene_name[np.all(np.abs(M - STD_M) < 1e-6, axis=1)])
        split = pd.read_csv(META / "metadata_images_split_scene_v1.csv")
        pub = split[(split.included_in_public_release) & (split.camera_name == "cam_00")]
        frames = pub.groupby("scene_name").frame_id.apply(lambda s: sorted(int(x) for x in s)).to_dict()
        used = set(sel["calib"]) | set(sel["test"])
        pool = sorted(s for s in std if s in frames and len(frames[s]) >= 60 and s not in used)
        rng = np.random.default_rng(SEED + seed_off)
        new = list(rng.choice(pool, size=n_new or len(pool), replace=False))
        n_cal = round(0.4 * len(new))
        sel[wave] = {"seed": SEED + seed_off, "pool_size": len(pool), "calib": sorted(new[:n_cal]), "test": sorted(new[n_cal:])}
        sel["calib"] = sorted(sel["calib"] + sel[wave]["calib"])
        sel["test"] = sorted(sel["test"] + sel[wave]["test"])
        sel["frames"].update({s: frames[s] for s in new})
        sel_path.write_text(json.dumps(sel, indent=1))
    RAW.mkdir(parents=True, exist_ok=True)
    ledger = ROOT / "data" / "fetch_ledger.jsonl"

    def job(scene: str):
        try:
            rs = RemoteScene(scene)
            rows = rs.fetch(members(scene, sel["frames"][scene]), RAW)
            append_ledger(ledger, scene, rows)
            return scene, rs.raw.n_bytes, sum(r.get("missing", False) for r in rows)
        except Exception as e:  # keep going; report
            return scene, -1, repr(e)

    with ThreadPoolExecutor(8) as ex:
        for scene, nb, miss in ex.map(job, sel["calib"] + sel["test"]):
            print(scene, f"{nb/1e6:.1f}MB" if nb >= 0 else "FAILED", "missing:", miss, flush=True)


if __name__ == "__main__":
    main()
