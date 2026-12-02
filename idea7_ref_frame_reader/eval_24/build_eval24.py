"""Stream untouched Kubric MOVi-D/E test shards and build the balanced 24-pair `eval_24` dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

EVAL_READER_DIR = Path(__file__).resolve().parent
READER_ROOT = EVAL_READER_DIR.parent
if str(READER_ROOT) not in sys.path:
    sys.path.insert(0, str(READER_ROOT))

import fetch_movi  # Reuse the clean TF-free shard extractor from idea7_ref_frame_reader
from config import DISCOVERY_PILOT_DIR, EVAL24_DIR, IMAGE_EPS, SCENE_EPS, classify_pair_type


def direction(delta: float, eps: float) -> str:
    return "right" if delta > eps else "left" if delta < -eps else "still"


def as_list(arr: Any) -> Any:
    return np.asarray(arr, dtype=np.float64).round(8).tolist()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def no_sci_notation(vals: Any) -> bool:
    s = str(np.round(vals, 5).tolist()).lower()
    return "e-" not in s and "e+" not in s


def extract_scene_candidates(folder: Path) -> dict[tuple[str, str, str], tuple[float, dict[str, Any]]]:
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    names: list[str] = meta["instances/asset_id"]
    n_obj = len(names)
    if n_obj == 0:
        return {}

    world = np.array(meta["instances/positions"], dtype=np.float64).reshape(n_obj, 24, 3)
    uv = np.array(meta["instances/image_positions"], dtype=np.float64).reshape(n_obj, 24, 2)
    origin = np.array(meta["camera/positions"], dtype=np.float64).reshape(24, 3)
    quat = np.array(meta["camera/quaternions"], dtype=np.float64).reshape(24, 4)

    basis = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix() @ np.diag([1.0, -1.0, -1.0])
    xyz = np.einsum("fki,ofk->ofi", basis, world - origin)
    focal = meta["camera/focal_length"][0] / meta["camera/sensor_width"][0]
    reproj = 0.5 + focal * xyz[:, :, :2] / xyz[:, :, 2:]
    if np.max(np.abs(reproj - uv)) > 1e-4:
        raise ValueError(f"{folder} projection disagrees with source")

    frames = list(range(24))
    visible: dict[tuple[int, int], tuple[int, np.ndarray]] = {}
    name_counts = Counter(names)

    for f in frames:
        mask = np.array(Image.open(folder / f"segmentations-{f}.png")).squeeze()
        for o in range(n_obj):
            if name_counts[names[o]] != 1:
                continue
            if not (0.05 < uv[o, f].min() and uv[o, f].max() < 0.95):
                continue
            y, x = np.where(mask == o + 1)
            if len(x) < 75:
                continue
            center = np.array([(x.mean() + 0.5) / 128.0, (y.mean() + 0.5) / 128.0], dtype=np.float64)
            if np.linalg.norm(center - uv[o, f]) < 0.075:
                visible[(o, f)] = (int(len(x)), center)

    best: dict[tuple[str, str, str], tuple[float, dict[str, Any]]] = {}
    for (o, a), (area1, c1) in visible.items():
        for b in range(a + 8, 24):
            if (o, b) not in visible:
                continue
            area2, c2 = visible[(o, b)]
            dx_img = float(uv[o, b, 0] - uv[o, a, 0])
            dy_img = float(uv[o, b, 1] - uv[o, a, 1])
            dx_mask = float(c2[0] - c1[0])

            # Check image horizontal margin
            if abs(dx_img) >= 0.04:
                if direction(dx_mask, 0.025) != direction(dx_img, IMAGE_EPS):
                    continue
                im = direction(dx_img, IMAGE_EPS)
            elif abs(dx_img) <= 0.010 and abs(dx_mask) <= 0.015:
                # Smooth tracking / genuine horizontal stillness check across [a, b]
                u_excursion = float(np.max(np.abs(uv[o, a : b + 1, 0] - uv[o, a, 0])))
                if u_excursion > 0.035:
                    continue
                im = "still"
            else:
                continue

            track_world = world[o, a : b + 1] - world[o, a]
            track_cam1 = track_world @ basis[a]  # Columns of basis[a]: (+x right, +y down, +z forward)
            dx_world = float(track_cam1[-1, 0])
            yz_disp = float(np.linalg.norm(track_cam1[-1, 1:]))
            max_exc_3d = float(np.max(np.linalg.norm(track_world, axis=1)))
            max_exc_x = float(np.max(np.abs(track_cam1[:, 0])))

            R = basis[b].T @ basis[a]
            t = basis[b].T @ (origin[a] - origin[b])
            cam_shift = float(np.linalg.norm(t))
            cam_turn = float(Rotation.from_matrix(R).magnitude())

            static_cam = cam_shift < 1e-5 and cam_turn < 1e-5
            moving_cam = cam_shift > 0.15 or cam_turn > np.deg2rad(3.0)
            if not (static_cam or moving_cam):
                continue

            # Determine scene label & physical regime with strict margins
            if max_exc_3d <= 0.015:
                # 3D stationary target
                if not moving_cam:
                    continue
                sc = "still"
                regime = "camera_only"
                if im == "still":
                    # Require clear vertical/depth visual change so views 1 and 2 are visibly distinct
                    rel_area_change = abs(area2 - area1) / max(area1, area2)
                    if abs(dy_img) < 0.035 and rel_area_change < 0.15:
                        continue
            elif abs(dx_world) >= 0.12:
                # Clear horizontal 3D target motion
                sc = direction(dx_world, SCENE_EPS)
                regime = "object_only" if static_cam else "both"
            elif max_exc_x <= 0.015 and yz_disp >= 0.15 and im == "still":
                # Pure vertical/depth 3D target motion with zero horizontal shift in both frames
                rel_area_change = abs(area2 - area1) / max(area1, area2)
                if abs(dy_img) < 0.035 and rel_area_change < 0.15:
                    continue
                sc = "still"
                regime = "object_only" if static_cam else "both"
            else:
                continue

            # Check scientific-notation freedom for rounded prompt coordinates
            ux_pair = [float(reproj[o, a, 0]), float(reproj[o, b, 0])]
            p1_local = xyz[o, a]
            p2_local = xyz[o, b]
            sx_pair = [float(p1_local[0]), float((R.T @ (p2_local - t))[0])]
            if not (no_sci_notation(ux_pair) and no_sci_notation(sx_pair)):
                continue

            # Quality score maximizing visibility + clear non-zero axis motion + minimal residual drift on still axes
            min_vis = min(area1, area2) ** 0.5
            if im != "still":
                quality = min_vis + 25.0 * min(abs(dx_img), 0.25)
                if sc != "still":
                    quality += 10.0 * min(abs(dx_world), 0.40)
            else:
                active_mag = abs(dx_world) if sc != "still" else max(yz_disp, cam_shift * 0.25)
                u_exc = float(np.max(np.abs(uv[o, a : b + 1, 0] - uv[o, a, 0])))
                quality = min_vis + 25.0 * min(active_mag, 0.30) - 150.0 * abs(dx_img) - 40.0 * u_exc

            cell = (regime, im, sc)
            if cell in best and best[cell][0] >= quality:
                continue

            best[cell] = (
                float(quality),
                {
                    "version": "1.0",
                    "target": names[o].replace("_", " "),
                    "scene_frame": "fixed_view1_opencv",
                    "views": [],
                    "object": {
                        "uv": as_list(reproj[o, [a, b]]),
                        "xyz_camera": as_list(xyz[o, [a, b]]),
                    },
                    "camera": {"R_21": as_list(R), "t_21": as_list(t)},
                    "gold": {"image": im, "scene": sc, "regime": regime},
                    "source": {
                        "dataset": "MOVi-" + folder.name[0].upper(),
                        "split": "test",
                        "scene": meta["metadata/video_name"][0],
                        "asset": names[o],
                        "instance": o,
                        "frames": [a, b],
                        "shard": meta["url"],
                        "record_offset": meta["offset"],
                        "record_sha256": meta["record_sha256"],
                    },
                    "verification": {
                        "source_du": float(dx_img),
                        "world_dx": float(dx_world),
                        "mask_du": float(dx_mask),
                        "mask_pixels": [area1, area2],
                        "max_world_excursion": max_exc_3d,
                    },
                },
            )
    return best


def solve_assignment(
    grouped: dict[str, dict[tuple[str, str, str], tuple[float, dict[str, Any], Path]]]
) -> tuple[list[tuple[str, str, str]], list[str], np.ndarray, np.ndarray] | None:
    scenes = sorted(grouped)
    if len(scenes) < 24:
        return None
    pool = [grouped[k] for k in scenes]

    # Try exact preferred second (still, still) regime in priority order
    for second_still_regime in ("object_only", "both", "camera_only"):
        slots: list[tuple[str, str, str]] = [
            # Type 1: Stationary object, moving camera (6 pairs)
            *[("camera_only", "left", "still")] * 3,
            *[("camera_only", "right", "still")] * 3,
            # Type 2: Camera follows moving object (6 pairs)
            *[("both", "still", "left")] * 3,
            *[("both", "still", "right")] * 3,
            # Type 3: Opposite directions (6 pairs)
            *[("both", "left", "right")] * 3,
            *[("both", "right", "left")] * 3,
            # Type 4: Agreement (6 pairs = 2 L/L + 2 R/R + 2 S/S)
            ("object_only", "left", "left"),
            ("both", "left", "left"),
            ("object_only", "right", "right"),
            ("both", "right", "right"),
            ("camera_only", "still", "still"),
            (second_still_regime, "still", "still"),
        ]
        scores = np.array([[entry[s][0] if s in entry else -1e6 for entry in pool] for s in slots], dtype=np.float64)
        rows, cols = linear_sum_assignment(scores, maximize=True)
        if len(rows) == len(slots) and float(np.min(scores[rows, cols])) > -1e5:
            return slots, scenes, rows, cols
    return None


def render_contact_sheet(
    selected: list[tuple[dict[str, Any], Path]],
    sheet_path: Path,
) -> None:
    """Render a 4x6 visual audit grid (View 1 | View 2 with red target mask outline) for human target-name inspection."""
    tile_w, tile_h = 280, 165
    cols_grid, rows_grid = 4, 6
    canvas = Image.new("RGB", (cols_grid * tile_w, rows_grid * tile_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    for idx, (rec, folder) in enumerate(selected):
        gx, gy = idx % cols_grid, idx // cols_grid
        ox, oy = gx * tile_w, gy * tile_h
        inst = rec["source"]["instance"]
        f1, f2 = rec["source"]["frames"]

        for vi, f in enumerate((f1, f2)):
            rgb = np.array(Image.open(folder / f"video-{f}.png").convert("RGB"), dtype=np.uint8)
            msk = np.array(Image.open(folder / f"segmentations-{f}.png")).squeeze() == (inst + 1)
            # Draw bright green boundary around target mask so we identify the exact object unambiguously
            eroded = (
                msk
                & np.roll(msk, 1, 0)
                & np.roll(msk, -1, 0)
                & np.roll(msk, 1, 1)
                & np.roll(msk, -1, 1)
            )
            border = msk & (~eroded)
            rgb[border] = [0, 255, 90]
            im_pil = Image.fromarray(rgb)
            canvas.paste(im_pil, (ox + 8 + vi * 134, oy + 32))

        header1 = f"#{idx+1} {rec['id']} ({rec['gold']['image']},{rec['gold']['scene']})"
        header2 = f"asset: {rec['source']['asset'][:34]}"
        draw.text((ox + 8, oy + 4), header1, fill=(255, 235, 140))
        draw.text((ox + 8, oy + 17), header2, fill=(200, 215, 255))

    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(sheet_path)


def build_eval24(
    cache_dir: Path,
    out_dir: Path,
    sheet_path: Path | None = None,
    d_max_shards: int = 6,
    e_max_shards: int = 24,
) -> None:
    disc_records = [
        json.loads(s)
        for s in (DISCOVERY_PILOT_DIR / "pairs.jsonl").read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]
    excluded_scenes = {r["source"]["scene"] for r in disc_records}

    # Fetch initial untouched shards: MOVi-D shard 1..3, MOVi-E shard 4..12
    d_end = 3
    e_end = 12
    fetch_movi.fetch(cache_dir, "d", 1, d_end)
    fetch_movi.fetch(cache_dir, "e", 4, e_end)

    parsed_folders: set[Path] = set()
    grouped: dict[str, dict[tuple[str, str, str], tuple[float, dict[str, Any], Path]]] = {}

    def _ingest_new_folders() -> None:
        for folder in sorted(cache_dir.glob("[de]-???-??")):
            if folder in parsed_folders:
                continue
            shard_idx = int(folder.name.split("-")[1])
            if (folder.name.startswith("d-") and shard_idx < 1) or (folder.name.startswith("e-") and shard_idx < 4):
                continue
            parsed_folders.add(folder)
            cands = extract_scene_candidates(folder)
            for cell, (q_score, rec) in cands.items():
                sc_id = rec["source"]["scene"]
                if sc_id in excluded_scenes:
                    continue
                grp = grouped.setdefault(sc_id, {})
                if cell not in grp or q_score > grp[cell][0]:
                    grp[cell] = (q_score, rec, folder)

    _ingest_new_folders()
    solved = solve_assignment(grouped)

    while solved is None and (e_end < 4 + e_max_shards or d_end < 1 + d_max_shards):
        cell_avail = Counter(s for entry in grouped.values() for s in entry)
        print(f"Expanding shard scan (current cell availability: {dict(cell_avail)})...", flush=True)
        if e_end < 4 + e_max_shards:
            fetch_movi.fetch(cache_dir, "e", e_end, min(e_end + 4, 64))
            e_end = min(e_end + 4, 64)
        if d_end < 1 + d_max_shards:
            fetch_movi.fetch(cache_dir, "d", d_end, min(d_end + 2, 64))
            d_end = min(d_end + 2, 64)
        _ingest_new_folders()
        solved = solve_assignment(grouped)

    if solved is None:
        cell_avail = Counter(s for entry in grouped.values() for s in entry)
        raise RuntimeError(f"Could not fill all 24 slots after shard scan. Available: {dict(cell_avail)}")

    slots, scenes, rows, cols = solved
    pool = [grouped[k] for k in scenes]

    # Load both pilot aliases (read-only) and eval_24 aliases
    pilot_aliases_path = READER_ROOT / "target_names.json"
    eval_aliases_path = EVAL_READER_DIR / "target_names.json"
    aliases: dict[str, str] = {}
    if pilot_aliases_path.exists():
        aliases.update(json.loads(pilot_aliases_path.read_text(encoding="utf-8")))
    if eval_aliases_path.exists():
        aliases.update(json.loads(eval_aliases_path.read_text(encoding="utf-8")))

    img_dir = out_dir / "images"
    if img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    selected_with_folders: list[tuple[dict[str, Any], Path]] = []
    pair_types_meta: dict[str, Any] = {}

    for row, col in sorted(zip(rows, cols), key=lambda rc: int(scenes[rc[1]])):
        _, r_proto, folder = pool[col][slots[row]]
        r = json.loads(json.dumps(r_proto))
        r["id"] = f"movi-{folder.name[0]}-{r['source']['scene']}"
        r["target"] = aliases.get(r["source"]["asset"], r["target"])
        for i, f in enumerate(r["source"]["frames"], 1):
            dest = img_dir / f"{r['id']}-{i}.png"
            shutil.copyfile(folder / f"video-{f}.png", dest)
            r["views"].append({"image": "images/" + dest.name, "size": [128, 128], "sha256": sha256_file(dest)})
        records.append(r)
        selected_with_folders.append((r, folder))
        pair_types_meta[r["id"]] = {
            "pair_type": classify_pair_type(r["gold"]),
            "regime": r["gold"]["regime"],
            "gold_image": r["gold"]["image"],
            "gold_scene": r["gold"]["scene"],
            "asset": r["source"]["asset"],
            "target": r["target"],
        }

    (out_dir / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    (out_dir / "pair_types.json").write_text(json.dumps(pair_types_meta, indent=2) + "\n", encoding="utf-8")

    if sheet_path is not None:
        render_contact_sheet(selected_with_folders, sheet_path)

    print(f"Built {len(records)} verified pairs in {out_dir}")
    for r in records:
        pt = classify_pair_type(r["gold"])
        v = r["verification"]
        print(
            f"  {r['id']:12s} | {pt:32s} | regime={r['gold']['regime']:11s} | "
            f"gold=({r['gold']['image']:5s},{r['gold']['scene']:5s}) | "
            f"du={v['source_du']:+.5f} (mask={v['mask_du']:+.5f}) | dx={v['world_dx']:+.5f} | "
            f"px={v['mask_pixels']} | asset={r['source']['asset']}"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("/tmp/idea7-movi-eval24"))
    p.add_argument("--out", type=Path, default=EVAL24_DIR)
    p.add_argument("--sheet", type=Path, default=None)
    args = p.parse_args()
    build_eval24(args.cache, args.out, args.sheet)
