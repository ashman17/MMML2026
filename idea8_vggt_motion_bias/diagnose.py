"""Score counterfactuals on the archived MOVi cohort using offline annotations."""
import argparse
import csv
import json
from collections import Counter

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial.transform import Rotation

from cohort import AUDIT, HERE, scene_data, write_json
from motion_features import at, candidates, fixed_delta, lift, project_samples

MIN_CORE = 20


def predictions(split):
    paths = sorted((HERE / "runs" / split).glob("batch-*.json"))
    reports = [json.loads(path.read_text()) for path in paths]
    rows = {k: v for report in reports for k, v in report["predictions"].items()}
    assert len(rows) == sum(len(report["predictions"]) for report in reports)
    return rows, reports


def archived_scores():
    with (AUDIT / "results" / "per_pair.csv").open() as file:
        rows = [r for r in csv.DictReader(file) if r["cohort"] == "fresh" and r["arm"] == "v2"]
    return {row["id"]: row for row in rows}


def score_2d_and_direction(rows, field, still_eps=.05):
    confusion = Counter()
    flags = {}
    for row in rows:
        dx = row[field]
        actual = row["gold_scene"]
        predicted = direction(dx, still_eps)
        confusion[actual, predicted] += 1
        flags[row["id"]] = (predicted, direction(row["image_du"], .02) == row["gold_image"])
    still_right = confusion["still", "still"]
    still_total = sum(confusion["still", choice] for choice in ("still", "left", "right"))
    still_calls = sum(confusion[choice, "still"] for choice in ("still", "left", "right"))
    return dict(
        pairs=sum(p == row["gold_scene"] and im for row in rows for p, im in [flags[row["id"]]]),
        image=sum(im for _, im in flags.values()),
        scene=sum(confusion[choice, choice] for choice in ("still", "left", "right")),
        still_right=still_right, still_total=still_total, still_calls=still_calls,
        still_precision=still_right / still_calls if still_calls else None,
        still_recall=still_right / still_total if still_total else None,
        false_still=still_calls - still_right,
        wrong_sign=sum(row[field] * row["truth"] < 0 for row in rows if row["gold_scene"] != "still"),
        confusion={actual: {p: confusion[actual, p] for p in ("left", "right", "still")}
                   for actual in ("left", "right", "still")},
        false_still_ids=[r["id"] for r in rows if r["gold_scene"] != "still" and flags[r["id"]][0] == "still"],
        still_lost_ids=[r["id"] for r in rows if r["gold_scene"] == "still" and flags[r["id"]][0] != "still"],
    )


def direction(dx, eps):
    if abs(dx) <= eps:
        return "still"
    return "right" if dx > 0 else "left"


def common_row(row, pred, estimates):
    truth = fixed_delta(np.asarray(row["object"]["xyz_camera"]), row["camera"])
    return dict(
        id=row["id"], gold_scene=row["gold"]["scene"], gold_image=row["gold"]["image"],
        truth=truth,
        static=not row["verification"]["camera_moving"],
        turn=row["verification"]["rotation_deg"],
        band=("still", "small", "moderate", "large")[np.searchsorted([.05, .20, .50], abs(truth))],
        lift=pred["diagnostics"]["lift_source"], **estimates,
    )


def resize_nearest(maps, shape):
    rows = ((np.arange(shape[0]) + .5) * maps.shape[1] / shape[0]).astype(int)
    cols = ((np.arange(shape[1]) + .5) * maps.shape[2] / shape[1]).astype(int)
    return maps[:, rows[:, None], cols]


def finite_points(z, K, px):
    points = project_samples(z, K, px)
    return points[np.isfinite(points).all(axis=1)]


def displacement(points, camera):
    if min(map(len, points)) < MIN_CORE:
        return None
    return fixed_delta(np.asarray([np.median(p, axis=0) for p in points]), camera)


def bg_gauge(depths, oracle, bg):
    aligned, disperse = [], []
    for z, truth, bg_mask in zip(depths, oracle, bg):
        valid = bg_mask & np.isfinite(z) & (z > 1e-4)
        if valid.sum() < 256:
            return None, []
        residual = np.log(truth[valid] / z[valid])
        scale = float(np.median(residual))
        aligned.append(z * np.exp(scale))
        disperse.append(float(np.median(np.abs(residual - scale))))
    return aligned, disperse


def rigid_target(points, row, truth):
    """Move visible points rigidly around the annotated instance origin in view-1 axes."""
    cam_q = truth["camera_q"][0]
    basis = Rotation.from_quat(cam_q[[1, 2, 3, 0]]).as_matrix() @ np.diag([1, -1, -1])
    obj_q = truth["object_q"]
    W1, W2 = Rotation.from_quat(obj_q[:, [1, 2, 3, 0]]).as_matrix()
    object_rot = basis.T @ W2 @ W1.T @ basis

    R = np.asarray(row["camera"]["R_21"])
    t = np.asarray(row["camera"]["t_21"])
    c1, c2_cam = np.asarray(row["object"]["xyz_camera"])
    c2 = (c2_cam - t) @ R
    second_scene = (points - c1) @ object_rot.T + c2
    actual = second_scene @ R.T + t
    height, width = truth["depth"][1].shape
    f = float(truth["focal"])
    xy = (actual[:, :2] / actual[:, 2:]) * [width * f, height * f] + [(width - 1) / 2, (height - 1) / 2]
    yx = np.rint(xy[:, ::-1]).astype(int)
    visible = (actual[:, 2] > 0) & (yx >= 0).all(axis=1) & (yx < [height, width]).all(axis=1)
    yx[:, 0] = np.clip(yx[:, 0], 0, height - 1)
    yx[:, 1] = np.clip(yx[:, 1], 0, width - 1)
    target_id = row["source"]["instance"] + 1
    visible &= at(truth["instances"][1], yx) == target_id
    z = at(truth["depth"][1], yx)
    visible &= np.abs(z - actual[:, 2]) <= np.maximum(.04, .015 * z)
    return actual, visible, xy


def diagnostic_case(row, pred, case, source_truth, archive):
    details = common_row(row, pred, candidates(case, pred))
    details["archived_dx"] = float(archive["pred_dx"])
    details["archived_aligned_dx"] = float(archive["aligned_dx"])
    details["archived_pose_dx"] = float(archive["true_pose_dx"])
    details["archived_uv_error"] = float(archive["max_uv_error"])
    details["rerun_aligned_dx"] = details["v2"] * float(archive["oracle_scale"])
    details["pose_source"] = pred["diagnostics"]["align"]["source"]

    shape = case["joint"][0].shape
    oracle = resize_nearest(source_truth["depth"], shape)
    labels = resize_nearest(source_truth["instances"], shape)
    target_id = row["source"]["instance"] + 1
    target = labels == target_id
    bg = resize_nearest(np.array([binary_erosion(m == 0, iterations=2)
                                  for m in source_truth["instances"]]), shape)
    f = float(source_truth["focal"])
    details["true_focal_widths"] = f
    details["pred_focal_widths_1"], details["pred_focal_widths_2"] = (
        float(value / shape[1]) for value in case["K"][:, 0, 0]
    )
    K = np.repeat([[[shape[1]*f, 0, (shape[1]-1)/2], [0, shape[0]*f, (shape[0]-1)/2], [0, 0, 1]]], 2, axis=0)
    details["min_iou"] = float(min((mask & gold).sum() / (mask | gold).sum()
                                   for mask, gold in zip(case["masks"], target)))
    pixels = tuple(case[key].astype(int) for key in ("first", "second"))
    oracle_rays = lift(case["joint"], K, pixels, float(case["alpha"]), float(case["med_z"]))
    details["v2_true_k_aligned_dx"] = (
        fixed_delta(oracle_rays, pred["camera"]) * float(archive["oracle_scale"])
    )
    is_flow = details["lift"].startswith("flow_matched")
    inside = [at(mask, coords) for mask, coords in zip(target, pixels)]
    clean = [coords[ok] for coords, ok in zip(pixels, inside)]
    details["target_fraction_1"], details["target_fraction_2"] = (
        float(ok.mean()) if len(ok) else 0. for ok in inside
    )
    details["background_fraction_1"], details["background_fraction_2"] = (
        float((at(grid, coords) == 0).mean()) if len(coords) else 0.
        for grid, coords in zip(labels, pixels)
    )
    # Keep the supported RAFT point pairs together when changing the depth head.
    if is_flow:
        both = inside[0] & inside[1]
        clean = [coords[both] for coords in pixels]
        details["both_target"] = float(both.mean())
    details["n_clean"] = int(min(map(len, clean)))
    camera = row["camera"]
    details["oracle_all_dx"] = displacement(
        [project_samples(z, intr, coords) for z, intr, coords in zip(oracle, K, pixels)], camera
    )
    details["oracle_clean_dx"] = displacement(
        [project_samples(z, intr, coords) for z, intr, coords in zip(oracle, K, clean)], camera
    )
    details["oracle_clean_pred_k_dx"] = displacement(
        [project_samples(z, intr, coords) for z, intr, coords in zip(oracle, case["K"], clean)], camera
    )

    for mode in ("joint", "solo", "duplicate"):
        depth, dispersion = bg_gauge(case[mode], oracle, bg)
        details[f"{mode}_bg_mad"] = max(dispersion) if dispersion else None
        details[f"{mode}_oracle_scale_dx"] = None
        details[f"{mode}_true_k_dx"] = None
        if depth is not None and details["n_clean"] >= MIN_CORE:
            for i, (z, exact, coords) in enumerate(zip(depth, oracle, clean), 1):
                details[f"{mode}_relative_target_z_{i}"] = float(np.median(at(z, coords) / at(exact, coords)))
            for suffix, intrs in (("oracle_scale", case["K"]), ("true_k", K)):
                details[f"{mode}_{suffix}_dx"] = displacement(
                    [finite_points(z, intr, coords)
                     for z, intr, coords in zip(depth, intrs, clean)], camera
                )

    details.update(rigid_dx=None, raft_visible_dx=None, rigid_n=0, raft_px_error=None)
    # Reproject the same original source pixels and check target ID and z-buffer visibility.
    source_pixels = pixels[0][inside[0]]
    source_points = project_samples(oracle[0], K[0], source_pixels)
    actual, visible, true_xy = rigid_target(source_points, row, source_truth)
    details["rigid_n"] = int(visible.sum())
    native_yx = ((source_pixels[visible] + .5) * source_truth["depth"].shape[1]
                 / shape[0]).astype(int)
    details["rigid_native_n"] = len(np.unique(native_yx, axis=0))
    if visible.sum() >= MIN_CORE and details["rigid_native_n"] >= 8:
        details["rigid_dx"] = displacement((source_points[visible], actual[visible]), camera)
        src_scene = source_points[visible]
        R, t = np.asarray(camera["R_21"]), np.asarray(camera["t_21"])
        details["rigid_material_dx"] = float(np.median(((actual[visible] - t) @ R - src_scene)[:, 0]))
        if is_flow:
            dest_pixels = pixels[1][inside[0]][visible]
            raft_points = project_samples(oracle[1], K[1], dest_pixels)
            details["raft_visible_dx"] = displacement((source_points[visible], raft_points), camera)
            raft_xy = (dest_pixels[:, ::-1] + .5) * source_truth["depth"].shape[-1] / shape[1] - .5
            details["raft_px_error"] = float(np.median(np.linalg.norm(raft_xy - true_xy[visible], axis=1)))
            details["raft_visible_background"] = float((at(labels[1], dest_pixels) == 0).mean())
            details["raft_visible_off_instance"] = float((at(labels[1], dest_pixels) != target_id).mean())
    return details


def compare(rows, first, second):
    eligible = [r for r in rows if r[first] is not None and r[second] is not None]
    if not eligible:
        return dict(n=0)
    truth = np.array([r["truth"] for r in eligible])
    a = np.array([r[first] for r in eligible])
    b = np.array([r[second] for r in eligible])
    denominator = np.abs(truth)
    err_a = np.abs(a-truth) / denominator
    err_b = np.abs(b-truth) / denominator
    gains = err_a - err_b
    indices = np.random.default_rng(81).integers(len(gains), size=(5000, len(gains)))
    ratio_a, ratio_b = (float(np.median(np.abs(x) / np.abs(truth))) for x in (a, b))
    return dict(
        n=len(eligible), mean_abs_err_a=float(np.mean(err_a)), mean_abs_err_b=float(np.mean(err_b)),
        mean_gain=float(np.mean(gains)), mean_gain_ci=np.quantile(gains[indices].mean(axis=1), [.025, .975]).tolist(),
        error_fraction_removed=float(gains.mean()/err_a.mean()) if err_a.mean() else None,
        median_magnitude_a=ratio_a, median_magnitude_b=ratio_b,
        gap_closed=(ratio_b-ratio_a)/(1-ratio_a) if ratio_a < 1 else None,
        wrong_a=int((a*truth < 0).sum()), wrong_b=int((b*truth < 0).sum()),
        wins=int((gains > 1e-6).sum()), losses=int((gains < -1e-6).sum()),
    )


def diagnosis_summary(rows, reports):
    movers = [r for r in rows if r["gold_scene"] != "still"]
    result = dict(n=len(rows), workers=sum(r["worker_seconds"] for r in reports),
                  modal_apps=sorted({r["app_id"] for r in reports}), strata={})
    result["rerun"] = score_2d_and_direction(rows, "v2")
    result["archive"] = score_2d_and_direction(rows, "archived_dx")
    result["rerun_archived_prediction_agreement"] = sum(
        direction(r["v2"], .05) == direction(r["archived_dx"], .05) for r in rows
    )
    result["archived_shrink_n"] = sum(abs(r["archived_aligned_dx"]) < abs(r["truth"]) for r in movers)
    result["archived_shrink_static"] = sum(
        r["static"] and abs(r["archived_aligned_dx"]) < abs(r["truth"]) for r in movers
    )
    static = [r for r in rows if r["static"]]
    result["focal"] = dict(
        static_n=len(static),
        static_median_predicted_over_true=float(np.median([
            r[key] / r["true_focal_widths"] for r in static
            for key in ("pred_focal_widths_1", "pred_focal_widths_2")
        ])),
        static_views_over_true=sum(r[key] > r["true_focal_widths"] for r in static
                                   for key in ("pred_focal_widths_1", "pred_focal_widths_2")),
        static_pairs_gt_5pct=sum(abs(r["pred_focal_widths_1"] / r["pred_focal_widths_2"] - 1) > .05
                                 for r in static),
    )
    result["max_archived_dx_difference"] = max(abs(r["v2"] - r["archived_dx"]) for r in rows)
    result["median_archived_dx_difference"] = float(np.median([abs(r["v2"]-r["archived_dx"]) for r in rows]))
    for name, group in (
        ("all", movers),
        ("static", [r for r in movers if r["static"]]),
        ("static_iou50", [r for r in movers if r["static"] and r["min_iou"] >= .5]),
        ("moving_iou50", [r for r in movers if not r["static"] and r["min_iou"] >= .5]),
    ):
        h2 = [r for r in group if r["rigid_dx"] is not None]
        for r in h2:
            r["subtract_surface_offset"] = r["rerun_aligned_dx"] - (r["rigid_material_dx"] - r["truth"])
        h3 = [r for r in group if r["lift"].startswith("flow_matched")]
        result["strata"][name] = dict(
            baseline=compare(group, "archived_aligned_dx", "rerun_aligned_dx"),
            original_gauge_true_k=compare(group, "rerun_aligned_dx", "v2_true_k_aligned_dx"),
            h1=compare(group, "joint_oracle_scale_dx", "solo_oracle_scale_dx"),
            h1_true_k=compare(group, "joint_true_k_dx", "solo_true_k_dx"),
            h1_duplicate=compare(group, "joint_oracle_scale_dx", "duplicate_oracle_scale_dx"),
            joint_to_oracle=compare(group, "joint_true_k_dx", "oracle_clean_dx"),
            joint_to_oracle_pred_k=compare(group, "joint_oracle_scale_dx", "oracle_clean_pred_k_dx"),
            oracle_k=compare(group, "oracle_clean_pred_k_dx", "oracle_clean_dx"),
            h2_rotation=compare([r for r in h2 if r["turn"] >= 15],
                                "rerun_aligned_dx", "subtract_surface_offset"),
            h2_low_rotation=compare([r for r in h2 if r["turn"] < 15],
                                    "rerun_aligned_dx", "subtract_surface_offset"),
            h3_mask=compare(h3, "oracle_all_dx", "oracle_clean_dx"),
            h3_raft=compare(h3, "raft_visible_dx", "rigid_dx"),
        )
    result["static_wrong_signs"] = [
        r["id"] for r in movers if r["static"] and r["archived_dx"]*r["truth"] < 0
    ]
    return result


def focal_attribution():
    """Swap only horizontal focal length, holding even the principal point fixed."""
    preds, _ = predictions("diagnosis")
    details = json.loads((HERE / "results" / "diagnosis_rows.json").read_text())
    archive = archived_scores()
    movers = []
    for row in details:
        if row["gold_scene"] == "still":
            continue
        rid = row["id"]
        pred = preds[rid]
        points = np.array(pred["object"]["xyz_camera"])
        estimated = np.array([row["pred_focal_widths_1"], row["pred_focal_widths_2"]])
        points[:, 0] *= estimated / row["true_focal_widths"]
        fixed = fixed_delta(points, pred["camera"]) * float(archive[rid]["oracle_scale"])
        movers.append(dict(id=rid, static=row["static"], truth=row["truth"],
                           original=row["rerun_aligned_dx"], verified_fx=fixed))
    result = dict(per_mover=movers, all=compare(movers, "original", "verified_fx"),
                  static=compare([r for r in movers if r["static"]], "original", "verified_fx"),
                  moving=compare([r for r in movers if not r["static"]], "original", "verified_fx"))
    write_json(HERE / "results" / "focal_attribution.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "per_mover"}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["smoke", "diagnosis", "focal"])
    split = parser.parse_args().split
    if split == "focal":
        focal_attribution()
        return
    _, manifest = scene_data("diagnosis")
    preds, reports = predictions(split)
    archive = archived_scores()
    assert preds and set(preds) <= set(archive)
    if split == "diagnosis":
        assert set(preds) == set(archive)
    rows = []
    for row in manifest:
        rid = row["id"]
        if rid not in preds:
            continue
        with np.load(HERE / "runs" / split / f"{rid}.npz") as case:
            with np.load(HERE / "offline_truth" / f"{rid}.npz") as truth:
                assert str(truth["record_sha256"]) == row["source"]["record_sha256"]
                rows.append(diagnostic_case(row, preds[rid], case, truth, archive[rid]))
    output = HERE / "results"
    summary = diagnosis_summary(rows, reports)
    write_json(output / f"{split}_summary.json", summary)
    write_json(output / f"{split}_rows.json", rows)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / f"{split}_rows.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
