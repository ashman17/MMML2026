"""Freeze the primary correction, then score it on scene-disjoint MOVi rows."""
import argparse
import csv
import json

import numpy as np

from cohort import HERE, cohort_path, scene_data, sha, write_json
from diagnose import common_row, direction, predictions, score_2d_and_direction
from motion_features import candidates, fixed_delta
from idea7_ref_frame_grounder.geometry_utils import erode_binary_mask

ARMS = ("v2", "solo", "extent", "core", "plane", "focal", "calibrated_focal", "gated_focal")
LOCK = HERE / "results" / "validation_lock.json"


def select():
    results = HERE / "results"
    report = json.loads((results / "diagnosis_summary.json").read_text())
    rows = json.loads((results / "diagnosis_rows.json").read_text())
    control = report["strata"]["static_iou50"]
    h1 = control["h1"]
    h2 = control["h2_rotation"]
    h3 = control["h3_raft"]
    support = [r for r in rows if r["gold_scene"] != "still" and r["static"]
               and r["min_iou"] >= .5 and r["raft_px_error"] is not None
               and (r["raft_px_error"] > 1.5 or r["raft_visible_off_instance"] > .10)]
    triggered = dict(
        solo=bool(h1.get("n", 0) and h1.get("gap_closed") is not None and h1["gap_closed"] >= .5
                  and h1["mean_gain"] > 0 and h1["wrong_b"] <= h1["wrong_a"]),
        extent=bool((h2.get("error_fraction_removed") or 0) >= .25),
        core=bool((h3.get("error_fraction_removed") or 0) >= .25 and len(support) >= 2),
    )
    name = next((arm for arm in ("solo", "extent", "core") if triggered[arm]), "extent")
    exploratory = not any(triggered.values())
    focal_path = results / "focal_calibration.json"
    focal = json.loads(focal_path.read_text())
    lock = dict(primary=name, exploratory=exploratory, triggered=triggered,
                h3_support_ids=[r["id"] for r in support],
                diagnosis=sha((results / "diagnosis_rows.json").read_bytes()),
                holdout=sha(cohort_path("holdout").read_bytes()),
                features=sha((HERE / "motion_features.py").read_bytes()),
                scorer=sha((HERE / "validate.py").read_bytes()),
                focal_fit=sha(focal_path.read_bytes()), focal_factor=focal["factor"],
                still_deadband=.05, minimum_rescues=3)
    if LOCK.exists():
        assert json.loads(LOCK.read_text()) == lock
    else:
        write_json(LOCK, lock)
    print(json.dumps(lock, indent=2))


def transitions(rows, arm):
    correct = []
    lost = []
    rescued = []
    wrong = []
    for r in rows:
        old = direction(r["v2"], .05)
        new = direction(r[arm], .05)
        gold = r["gold_scene"]
        if old != gold and new == gold:
            correct.append(r["id"])
            if old == "still":
                rescued.append(r["id"])
        if old == gold and new != gold:
            lost.append(r["id"])
        if gold != "still" and r["v2"] * r["truth"] >= 0 and r[arm] * r["truth"] < 0:
            wrong.append(r["id"])
    return dict(scene_wins=correct, scene_losses=lost, mover_rescues=rescued, newly_wrong_sign=wrong)


def plane_rescue(case, pred, values):
    """Fit the second centroid ray to the first centroid's predicted scene depth."""
    baseline = values["v2"]
    if abs(baseline) > .05:
        return baseline
    core = erode_binary_mask(case["masks"][0], radius_px=8)
    depth_map = case["joint"][0]
    observed = depth_map[core & np.isfinite(depth_map) & (depth_map > 1e-4)]
    if len(observed) < 32:
        return baseline
    camera = pred["camera"]
    rot = np.asarray(camera["R_21"])
    trans = np.asarray(camera["t_21"])
    rays = []
    for (u, v), rect, K in zip(pred["object"]["uv"], case["rects"], case["K"]):
        x = rect[0] + u * (rect[2] - rect[0]) - .5
        y = rect[1] + v * (rect[3] - rect[1]) - .5
        rays.append(np.linalg.solve(K, [x, y, 1]))
    depth = float(np.median(observed) * 5 / case["med_z"])
    ray_second_scene = rays[1] @ rot
    if ray_second_scene[2] <= .25:
        return baseline
    shift = trans @ rot
    z2 = (depth + shift[2]) / ray_second_scene[2]
    if z2 <= 0:
        return baseline
    dx, dy, _ = z2 * ray_second_scene - shift - depth * rays[0]
    if abs(dx) > .05 and dx * values["extent"] > 0 and abs(dy) <= abs(dx):
        return float(dx)
    return baseline


def shared_focal(case, pred, baseline, factor=1.):
    """Enforce one horizontal focal length when v2 detects an unchanged camera."""
    if pred["diagnostics"]["align"]["source"] != "static_camera_exact":
        return baseline
    focal = case["K"][:, 0, 0].astype(float)
    points = np.array(pred["object"]["xyz_camera"])
    points[:, 0] *= focal / (factor * np.sqrt(focal.prod()))
    return fixed_delta(points, pred["camera"])


def score(split):
    lock = json.loads(LOCK.read_text())
    assert lock["holdout"] == sha(cohort_path("holdout").read_bytes())
    assert lock["features"] == sha((HERE / "motion_features.py").read_bytes())
    assert lock["scorer"] == sha((HERE / "validate.py").read_bytes())
    assert lock["focal_fit"] == sha((HERE / "results" / "focal_calibration.json").read_bytes())
    _, manifest = scene_data(split)
    preds, reports = predictions(split)
    assert set(preds) == {r["id"] for r in manifest} and len(manifest) == 48
    assert all(report["manifest"] == sha(cohort_path(split).read_bytes()) for report in reports)
    rows = []
    for r in manifest:
        rid = r["id"]
        with np.load(HERE / "runs" / split / f"{rid}.npz") as arrays:
            values = candidates(arrays, preds[rid])
            values["plane"] = plane_rescue(arrays, preds[rid], values)
            values["focal"] = shared_focal(arrays, preds[rid], values["v2"])
            calibrated = shared_focal(arrays, preds[rid], values["v2"], lock["focal_factor"])
            values["calibrated_focal"] = calibrated
            # Require evidence of image translation and corroboration by the independent center lift.
            consistent = (abs(values["image_du"]) > .02 and calibrated * values["image_du"] > 0
                          and calibrated * values["extent"] > 0)
            values["gated_focal"] = calibrated if abs(values["v2"]) <= .05 and consistent else values["v2"]
            values["predicted_static"] = preds[rid]["diagnostics"]["align"]["source"] == "static_camera_exact"
        rows.append(common_row(r, preds[rid], values))
    summary = dict(n=len(rows), workers=sum(r["worker_seconds"] for r in reports),
                   modal_apps=sorted({r["app_id"] for r in reports}), arms={}, lock=lock)
    baseline = score_2d_and_direction(rows, "v2")
    for arm in ARMS:
        result = score_2d_and_direction(rows, arm)
        moved = transitions(rows, arm)
        result.update(moved)
        result["passed"] = (
            arm != "v2" and len(moved["mover_rescues"]) >= lock["minimum_rescues"]
            and result["still_right"] >= baseline["still_right"]
            and result["still_precision"] is not None
            and result["still_precision"] >= baseline["still_precision"]
            and not moved["newly_wrong_sign"]
        )
        result["static"] = score_2d_and_direction([r for r in rows if r["static"]], arm)
        result["moving"] = score_2d_and_direction([r for r in rows if not r["static"]], arm)
        summary["arms"][arm] = result
    tag = "holdout" if split == "holdout" else "diagnosis_corrections"
    write_json(HERE / "results" / f"{tag}_summary.json", summary)
    write_json(HERE / "results" / f"{tag}_rows.json", rows)
    with (HERE / "results" / f"{tag}_rows.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for arm in ARMS:
        print(arm, {k: v for k, v in summary["arms"][arm].items() if k not in ("static", "moving")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["select", "score"])
    parser.add_argument("--split", choices=["diagnosis", "holdout"], default="holdout")
    args = parser.parse_args()
    if args.command == "select":
        select()
    else:
        score(args.split)
