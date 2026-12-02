"""Shared pilot loader, blinded prompt builder (byte-parity with `idea7_ref_frame_reader`), and scorer."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .geometry_utils import (
    IMAGE_EPS,
    SCENE_EPS,
    classify_failure_mode,
    direction,
    fixed_x,
    read_geometry,
    rotation_angle_deg,
)

ROOT = Path(__file__).resolve().parent
PILOT_DIR = ROOT.parent / "idea7_ref_frame_pilot"
READER_RESULTS_DIR = ROOT.parent / "idea7_ref_frame_reader" / "results"

ARMS = ("images", "object", "camera", "both")
FRAMES = ("image", "scene")
LABELS = ("left", "right", "still")


def load_pilot_records(pilot_dir: Path = PILOT_DIR) -> list[dict[str, Any]]:
    """Read and integrity-check the frozen 24-pair shared pilot (`idea7_ref_frame_pilot/pairs.jsonl`)."""
    manifest_path = pilot_dir / "pairs.jsonl"
    records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 24 and len({r["id"] for r in records}) == 24

    seen_hashes: set[str] = set()
    for r in records:
        assert r["version"] == "1.0" and r["scene_frame"] == "fixed_view1_opencv"
        for view in r["views"]:
            img_path = pilot_dir / view["image"]
            digest = hashlib.sha256(img_path.read_bytes()).hexdigest()
            assert digest == view["sha256"], f"Image hash mismatch for {img_path}"
            assert digest not in seen_hashes, f"Duplicate image hash in pilot: {img_path}"
            seen_hashes.add(digest)
        det = read_geometry(r["object"], r["camera"])
        assert det == {"image": r["gold"]["image"], "scene": r["gold"]["scene"]}, (
            f"Verified geometry mismatch on {r['id']}: {det} vs {r['gold']}"
        )
    return records


def make_blinded_inputs(records: list[dict[str, Any]], pilot_dir: Path = PILOT_DIR) -> list[dict[str, Any]]:
    """Strip all ground-truth fields (`gold`, `object`, `camera`, `verification`, `source`) before inference."""
    blinded = []
    for r in records:
        blinded.append(
            {
                "id": r["id"],
                "target": r["target"],
                "img1_bytes": (pilot_dir / r["views"][0]["image"]).read_bytes(),
                "img2_bytes": (pilot_dir / r["views"][1]["image"]).read_bytes(),
                "size1": list(r["views"][0]["size"]),
                "size2": list(r["views"][1]["size"]),
            }
        )
    return blinded


def build_prompt(
    target: str,
    pred_obj: dict[str, Any] | None,
    pred_cam: dict[str, Any] | None,
    arm: str,
    frame: str,
) -> str:
    """Exact byte-for-byte prompt match with `idea7_ref_frame_reader/reader.py::prompt`."""
    intro = (
        f"The images are in time order. Track the center of the {target}. "
        "Consider horizontal displacement only. In image coordinates u increases to the right. "
        "The fixed scene axes coincide with camera 1 at view 1 (+x right, +y down, +z forward) "
        "and stay fixed. Count absolute shifts up to 0.02 of image width or 0.05 scene units "
        "as still in the corresponding frame."
    )
    evidence: list[str] = []
    if arm in ("object", "both"):
        assert pred_obj is not None, f"Arm {arm} requires object evidence"
        evidence.append(
            "Object in views 1,2: normalized image (u,v) = "
            + str(np.round(pred_obj["uv"], 5).tolist())
            + "; XYZ in each view's own camera axes = "
            + str(np.round(pred_obj["xyz_camera"], 5).tolist())
            + "."
        )
    if arm in ("camera", "both"):
        assert pred_cam is not None, f"Arm {arm} requires camera evidence"
        evidence.append(
            "Relative pose for any fixed point: XYZ2 = R @ XYZ1 + t. R rows = "
            + str(np.round(pred_cam["R_21"], 5).tolist())
            + ", t = "
            + str(np.round(pred_cam["t_21"], 5).tolist())
            + "."
        )
    if arm == "structured":
        assert pred_obj is not None and pred_cam is not None, "Arm structured requires object and camera"
        ux = [p[0] for p in pred_obj["uv"]]
        sx = fixed_x(pred_obj, pred_cam)
        evidence.append(
            "Horizontal positions at views 1,2: image u = "
            + str(np.round(ux, 5).tolist())
            + "; fixed-scene x = "
            + str(np.round(sx, 5).tolist())
            + "."
        )
    if arm == "structured_delta":
        # Exploratory diagnostic arm: supplies continuous displacements (no direction words/labels!)
        # to isolate 2-number subtraction error from dead-band comparison in frozen Qwen3-VL.
        assert pred_obj is not None and pred_cam is not None
        u1, u2 = pred_obj["uv"][0][0], pred_obj["uv"][1][0]
        x1, x2 = fixed_x(pred_obj, pred_cam)
        du = float(np.round(u2 - u1, 5))
        dx = float(np.round(x2 - x1, 5))
        evidence.append(
            f"Continuous horizontal shifts (view 2 minus view 1): "
            f"image du = {du:.5f} (|du| = {abs(du):.5f}, still threshold 0.02000); "
            f"fixed-scene dx = {dx:.5f} (|dx| = {abs(dx):.5f}, still threshold 0.05000)."
        )

    reference = {"image": "across the two images", "scene": "in the fixed scene"}[frame]
    return "\n".join(
        [
            intro,
            *evidence,
            f"From view 1 to view 2, which way did its center shift {reference}? "
            "Answer with exactly one word: left, right, or still.",
        ]
    )


def make_reader_jobs(
    records: list[dict[str, Any]],
    preds_by_id: dict[str, dict[str, Any]],
    arms: tuple[str, ...] | list[str],
    seed: int = 777,
) -> list[tuple[str, str, str, str]]:
    """Build deterministic shuffled reader query list matching `idea7_ref_frame_reader`."""
    jobs = []
    for r in records:
        rid = r["id"]
        pred = preds_by_id[rid]
        for arm in arms:
            for frame in FRAMES:
                q_text = build_prompt(r["target"], pred["object"], pred["camera"], arm, frame)
                jobs.append((rid, arm, frame, q_text))
    random.Random(seed).shuffle(jobs)
    return jobs


def normalize_answer(raw: str) -> str:
    """Exact normalization matching `idea7_ref_frame_reader/reader.py::score`."""
    return str(raw).strip().lower().rstrip(".")


def score_predictions(
    records: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    arms: tuple[str, ...] | list[str],
) -> dict[str, Any]:
    """Exact group-level and Wilson-95% paired scoring matching `idea7_ref_frame_reader/reader.py`."""
    lookup: dict[tuple[str, str, str], str] = {}
    for row in rows:
        key = (row["id"], row["arm"], row["frame"])
        if key in lookup:
            raise ValueError(f"Duplicate prediction {key}")
        lookup[key] = normalize_answer(row["answer"])

    expected = {(r["id"], arm, f) for r in records for arm in arms for f in FRAMES}
    if set(lookup) != expected:
        missing = expected - set(lookup)
        extra = set(lookup) - expected
        raise ValueError(f"Prediction mismatch: missing={len(missing)}, extra={len(extra)}")

    result: dict[str, Any] = {}
    for arm in arms:
        groups: dict[str, dict[str, Any]] = {}
        for r in records:
            g = r["gold"]
            agreement = "agreement" if g["image"] == g["scene"] else "disagreement"
            answers = [lookup[(r["id"], arm, f)] for f in FRAMES]
            correct = [ans == g[f] for ans, f in zip(answers, FRAMES)]
            for group in ("all", agreement, g["regime"], g["regime"] + "/" + agreement):
                c = groups.setdefault(
                    group,
                    {"n": 0, "paired": 0, "image": 0, "scene": 0, "same_answer": 0, "invalid": 0},
                )
                c["n"] += 1
                c["paired"] += int(all(correct))
                c["image"] += int(correct[0])
                c["scene"] += int(correct[1])
                c["same_answer"] += int(answers[0] == answers[1])
                c["invalid"] += sum(ans not in LABELS for ans in answers)

        for c in groups.values():
            n = c["n"]
            p = c["paired"] / n
            z = 1.959964
            center = (p + z * z / (2 * n)) / (1 + z * z / n)
            radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            c["paired_accuracy"] = round(p, 6)
            c["wilson95"] = [round(max(0.0, center - radius), 4), round(min(1.0, center + radius), 4)]
        result[arm] = groups
    return result


def score_deterministic_readout(
    records: list[dict[str, Any]],
    preds_by_id: dict[str, dict[str, Any]],
    arm_name: str = "geometry_pred",
    image_eps: float = IMAGE_EPS,
    scene_eps: float = SCENE_EPS,
) -> dict[str, Any]:
    """Run deterministic `read_geometry` on predicted evidence and score across all pilot strata."""
    rows = []
    for r in records:
        pred = preds_by_id[r["id"]]
        det = read_geometry(pred["object"], pred["camera"], image_eps=image_eps, scene_eps=scene_eps)
        for f in FRAMES:
            rows.append({"id": r["id"], "arm": arm_name, "frame": f, "answer": det[f]})
    return score_predictions(records, rows, [arm_name])[arm_name]


def summarize_evidence_vs_verified(
    records: list[dict[str, Any]],
    preds_by_id: dict[str, dict[str, Any]],
    image_eps: float = IMAGE_EPS,
    scene_eps: float = SCENE_EPS,
) -> dict[str, Any]:
    """Comprehensive geometric & failure-taxonomy comparison of predicted vs verified evidence."""
    per_item = [
        classify_failure_mode(
            r,
            preds_by_id[r["id"]]["object"],
            preds_by_id[r["id"]]["camera"],
            image_eps=image_eps,
            scene_eps=scene_eps,
        )
        for r in records
    ]

    uv_all = [it["uv_err_view1"] for it in per_item] + [it["uv_err_view2"] for it in per_item]
    du_errs = [abs(it["du_pred"] - it["du_ver"]) for it in per_item]
    rot_errs = [it["rot_err_deg"] for it in per_item]
    moving_trans_angles = [
        it["trans_angle_deg"] for it, r in zip(per_item, records) if r["gold"]["regime"] != "object_only"
    ]
    static_cam_t_norms = [
        it["t_pred_norm"] for it, r in zip(per_item, records) if r["gold"]["regime"] == "object_only"
    ]
    dx_errs = [abs(it["scene_dx_pred"] - it["scene_dx_ver"]) for it in per_item]

    axis_counts = Counter(it["primary_failure_axis"] for it in per_item if not it["paired_ok"])
    sub_counts = Counter(it["failure_subreason"] for it in per_item if not it["paired_ok"])

    det_scores = score_deterministic_readout(
        records, preds_by_id, arm_name="det_pred", image_eps=image_eps, scene_eps=scene_eps
    )

    # Factorial hybrid deterministic scores (isolating localization vs depth/scale vs camera pose)
    rows_ver_obj_pred_cam = []
    rows_pred_obj_ver_cam = []
    rows_oracle_scaled = []
    for r, it in zip(records, per_item):
        pred = preds_by_id[r["id"]]
        ver_img = r["gold"]["image"]
        pred_img = it["pred"]["image"]

        rows_ver_obj_pred_cam.append({"id": r["id"], "arm": "ver_obj_pred_cam", "frame": "image", "answer": ver_img})
        rows_ver_obj_pred_cam.append(
            {"id": r["id"], "arm": "ver_obj_pred_cam", "frame": "scene", "answer": it["ver_obj_pred_cam_scene"]}
        )

        rows_pred_obj_ver_cam.append({"id": r["id"], "arm": "pred_obj_ver_cam", "frame": "image", "answer": pred_img})
        rows_pred_obj_ver_cam.append(
            {"id": r["id"], "arm": "pred_obj_ver_cam", "frame": "scene", "answer": it["pred_obj_ver_cam_scene"]}
        )

        rows_oracle_scaled.append({"id": r["id"], "arm": "oracle_scaled", "frame": "image", "answer": pred_img})
        rows_oracle_scaled.append(
            {"id": r["id"], "arm": "oracle_scaled", "frame": "scene", "answer": it["oracle_scaled_scene_pred"]}
        )

    hybrid_scores = {
        "pred_obj_pred_cam": det_scores,
        "ver_obj_pred_cam": score_predictions(records, rows_ver_obj_pred_cam, ["ver_obj_pred_cam"])[
            "ver_obj_pred_cam"
        ],
        "pred_obj_ver_cam": score_predictions(records, rows_pred_obj_ver_cam, ["pred_obj_ver_cam"])[
            "pred_obj_ver_cam"
        ],
        "pred_oracle_scaled": score_predictions(records, rows_oracle_scaled, ["oracle_scaled"])["oracle_scaled"],
    }

    return {
        "n_pairs": len(records),
        "geometric_errors": {
            "uv_l2_mean": round(float(np.mean(uv_all)), 5),
            "uv_l2_median": round(float(np.median(uv_all)), 5),
            "uv_hit_le_0.075_rate": round(float(np.mean([e <= 0.075 for e in uv_all])), 4),
            "du_mae": round(float(np.mean(du_errs)), 5),
            "rot_err_deg_mean": round(float(np.mean(rot_errs)), 3),
            "rot_err_deg_median": round(float(np.median(rot_errs)), 3),
            "moving_cam_trans_angle_deg_median": round(float(np.median(moving_trans_angles)), 2)
            if moving_trans_angles
            else 0.0,
            "static_cam_t_norm_median": round(float(np.median(static_cam_t_norms)), 4)
            if static_cam_t_norms
            else 0.0,
            "scene_dx_mae": round(float(np.mean(dx_errs)), 4),
            "scene_dx_median_ae": round(float(np.median(dx_errs)), 4),
        },
        "failure_taxonomy": {
            "total_failed_pairs": sum(not it["paired_ok"] for it in per_item),
            "by_primary_axis": dict(axis_counts),
            "by_subreason": dict(sub_counts),
        },
        "deterministic_readout": det_scores,
        "factorial_hybrid_readout": hybrid_scores,
        "per_item": per_item,
    }
