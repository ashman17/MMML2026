"""Deterministic verifier, blinded prompt constructor, and full metric scorer for `eval_24`."""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
from PIL import Image

from config import (
    DISCOVERY_PILOT_DIR,
    EVAL24_DIR,
    FOLLOWUP_NO_IMAGES_COND,
    FRAMES,
    FROZEN_ROUTED_CLAMPED_COND,
    IMAGE_EPS,
    IMAGES_ONLY_COND,
    LABELS,
    MAIN_CONDITIONS,
    PAIR_TYPES,
    PAIR_TYPE_TITLES,
    RESULTS_DIR,
    SCENE_EPS,
    SHUFFLE_SEED,
    classify_pair_type,
)


def direction(delta: float, eps: float) -> str:
    if abs(delta) <= eps:
        return "still"
    return "right" if delta > 0 else "left"


def fixed_x(obj: dict[str, Any], camera: dict[str, Any]) -> list[float]:
    p1, p2 = np.array(obj["xyz_camera"], dtype=np.float64)
    rot = np.array(camera["R_21"], dtype=np.float64)
    t_21 = np.array(camera["t_21"], dtype=np.float64)
    return [float(p1[0]), float((rot.T @ (p2 - t_21))[0])]


def read_geometry(obj: dict[str, Any], camera: dict[str, Any]) -> dict[str, str]:
    x1, x2 = fixed_x(obj, camera)
    u1, u2 = obj["uv"]
    return {
        "image": direction(u2[0] - u1[0], IMAGE_EPS),
        "scene": direction(x2 - x1, SCENE_EPS),
    }


def format_signed_5(val: float) -> str:
    rounded = round(float(val), 5)
    if abs(rounded) < 0.5e-5:
        return "+0.00000"
    return f"{rounded:+.5f}"


def format_clamped_signed_5(val: float, eps: float) -> str:
    """Apply pre-registered deadband inside geometry module (|val| <= eps -> +0.00000)."""
    if abs(float(val)) <= eps:
        return "+0.00000"
    return format_signed_5(val)


def format_pos_list_5(vals: list[float]) -> str:
    parts = []
    for v in vals:
        r = round(float(v), 5)
        if abs(r) < 0.5e-5:
            parts.append("0.0")
        else:
            s = f"{r:.5f}".rstrip("0")
            if s.endswith("."):
                s += "0"
            parts.append(s)
    return "[" + ", ".join(parts) + "]"


def build_question_line(frame: str) -> str:
    reference = {"image": "across the two images", "scene": "in the fixed scene"}[frame]
    return (
        f"From view 1 to view 2, which way did its center shift {reference}? "
        "Answer with exactly one word: left, right, or still."
    )


def build_router_prompt(question_line: str) -> str:
    """Blinded text-only router prompt mapping question text -> {'image', 'scene'}."""
    return (
        "Classify which coordinate frame the following question asks about. "
        "Answer with exactly one word: image or scene.\n"
        f"Question: {question_line}"
    )


def wilson95(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    z = 1.959964
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, center - radius), 4), round(min(1.0, center + radius), 4)]


def load_and_verify_eval24(eval_dir: Path = EVAL24_DIR, discovery_dir: Path = DISCOVERY_PILOT_DIR) -> list[dict[str, Any]]:
    """Verify schema, image hashes, strict disjointness vs discovery pilot, balance, and 100% deterministic readout."""
    records = [json.loads(s) for s in (eval_dir / "pairs.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    validator = jsonschema.Draft202012Validator(json.loads((eval_dir / "schema.json").read_text(encoding="utf-8")))

    # Load discovery pilot metadata strictly for disjointness verification
    disc_records = [
        json.loads(s) for s in (discovery_dir / "pairs.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()
    ]
    disc_scenes = {r["source"]["scene"] for r in disc_records}
    disc_ids = {r["id"] for r in disc_records}
    disc_hashes = {v["sha256"] for r in disc_records for v in r["views"]}

    scenes: set[str] = set()
    seen_images: set[str] = set()
    type_counts: Counter[str] = Counter()
    cell_counts: Counter[tuple[str, str]] = Counter()

    for r in records:
        validator.validate(r)
        assert r["id"] not in disc_ids, f"ID {r['id']} collides with discovery pilot!"
        src = r["source"]
        assert src["dataset"] in {"MOVi-D", "MOVi-E"} and src["split"] == "test"
        assert src["scene"] not in disc_scenes, f"Scene {src['scene']} was used in discovery pilot!"
        assert src["scene"] not in scenes, f"Duplicate scene {src['scene']} inside eval_24!"
        assert src["frames"][0] < src["frames"][1], f"Non-chronological frames in {r['id']}"
        scenes.add(src["scene"])

        # Verify untouched shard constraint (d >= 1, e >= 4)
        shard_num = int(src["shard"].split("tfrecord-")[1].split("-of-")[0])
        if src["dataset"] == "MOVi-D":
            assert shard_num >= 1, f"MOVi-D shard {shard_num} overlaps discovery shard 0"
        else:
            assert shard_num >= 4, f"MOVi-E shard {shard_num} overlaps discovery shards 0..3"

        for view in r["views"]:
            path = eval_dir / view["image"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with Image.open(path) as im:
                assert im.size == tuple(view["size"]) and im.format == "PNG"
            assert digest == view["sha256"], f"SHA-256 mismatch on {path}"
            assert digest not in seen_images, f"Duplicate image hash inside eval_24: {path}"
            assert digest not in disc_hashes, f"Image hash collides with discovery pilot: {path}"
            seen_images.add(digest)

        rot = np.array(r["camera"]["R_21"], dtype=np.float64)
        assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-6) and abs(np.linalg.det(rot) - 1.0) < 1e-6
        assert all(p[2] > 0 for p in r["object"]["xyz_camera"])

        audit = r["verification"]
        assert direction(audit["source_du"], IMAGE_EPS) == direction(audit["mask_du"], IMAGE_EPS) == r["gold"]["image"], (
            f"Image verification mismatch on {r['id']}: {audit} vs {r['gold']}"
        )
        assert direction(audit["world_dx"], SCENE_EPS) == r["gold"]["scene"], (
            f"Scene verification mismatch on {r['id']}: {audit} vs {r['gold']}"
        )

        det = read_geometry(r["object"], r["camera"])
        assert det == {"image": r["gold"]["image"], "scene": r["gold"]["scene"]}, (
            f"Deterministic reader failed on {r['id']}: {det} != {r['gold']}"
        )

        ptype = classify_pair_type(r["gold"])
        type_counts[ptype] += 1
        cell_counts[(r["gold"]["image"], r["gold"]["scene"])] += 1

    assert len(records) == 24 and len({r["id"] for r in records}) == 24
    for pt in PAIR_TYPES:
        assert type_counts[pt] == 6, f"Expected 6 pairs for {pt}, got {type_counts[pt]}"

    # Check exact cell balance (8 left / 8 right / 8 still in BOTH frames)
    expected_cells = {
        ("left", "still"): 3,
        ("right", "still"): 3,
        ("still", "left"): 3,
        ("still", "right"): 3,
        ("left", "right"): 3,
        ("right", "left"): 3,
        ("left", "left"): 2,
        ("right", "right"): 2,
        ("still", "still"): 2,
    }
    assert dict(cell_counts) == expected_cells, f"Cell counts {dict(cell_counts)} != expected {expected_cells}"
    return records


def build_prompt_from_evidence(
    target: str,
    obj: dict[str, Any] | None,
    camera: dict[str, Any] | None,
    condition: str,
    question_frame: str,
    routed_frame: str | None = None,
) -> str:
    """Build blinded reader prompt from (target, obj, camera), changing ONLY the numeric evidence line."""
    intro = (
        f"The images are in time order. Track the center of the {target}. "
        "Consider horizontal displacement only. In image coordinates u increases to the right. "
        "The fixed scene axes coincide with camera 1 at view 1 (+x right, +y down, +z forward) "
        "and stay fixed. Count absolute shifts up to 0.02 of image width or 0.05 scene units "
        "as still in the corresponding frame."
    )
    question = build_question_line(question_frame)
    if condition == IMAGES_ONLY_COND:
        return "\n".join([intro, question])

    assert obj is not None and camera is not None, f"Condition {condition} requires obj and camera"
    ux = [float(p[0]) for p in obj["uv"]]
    sx = fixed_x(obj, camera)
    ev_frame = routed_frame if routed_frame is not None else question_frame

    if condition == "cond1_both_pos":
        ev = (
            "Horizontal positions at views 1,2: image u = "
            + format_pos_list_5(ux)
            + "; fixed-scene x = "
            + format_pos_list_5(sx)
            + "."
        )
    elif condition == "cond2_frame_pos":
        if ev_frame == "image":
            ev = "Horizontal positions at views 1,2: image u = " + format_pos_list_5(ux) + "."
        elif ev_frame == "scene":
            ev = "Horizontal positions at views 1,2: fixed-scene x = " + format_pos_list_5(sx) + "."
        else:
            raise ValueError(f"Unknown frame {ev_frame}")
    elif condition in ("cond3_frame_delta", FOLLOWUP_NO_IMAGES_COND):
        if ev_frame == "image":
            du_str = format_signed_5(ux[1] - ux[0])
            ev = f"Horizontal shift from view 1 to view 2 (view 2 minus view 1): image u2 - u1 = {du_str}."
        elif ev_frame == "scene":
            dx_str = format_signed_5(sx[1] - sx[0])
            ev = f"Horizontal shift from view 1 to view 2 (view 2 minus view 1): fixed-scene x2 - x1 = {dx_str}."
        else:
            raise ValueError(f"Unknown frame {ev_frame}")
    elif condition == FROZEN_ROUTED_CLAMPED_COND:
        if ev_frame == "image":
            du_str = format_clamped_signed_5(ux[1] - ux[0], IMAGE_EPS)
            ev = f"Horizontal shift from view 1 to view 2 (view 2 minus view 1): image u2 - u1 = {du_str}."
        elif ev_frame == "scene":
            dx_str = format_clamped_signed_5(sx[1] - sx[0], SCENE_EPS)
            ev = f"Horizontal shift from view 1 to view 2 (view 2 minus view 1): fixed-scene x2 - x1 = {dx_str}."
        else:
            raise ValueError(f"Unknown routed frame {ev_frame}")
    else:
        raise ValueError(f"Unknown condition {condition}")

    assert "e-" not in ev and "e+" not in ev, f"Scientific notation leaked into evidence line: {ev}"
    return "\n".join([intro, ev, question])


def build_prompt(r: dict[str, Any], condition: str, frame: str, routed_frame: str | None = None) -> str:
    """Build blinded prompt changing ONLY the numeric evidence line across Conditions."""
    return build_prompt_from_evidence(r["target"], r["object"], r["camera"], condition, frame, routed_frame=routed_frame)


def make_jobs(records: list[dict[str, Any]], conditions: tuple[str, ...] | list[str]) -> list[tuple[str, str, str, str]]:
    jobs = [
        (r["id"], cond, frame, build_prompt(r, cond, frame))
        for r in records
        for cond in conditions
        for frame in FRAMES
    ]
    random.Random(SHUFFLE_SEED).shuffle(jobs)
    return jobs


def normalize_answer(raw: str) -> str:
    return str(raw).strip().lower().rstrip(".")


def score_eval24(
    records: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    conditions: tuple[str, ...] | list[str],
) -> dict[str, Any]:
    """Compute paired accuracy (overall + 4 pair types), separate still accuracy, and per-pair transitions."""
    lookup: dict[tuple[str, str, str], str] = {}
    for row in rows:
        key = (row["id"], row["arm"], row["frame"])
        if key in lookup:
            raise ValueError(f"Duplicate prediction {key}")
        lookup[key] = normalize_answer(row["answer"])

    expected = {(r["id"], cond, f) for r in records for cond in conditions for f in FRAMES}
    if set(lookup) != expected:
        missing = expected - set(lookup)
        extra = set(lookup) - expected
        raise ValueError(f"Prediction mismatch: missing={len(missing)}, extra={len(extra)}")

    by_condition: dict[str, Any] = {}
    for cond in conditions:
        groups: dict[str, dict[str, Any]] = {}
        still_stats = {
            "image_still_all": {"n": 0, "correct": 0},
            "image_still_type2": {"n": 0, "correct": 0},
            "image_still_type4_agree": {"n": 0, "correct": 0},
            "image_false_still_on_moving": {"n": 0, "pred_still": 0},
            "scene_still_all": {"n": 0, "correct": 0},
            "scene_still_type1": {"n": 0, "correct": 0},
            "scene_still_type4_agree": {"n": 0, "correct": 0},
            "scene_false_still_on_moving": {"n": 0, "pred_still": 0},
        }
        confusion = {f: Counter() for f in FRAMES}

        for r in records:
            g = r["gold"]
            ptype = classify_pair_type(g)
            agreement = "agreement" if g["image"] == g["scene"] else "disagreement"
            answers = [lookup[(r["id"], cond, f)] for f in FRAMES]
            correct = [ans == g[f] for ans, f in zip(answers, FRAMES)]

            for f, ans in zip(FRAMES, answers):
                confusion[f][f"gold={g[f]}->pred={ans}"] += 1

            # Separate "still" accuracy tracking
            if g["image"] == "still":
                hit_im = int(answers[0] == "still")
                still_stats["image_still_all"]["n"] += 1
                still_stats["image_still_all"]["correct"] += hit_im
                sub = "image_still_type2" if ptype == "type2_cam_follows_moving_obj" else "image_still_type4_agree"
                still_stats[sub]["n"] += 1
                still_stats[sub]["correct"] += hit_im
            else:
                still_stats["image_false_still_on_moving"]["n"] += 1
                still_stats["image_false_still_on_moving"]["pred_still"] += int(answers[0] == "still")

            if g["scene"] == "still":
                hit_sc = int(answers[1] == "still")
                still_stats["scene_still_all"]["n"] += 1
                still_stats["scene_still_all"]["correct"] += hit_sc
                sub = "scene_still_type1" if ptype == "type1_stationary_obj_moving_cam" else "scene_still_type4_agree"
                still_stats[sub]["n"] += 1
                still_stats[sub]["correct"] += hit_sc
            else:
                still_stats["scene_false_still_on_moving"]["n"] += 1
                still_stats["scene_false_still_on_moving"]["pred_still"] += int(answers[1] == "still")

            for grp in ("all", ptype, agreement, g["regime"]):
                c = groups.setdefault(
                    grp,
                    {"n": 0, "paired": 0, "image": 0, "scene": 0, "same_answer": 0, "invalid": 0},
                )
                c["n"] += 1
                c["paired"] += int(all(correct))
                c["image"] += int(correct[0])
                c["scene"] += int(correct[1])
                c["same_answer"] += int(answers[0] == answers[1])
                c["invalid"] += sum(ans not in LABELS for ans in answers)

        for c in groups.values():
            c["paired_accuracy"] = round(c["paired"] / c["n"], 6)
            c["image_accuracy"] = round(c["image"] / c["n"], 6)
            c["scene_accuracy"] = round(c["scene"] / c["n"], 6)
            c["wilson95"] = wilson95(c["paired"], c["n"])

        for k, st in still_stats.items():
            if "correct" in st:
                st["accuracy"] = round(st["correct"] / st["n"], 6) if st["n"] else 0.0
                st["wilson95"] = wilson95(st["correct"], st["n"])
            else:
                st["rate"] = round(st["pred_still"] / st["n"], 6) if st["n"] else 0.0

        by_condition[cond] = {
            "groups": groups,
            "still_breakdown": still_stats,
            "confusion": {f: dict(sorted(confusion[f].items())) for f in FRAMES},
        }

    # Build per-pair fix/regression table ordered cleanly by pair_type then id
    type_rank = {pt: idx for idx, pt in enumerate(PAIR_TYPES)}
    ordered_records = sorted(records, key=lambda r: (type_rank[classify_pair_type(r["gold"])], r["id"]))

    def _transition(prev_ok: bool, curr_ok: bool) -> str:
        if not prev_ok and curr_ok:
            return "FIXED"
        if prev_ok and not curr_ok:
            return "REGRESSED"
        return "STILL_PASS" if curr_ok else "STILL_FAIL"

    per_pair_table: list[dict[str, Any]] = []
    for r in ordered_records:
        rid = r["id"]
        g = r["gold"]
        ptype = classify_pair_type(g)
        u1, u2 = r["object"]["uv"][0][0], r["object"]["uv"][1][0]
        x1, x2 = fixed_x(r["object"], r["camera"])
        entry: dict[str, Any] = {
            "id": rid,
            "pair_type": ptype,
            "pair_type_title": PAIR_TYPE_TITLES[ptype],
            "regime": g["regime"],
            "target": r["target"],
            "gold": [g["image"], g["scene"]],
            "du": round(u2 - u1, 5),
            "dx": round(x2 - x1, 5),
            "conditions": {},
            "transitions": {},
        }
        for cond in conditions:
            ans_im = lookup[(rid, cond, "image")]
            ans_sc = lookup[(rid, cond, "scene")]
            ok_im = ans_im == g["image"]
            ok_sc = ans_sc == g["scene"]
            entry["conditions"][cond] = {
                "pred": [ans_im, ans_sc],
                "image_ok": ok_im,
                "scene_ok": ok_sc,
                "paired_ok": bool(ok_im and ok_sc),
            }
        if "cond1_both_pos" in entry["conditions"] and "cond2_frame_pos" in entry["conditions"]:
            entry["transitions"]["c1_to_c2"] = _transition(
                entry["conditions"]["cond1_both_pos"]["paired_ok"],
                entry["conditions"]["cond2_frame_pos"]["paired_ok"],
            )
        if "cond2_frame_pos" in entry["conditions"] and "cond3_frame_delta" in entry["conditions"]:
            entry["transitions"]["c2_to_c3"] = _transition(
                entry["conditions"]["cond2_frame_pos"]["paired_ok"],
                entry["conditions"]["cond3_frame_delta"]["paired_ok"],
            )
        if "cond1_both_pos" in entry["conditions"] and "cond3_frame_delta" in entry["conditions"]:
            entry["transitions"]["c1_to_c3"] = _transition(
                entry["conditions"]["cond1_both_pos"]["paired_ok"],
                entry["conditions"]["cond3_frame_delta"]["paired_ok"],
            )
        if "cond3_frame_delta" in entry["conditions"] and FOLLOWUP_NO_IMAGES_COND in entry["conditions"]:
            entry["transitions"]["c3_to_c3_no_images"] = _transition(
                entry["conditions"]["cond3_frame_delta"]["paired_ok"],
                entry["conditions"][FOLLOWUP_NO_IMAGES_COND]["paired_ok"],
            )
        if "cond3_frame_delta" in entry["conditions"] and FROZEN_ROUTED_CLAMPED_COND in entry["conditions"]:
            entry["transitions"]["c3_to_c4"] = _transition(
                entry["conditions"]["cond3_frame_delta"]["paired_ok"],
                entry["conditions"][FROZEN_ROUTED_CLAMPED_COND]["paired_ok"],
            )
        if "cond1_both_pos" in entry["conditions"] and FROZEN_ROUTED_CLAMPED_COND in entry["conditions"]:
            entry["transitions"]["c1_to_c4"] = _transition(
                entry["conditions"]["cond1_both_pos"]["paired_ok"],
                entry["conditions"][FROZEN_ROUTED_CLAMPED_COND]["paired_ok"],
            )
        per_pair_table.append(entry)

    transition_summary = {}
    for tkey in ("c1_to_c2", "c2_to_c3", "c1_to_c3", "c3_to_c3_no_images", "c3_to_c4", "c1_to_c4"):
        vals = [p["transitions"][tkey] for p in per_pair_table if tkey in p["transitions"]]
        if vals:
            transition_summary[tkey] = dict(Counter(vals))

    return {
        "by_condition": by_condition,
        "transition_summary": transition_summary,
        "per_pair_table": per_pair_table,
    }


def save_json(name: str, data: Any, out_dir: Path = RESULTS_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    stage.replace(path)
    return path


if __name__ == "__main__":
    recs = load_and_verify_eval24()
    det_rows = []
    for r in recs:
        det = read_geometry(r["object"], r["camera"])
        for cond in MAIN_CONDITIONS:
            for f in FRAMES:
                det_rows.append({"id": r["id"], "arm": cond, "frame": f, "answer": det[f]})
    report = score_eval24(recs, det_rows, MAIN_CONDITIONS)
    save_json("deterministic_verification.json", report)
    c1_all = report["by_condition"]["cond1_both_pos"]["groups"]["all"]
    print(f"Verified 24/24 eval_24 pairs: deterministic paired = {c1_all['paired']}/{c1_all['n']} (100.0%)")
    if c1_all["paired"] != 24:
        raise SystemExit("Deterministic verification failed!")
