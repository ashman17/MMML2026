#!/usr/bin/env python3
"""Rebuild compact checkpoint evidence from archived project results. CPU only."""

import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
DATA = ROOT / "evidence"
ARCHIVE = {
    "midterm": "report/idea2_geometric_evidence.tex",
    "mmsi": "idea6_geoground_vggt/outputs/act7a_full1000/act7a_full1000_report.json",
    "mmsi_qwen25": "idea6_geoground_vggt/outputs/act7b_qwen25/act7b_qwen25_report_seed42.json",
    "davis_report": "idea5_learned_grounding/local/run_word_x_v1/report.json",
    "davis_cohort": "idea5_learned_grounding/local/run_word_x_v1/cohort.json",
    "davis_predictions": "idea5_learned_grounding/local/run_word_x_v1/predictions.json",
    "reader": "idea7_ref_frame_reader/eval_24/results/main_summary.json",
    "reader_transfer": "idea7_ref_frame_reader/eval_24/results/transfer_summary.json",
    "audit": "idea7_displacement_audit/results/summary.json",
    "audit_rows": "idea7_displacement_audit/results/per_pair.csv",
    "audit_changes": "idea7_displacement_audit/results/paired_changes.json",
    "audit_oracle": "idea7_displacement_audit/results/oracle_summary.csv",
    "control_manifest": "idea7_ref_frame_pilot/eval_24/pairs.jsonl",
    "discovery_manifest": "idea7_ref_frame_pilot/pairs.jsonl",
    "fresh_manifest": "idea7_displacement_audit/fresh/pairs.jsonl",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(name):
    return json.loads((REPO / ARCHIVE[name]).read_text())


def records(name):
    with (REPO / ARCHIVE[name]).open(newline="") as handle:
        return list(csv.DictReader(handle))


def manifest(name):
    return {
        item["id"]: item
        for item in map(json.loads, (REPO / ARCHIVE[name]).read_text().splitlines())
    }


def primary_davis():
    davis = load("davis_report")
    cohort = load("davis_cohort")
    rows = load("davis_predictions")
    actual = {(row["video"], row["frame"], row["obj"]) for row in rows}
    require(actual == set(map(tuple, cohort["primary"])) and len(actual) == len(rows),
            "DAVIS predictions must match the unique frozen primary keys")
    require({row["config"] for row in rows} == {cohort["config"]} == {davis["config"]},
            "DAVIS artifact configuration mismatch")
    counts = Counter(row["label"] for row in rows)
    require(counts == davis["class_counts"], "DAVIS class counts differ")
    require(len(rows) == davis["expected_primary"] and
            len({row["video"] for row in rows}) == davis["videos"],
            "DAVIS cohort size differs")
    arms = ("raw", "independent", "fixed", "learned")
    scores = {}
    for arm in arms:
        correct = sum(row[arm] == row["label"] for row in rows)
        require(math.isclose(correct / len(rows), davis["accuracy"][arm]),
                f"DAVIS accuracy differs for {arm}")
        scores[arm] = {
            "correct": correct, "balanced_accuracy": davis["balanced_accuracy"][arm],
            "mean_iou": davis["mean_iou"].get(arm),
            "unchanged": davis["dead_band"].get(arm),
        }
    return dict(n=len(rows), videos=davis["videos"], classes=dict(counts), scores=scores,
                paired_ci=davis["learned_minus_independent_ci"],
                combined_protocol_complete=davis["complete"],
                passed=davis["passed"], mmsi_opened=davis["mmsi_opened"])


def mmsi_scores():
    b = load("mmsi")
    for name, group in b["conditions"].items():
        counts = group["by_category"]
        n = sum(row["n"] for row in counts.values())
        correct = sum(row["correct"] for row in counts.values())
        require(n == b["subset_counts"]["all_1000"] and
                math.isclose(correct / n, group["subsets"]["all_1000"]),
                f"MMSI category totals differ for {name}")
    source = (REPO / ARCHIVE["midterm"]).read_text()
    overall = re.search(r"^Overall\s*&\s*1000\s*&\s*26\.5\s*&\s*30\.0", source, re.M)
    camera = re.search(r"^Motion \(Cam\.\)\s*&\s*74\s*&\s*14\.9.*37\.8", source, re.M)
    require(overall and camera, "Midterm baseline rows changed")
    return b


def reader_scores():
    comparisons = load("reader")["results"]["by_condition"]
    transfer = load("reader_transfer")
    qwen = transfer["transfer_qwen_arms"]["by_condition"]
    det = transfer["deterministic_on_predicted"]
    return {
        "verified": {
            "images_only": qwen["ver__images_only"]["groups"]["all"],
            "both_frames": comparisons["cond1_both_pos"]["groups"]["all"],
            "requested_frame": comparisons["cond2_frame_pos"]["groups"]["all"],
            "signed_delta": comparisons["cond3_frame_delta"]["groups"]["all"],
            "routed_clamped": qwen["ver__cond4_routed_clamped"]["groups"]["all"],
        },
        "predicted_v2": {
            "both_frames": qwen["pred_v2__cond1_both_pos"]["groups"]["all"],
            "requested_frame": qwen["pred_v2__cond2_frame_pos"]["groups"]["all"],
            "signed_delta": qwen["pred_v2__cond3_frame_delta"]["groups"]["all"],
            "routed_clamped": qwen["pred_v2__cond4_routed_clamped"]["groups"]["all"],
            "deterministic": det["det__v2_full_sam2vid_raft_ransac"]["groups"]["all"],
        },
        "predicted_v2b": {
            "routed_clamped": qwen["pred_v2b__cond4_routed_clamped"]["groups"]["all"],
            "deterministic": det["det__v2b_flow_consistent_sam2vid_ransac"]["groups"]["all"],
        },
        "router": transfer["router_accuracy"],
    }


def write_csv(name, rows):
    with (DATA / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit_scores():
    audit = load("audit")
    changes = load("audit_changes")["fresh"]["v2_to_candidate"]
    control = manifest("control_manifest")
    fresh = manifest("fresh_manifest")
    require(set(fresh).isdisjoint(set(control) | set(manifest("discovery_manifest"))),
            "Fresh and earlier MOVi manifests share scene IDs")
    rows = [row for row in records("audit_rows") if row["cohort"] == "fresh"]
    for arm, totals in audit["fresh"].items():
        selected = [row for row in rows if row["arm"] == arm]
        require({row["id"] for row in selected} == fresh.keys() and len(selected) == len(fresh),
                f"MOVi cohort mismatch for {arm}")
        for field, key in (("pair_ok", "pair"), ("image_ok", "image"),
                           ("scene_ok", "scene"), ("false_still", "false_still")):
            require(sum(row[field] == "True" for row in selected) == totals[key],
                    f"MOVi aggregate mismatch for {arm}/{key}")
    v2 = [row for row in rows if row["arm"] == "v2"]
    bands = {}
    for band in ("small", "moderate", "large"):
        selected = [row for row in v2 if row["band"] == band]
        bands[band] = dict(n=len(selected), false_still=sum(row["false_still"] == "True" for row in selected))
    write_csv("fresh_v2_displacements.csv", v2)
    oracle = [row for row in records("audit_oracle") if row["cohort"] == "fresh" and row["arm"] == "v2"]
    return dict(**audit, bands=bands, threshold_transitions=changes, oracle_v2=oracle)


def main():
    DATA.mkdir(exist_ok=True)
    summary = dict(mmsi=mmsi_scores(), mmsi_qwen25=load("mmsi_qwen25"),
                   davis=primary_davis(), reader=reader_scores(), motion=audit_scores())
    (DATA / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_csv("source_manifest.csv", [
        dict(role=key, path=path, sha256=hashlib.sha256((REPO / path).read_bytes()).hexdigest())
        for key, path in ARCHIVE.items()
    ])
    print("Verified and saved MMSI, Ref-DAVIS17, MOVi reader, and fresh MOVi evidence.")


if __name__ == "__main__":
    main()

