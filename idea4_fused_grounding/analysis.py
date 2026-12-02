"""Paired scoring and audit summaries. Gold is read only here."""

import csv
from collections import Counter

from idea4_visual_reasoning import data
from idea4_world_state.analysis import load_gold, paired_bootstrap, record_is_correct
from idea4_world_state.backend import canonical_json
from idea4_world_state.calllog import cache_path
from . import evidence, runner, selection

PAIRS = (
    ("fused_graph", "localized", "Cam-Obj", "primary"),
    ("pose", "raw", "all", "legacy pose hints"),
    ("fused_graph", "pose", "Cam-Cam", "camera frame conversion"),
    ("fused_graph", "sparse", "all", "prior graph workflow"),
    ("fused_graph", "fused_flat", "all", "graph organization"),
    ("annotated", "neutral", "all", "annotated presentation"),
)


def _load_outputs(run_dir, config, summary, items, gold):
    records, states, costs = {}, {}, {}
    for item in items:
        item_id = str(item["id"])
        record = data.read_json(run_dir / "records" / f"{item_id}.json")
        if (record["id"] != item_id or record["category"] != item["category"]
                or record["evidence_sha256"] != summary["evidence"][item_id]
                or set(record["answers"]) != set(config["conditions"])):
            raise ValueError(f"Invalid paired record for item {item_id}")
        states[item_id] = runner.read_evidence(run_dir, item_id, record["evidence_sha256"])
        records[item_id] = {}
        for condition, answer in record["answers"].items():
            keys = [answer["call"]]
            if condition == "sparse":
                keys.append(record["extraction_calls"].get("sparse_extraction"))
            elif condition not in ("raw", "pose"):
                keys.append(record["extraction_calls"].get("localization"))
            for key in filter(None, keys):
                if key not in costs:
                    costs[key] = data.read_json(cache_path(config["cache"], key))
            records[item_id][condition] = {
                **answer, "correct": record_is_correct(answer["status"], answer["pred"], gold[item_id]),
                "calls": [key for key in keys if key],
            }
    return records, states, costs


def _usage(keys, calls):
    entries = [calls[key] for key in set(keys)]
    totals = {"unique_calls": len(entries)}
    for field in ("input_tokens", "output_tokens", "latency_seconds"):
        values = [entry[field] for entry in entries if entry[field] is not None]
        totals[field] = sum(values) if values else None
        totals[f"{field}_reported_calls"] = len(values)
    return totals


def _tables(config, items, records, costs, pairs):
    scores, comparisons = [], []
    for category in ("all", *selection.CATEGORIES):
        subset = [row for row in items if category in ("all", row["category"])]
        for condition in config["conditions"]:
            rows = [records[str(item["id"])][condition] for item in subset]
            correct = sum(row["correct"] for row in rows)
            scores.append({
                "category": category, "condition": condition, "n": len(rows), "correct": correct,
                "accuracy": correct / len(rows) if rows else None,
                "statuses": dict(Counter(row["status"] for row in rows)),
                **_usage([key for row in rows for key in row["calls"]], costs),
            })
    for x, y, category, role in pairs:
        subset = [row for row in items if category in ("all", row["category"])]
        comparisons.append({
            "x": x, "y": y, "category": category, "role": role,
            **paired_bootstrap(
                (records[str(item["id"])][x]["correct"] for item in subset),
                (records[str(item["id"])][y]["correct"] for item in subset),
                [item["category"] for item in subset],
            ),
        })
    return {"scores": scores, "paired": comparisons, "unique_model_usage": _usage(costs, costs)}


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersect = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersect
    return intersect / union


def _grounding_summary(items, states, labels):
    result = {}
    for category in selection.CATEGORIES:
        ids = [str(row["id"]) for row in items if row["category"] == category]
        stats = {
            "items": len(ids), "items_with_edge": sum(bool(states[i]["relations"]) for i in ids),
            "items_with_box": sum(bool((states[i]["localization"] or {}).get("box")) for i in ids),
            "geometry_seconds_sum": sum(states[i]["geometry_seconds"] or 0 for i in ids),
            "abstentions": dict(Counter(states[i]["abstention"] for i in ids if states[i]["abstention"])),
            "localization_errors": dict(Counter(states[i]["localization_error"] for i in ids
                                                if states[i]["localization_error"])),
            "reviewed": labels is not None,
        }
        if labels:
            edge_labels, box_iou, frames = [], [], []
            for item_id in ids:
                row = labels["items"][item_id]
                edge_labels.extend(row["edges"].values())
                local = states[item_id]["localization"] or {}
                if row["reference_camera"] in evidence.CAMERAS:
                    frames.append(local.get("query_camera") == row["reference_camera"])
                if row["oracle_box"]:
                    oracle = evidence.parse_localization(canonical_json(row["oracle_box"]))
                    box_iou.append(iou(local["box"], oracle["box"])
                                   if local.get("box") and local["source_image"] == oracle["source_image"] else 0)
            stats.update(
                edge_labels=dict(Counter(edge_labels)), boxes_reviewed=len(box_iou),
                boxes_iou_at_least_half=sum(value >= 0.5 for value in box_iou),
                mean_box_iou=sum(box_iou) / len(box_iou) if box_iou else None,
                frames_reviewed=len(frames), frames_correct=sum(frames),
            )
        result[category] = stats
    return result


def analyze(args):
    config, summary = runner.read_run(args.run)
    if config["family"] != "qwen3":
        raise ValueError("--run must be the main Qwen3 run")
    chosen = selection.checked(args.selection)
    if chosen["sha256"] != config["selection_sha256"]:
        raise ValueError("Analysis selection does not match the run")
    selection.check_dataset(args.dataset, chosen["dataset_sha256"])
    items = [item for item in chosen["items"] if item["partition"] == config["partition"]]
    gold = load_gold(args.dataset)
    if any(gold.get(str(item["id"])) not in {"A", "B", "C", "D"} for item in items):
        raise ValueError("Missing or invalid gold label for a selected item")
    records, states, costs = _load_outputs(args.run, config, summary, items, gold)
    labels = runner.audit_labels(args.audit, config, summary, args.run) if args.audit else None
    output = {
        "mock": config["mock"], "partition": config["partition"], "selection_counts": chosen["counts"],
        "prior_eval_id_overlap": sum(item["prior_eval_id"] for item in items),
        "prior_eval_image_group_overlap": sum(item["prior_eval_group"] for item in items),
        "qwen3": _tables(config, items, records, costs, PAIRS),
        "grounding": _grounding_summary(items, states, labels),
    }
    all_records = {"qwen3": records}
    if args.qwen25_run:
        other, other_summary = runner.read_run(args.qwen25_run)
        if (other["family"] != "qwen25" or other["source_run_sha256"] != config["sha256"]
                or other["source_evidence"] != summary["evidence"] or other["freeze_sha256"] != config["freeze_sha256"]):
            raise ValueError("Qwen2.5 run did not use this Qwen3 evaluation and evidence")
        second, _, second_costs = _load_outputs(args.qwen25_run, other, other_summary, items, gold)
        pairs = (("pose", "raw", "all", "legacy pose hints"),
                 ("fused_graph", "pose", "all", "fusion versus pose hints"))
        output["qwen25"] = _tables(other, items, second, second_costs, pairs)
        categories = [item["category"] for item in items]
        output["qwen3_minus_qwen25"] = {
            condition: paired_bootstrap(
                (records[str(item["id"])][condition]["correct"] for item in items),
                (second[str(item["id"])][condition]["correct"] for item in items), categories,
            ) for condition in runner.SECONDARY
        }
        all_records["qwen25"] = second

    selection.new_directory(args.out)
    data.write_json(args.out / "summary.json", output)
    with (args.out / "outcomes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("family", "id", "category", "condition", "status", "prediction", "gold", "correct"))
        for family, family_records in all_records.items():
            for item in items:
                item_id = str(item["id"])
                for condition, row in family_records[item_id].items():
                    writer.writerow((family, item_id, item["category"], condition, row["status"], row["pred"],
                                     gold[item_id], int(row["correct"])))
    write_report(args.out / "report.md", output)
    return output


def write_report(path, result):
    title = "# MOCK fused grounding pilot" if result["mock"] else "# Fused grounding pilot"
    lines = [
        title, "", f"Partition {result['partition']}. Each condition uses the full selected denominator.",
        "Intervals use 2,000 paired bootstrap draws stratified by category. "
        "The pilot is exploratory. Historical full-benchmark scores describe different populations.",
        f"Prior evaluation overlap by item and image group: {result['prior_eval_id_overlap']} and "
        f"{result['prior_eval_image_group_overlap']}.", "",
    ]
    for family in ("qwen3", "qwen25"):
        if family not in result:
            continue
        lines.extend([f"## {family}", "", "| Category | Condition | Correct / N |", "|---|---|---:|"])
        for row in result[family]["scores"]:
            lines.append(f"| {row['category']} | {row['condition']} | {row['correct']} / {row['n']} |")
        lines.extend(["", "| Comparison | Category | Δ pp | 95% interval | Corrected / introduced |",
                      "|---|---|---:|---:|---:|"])
        for row in result[family]["paired"]:
            if row["n"]:
                lines.append(f"| {row['x']} − {row['y']} | {row['category']} | {100 * row['diff']:.1f} | "
                             f"{100 * row['ci_low']:.1f} to {100 * row['ci_high']:.1f} | "
                             f"{row['corrected']} / {row['introduced']} |")
        lines.append("")
    lines.extend(["## Grounding", ""])
    for category, metrics in result["grounding"].items():
        lines.append(f"- {category} emitted an edge on {metrics['items_with_edge']}/{metrics['items']} items. "
                     f"Independent review {'available' if metrics['reviewed'] else 'pending'}.")
    lines.extend(["", "See summary.json for coverage, audit metrics, token counts, latency, and model comparisons. "
                  "Per-condition costs include applicable shared construction calls."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
