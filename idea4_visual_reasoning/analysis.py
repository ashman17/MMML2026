"""Paired scoring, clustered uncertainty, and blinded intermediate-state audits."""
from __future__ import annotations

import csv
import html
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .data import checked_manifest, read_json, score_answers, sha256_file, write_json
from .render import render
from .state import digest

COMPARISONS = (
    ("a_visual", "a_packaging", "PRIMARY: human-state visual feedback"),
    ("a_text_state", "a_raw", "Extra structured evidence"),
    ("a_packaging", "a_text_state", "Packaging effect"),
    ("b_visual_feedback", "b_text_feedback", "Model-state visual feedback"),
    ("b_visual_feedback", "b_visual_withheld", "Fixed-state render withholding"),
    ("b_visual_feedback", "a_raw", "Complete visual loop versus raw images (unequal call budgets)"),
    ("b_text_feedback", "a_raw", "Structured text loop versus raw images (unequal call budgets)"),
)
AUDIT_FIELDS = ("grounding_error", "correspondence_error", "reference_frame_error", "schematic_error")


def paired_stats(a, b, groups, reps=2000, seed=0):
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    if not len(a) or len(a) != len(b) or len(a) != len(groups):
        raise ValueError("Paired comparisons require equal nonempty arrays")
    delta = a - b
    group_indices = defaultdict(list)
    for i, group in enumerate(groups):
        group_indices[group].append(i)
    units = [np.asarray(v) for _, v in sorted(group_indices.items())]
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(reps):
        selected = np.concatenate([units[i] for i in rng.integers(0, len(units), len(units))])
        boot.append(float(delta[selected].mean()))
    wins, losses = int((delta == 1).sum()), int((delta == -1).sum())
    discordant = wins + losses
    p = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1)) / 2**discordant) if discordant else 1.0
    return {"n": len(a), "image_groups": len(units), "delta": float(delta.mean()),
            "ci95": np.quantile(boot, [0.025, 0.975]).tolist() if boot else None,
            "corrected": wins, "introduced_errors": losses,
            "mcnemar_exact_p": p if len(units) == len(a) else None,
            "mcnemar_note": "Omitted for correlated questions" if len(units) != len(a) else "Secondary, unadjusted"}


def audit_summary(run_dir):
    path = Path(run_dir) / "audit" / "reviews.csv"
    if not path.exists():
        return {"reviewed_states": 0, "message": "No independent state audit available"}
    with path.open() as f:
        rows = list(csv.DictReader(f))
    expected = {(p.parent.name, p.stem): digest(read_json(p)) for p in (Path(run_dir) / "states").glob("*/*.json")}
    seen, reviewed = set(), []
    for row in rows:
        key = (row["id"], row["stage"])
        if key in seen or key not in expected or row["state_sha256"] != expected[key]:
            raise ValueError("Duplicate, unexpected, or stale intermediate-state audit")
        seen.add(key)
        if row["reviewer"].strip():
            if any(row[k] not in ("yes", "no", "unknown", "not_applicable") for k in AUDIT_FIELDS):
                raise ValueError("Completed audits require every error field")
            reviewed.append(row)
    summary = {"reviewed_states": len(reviewed), "available_states": len(expected)}
    for field in AUDIT_FIELDS:
        counts = Counter(r[field] for r in reviewed)
        denominator = counts["yes"] + counts["no"]
        summary[field] = {"counts": dict(counts), "assessed": denominator,
                          "error_rate": counts["yes"] / denominator if denominator else None}
    return summary


def analyze(run_dir, dataset, bootstrap=2000):
    run_dir = Path(run_dir)
    config = read_json(run_dir / "run_config.json")
    if sha256_file(dataset) != config["dataset_sha256"]:
        raise ValueError("Scoring dataset differs from the pinned inference dataset")
    gold = score_answers(dataset)
    records = [read_json(p) for p in sorted((run_dir / "records").glob("*.json"))]
    expected = {(item["id"], condition) for item in config["items"] for condition in config["conditions"]}
    by_key = {}
    for record in records:
        key = record["id"], record["condition"]
        if key not in expected or key in by_key or record["synthetic"] != config["synthetic"]:
            raise ValueError("Unexpected, duplicate, or mixed mock/real prediction")
        by_key[key] = record
    calls = {}
    if (run_dir / "calls.jsonl").exists():
        for line in (run_dir / "calls.jsonl").read_text().splitlines():
            call = json.loads(line)
            calls[call["key"]] = call
    score, conditions, category_rows = {}, {}, []
    for condition in config["conditions"]:
        statuses, costs, values, state_coverages = Counter(), [], [], []
        for item in config["items"]:
            record = by_key.get((item["id"], condition), {"pred": None, "status": "missing", "calls": []})
            correct = record["status"] == "ok" and record["pred"] == gold[item["id"]]
            score[item["id"], condition] = int(correct)
            values.append(int(correct))
            statuses[record["status"]] += 1
            costs.extend(calls[k] for k in record["calls"])
            if record.get("state_coverage") is not None:
                state_coverages.append(record["state_coverage"])
        conditions[condition] = {"n": len(values), "correct": sum(values), "accuracy": float(np.mean(values)),
                                 "statuses": dict(statuses), "accounted_calls": len(costs),
                                 "latency_seconds": sum(c["latency_seconds"] for c in costs),
                                 "input_tokens": sum(c["input_tokens"] for c in costs) if costs and all(c["input_tokens"] is not None for c in costs) else None,
                                 "output_tokens": sum(c["output_tokens"] for c in costs) if costs and all(c["output_tokens"] is not None for c in costs) else None,
                                 "state_coverage": {"states_logged": len(state_coverages),
                                     "no_observations": sum(s["observations"] == 0 for s in state_coverages),
                                     "known_camera_2_pose": sum(s["known_camera_2_pose"] for s in state_coverages),
                                     "known_query_frame": sum(s["query_frame_known"] for s in state_coverages)}}
        for category in sorted({i["category"] for i in config["items"]}):
            subset = [i for i in config["items"] if i["category"] == category]
            category_rows.append({"condition": condition, "category": category, "n": len(subset),
                                  "correct": sum(score[i["id"], condition] for i in subset)})
    comparisons = []
    for a, b, label in COMPARISONS:
        if a not in config["conditions"] or b not in config["conditions"]:
            continue
        result = paired_stats([score[i["id"], a] for i in config["items"]],
                              [score[i["id"], b] for i in config["items"]],
                              [i["image_group"] for i in config["items"]], bootstrap)
        comparisons.append({"a": a, "b": b, "label": label, **result})
    summary = {"synthetic": config["synthetic"], "partition": config["partition"],
               "analysis_code_sha256": sha256_file(__file__), "bootstrap_replicates": bootstrap, "analysis_seed": 0,
               "completed_records": len(records), "expected_records": len(expected),
               "conditions": conditions, "comparisons": comparisons, "by_category": category_rows,
               "unique_physical_calls": len(calls), "state_audit": audit_summary(run_dir)}
    write_json(run_dir / "summary.json", summary)
    with (run_dir / "per_category.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "category", "n", "correct"])
        w.writeheader()
        w.writerows(category_rows)
    title = "SYNTHETIC PIPELINE CHECK — NOT MODEL RESULTS" if config["synthetic"] else "Visual intermediate reasoning pilot"
    lines = [f"# {title}", "", f"Partition: {config['partition']}. Records: {len(records)}/{len(expected)}.",
             "", f"Model: `{config['backend']['model']}`; revision: `{config['backend']['revision']}`.",
             f"Dataset SHA-256: `{config['dataset_sha256']}`.",
             "", "All selected items remain in the denominator. Failed and missing predictions score zero; missing records mean the run is incomplete.",
             "", "| Condition | Correct / N | Accuracy | Non-ok records |", "|---|---:|---:|---:|"]
    for name, result in conditions.items():
        lines.append(f"| {name} | {result['correct']} / {result['n']} | {result['accuracy']:.1%} | {result['n'] - result['statuses'].get('ok', 0)} |")
    lines += ["", "| Paired comparison | Difference (pp) | 95% interval (pp) | Corrected | Introduced errors |",
              "|---|---:|---:|---:|---:|"]
    for result in comparisons:
        interval = "disabled" if result["ci95"] is None else " to ".join(f"{v*100:.1f}" for v in result["ci95"])
        lines.append(f"| {result['label']} | {result['delta']*100:.1f} | {interval} | {result['corrected']} | {result['introduced_errors']} |")
    lines += ["", "Intervals use paired bootstrap resampling of shared-image groups (seed 0). "
              "Secondary exact McNemar results are in summary.json when groups are independent. "
              "These are exploratory comparisons; no multiple-comparison adjustment is applied.",
              "", "## Category breakdown", "", "| Condition | Category | Correct / N |", "|---|---|---:|"]
    lines += [f"| {r['condition']} | {r['category']} | {r['correct']} / {r['n']} |" for r in category_rows]
    lines += ["", "## Evidence quality and cost", "",
              f"Independent state audits completed: {summary['state_audit']['reviewed_states']}.",
              f"Unique physical model calls: {len(calls)}. Per-condition accounting includes shared construction prefixes; totals across conditions double-count those shared calls.",
              "Token totals, latency, failure types and audit error rates are in summary.json. A missing token count remains null, never zero.",
              "", "## Interpretation", ""]
    if config["synthetic"]:
        lines.append("Mock responses test orchestration only. None of these numbers measures Qwen, visual reasoning, or human-checked representation quality.")
    elif len(records) != len(expected):
        lines.append("Incomplete run. Resume with the same configuration before interpreting accuracy differences.")
    else:
        for result in comparisons:
            ci = result["ci95"]
            finding = ("positive paired evidence in this pilot" if ci and ci[0] > 0 else
                       "negative paired evidence in this pilot" if ci and ci[1] < 0 else "inconclusive")
            lines.append(f"- {result['label']}: {finding}.")
        lines.append("\nInterpret gains alongside audited state quality. Human assistance, public benchmark exposure, model specificity, and small per-category samples limit generalization.")
    (run_dir / "report.md").write_text("\n".join(lines) + "\n")
    return summary


def make_audit(run_dir, packet):
    run_dir, packet = Path(run_dir), Path(packet)
    out = run_dir / "audit"
    if out.exists():
        raise ValueError("Refusing to overwrite independent audit labels")
    config = read_json(run_dir / "run_config.json")
    packet_manifests = [checked_manifest(packet / name) for name in ("selection.json", "manifest.json") if (packet / name).exists()]
    if config["manifest_sha256"] not in {m["manifest_sha256"] for m in packet_manifests}:
        raise ValueError("Audit packet does not match the inference selection")
    items = {str(i["id"]): i for i in config["items"]}
    out.mkdir()
    rows, sections = [], []
    for path in sorted((run_dir / "states").glob("*/*.json")):
        ident, stage = path.parent.name, path.stem
        state = read_json(path)
        images = [(packet / "items" / ident / f"image_{i}.png").read_bytes() for i in (1, 2)]
        # Reviewer sees input images, stem, state and rendering, never the model answer.
        board_name, state_name = f"{ident}_{stage}.png", f"{ident}_{stage}.json"
        (out / board_name).write_bytes(render(images, state))
        write_json(out / state_name, state)
        rows.append({"id": ident, "stage": stage, "state_sha256": digest(state), "reviewer": "",
                     **{k: "" for k in AUDIT_FIELDS}, "notes": ""})
        sections.append(f'<section><h2>{ident} / {stage}</h2><p>{html.escape(items[ident]["stem"])}</p>'
                        f'<img width="100%" src="{board_name}"><p><a href="{state_name}">State record</a></p></section>')
    with (out / "reviews.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "stage", "state_sha256", "reviewer", *AUDIT_FIELDS, "notes"])
        writer.writeheader()
        writer.writerows(rows)
    (out / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Blinded state audit</title>'
        '<style>body{font:18px system-ui;max-width:1280px;margin:32px auto}section{margin:40px 0}</style>'
        '<h1>Intermediate-state audit</h1><p>Error fields: yes / no / unknown / not_applicable. '
        'Assess evidence fidelity independently of final answers. Synthetic=' + str(config["synthetic"]) + '</p>' + ''.join(sections))
    return {"states": len(rows), "path": str(out)}
