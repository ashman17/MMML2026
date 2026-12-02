"""Unified post-hoc paired statistical analysis across all Idea 6 conditions (Phase 4 + Pivot C).

Reads strictly local MMSI-Bench gold answers and saved prediction JSONLs, computing
overall & per-category accuracy, paired stratified bootstrap 95% CIs, and exact McNemar p-values.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from idea6_geoground_vggt.mmsi_eval_utils import paired_stratified_bootstrap, parse_answer_letter


def run_unified_analysis() -> dict:
    import collections
    import pyarrow.parquet as pq

    mmsi_parquet = ROOT.parent / "data" / "MMSI_Bench.parquet"
    combined_preds = ROOT / "outputs" / "pivot_c" / "mmsi_preds_combined_all.jsonl"
    assert combined_preds.exists(), f"Missing {combined_preds}"

    tbl = pq.read_table(mmsi_parquet, columns=["id", "question_type", "answer"])
    gold_by_id = {int(tbl["id"][i].as_py()): str(tbl["answer"][i].as_py()).strip().upper() for i in range(tbl.num_rows)}
    cat_by_id = {int(tbl["id"][i].as_py()): str(tbl["question_type"][i].as_py()) for i in range(tbl.num_rows)}

    records = collections.defaultdict(dict)
    with combined_preds.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            c = str(r["condition"])
            iid = int(r["id"])
            pred, pat_idx = parse_answer_letter(r.get("response_text", ""))
            records[c][iid] = {
                "id": iid,
                "category": cat_by_id[iid],
                "gold": gold_by_id[iid],
                "pred": pred,
                "correct": int(pred == gold_by_id[iid]),
            }

    correct_maps = {c: {iid: d["correct"] for iid, d in items.items()} for c, items in records.items()}
    cats_present = sorted({cat_by_id[i] for i in next(iter(correct_maps.values())).keys()})

    out = {"conditions": {}, "paired": {}}
    for c, items in sorted(records.items()):
        n = len(items)
        ok = sum(d["correct"] for d in items.values())
        parsed = sum(1 for d in items.values() if d["pred"] is not None)
        by_cat = {}
        for cat in cats_present:
            sub = [d for d in items.values() if d["category"] == cat]
            by_cat[cat] = {
                "correct": sum(d["correct"] for d in sub),
                "n": len(sub),
                "acc": round(sum(d["correct"] for d in sub) / max(1, len(sub)), 4),
            }
        # Letter distribution check (verify zero A/B bias!)
        letter_dist = collections.Counter(d["pred"] or "NONE" for d in items.values())
        out["conditions"][c] = {
            "correct": ok,
            "n": n,
            "acc": round(ok / max(1, n), 4),
            "parsed_rate": round(parsed / max(1, n), 4),
            "letter_dist": dict(sorted(letter_dist.items())),
            "by_category": by_cat,
        }

    comparisons = [
        ("lora_plus_vggt", "lora_no_vggt"),
        ("lora_plus_vggt", "raw"),
        ("lora_plus_vggt", "vggt_heuristic"),
        ("lora_plus_vggt", "geoground_vggt"),
        ("proj_only_vggt", "raw"),
        ("proj_only_vggt", "geoground_vggt"),
        ("proj_only_vggt", "vggt_heuristic"),
        ("lora_no_vggt", "raw"),
        ("vggt_heuristic", "raw"),
        ("geoground_vggt", "raw"),
    ]
    for a, b in comparisons:
        if a in correct_maps and b in correct_maps:
            key = f"{a}_minus_{b}"
            out["paired"][key] = {
                "overall": paired_stratified_bootstrap(correct_maps[a], correct_maps[b], cat_by_id),
                "by_category": {
                    cat: paired_stratified_bootstrap(
                        {i: v for i, v in correct_maps[a].items() if cat_by_id[i] == cat},
                        {i: v for i, v in correct_maps[b].items() if cat_by_id[i] == cat},
                        cat_by_id,
                    )
                    for cat in cats_present
                },
            }

    out_path = ROOT / "outputs" / "unified_analysis_report.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}\n")
    print("=== CONDITIONS (N=329) ===")
    for c, d in out["conditions"].items():
        cat_str = " | ".join(f"{k.split('(')[-1].rstrip(')')}:{v['acc']*100:.1f}%" for k, v in d["by_category"].items())
        print(f"  {c:16s}: {d['acc']*100:5.1f}% ({d['correct']:3d}/{d['n']})  [{cat_str}]  letters={d['letter_dist']}")
    print("\n=== KEY PAIRED COMPARISONS (Overall, N=329) ===")
    for k, d in out["paired"].items():
        ov = d["overall"]
        print(
            f"  {k:34s}: {ov['mean_diff']*100:+5.1f} pp  95%CI=[{ov['ci95_low']*100:+5.1f}, {ov['ci95_high']*100:+5.1f}] "
            f"(+{ov['corrected']}/-{ov['introduced']}, McNemar p={ov['mcnemar_p']:.5f})"
        )
    return out


if __name__ == "__main__":
    run_unified_analysis()
