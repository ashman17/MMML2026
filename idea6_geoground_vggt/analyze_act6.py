"""Act 6 unified paired statistical analysis across all 423 held-out MMSI-Bench items."""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from idea6_geoground_vggt.mmsi_eval_utils import paired_stratified_bootstrap, parse_answer_letter


def analyze_act6(seed: int = 42) -> dict:
    import pyarrow.parquet as pq

    mmsi_parquet = ROOT.parent / "data" / "MMSI_Bench.parquet"
    tbl = pq.read_table(mmsi_parquet, columns=["id", "question_type", "answer"])
    gold = {int(tbl["id"][i].as_py()): str(tbl["answer"][i].as_py()).strip().upper() for i in range(tbl.num_rows)}
    cat = {int(tbl["id"][i].as_py()): str(tbl["question_type"][i].as_py()) for i in range(tbl.num_rows)}

    recs = collections.defaultdict(dict)  # recs[cond][id] = 0/1

    def _ingest(path: Path, only_direct: bool = True, allowed: set[str] | None = None):
        if not path.exists():
            return
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if only_direct and r.get("regime", "direct") != "direct":
                    continue
                cond = str(r["condition"])
                if allowed is not None and cond not in allowed:
                    continue
                iid = int(r["id"])
                pred, _ = parse_answer_letter(r.get("response_text", ""))
                recs[cond][iid] = int(pred == gold[iid])

    _ingest(ROOT / "outputs" / "mmsi_predictions_qwen3_direct.jsonl", allowed={"raw", "vggt_heuristic"})
    _ingest(ROOT / "outputs" / "act5_dual_channel" / "mmsi_obj_obj_frozen_baselines.jsonl", allowed={"raw", "vggt_heuristic"})
    _ingest(ROOT / "outputs" / "act5_dual_channel" / "mmsi_preds_act5_seed42.jsonl", allowed={"lora_plus_pose_text", "dual_channel_vggt"})
    _ingest(ROOT / "outputs" / "act6_bootstrap" / f"mmsi_preds_act6_seed{seed}.jsonl")

    cam_cats = {"Motion (Cam.)", "Positional Relationship (Cam.–Cam.)"}
    obj_cats = {"Motion (Obj.)", "Positional Relationship (Cam.–Obj.)"}
    core_cats = cam_cats | obj_cats
    oo_cat = "Positional Relationship (Obj.–Obj.)"

    cond_order = [
        "raw",
        "vggt_heuristic",
        "lora_plus_pose_text",
        "boot_lora_no_vggt",
        "boot_lora_pose_text",
        "boot_dual_channel_vggt",
    ]

    report = {"seed": seed, "conditions": {}, "paired": {}}
    print("\n=== ACT 6 UNIFIED COMPARISON (DIRECT DECODING, N=423) ===")
    for cond in cond_order:
        if cond not in recs:
            continue
        m = recs[cond]
        all_ids = list(m.keys())
        core_ids = [i for i in all_ids if cat[i] in core_cats]
        cam_ids = [i for i in all_ids if cat[i] in cam_cats]
        obj_ids = [i for i in all_ids if cat[i] in obj_cats]
        co_ids = [i for i in all_ids if cat[i] == "Positional Relationship (Cam.–Obj.)"]
        oo_ids = [i for i in all_ids if cat[i] == oo_cat]
        all_obj_ids = obj_ids + oo_ids  # All 256 object-involved questions!

        def _acc(ids):
            return round(sum(m[i] for i in ids) / max(1, len(ids)), 4)

        by_cat = {
            c: {
                "correct": sum(m[i] for i in all_ids if cat[i] == c),
                "n": sum(1 for i in all_ids if cat[i] == c),
                "acc": _acc([i for i in all_ids if cat[i] == c]),
            }
            for c in sorted({cat[i] for i in all_ids})
        }
        report["conditions"][cond] = {
            "all_423": _acc(all_ids),
            "core_329": _acc(core_ids),
            "cam_only_167": _acc(cam_ids),
            "obj_anch_162": _acc(obj_ids),
            "all_obj_256": _acc(all_obj_ids),
            "cam_obj_86": _acc(co_ids),
            "obj_obj_94": _acc(oo_ids),
            "by_category": by_cat,
        }
        print(
            f"  {cond:24s} | All423={_acc(all_ids)*100:5.1f}% | Core329={_acc(core_ids)*100:5.1f}% "
            f"| Cam167={_acc(cam_ids)*100:5.1f}% | Obj162={_acc(obj_ids)*100:5.1f}% "
            f"| CamObj86={_acc(co_ids)*100:5.1f}% | ObjObj94={_acc(oo_ids)*100:5.1f}%"
        )

    common_ids = sorted(set.intersection(*(set(recs[c].keys()) for c in cond_order if c in recs)))
    subsets = {
        "all_423": common_ids,
        "core_329": [i for i in common_ids if cat[i] in core_cats],
        "cam_only_167": [i for i in common_ids if cat[i] in cam_cats],
        "obj_anch_162": [i for i in common_ids if cat[i] in obj_cats],
        "all_obj_256": [i for i in common_ids if cat[i] in (obj_cats | {oo_cat})],
        "cam_obj_86": [i for i in common_ids if cat[i] == "Positional Relationship (Cam.–Obj.)"],
        "obj_obj_94": [i for i in common_ids if cat[i] == oo_cat],
    }
    pairs = [
        ("boot_dual_channel_vggt", "raw"),
        ("boot_dual_channel_vggt", "vggt_heuristic"),
        ("boot_dual_channel_vggt", "boot_lora_no_vggt"),
        ("boot_dual_channel_vggt", "boot_lora_pose_text"),
        ("boot_lora_pose_text", "raw"),
        ("boot_lora_pose_text", "vggt_heuristic"),
        ("boot_lora_pose_text", "boot_lora_no_vggt"),
        ("boot_lora_pose_text", "lora_plus_pose_text"),
        ("boot_lora_no_vggt", "raw"),
    ]
    print("\n--- Key Paired Comparisons (DIRECT) ---")
    for a, b in pairs:
        if a not in recs or b not in recs:
            continue
        k = f"{a}_minus_{b}"
        report["paired"][k] = {
            sn: paired_stratified_bootstrap(
                {i: recs[a][i] for i in sids}, {i: recs[b][i] for i in sids}, cat
            )
            for sn, sids in subsets.items()
        }
        al = report["paired"][k]["all_423"]
        cr = report["paired"][k]["core_329"]
        ob = report["paired"][k]["all_obj_256"]
        oo = report["paired"][k]["obj_obj_94"]
        print(
            f"  {k:44s} | All423={al['mean_diff']*100:+5.1f}pp (p={al['mcnemar_p']:.4f}) "
            f"| Core329={cr['mean_diff']*100:+5.1f}pp (p={cr['mcnemar_p']:.4f}) "
            f"| AllObj256={ob['mean_diff']*100:+5.1f}pp (p={ob['mcnemar_p']:.4f}) "
            f"| ObjObj94={oo['mean_diff']*100:+5.1f}pp (p={oo['mcnemar_p']:.4f})"
        )

    out_path = ROOT / "outputs" / "act6_bootstrap" / f"act6_unified_report_seed{seed}.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_path}")
    return report


if __name__ == "__main__":
    analyze_act6()
