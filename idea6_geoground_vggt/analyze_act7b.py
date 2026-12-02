"""Act 7b unified paired statistical analysis for Qwen2.5-VL-7B cross-family transfer (N=423)."""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from idea6_geoground_vggt.mmsi_eval_utils import paired_stratified_bootstrap, parse_answer_letter


def analyze_act7b(seed: int = 42) -> dict:
    import pyarrow.parquet as pq

    mmsi_parquet = ROOT.parent / "data" / "MMSI_Bench.parquet"
    tbl = pq.read_table(mmsi_parquet, columns=["id", "question_type", "answer"])
    gold = {int(tbl["id"][i].as_py()): str(tbl["answer"][i].as_py()).strip().upper() for i in range(tbl.num_rows)}
    cat = {int(tbl["id"][i].as_py()): str(tbl["question_type"][i].as_py()) for i in range(tbl.num_rows)}

    out_dir = ROOT / "outputs" / "act7b_qwen25"
    pred_path = out_dir / f"mmsi_preds_qwen25_seed{seed}.jsonl"
    recs: dict[str, dict[int, int]] = collections.defaultdict(dict)
    with pred_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            iid = int(r["id"])
            pred, _ = parse_answer_letter(r.get("response_text", ""))
            recs[str(r["condition"])][iid] = int(pred == gold[iid])

    cam_cats = {"Motion (Cam.)", "Positional Relationship (Cam.–Cam.)"}
    obj_cats = {"Motion (Obj.)", "Positional Relationship (Cam.–Obj.)"}
    core_cats = cam_cats | obj_cats
    oo_cat = "Positional Relationship (Obj.–Obj.)"

    cond_order = [
        "qwen25_raw",
        "qwen25_vggt_heuristic",
        "qwen25_boot_lora_no_vggt",
        "qwen25_boot_lora_pose_text",
    ]
    common_ids = sorted(set.intersection(*(set(recs[c].keys()) for c in cond_order)))
    subsets = {
        "all_423": common_ids,
        "core_329": [i for i in common_ids if cat[i] in core_cats],
        "cam_only_167": [i for i in common_ids if cat[i] in cam_cats],
        "obj_anch_162": [i for i in common_ids if cat[i] in obj_cats],
        "cam_obj_86": [i for i in common_ids if cat[i] == "Positional Relationship (Cam.–Obj.)"],
        "obj_obj_94": [i for i in common_ids if cat[i] == oo_cat],
    }

    def _acc(m: dict[int, int], ids: list[int]) -> float:
        return round(sum(m[i] for i in ids) / max(1, len(ids)), 4)

    report = {"seed": seed, "conditions": {}, "paired": {}}
    print("\n=== ACT 7b: QWEN2.5-VL-7B CROSS-VLM TRANSFER (N=423) ===")
    for cond in cond_order:
        m = recs[cond]
        by_cat = {
            c: {
                "correct": sum(m[i] for i in common_ids if cat[i] == c),
                "n": sum(1 for i in common_ids if cat[i] == c),
                "acc": _acc(m, [i for i in common_ids if cat[i] == c]),
            }
            for c in sorted({cat[i] for i in common_ids})
        }
        sub_accs = {k: _acc(m, ids) for k, ids in subsets.items()}
        report["conditions"][cond] = {**sub_accs, "by_category": by_cat}
        print(
            f"  {cond:27s} | All423={sub_accs['all_423']*100:5.1f}% | Core329={sub_accs['core_329']*100:5.1f}% "
            f"| Cam167={sub_accs['cam_only_167']*100:5.1f}% | Obj162={sub_accs['obj_anch_162']*100:5.1f}% "
            f"| CamObj86={sub_accs['cam_obj_86']*100:5.1f}% | ObjObj94={sub_accs['obj_obj_94']*100:5.1f}%"
        )

    pairs = [
        ("qwen25_boot_lora_pose_text", "qwen25_raw"),
        ("qwen25_boot_lora_pose_text", "qwen25_vggt_heuristic"),
        ("qwen25_boot_lora_pose_text", "qwen25_boot_lora_no_vggt"),
        ("qwen25_boot_lora_no_vggt", "qwen25_raw"),
        ("qwen25_vggt_heuristic", "qwen25_raw"),
    ]
    print("\n=== PAIRED STRATIFIED BOOTSTRAP & EXACT MCNEMAR ===")
    for a, b in pairs:
        key = f"{a}_minus_{b}"
        report["paired"][key] = {}
        print(f"\n[{a} - {b}]")
        for sname, sids in subsets.items():
            st = paired_stratified_bootstrap(
                {i: recs[a][i] for i in sids},
                {i: recs[b][i] for i in sids},
                {i: cat[i] for i in sids},
                n_resamples=2000,
                seed=0,
            )
            report["paired"][key][sname] = st
            print(
                f"  {sname:14s}: diff={st['mean_diff']*100:+5.1f} pp "
                f"95%CI=[{st['ci95_low']*100:+5.1f}, {st['ci95_high']*100:+5.1f}] "
                f"(+{st['corrected']}/-{st['introduced']}, p={st['mcnemar_p']:.5f})"
            )

    out_path = out_dir / f"act7b_qwen25_report_seed{seed}.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_path}")
    return report


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    analyze_act7b(seed=seed)
