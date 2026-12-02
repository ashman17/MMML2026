"""Act 7a unified paired statistical analysis across ALL 1,000 held-out MMSI-Bench items."""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from idea6_geoground_vggt.mmsi_eval_utils import paired_stratified_bootstrap, parse_answer_letter


def analyze_act7a() -> dict:
    import pyarrow.parquet as pq

    mmsi_parquet = ROOT.parent / "data" / "MMSI_Bench.parquet"
    tbl = pq.read_table(mmsi_parquet, columns=["id", "question_type", "answer", "images"])
    gold = {int(tbl["id"][i].as_py()): str(tbl["answer"][i].as_py()).strip().upper() for i in range(tbl.num_rows)}
    cat = {int(tbl["id"][i].as_py()): str(tbl["question_type"][i].as_py()) for i in range(tbl.num_rows)}
    n_imgs = {int(tbl["id"][i].as_py()): len(tbl["images"][i].as_py()) for i in range(tbl.num_rows)}

    recs: dict[str, dict[int, int]] = collections.defaultdict(dict)

    def _ingest_423(path: Path, target_key: str, source_cond: str):
        if not path.exists():
            return
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("regime", "direct") != "direct":
                    continue
                if str(r["condition"]) != source_cond:
                    continue
                iid = int(r["id"])
                pred, _ = parse_answer_letter(r.get("response_text", ""))
                recs[target_key][iid] = int(pred == gold[iid])

    def _ingest_577(path: Path, target_key: str):
        if not path.exists():
            return
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                iid = int(r["id"])
                pred, _ = parse_answer_letter(r.get("response_text", ""))
                recs[target_key][iid] = int(pred == gold[iid])

    # Load 423-item predictions
    p_core = ROOT / "outputs" / "mmsi_predictions_qwen3_direct.jsonl"
    p_oo = ROOT / "outputs" / "act5_dual_channel" / "mmsi_obj_obj_frozen_baselines.jsonl"
    p_s42 = ROOT / "outputs" / "act6_bootstrap" / "mmsi_preds_act6_seed42.jsonl"
    p_s123 = ROOT / "outputs" / "act6_bootstrap" / "mmsi_preds_act6_seed123.jsonl"

    _ingest_423(p_core, "raw", "raw")
    _ingest_423(p_oo, "raw", "raw")
    _ingest_423(p_core, "vggt_heuristic", "vggt_heuristic")
    _ingest_423(p_oo, "vggt_heuristic", "vggt_heuristic")

    _ingest_423(p_s42, "boot_lora_no_vggt_s42", "boot_lora_no_vggt")
    _ingest_423(p_s123, "boot_lora_no_vggt_s123", "boot_lora_no_vggt")
    _ingest_423(p_s42, "boot_lora_pose_text_s42", "boot_lora_pose_text")
    _ingest_423(p_s123, "boot_lora_pose_text_s123", "boot_lora_pose_text")

    # Load 577-item predictions
    a7_dir = ROOT / "outputs" / "act7a_full1000"
    _ingest_577(a7_dir / "preds_rest577_raw_s0.jsonl", "raw")
    _ingest_577(a7_dir / "preds_rest577_vggt_heuristic_s0.jsonl", "vggt_heuristic")
    _ingest_577(a7_dir / "preds_rest577_boot_lora_no_vggt_s42.jsonl", "boot_lora_no_vggt_s42")
    _ingest_577(a7_dir / "preds_rest577_boot_lora_no_vggt_s123.jsonl", "boot_lora_no_vggt_s123")
    _ingest_577(a7_dir / "preds_rest577_boot_lora_pose_text_s42.jsonl", "boot_lora_pose_text_s42")
    _ingest_577(a7_dir / "preds_rest577_boot_lora_pose_text_s123.jsonl", "boot_lora_pose_text_s123")

    cond_order = [
        "raw",
        "vggt_heuristic",
        "boot_lora_no_vggt_s42",
        "boot_lora_no_vggt_s123",
        "boot_lora_pose_text_s42",
        "boot_lora_pose_text_s123",
    ]
    for c in cond_order:
        assert len(recs[c]) == 1000, f"{c} has {len(recs[c])} items, expected 1000"

    all_ids = sorted(gold.keys())
    core_cats = {
        "Motion (Cam.)",
        "Positional Relationship (Cam.–Cam.)",
        "Motion (Obj.)",
        "Positional Relationship (Cam.–Obj.)",
    }
    seen_cats = core_cats | {"Positional Relationship (Obj.–Obj.)"}
    attr_cats = {"Attribute (Appr.)", "Attribute (Meas.)"}
    reg_cats = {
        "Positional Relationship (Cam.–Reg.)",
        "Positional Relationship (Obj.–Reg.)",
        "Positional Relationship (Reg.–Reg.)",
    }

    subsets = {
        "all_1000": all_ids,
        "core_329": [i for i in all_ids if cat[i] in core_cats and n_imgs[i] == 2],
        "seen_423": [i for i in all_ids if cat[i] in seen_cats and n_imgs[i] == 2],
        "unseen_577": [i for i in all_ids if not (cat[i] in seen_cats and n_imgs[i] == 2)],
        "unseen_2img_387": [i for i in all_ids if not (cat[i] in seen_cats and n_imgs[i] == 2) and n_imgs[i] == 2],
        "unseen_multi_190": [i for i in all_ids if n_imgs[i] > 2],
        "attributes_130": [i for i in all_ids if cat[i] in attr_cats],
        "reg_cats_249": [i for i in all_ids if cat[i] in reg_cats],
        "cam_reg_83": [i for i in all_ids if cat[i] == "Positional Relationship (Cam.–Reg.)"],
        "obj_reg_85": [i for i in all_ids if cat[i] == "Positional Relationship (Obj.–Reg.)"],
        "reg_reg_81": [i for i in all_ids if cat[i] == "Positional Relationship (Reg.–Reg.)"],
        "msr_198": [i for i in all_ids if cat[i] == "MSR"],
    }

    def _acc(m: dict[int, int], ids: list[int]) -> float:
        return round(sum(m[i] for i in ids) / max(1, len(ids)), 4)

    report = {
        "subset_counts": {k: len(v) for k, v in subsets.items()},
        "conditions": {},
        "paired": {},
    }

    print("\n=== ACT 7a: FULL 1,000-ITEM MMSI-BENCH REGRESSION & ZERO-SHOT TRANSFER ===")
    print(f"Subset counts: {report['subset_counts']}\n")
    for cond in cond_order:
        m = recs[cond]
        by_cat = {
            c: {
                "correct": sum(m[i] for i in all_ids if cat[i] == c),
                "n": sum(1 for i in all_ids if cat[i] == c),
                "acc": _acc(m, [i for i in all_ids if cat[i] == c]),
            }
            for c in sorted(set(cat.values()))
        }
        sub_accs = {k: _acc(m, ids) for k, ids in subsets.items()}
        report["conditions"][cond] = {"subsets": sub_accs, "by_category": by_cat}
        print(
            f"  {cond:25s} | All1000={sub_accs['all_1000']*100:5.1f}% | Core329={sub_accs['core_329']*100:5.1f}% "
            f"| Unseen577={sub_accs['unseen_577']*100:5.1f}% | Attr130={sub_accs['attributes_130']*100:5.1f}% "
            f"| CamReg={sub_accs['cam_reg_83']*100:5.1f}% | ObjReg={sub_accs['obj_reg_85']*100:5.1f}% "
            f"| RegReg={sub_accs['reg_reg_81']*100:5.1f}% | MSR={sub_accs['msr_198']*100:5.1f}%"
        )

    pairs = [
        ("vggt_heuristic", "raw"),
        ("boot_lora_no_vggt_s42", "raw"),
        ("boot_lora_no_vggt_s123", "raw"),
        ("boot_lora_pose_text_s42", "raw"),
        ("boot_lora_pose_text_s123", "raw"),
        ("boot_lora_pose_text_s42", "vggt_heuristic"),
        ("boot_lora_pose_text_s123", "vggt_heuristic"),
        ("boot_lora_pose_text_s42", "boot_lora_no_vggt_s42"),
        ("boot_lora_pose_text_s123", "boot_lora_no_vggt_s123"),
    ]
    print("\n=== PAIRED STRATIFIED BOOTSTRAP & EXACT MCNEMAR ===")
    for a, b in pairs:
        key = f"{a}_minus_{b}"
        report["paired"][key] = {}
        print(f"\n[{a} - {b}]")
        for sname in ("all_1000", "core_329", "unseen_577", "attributes_130", "reg_cats_249", "cam_reg_83", "msr_198"):
            sids = subsets[sname]
            sub_a = {i: recs[a][i] for i in sids}
            sub_b = {i: recs[b][i] for i in sids}
            sub_c = {i: cat[i] for i in sids}
            st = paired_stratified_bootstrap(sub_a, sub_b, sub_c, n_resamples=2000, seed=0)
            report["paired"][key][sname] = st
            print(
                f"  {sname:15s}: diff={st['mean_diff']*100:+5.1f} pp "
                f"95%CI=[{st['ci95_low']*100:+5.1f}, {st['ci95_high']*100:+5.1f}] "
                f"(+{st['corrected']}/-{st['introduced']}, p={st['mcnemar_p']:.5f})"
            )

    out_path = a7_dir / "act7a_full1000_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_path}")
    return report


if __name__ == "__main__":
    analyze_act7a()
