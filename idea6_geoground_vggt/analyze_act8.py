"""Act 8 unified paired statistical analysis + Pos. Cam.-Obj. front/back bias audit across ALL 1,000 MMSI items."""

from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from idea6_geoground_vggt.mmsi_eval_utils import paired_stratified_bootstrap, parse_answer_letter


def _extract_option_text(question: str, letter: str | None) -> str:
    if not letter:
        return ""
    m = re.search(r"Options\s*:\s*(.*)$", question, re.DOTALL)
    if not m:
        return ""
    opts_part = m.group(1)
    # Parse A: ..., B: ..., C: ..., D: ...
    matches = list(re.finditer(r"([A-D])\s*:\s*", opts_part))
    for i, mm in enumerate(matches):
        if mm.group(1) == letter:
            start = mm.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(opts_part)
            return opts_part[start:end].strip().rstrip(",").strip().lower()
    return ""


def _fb_bucket(opt_txt: str) -> str:
    has_front = ("front" in opt_txt) or ("forward" in opt_txt) or ("ahead" in opt_txt)
    has_back = ("back" in opt_txt) or ("behind" in opt_txt) or ("rear" in opt_txt)
    if has_front and not has_back:
        return "front"
    if has_back and not has_front:
        return "back"
    return "other"


def analyze_act8(seed: int = 42) -> dict:
    import pyarrow.parquet as pq

    mmsi_parquet = ROOT.parent / "data" / "MMSI_Bench.parquet"
    tbl = pq.read_table(mmsi_parquet, columns=["id", "question_type", "question", "answer", "images"])
    gold = {int(tbl["id"][i].as_py()): str(tbl["answer"][i].as_py()).strip().upper() for i in range(tbl.num_rows)}
    cat = {int(tbl["id"][i].as_py()): str(tbl["question_type"][i].as_py()) for i in range(tbl.num_rows)}
    q_by_id = {int(tbl["id"][i].as_py()): str(tbl["question"][i].as_py()) for i in range(tbl.num_rows)}
    n_imgs = {int(tbl["id"][i].as_py()): len(tbl["images"][i].as_py()) for i in range(tbl.num_rows)}

    recs: dict[str, dict[int, int]] = collections.defaultdict(dict)
    pred_letters: dict[str, dict[int, str | None]] = collections.defaultdict(dict)

    def _ingest(path: Path, target_key: str, source_cond: str | None = None, only_direct: bool = True):
        if not path.exists():
            return
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if only_direct and r.get("regime", "direct") != "direct":
                    continue
                if source_cond is not None and str(r["condition"]) != source_cond:
                    continue
                iid = int(r["id"])
                pred, _ = parse_answer_letter(r.get("response_text", ""))
                recs[target_key][iid] = int(pred == gold[iid])
                pred_letters[target_key][iid] = pred

    # Ingest baselines + Act 6 winner (full 1,000 items)
    p_core = ROOT / "outputs" / "mmsi_predictions_qwen3_direct.jsonl"
    p_oo = ROOT / "outputs" / "act5_dual_channel" / "mmsi_obj_obj_frozen_baselines.jsonl"
    p_a6 = ROOT / "outputs" / "act6_bootstrap" / f"mmsi_preds_act6_seed{seed}.jsonl"
    a7_dir = ROOT / "outputs" / "act7a_full1000"

    _ingest(p_core, "raw", "raw")
    _ingest(p_oo, "raw", "raw")
    _ingest(a7_dir / "preds_rest577_raw_s0.jsonl", "raw")

    _ingest(p_core, "vggt_heuristic", "vggt_heuristic")
    _ingest(p_oo, "vggt_heuristic", "vggt_heuristic")
    _ingest(a7_dir / "preds_rest577_vggt_heuristic_s0.jsonl", "vggt_heuristic")

    _ingest(p_a6, "act6_boot_lora_pose_text", "boot_lora_pose_text")
    _ingest(a7_dir / f"preds_rest577_boot_lora_pose_text_s{seed}.jsonl", "act6_boot_lora_pose_text")

    # Ingest Act 8 full 1,000 items
    a8_dir = ROOT / "outputs" / "act8_wide_baseline"
    p_a8 = a8_dir / f"mmsi_preds_act8_full1000_seed{seed}.jsonl"
    _ingest(p_a8, "re10k_wb_lora_no_vggt", "re10k_wb_lora_no_vggt", only_direct=False)
    _ingest(p_a8, "re10k_wb_lora_pose_text", "re10k_wb_lora_pose_text", only_direct=False)

    cond_order = [
        "raw",
        "vggt_heuristic",
        "act6_boot_lora_pose_text",
        "re10k_wb_lora_no_vggt",
        "re10k_wb_lora_pose_text",
    ]
    for c in cond_order:
        assert len(recs[c]) == 1000, f"{c} has {len(recs[c])} items, expected 1000"

    all_ids = sorted(gold.keys())
    cam_cats = {"Motion (Cam.)", "Positional Relationship (Cam.–Cam.)"}
    obj_cats = {"Motion (Obj.)", "Positional Relationship (Cam.–Obj.)"}
    core_cats = cam_cats | obj_cats
    seen_cats = core_cats | {"Positional Relationship (Obj.–Obj.)"}
    attr_cats = {"Attribute (Appr.)", "Attribute (Meas.)"}

    subsets = {
        "all_1000": all_ids,
        "all_423": [i for i in all_ids if cat[i] in seen_cats and n_imgs[i] == 2],
        "core_329": [i for i in all_ids if cat[i] in core_cats and n_imgs[i] == 2],
        "cam_only_167": [i for i in all_ids if cat[i] in cam_cats and n_imgs[i] == 2],
        "obj_anch_162": [i for i in all_ids if cat[i] in obj_cats and n_imgs[i] == 2],
        "cam_obj_86": [i for i in all_ids if cat[i] == "Positional Relationship (Cam.–Obj.)"],
        "obj_obj_94": [i for i in all_ids if cat[i] == "Positional Relationship (Obj.–Obj.)"],
        "unseen_577": [i for i in all_ids if not (cat[i] in seen_cats and n_imgs[i] == 2)],
        "attributes_130": [i for i in all_ids if cat[i] in attr_cats],
        "cam_reg_83": [i for i in all_ids if cat[i] == "Positional Relationship (Cam.–Reg.)"],
        "obj_reg_85": [i for i in all_ids if cat[i] == "Positional Relationship (Obj.–Reg.)"],
        "reg_reg_81": [i for i in all_ids if cat[i] == "Positional Relationship (Reg.–Reg.)"],
        "msr_198": [i for i in all_ids if cat[i] == "MSR"],
    }

    def _acc(m: dict[int, int], ids: list[int]) -> float:
        return round(sum(m[i] for i in ids) / max(1, len(ids)), 4)

    report = {"seed": seed, "conditions": {}, "paired": {}, "cam_obj_bias_audit": {}}

    print("\n=== ACT 8: WIDE-BASELINE REALESTATE10K + SAT (ALL 1,000 MMSI ITEMS) ===")
    for cond in cond_order:
        m = recs[cond]
        sub_accs = {k: _acc(m, ids) for k, ids in subsets.items()}
        by_cat = {
            c: {
                "correct": sum(m[i] for i in all_ids if cat[i] == c),
                "n": sum(1 for i in all_ids if cat[i] == c),
                "acc": _acc(m, [i for i in all_ids if cat[i] == c]),
            }
            for c in sorted(set(cat.values()))
        }
        report["conditions"][cond] = {"subsets": sub_accs, "by_category": by_cat}
        print(
            f"  {cond:25s} | All1000={sub_accs['all_1000']*100:5.1f}% | All423={sub_accs['all_423']*100:5.1f}% "
            f"| Core329={sub_accs['core_329']*100:5.1f}% | Cam167={sub_accs['cam_only_167']*100:5.1f}% "
            f"| CamObj86={sub_accs['cam_obj_86']*100:5.1f}% | ObjObj94={sub_accs['obj_obj_94']*100:5.1f}% "
            f"| CamReg={sub_accs['cam_reg_83']*100:5.1f}% | MSR={sub_accs['msr_198']*100:5.1f}%"
        )

    # Exact Pos. Cam.-Obj. (N=86) front/back/other bias audit
    co_ids = subsets["cam_obj_86"]
    co_gold_bucket = {i: _fb_bucket(_extract_option_text(q_by_id[i], gold[i])) for i in co_ids}
    bucket_counts = collections.Counter(co_gold_bucket.values())
    print(f"\n=== POS. CAM.-OBJ. (N=86) FRONT / BACK / OTHER BIAS AUDIT {dict(bucket_counts)} ===")
    for cond in cond_order:
        b_res = {}
        pred_b_counts = collections.Counter()
        for b in ("front", "back", "other"):
            bids = [i for i in co_ids if co_gold_bucket[i] == b]
            corr = sum(recs[cond][i] for i in bids)
            b_res[b] = {"correct": corr, "n": len(bids), "acc": round(corr / max(1, len(bids)), 4)}
        for i in co_ids:
            if co_gold_bucket[i] in ("front", "back"):
                pb = _fb_bucket(_extract_option_text(q_by_id[i], pred_letters[cond][i]))
                pred_b_counts[pb] += 1
        report["cam_obj_bias_audit"][cond] = {**b_res, "pred_dist_on_fb38": dict(pred_b_counts)}
        print(
            f"  {cond:25s} | front={b_res['front']['correct']:2d}/{b_res['front']['n']} ({b_res['front']['acc']*100:5.1f}%) "
            f"| back={b_res['back']['correct']:2d}/{b_res['back']['n']} ({b_res['back']['acc']*100:5.1f}%) "
            f"| other={b_res['other']['correct']:2d}/{b_res['other']['n']} ({b_res['other']['acc']*100:5.1f}%) "
            f"| pred_on_fb={dict(pred_b_counts)}"
        )

    # Paired stats
    pairs = [
        ("re10k_wb_lora_pose_text", "raw"),
        ("re10k_wb_lora_pose_text", "vggt_heuristic"),
        ("re10k_wb_lora_pose_text", "act6_boot_lora_pose_text"),
        ("re10k_wb_lora_pose_text", "re10k_wb_lora_no_vggt"),
        ("re10k_wb_lora_no_vggt", "raw"),
    ]
    print("\n=== PAIRED STRATIFIED BOOTSTRAP & EXACT MCNEMAR ===")
    for a, b in pairs:
        key = f"{a}_minus_{b}"
        report["paired"][key] = {}
        print(f"\n[{a} - {b}]")
        for sname in ("all_1000", "all_423", "core_329", "cam_only_167", "cam_obj_86", "obj_obj_94", "cam_reg_83", "msr_198"):
            sids = subsets[sname]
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

    out_path = a8_dir / f"act8_full1000_report_seed{seed}.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_path}")
    return report


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    analyze_act8(seed=seed)
