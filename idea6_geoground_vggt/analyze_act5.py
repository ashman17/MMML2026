"""Act 5 unified paired analysis across Direct & Brief-CoT and all 423 MMSI-Bench items
(329 core + 94 untouched zero-shot `Positional Relationship (Obj.–Obj.)`).
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from idea6_geoground_vggt.mmsi_eval_utils import paired_stratified_bootstrap, parse_answer_letter


def analyze_act5(seed: int = 42) -> dict:
    import pyarrow.parquet as pq

    mmsi_parquet = ROOT.parent / "data" / "MMSI_Bench.parquet"
    tbl = pq.read_table(mmsi_parquet, columns=["id", "question_type", "answer"])
    gold = {int(tbl["id"][i].as_py()): str(tbl["answer"][i].as_py()).strip().upper() for i in range(tbl.num_rows)}
    cat = {int(tbl["id"][i].as_py()): str(tbl["question_type"][i].as_py()) for i in range(tbl.num_rows)}

    # Load frozen baselines (raw, vggt_heuristic) for both core (329) & obj_obj (94), Direct & CoT
    recs = collections.defaultdict(lambda: collections.defaultdict(dict))  # recs[regime][cond][id] = 0/1
    comp_toks = collections.defaultdict(lambda: collections.defaultdict(list))

    def _ingest(path: Path, default_regime: str | None = None, allowed_conds: set[str] | None = None):
        if not path.exists():
            return
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                cond = str(r["condition"])
                if allowed_conds is not None and cond not in allowed_conds:
                    continue
                regime = str(r.get("regime", default_regime or "direct"))
                iid = int(r["id"])
                pred, _ = parse_answer_letter(r.get("response_text", ""))
                recs[regime][cond][iid] = int(pred == gold[iid])
                if r.get("completion_tokens") is not None:
                    comp_toks[regime][cond].append(int(r["completion_tokens"]))

    _ingest(ROOT / "outputs" / "mmsi_predictions_qwen3_direct.jsonl", default_regime="direct", allowed_conds={"raw", "vggt_heuristic"})
    _ingest(ROOT / "outputs" / "mmsi_predictions_qwen3_cot.jsonl", default_regime="cot", allowed_conds={"raw", "vggt_heuristic"})
    _ingest(ROOT / "outputs" / "act5_dual_channel" / "mmsi_obj_obj_frozen_baselines.jsonl")
    _ingest(ROOT / "outputs" / "act5_dual_channel" / f"mmsi_preds_act5_seed{seed}.jsonl")

    cam_cats = {"Motion (Cam.)", "Positional Relationship (Cam.–Cam.)"}
    obj_cats = {"Motion (Obj.)", "Positional Relationship (Cam.–Obj.)"}
    core_cats = cam_cats | obj_cats
    oo_cat = "Positional Relationship (Obj.–Obj.)"

    report: dict = {"seed": seed, "regimes": {}}
    cond_order = ["raw", "vggt_heuristic", "lora_plus_pose_text", "aligned_latent_only", "dual_channel_vggt"]

    for regime in ("direct", "cot"):
        if regime not in recs:
            continue
        reg_out = {"conditions": {}, "paired": {}}
        print(f"\n==================== REGIME: {regime.upper()} ====================")

        for cond in cond_order:
            if cond not in recs[regime]:
                continue
            m = recs[regime][cond]
            core_ids = [i for i in m if cat[i] in core_cats]
            cam_ids = [i for i in m if cat[i] in cam_cats]
            obj_ids = [i for i in m if cat[i] in obj_cats]
            co_ids = [i for i in m if cat[i] == "Positional Relationship (Cam.–Obj.)"]
            oo_ids = [i for i in m if cat[i] == oo_cat]
            all_ids = list(m.keys())

            def _acc(id_list):
                return round(sum(m[i] for i in id_list) / max(1, len(id_list)), 4)

            by_cat = {}
            for cname in sorted({cat[i] for i in all_ids}):
                cids = [i for i in all_ids if cat[i] == cname]
                by_cat[cname] = {"correct": sum(m[i] for i in cids), "n": len(cids), "acc": _acc(cids)}

            avg_tok = round(sum(comp_toks[regime][cond]) / max(1, len(comp_toks[regime][cond])), 1)
            reg_out["conditions"][cond] = {
                "all_423_acc": _acc(all_ids),
                "core_329_acc": _acc(core_ids),
                "cam_only_167_acc": _acc(cam_ids),
                "obj_anch_162_acc": _acc(obj_ids),
                "cam_obj_86_acc": _acc(co_ids),
                "obj_obj_94_acc": _acc(oo_ids),
                "mean_completion_tokens": avg_tok,
                "by_category": by_cat,
            }
            print(
                f"  {cond:20s} | All423={_acc(all_ids)*100:5.1f}% | Core329={_acc(core_ids)*100:5.1f}% "
                f"| Cam167={_acc(cam_ids)*100:5.1f}% | Obj162={_acc(obj_ids)*100:5.1f}% "
                f"| CamObj86={_acc(co_ids)*100:5.1f}% | ObjObj94={_acc(oo_ids)*100:5.1f}% | tok={avg_tok}"
            )

        # Paired stats on key subsets
        ref_ids = sorted(set.intersection(*(set(recs[regime][c].keys()) for c in cond_order if c in recs[regime])))
        subsets = {
            "all_423": ref_ids,
            "core_329": [i for i in ref_ids if cat[i] in core_cats],
            "cam_only_167": [i for i in ref_ids if cat[i] in cam_cats],
            "obj_anch_162": [i for i in ref_ids if cat[i] in obj_cats],
            "cam_obj_86": [i for i in ref_ids if cat[i] == "Positional Relationship (Cam.–Obj.)"],
            "obj_obj_94": [i for i in ref_ids if cat[i] == oo_cat],
        }
        pairs = [
            ("dual_channel_vggt", "raw"),
            ("dual_channel_vggt", "vggt_heuristic"),
            ("dual_channel_vggt", "lora_plus_pose_text"),
            ("dual_channel_vggt", "aligned_latent_only"),
            ("lora_plus_pose_text", "vggt_heuristic"),
            ("lora_plus_pose_text", "raw"),
            ("aligned_latent_only", "vggt_heuristic"),
            ("aligned_latent_only", "raw"),
        ]
        print(f"\n--- Key Paired Comparisons ({regime.upper()}) ---")
        for a, b in pairs:
            if a not in recs[regime] or b not in recs[regime]:
                continue
            pkey = f"{a}_minus_{b}"
            reg_out["paired"][pkey] = {}
            for sname, sids in subsets.items():
                sa = {i: recs[regime][a][i] for i in sids}
                sb = {i: recs[regime][b][i] for i in sids}
                reg_out["paired"][pkey][sname] = paired_stratified_bootstrap(sa, sb, cat)
            ov = reg_out["paired"][pkey]["core_329"]
            ob = reg_out["paired"][pkey]["obj_anch_162"]
            co = reg_out["paired"][pkey]["cam_obj_86"]
            oo = reg_out["paired"][pkey]["obj_obj_94"]
            print(
                f"  {pkey:42s} | Core329={ov['mean_diff']*100:+5.1f}pp (p={ov['mcnemar_p']:.4f}) "
                f"| Obj162={ob['mean_diff']*100:+5.1f}pp (p={ob['mcnemar_p']:.4f}) "
                f"| CamObj={co['mean_diff']*100:+5.1f}pp (p={co['mcnemar_p']:.4f}) "
                f"| ObjObj={oo['mean_diff']*100:+5.1f}pp (p={oo['mcnemar_p']:.4f})"
            )

        report["regimes"][regime] = reg_out

    out_path = ROOT / "outputs" / "act5_dual_channel" / f"act5_unified_report_seed{seed}.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_path}")
    return report


if __name__ == "__main__":
    analyze_act5()
