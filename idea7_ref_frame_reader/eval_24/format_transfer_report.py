"""Format the complete Verified -> Predicted transfer report on `eval_24`."""
from __future__ import annotations

import json
from pathlib import Path

EVAL_READER_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_READER_DIR / "results"


def fmt_frac(k: int, n: int) -> str:
    pct = (100.0 * k / n) if n else 0.0
    return f"{k}/{n} ({pct:.1f}%)"


def main() -> None:
    rep = json.loads((RESULTS_DIR / "transfer_summary.json").read_text(encoding="utf-8"))
    rt = rep["router_accuracy"]
    print(f"=== 0. BLINDED LANGUAGE ROUTER ACCURACY: {rt['correct']}/{rt['total']} ({100*rt['accuracy']:.1f}%) ===\n")

    ver_1_3 = rep["verified_conditions_1_to_3"]
    tr_arms = rep["transfer_qwen_arms"]["by_condition"]
    det_pred = rep["deterministic_on_predicted"]

    rows_order = [
        ("Verified: Images Only (Qwen3-VL)", tr_arms["ver__images_only"]),
        ("Verified: Cond 1 (Both Frames Pos)", ver_1_3["cond1_both_pos"]),
        ("Verified: Cond 2 (Req Frame Pos)", ver_1_3["cond2_frame_pos"]),
        ("Verified: Cond 3 (Signed Delta)", ver_1_3["cond3_frame_delta"]),
        ("Verified: Cond 4 (Routed + Clamped Qwen)", tr_arms["ver__cond4_routed_clamped"]),
        ("Predicted v2: Cond 1 (Both Frames Pos)", tr_arms["pred_v2__cond1_both_pos"]),
        ("Predicted v2: Cond 2 (Routed Frame Pos)", tr_arms["pred_v2__cond2_frame_pos"]),
        ("Predicted v2: Cond 3 (Routed Signed Delta)", tr_arms["pred_v2__cond3_frame_delta"]),
        ("Predicted v2: Cond 4 (Routed + Clamped Qwen)", tr_arms["pred_v2__cond4_routed_clamped"]),
        ("Predicted v2: Deterministic Readout", det_pred["det__v2_full_sam2vid_raft_ransac"]),
        ("Predicted v2b (+Flow-Mask Gate): Cond 4 Qwen", tr_arms["pred_v2b__cond4_routed_clamped"]),
        ("Predicted v2b (+Flow-Mask Gate): Det Readout", det_pred["det__v2b_flow_consistent_sam2vid_ransac"]),
        ("Predicted v2 Ablation (No Flow): Det Readout", det_pred["det__v2_no_flow_surface_only_ransac"]),
        ("Predicted v2 Ablation (Raw VGGT Pose): Det", det_pred["det__v2_no_ransac_vggt_pose_raw"]),
    ]

    print("=== 1. VERIFIED VS PREDICTED PAIRED ACCURACY (OVERALL & BY 4 PAIR TYPES) ===")
    for label, entry in rows_order:
        g = entry["groups"]
        st = entry["still_breakdown"]
        print(
            f"{label:45s} | All={fmt_frac(g['all']['paired'], 24):13s} "
            f"| T1={fmt_frac(g['type1_stationary_obj_moving_cam']['paired'], 6):11s} "
            f"| T2={fmt_frac(g['type2_cam_follows_moving_obj']['paired'], 6):11s} "
            f"| T3={fmt_frac(g['type3_opposite_directions']['paired'], 6):11s} "
            f"| T4={fmt_frac(g['type4_agreement']['paired'], 6):11s} "
            f"| ImStill={st['image_still_all']['correct']}/8 "
            f"| ScStill={st['scene_still_all']['correct']}/8"
        )

    print("\n=== 2. GROUNDER v2 GEOMETRIC ERRORS & 3-AXIS FAILURE TAXONOMY ON EVAL_24 ===")
    for vname in ("v2_full_sam2vid_raft_ransac", "v2b_flow_consistent_sam2vid_ransac"):
        aud = rep["grounder_3axis_audits"][vname]
        print(f"--- {vname} ---")
        print("  Geometric errors:", json.dumps(aud["geometric_errors"]))
        print("  Failure taxonomy:", json.dumps(aud["failure_taxonomy"]))
        hyb = {k: v["all"]["paired"] for k, v in aud["factorial_hybrid_readout"].items()}
        print("  Factorial hybrid paired (/24):", hyb)

    print("\n=== 3. PER-PAIR VERIFIED COND 4 -> PREDICTED v2 COND 4 & FAILURE AUDIT ===")
    per_pair_tr = {p["id"]: p for p in rep["transfer_qwen_arms"]["per_pair_table"]}
    per_item_aud = {it["id"]: it for it in rep["grounder_3axis_audits"]["v2_full_sam2vid_raft_ransac"]["per_item"]}
    for pid, p in per_pair_tr.items():
        vc4 = p["conditions"]["ver__cond4_routed_clamped"]
        pc4 = p["conditions"]["pred_v2__cond4_routed_clamped"]
        pb4 = p["conditions"]["pred_v2b__cond4_routed_clamped"]
        it = per_item_aud[pid]
        status = (
            "RETAINED_PASS"
            if (vc4["paired_ok"] and pc4["paired_ok"])
            else ("DROPPED" if (vc4["paired_ok"] and not pc4["paired_ok"]) else "OTHER")
        )
        print(
            f"{pid:11s} | {p['pair_type'][:16]:16s} | gold=({p['gold'][0]:5s},{p['gold'][1]:5s}) "
            f"| VerC4=({vc4['pred'][0]:5s},{vc4['pred'][1]:5s})[{'OK' if vc4['paired_ok'] else 'XX'}] "
            f"| PredV2_C4=({pc4['pred'][0]:5s},{pc4['pred'][1]:5s})[{'OK' if pc4['paired_ok'] else 'XX'}] "
            f"| PredV2b_C4=({pb4['pred'][0]:5s},{pb4['pred'][1]:5s})[{'OK' if pb4['paired_ok'] else 'XX'}] "
            f"| {status:13s} | du_p={it['du_pred']:+.4f}(ver {it['du_ver']:+.4f}) "
            f"dx_p={it['scene_dx_pred']:+.4f}(ver {it['scene_dx_ver']:+.4f}) "
            f"uv_err={it['max_uv_err']:.4f} rot_err={it['rot_err_deg']:.2f}deg axis={it['primary_failure_axis']}({it['failure_subreason']})"
        )


if __name__ == "__main__":
    main()
