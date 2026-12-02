"""Generate publication-quality diagnostic figures for Idea 7 Evidence Recovery Pilot (v1 -> v2 + Real Transfer)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"


def generate_plots() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    movi_v1 = json.loads((RES_DIR / "movi_pilot_report.json").read_text(encoding="utf-8"))
    movi_v2_path = RES_DIR / "movi_pilot_v2_report.json"
    movi_v2 = json.loads(movi_v2_path.read_text(encoding="utf-8")) if movi_v2_path.exists() else None

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "figure.dpi": 200,
        }
    )

    # -------------------------------------------------------------------------
    # Figure 1: Verified vs Predicted Evidence Across All Readout Conditions
    # -------------------------------------------------------------------------
    ver_frozen = movi_v1.get("qwen3_reader_on_verified_ref", {}).get("frozen_4arms", {})
    ver_struct = movi_v1.get("qwen3_reader_on_verified_ref", {}).get("structured", {})
    ver_extra = movi_v2.get("qwen3_reader_on_verified_extra_arms", {}) if movi_v2 else {}

    pred_qwen = (
        movi_v2["qwen3_reader_on_v2_predicted"]
        if movi_v2
        else movi_v1["qwen3_reader_on_predicted"]["predicted_primary"]
    )
    best_v2_key = "v2_full_sam2vid_raft_ransac"
    det_pred = (
        movi_v2["v2_variant_summaries"][best_v2_key]["deterministic_readout"]
        if movi_v2
        else movi_v1["variant_summaries"]["loc_qwen3_indep_sam2"]["deterministic_readout"]
    )

    arm_keys = ["images", "object", "camera", "both", "structured", "structured_scoped", "structured_cot", "deterministic"]
    arm_labels = [
        "Images\nOnly",
        "+Object\n(raw 3D)",
        "+Camera\n(R, t)",
        "+Both\n(raw 3D+R,t)",
        "Structured\n(u, scene x)",
        "Scoped\n(1-frame)",
        "Struct+\nBrief-CoT",
        "Deterministic\nReadout",
    ]

    def _get_ver(k: str, group: str) -> float:
        if k == "deterministic":
            return 100.0
        if k == "structured":
            return ver_struct.get(group, {}).get("paired_accuracy", 0.0) * 100.0
        if k in ver_extra:
            return ver_extra[k].get(group, {}).get("paired_accuracy", 0.0) * 100.0
        return ver_frozen.get(k, {}).get(group, {}).get("paired_accuracy", 0.0) * 100.0

    def _get_pred(k: str, group: str) -> float:
        if k == "deterministic":
            return det_pred.get(group, {}).get("paired_accuracy", 0.0) * 100.0
        return pred_qwen.get(k, {}).get(group, {}).get("paired_accuracy", 0.0) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.7), sharey=True)
    for ax, (grp, title) in zip(
        axes,
        [
            ("all", "All 24 Shared MOVi Pairs (% Both Questions Correct)"),
            ("disagreement", "Divergent Subset (N=12: Image Answer != Scene Answer)"),
        ],
    ):
        x = np.arange(len(arm_keys))
        w = 0.37
        v_vals = [_get_ver(k, grp) for k in arm_keys]
        p_vals = [_get_pred(k, grp) for k in arm_keys]
        b1 = ax.bar(x - w / 2, v_vals, w, label="Verified Simulator Evidence", color="#2b5c8f", alpha=0.92)
        b2 = ax.bar(x + w / 2, p_vals, w, label="Predicted Zero-Label Evidence (v2)", color="#d95f02", alpha=0.92)
        ax.set_xticks(x)
        ax.set_xticklabels(arm_labels, fontsize=8)
        ax.set_ylim(0, 114)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=7)
    axes[0].set_ylabel("Paired Accuracy (%)")
    axes[0].legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_verified_vs_predicted_arms.png", dpi=220)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: Pipeline Progression (v1 -> v2) & Confound Isolation
    # -------------------------------------------------------------------------
    vs1 = movi_v1["variant_summaries"]
    vs2 = movi_v2["v2_variant_summaries"] if movi_v2 else {}

    rows_prog = [
        ("v1: Paired Qwen3 Box (Copy-Paste Bias)", vs1["loc_qwen3_paired_box"]["deterministic_readout"]),
        ("v1: Paired Qwen3 Raw Box Mean (Bleed)", vs1["lift_bbox_mean_pts"]["deterministic_readout"]),
        ("v1: GroundingDINO + SAM2 + VGGT", vs1["loc_gdino_sam2"]["deterministic_readout"]),
        ("v1: Indep Qwen3 + SAM2 + VGGT Head", vs1["loc_qwen3_indep_sam2"]["deterministic_readout"]),
        ("v1: Idea 5 CLIPSeg+Proto + VGGT", vs1["loc_clipseg_proto_idea5"]["deterministic_readout"]),
    ]
    if vs2:
        rows_prog.extend(
            [
                ("v2: SAM2-Vid + BG-RANSAC (No Surf Flow)", vs2["v2_no_flow_surface_only_ransac"]["deterministic_readout"]),
                ("v2: SAM2-Vid + RAFT Surf (Unfiltered)", vs2["v2_full_sam2vid_raft_ransac"]["deterministic_readout"]),
            ]
        )
        if "v2b_flow_consistent_sam2vid_ransac" in vs2:
            rows_prog.append(
                ("v2b: + Flow-Mask Consistency Gate", vs2["v2b_flow_consistent_sam2vid_ransac"]["deterministic_readout"])
            )

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8))
    names = [lbl for lbl, _ in rows_prog]
    all_acc = [d["all"]["paired_accuracy"] * 100.0 for _, d in rows_prog]
    dis_acc = [d["disagreement"]["paired_accuracy"] * 100.0 for _, d in rows_prog]
    y = np.arange(len(names))
    hb = 0.36
    axes[0].barh(y + hb / 2, all_acc, hb, label="All Pairs (N=24)", color="#386cb0")
    axes[0].barh(y - hb / 2, dis_acc, hb, label="Disagreement (N=12)", color="#e66101")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=8)
    axes[0].set_xlim(0, 110)
    axes[0].set_xlabel("Deterministic Paired Accuracy (%)")
    axes[0].set_title("Pipeline Exploration & Confound Fixes (Zero GT)", fontweight="bold")
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)
    axes[0].legend(loc="lower right", fontsize=8.5)

    # Right panel: Factorial Hybrid Swap on Best Pipeline
    best_summary = vs2[best_v2_key] if vs2 else vs1["loc_qwen3_indep_sam2"]
    hyb = best_summary["factorial_hybrid_readout"]
    h_keys = ["pred_obj_pred_cam", "pred_oracle_scaled", "pred_obj_ver_cam", "ver_obj_pred_cam"]
    h_labels = [
        "Full Predicted\n(Pred Obj + Pred Cam)",
        "+ Oracle Scale s*\n(Isolates Scale Ambiguity)",
        "+ Verified Camera Pose\n(Isolates Pose Error)",
        "+ Verified 2D/3D Obj\n(Isolates Loc/Surface)",
        "Full Verified\n(Simulator Upper Bound)",
    ]
    hy_all = [hyb[k]["all"]["paired_accuracy"] * 100.0 for k in h_keys] + [100.0]
    hy_dis = [hyb[k]["disagreement"]["paired_accuracy"] * 100.0 for k in h_keys] + [100.0]
    yh = np.arange(len(h_labels))
    axes[1].barh(yh + hb / 2, hy_all, hb, label="All Pairs (N=24)", color="#2ca25f")
    axes[1].barh(yh - hb / 2, hy_dis, hb, label="Disagreement (N=12)", color="#8856a7")
    axes[1].set_yticks(yh)
    axes[1].set_yticklabels(h_labels, fontsize=8.5)
    axes[1].set_xlim(0, 110)
    axes[1].set_xlabel("Deterministic Paired Accuracy (%)")
    axes[1].set_title("Factorial Hybrid Oracle Swap (v2 Confound Isolation)", fontweight="bold")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_ablations_and_confound_isolation.png", dpi=220)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 3: Real-Photo & Real-Video External Validation
    # -------------------------------------------------------------------------
    real_path = RES_DIR / "real_external_validation.json"
    if real_path.exists():
        real_d = json.loads(real_path.read_text(encoding="utf-8"))
        fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))

        sat_d = real_d["sat_test_real"]
        s_lbls = ["Idea 6 GeoGround\n(8x8 SigLIPxVGGT)", "Naive Box Mean\n+ VGGT Pts", "Ours v2: SAM2-Vid\n+ RAFT-RANSAC VGGT"]
        s_lat = [
            sat_d["idea6_published_reference"]["obj_lat_acc"] * 100.0,
            sat_d["naive_box_mean_pts"]["obj_lat_acc"] * 100.0,
            sat_d["qwen3_paired_sam2_depth"]["obj_lat_acc"] * 100.0,
        ]
        s_dep = [
            sat_d["idea6_published_reference"]["obj_depth_acc"] * 100.0,
            sat_d["naive_box_mean_pts"]["obj_depth_acc"] * 100.0,
            sat_d["qwen3_paired_sam2_depth"]["obj_depth_acc"] * 100.0,
        ]
        xs = np.arange(len(s_lbls))
        axes[0].bar(xs - 0.18, s_lat, 0.35, label="Lateral (Left/Right)", color="#d95f02")
        axes[0].bar(xs + 0.18, s_dep, 0.35, label="Depth (Toward/Away)", color="#1b9e77")
        axes[0].axhline(50.0, color="gray", linestyle=":", linewidth=1.0)
        axes[0].set_xticks(xs)
        axes[0].set_xticklabels(s_lbls, fontsize=8)
        axes[0].set_ylim(0, 108)
        axes[0].set_title("SAT-Real Test (Object + Cam Moving)", fontweight="bold")
        axes[0].set_ylabel("Accuracy (%)")
        axes[0].legend(fontsize=8)

        re_d = real_d["realestate10k_camera_only"]
        n_re = max(1, re_d["n_pairs"])
        re_items = re_d.get("items", [])
        flow_sub = [x for x in re_items if x.get("lift_mode") == "flow_consistent_surface"]
        flow_good_pose = [x for x in flow_sub if x.get("vggt_colmap_rot_err_deg", 99.0) <= 3.5]
        flow_sub_acc = (
            sum(x["det_indoor_2.5pct"] == x["gold"] for x in flow_sub) / max(1, len(flow_sub)) * 100.0
            if flow_sub
            else 0.0
        )
        flow_gp_acc = (
            sum(x["det_indoor_2.5pct"] == x["gold"] for x in flow_good_pose) / max(1, len(flow_good_pose)) * 100.0
            if flow_good_pose
            else 0.0
        )

        r_lbls = [
            "Qwen3\n+Both",
            "Qwen3\nStruct-CoT",
            "Det: All\n(N=20)",
            f"Det: Flow-OK\n(N={len(flow_sub)})",
            f"Det: Flow+Pose\n(N={len(flow_good_pose)})",
        ]
        r_vals = [
            re_d["qwen3_reader_arms"]["both"]["paired"] / n_re * 100.0,
            re_d["qwen3_reader_arms"].get("structured_cot", {"paired": 0})["paired"] / n_re * 100.0,
            re_d["det_paired_indoor_2.5pct"] / n_re * 100.0,
            flow_sub_acc,
            flow_gp_acc,
        ]
        xr = np.arange(len(r_lbls))
        bars_r = axes[1].bar(xr, r_vals, 0.56, color=["#7570b3", "#54278f", "#e7298a", "#2b8cbe", "#006d2c"])
        for br in bars_r:
            hv = br.get_height()
            axes[1].text(br.get_x() + br.get_width() / 2, hv + 1.5, f"{hv:.0f}%", ha="center", va="bottom", fontsize=7.5)
        axes[1].set_xticks(xr)
        axes[1].set_xticklabels(r_lbls, fontsize=7.5)
        axes[1].set_ylim(0, 112)
        axes[1].set_title(f"RealEstate10K Wide Pan (12-35°, Disagreement)", fontweight="bold")

        dv_d = real_d["ref_davis17_multi_object"]
        n_sw = max(1, dv_d.get("phrase_swap_pairs_n", 12))
        d_lbls = ["Mask IoU\n(%)", "Single-Query\nDisp Acc (%)", "Phrase-Swap\nBoth Correct (%)"]
        cs_vals = [
            dv_d["mean_iou_clipseg_idea5"] * 100.0,
            dv_d["det_acc_clipseg_idea5"] * 100.0,
            dv_d.get("phrase_swap_both_correct_clipseg", 0) / n_sw * 100.0,
        ]
        sm_vals = [
            dv_d["mean_iou_qwen3_paired_sam2"] * 100.0,
            dv_d["det_acc_qwen3_paired_sam2"] * 100.0,
            dv_d.get("phrase_swap_both_correct_qwen3_sam2", 0) / n_sw * 100.0,
        ]
        xd = np.arange(len(d_lbls))
        axes[2].bar(xd - 0.18, cs_vals, 0.35, label="Idea 5 CLIPSeg+Proto", color="#a6761d")
        axes[2].bar(xd + 0.18, sm_vals, 0.35, label="Ours v2: Qwen3+SAM2-Vid", color="#2b5c8f")
        axes[2].set_xticks(xd)
        axes[2].set_xticklabels(d_lbls, fontsize=8)
        axes[2].set_ylim(0, 108)
        axes[2].set_title("Ref-DAVIS17 Multi-Object Real Video", fontweight="bold")
        axes[2].legend(fontsize=8)

        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig3_real_world_external_validation.png", dpi=220)
        plt.close(fig)

    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    generate_plots()
