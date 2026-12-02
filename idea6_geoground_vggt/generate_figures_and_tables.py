"""Generate publication-ready PDF/PNG figures and booktabs LaTeX tables from all saved JSON reports.

Zero GPU cost — reads exclusively from verified local JSON summaries produced by Acts 1-8.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
FIG_DIR = ROOT / "figures"
TAB_DIR = ROOT / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)


def _load(rel_path: str) -> dict:
    return json.loads((OUT / rel_path).read_text())


def make_fig1_progression(a6_s42: dict, a6_s123: dict, a8: dict, a4: dict) -> None:
    """Fig 1: Full 8-Act Research Progression on Held-Out MMSI-Bench Core 329 (Qwen3-VL-8B Direct)."""
    a4_c = a4["conditions"]
    a6_no_mean = 0.5 * (a6_s42["conditions"]["boot_lora_no_vggt"]["core_329"] + a6_s123["conditions"]["boot_lora_no_vggt"]["core_329"]) * 100
    a6_no_err = 0.5 * abs(a6_s42["conditions"]["boot_lora_no_vggt"]["core_329"] - a6_s123["conditions"]["boot_lora_no_vggt"]["core_329"]) * 100
    a6_pt_mean = 0.5 * (a6_s42["conditions"]["boot_lora_pose_text"]["core_329"] + a6_s123["conditions"]["boot_lora_pose_text"]["core_329"]) * 100
    a6_pt_err = 0.5 * abs(a6_s42["conditions"]["boot_lora_pose_text"]["core_329"] - a6_s123["conditions"]["boot_lora_pose_text"]["core_329"]) * 100

    items = [
        ("Act 2\nShuffled Text\n(Format Ctrl)", a4_c["shuffled"]["overall_acc"] * 100, 0.0, "#9e9e9e"),
        ("Act 2\nGeoGround v2\n(Discrete Text)", a4_c["geoground_vggt"]["overall_acc"] * 100, 0.0, "#d95f02"),
        ("Baseline\nFrozen Raw\nQwen3-VL-8B", a6_s42["conditions"]["raw"]["core_329"] * 100, 0.0, "#636363"),
        ("Act 3–4\nAligned 34-Tok\nVGGT + LoRA", a4_c["aligned_proj_plus_lora"]["overall_acc"] * 100, 0.0, "#7570b3"),
        ("Act 2\nVGGT Heuristic\n(Frozen+Pose)", a6_s42["conditions"]["vggt_heuristic"]["core_329"] * 100, 0.0, "#386cb0"),
        ("Act 5\nSAT-Only LoRA\n+ Pose Text", a6_s42["conditions"]["lora_plus_pose_text"]["core_329"] * 100, 0.0, "#41b6c4"),
        ("Act 6\nVLM×VGGT Distill\n(No Test VGGT)", a6_no_mean, a6_no_err, "#66c2a5"),
        ("Act 6\nVLM×VGGT Distill\n+ Pose Text (2-seed)", a6_pt_mean, a6_pt_err, "#1b9e77"),
        ("Act 8\nRE10K Wide-Base\n+ Pose Text", a8["conditions"]["re10k_wb_lora_pose_text"]["subsets"]["core_329"] * 100, 0.0, "#006d2c"),
    ]

    labels = [x[0] for x in items]
    vals = [x[1] for x in items]
    errs = [x[2] for x in items]
    colors = [x[3] for x in items]

    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    x = np.arange(len(items))
    bars = ax.bar(x, vals, width=0.62, color=colors, edgecolor="#222222", linewidth=0.6, zorder=3)
    for i, e in enumerate(errs):
        if e > 0:
            ax.errorbar(x[i], vals[i], yerr=e, fmt="none", ecolor="#111111", elinewidth=1.4, capsize=4, zorder=4)

    ax.axhline(25.0, color="#aaaaaa", linestyle=":", linewidth=1.0, label="4-option chance (25.0%)", zorder=1)
    ax.axhline(vals[2], color="#555555", linestyle="--", linewidth=1.0, alpha=0.7, label=f"Frozen Raw ({vals[2]:.1f}%)", zorder=2)

    for i, (b, v, e) in enumerate(zip(bars, vals, errs)):
        y_txt = v + e + 1.0
        star = "***" if i >= 7 else ("**" if i in (5, 6) else ("*" if i == 4 else ""))
        ax.text(b.get_x() + b.get_width() / 2, y_txt, f"{v:.1f}%{star}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Accuracy (%) on MMSI-Bench Core 329")
    ax.set_ylim(0, 56)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.set_title("Research Progression Across Acts 2–8 on Held-Out MMSI-Bench Core 329 (Qwen3-VL-8B, Direct)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    fig.text(0.99, 0.01, "Paired McNemar vs Raw: * p<.01, ** p<.001, *** p<1e-4; error bars = ±half-range across seeds 42 & 123", ha="right", fontsize=7.8, color="#555555")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(FIG_DIR / "fig1_research_progression.png")
    fig.savefig(FIG_DIR / "fig1_research_progression.pdf")
    plt.close(fig)


def make_fig2_full1000_categories(a7a: dict, a8: dict) -> None:
    """Fig 2: Full 1,000-Item MMSI-Bench 11-Category Breakdown (Act 7a + Act 8)."""
    cat_order = [
        ("Motion (Cam.)", "Motion\n(Cam., 74)"),
        ("Positional Relationship (Cam.–Cam.)", "Pos.\nCam–Cam (93)"),
        ("Motion (Obj.)", "Motion\n(Obj., 76)"),
        ("Positional Relationship (Cam.–Obj.)", "Pos.\nCam–Obj (86)"),
        ("Positional Relationship (Obj.–Obj.)", "Pos.\nObj–Obj (94)"),
        ("Positional Relationship (Cam.–Reg.)", "Pos.\nCam–Reg* (83)"),
        ("Positional Relationship (Obj.–Reg.)", "Pos.\nObj–Reg* (85)"),
        ("Positional Relationship (Reg.–Reg.)", "Pos.\nReg–Reg* (81)"),
        ("Attribute (Appr.)", "Attr.\nAppr.* (66)"),
        ("Attribute (Meas.)", "Attr.\nMeas.* (64)"),
        ("MSR", "MSR*\n(3–10 img, 198)"),
    ]
    c_raw = a7a["conditions"]["raw"]["by_category"]
    c_vggt = a7a["conditions"]["vggt_heuristic"]["by_category"]
    c_a6_42 = a7a["conditions"]["boot_lora_pose_text_s42"]["by_category"]
    c_a6_123 = a7a["conditions"]["boot_lora_pose_text_s123"]["by_category"]
    c_a8 = a8["conditions"]["re10k_wb_lora_pose_text"]["by_category"]

    series = [
        ("Frozen Raw (30.2%)", [c_raw[k]["acc"] * 100 for k, _ in cat_order], "#737373"),
        ("VGGT Heuristic (32.7%)", [c_vggt[k]["acc"] * 100 for k, _ in cat_order], "#386cb0"),
        ("Act 6 SAT Boot+Pose (35.0% avg)", [50.0 * (c_a6_42[k]["acc"] + c_a6_123[k]["acc"]) for k, _ in cat_order], "#1b9e77"),
        ("Act 8 RE10K+SAT Boot+Pose (34.5%)", [c_a8[k]["acc"] * 100 for k, _ in cat_order], "#d95f02"),
    ]

    fig, ax = plt.subplots(figsize=(13.0, 4.8))
    x = np.arange(len(cat_order))
    w = 0.20
    for idx, (name, vals, col) in enumerate(series):
        ax.bar(x + (idx - 1.5) * w, vals, width=w, label=name, color=col, edgecolor="#222222", linewidth=0.4, zorder=3)

    ax.axvline(3.5, color="#333333", linestyle="--", linewidth=1.0, alpha=0.6)
    ax.axvline(4.5, color="#888888", linestyle=":", linewidth=1.0, alpha=0.6)
    ax.axhline(25.0, color="#aaaaaa", linestyle=":", linewidth=0.9, zorder=1)
    ax.text(1.5, 67.5, "Core 329 (Target 2-img)", ha="center", fontsize=8.8, fontweight="bold", color="#222222")
    ax.text(7.5, 67.5, "Unseen 577 Categories (* = Zero-Shot Transfer / Regression Audit)", ha="center", fontsize=8.8, fontweight="bold", color="#222222")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in cat_order], fontsize=8.0)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 73)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.set_title("Full 1,000-Item MMSI-Bench Category Breakdown: Gains, Zero-Shot Transfer (Cam–Reg), and MSR Forgetting", pad=28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=4, frameon=True, framealpha=0.95, fontsize=8.6)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_full1000_categories.png")
    fig.savefig(FIG_DIR / "fig2_full1000_categories.pdf")
    plt.close(fig)


def make_fig3_front_back_audit(a8: dict) -> None:
    """Fig 3: Pos. Cam.-Obj. (N=86) Front/Back Calibration Audit — Act 6 vs Act 8 RealEstate10K."""
    aud = a8["cam_obj_bias_audit"]
    models = [
        ("raw", "Frozen Raw", "#737373"),
        ("vggt_heuristic", "VGGT Heuristic", "#386cb0"),
        ("act6_boot_lora_pose_text", "Act 6 (SAT-only)", "#66c2a5"),
        ("re10k_wb_lora_pose_text", "Act 8 (RE10K+SAT)", "#006d2c"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    # Left: accuracy on front (30), back (8), other (48)
    buckets = [("front", "Gold = Front\n(n=30)"), ("back", "Gold = Back\n(n=8)"), ("other", "Non-Front/Back\n(n=48)")]
    x = np.arange(len(buckets))
    w = 0.19
    for idx, (k, lbl, col) in enumerate(models):
        vals = [aud[k][b]["acc"] * 100 for b, _ in buckets]
        bars = ax1.bar(x + (idx - 1.5) * w, vals, width=w, label=lbl, color=col, edgecolor="#222222", linewidth=0.5, zorder=3)
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([b[1] for b in buckets])
    ax1.set_ylabel("Accuracy (%) on Pos. Cam.–Obj. (N=86)")
    ax1.set_ylim(0, 74)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.set_title("(a) Accuracy by Ground-Truth Direction Bucket")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.0, frameon=True)

    # Right: predicted front/back/other distribution on the 38 front/back items vs Gold (30/8/0)
    rows = [("Gold Truth\n(N=38)", 30, 8, 0)]
    for k, lbl, _ in models:
        d = aud[k]["pred_dist_on_fb38"]
        rows.append((lbl, d.get("front", 0), d.get("back", 0), d.get("other", 0)))

    y = np.arange(len(rows))
    fronts = np.array([r[1] for r in rows])
    backs = np.array([r[2] for r in rows])
    others = np.array([r[3] for r in rows])

    ax2.barh(y, fronts, color="#1b9e77", edgecolor="#222222", linewidth=0.5, label="Predicted Front", zorder=3)
    ax2.barh(y, backs, left=fronts, color="#d95f02", edgecolor="#222222", linewidth=0.5, label="Predicted Back", zorder=3)
    ax2.barh(y, others, left=fronts + backs, color="#bdbdbd", edgecolor="#222222", linewidth=0.5, label="Predicted Other", zorder=3)

    for yi, f, b in zip(y, fronts, backs):
        if f >= 4:
            ax2.text(f / 2, yi, f"{f}", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        if b >= 4:
            ax2.text(f + b / 2, yi, f"{b}", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)

    ax2.set_yticks(y)
    ax2.set_yticklabels([r[0] for r in rows])
    ax2.invert_yaxis()
    ax2.set_xlabel("Prediction Count on the 38 Front/Back Items")
    ax2.set_xlim(0, 40)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax2.set_title("(b) Front vs. Back Calibration (Gold: 30 Front / 8 Back)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8.2, frameon=True)

    fig.suptitle("Pos. Cam.–Obj. Bias Audit: Wide-Baseline RealEstate10K Restores Back Accuracy (0% → 50%) Without Losing Front (60%)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(FIG_DIR / "fig3_front_back_bias_calibration.png")
    fig.savefig(FIG_DIR / "fig3_front_back_bias_calibration.pdf")
    plt.close(fig)


def make_fig4_cross_vlm(a6_s42: dict, a6_s123: dict, a7b: dict) -> None:
    """Fig 4: Cross-VLM Family Transfer — Qwen3-VL-8B vs Qwen2.5-VL-7B on Core 329, Cam-Only 167, Cam-Obj 86."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), sharey=True)

    metrics = [("core_329", "Core 329"), ("cam_only_167", "Cam-Only\n(167)"), ("cam_obj_86", "Pos. Cam–Obj\n(86)"), ("all_423", "All 423")]
    x = np.arange(len(metrics))
    w = 0.19

    # Panel A: Qwen3-VL-8B (2-seed mean for Act 6 LoRA)
    q3_series = [
        ("Raw", [a6_s42["conditions"]["raw"][m] * 100 for m, _ in metrics], "#737373"),
        ("VGGT Heuristic", [a6_s42["conditions"]["vggt_heuristic"][m] * 100 for m, _ in metrics], "#386cb0"),
        ("Boot LoRA (No Test VGGT)", [50.0 * (a6_s42["conditions"]["boot_lora_no_vggt"][m] + a6_s123["conditions"]["boot_lora_no_vggt"][m]) for m, _ in metrics], "#66c2a5"),
        ("Boot LoRA + Pose Text", [50.0 * (a6_s42["conditions"]["boot_lora_pose_text"][m] + a6_s123["conditions"]["boot_lora_pose_text"][m]) for m, _ in metrics], "#1b9e77"),
    ]
    # Panel B: Qwen2.5-VL-7B (Act 7b)
    q25_c = a7b["conditions"]
    q25_series = [
        ("Raw", [q25_c["qwen25_raw"][m] * 100 for m, _ in metrics], "#737373"),
        ("VGGT Heuristic", [q25_c["qwen25_vggt_heuristic"][m] * 100 for m, _ in metrics], "#386cb0"),
        ("Boot LoRA (No Test VGGT)", [q25_c["qwen25_boot_lora_no_vggt"][m] * 100 for m, _ in metrics], "#66c2a5"),
        ("Boot LoRA + Pose Text", [q25_c["qwen25_boot_lora_pose_text"][m] * 100 for m, _ in metrics], "#1b9e77"),
    ]

    for ax, title, ser in [(axes[0], "Qwen3-VL-8B-Instruct (Act 6, 2-Seed Mean)", q3_series), (axes[1], "Qwen2.5-VL-7B-Instruct (Act 7b, Cross-Family Transfer)", q25_series)]:
        for idx, (lbl, vals, col) in enumerate(ser):
            bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, label=lbl, color=col, edgecolor="#222222", linewidth=0.5, zorder=3)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax.axhline(25.0, color="#aaaaaa", linestyle=":", linewidth=0.9, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels([m[1] for m in metrics])
        ax.set_ylim(0, 62)
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
        ax.set_title(title)

    axes[0].set_ylabel("Accuracy (%) on Held-Out MMSI-Bench")
    axes[1].legend(loc="upper right", fontsize=8.2, frameon=True)
    fig.suptitle("Cross-VLM Generalization: VLM × VGGT 3D Bootstrapping Transfers Across Model Families", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig4_cross_vlm_transfer.png")
    fig.savefig(FIG_DIR / "fig4_cross_vlm_transfer.pdf")
    plt.close(fig)


def write_latex_tables(a6_s42: dict, a6_s123: dict, a7a: dict, a7b: dict, a8: dict) -> None:
    """Emit ready-to-paste booktabs LaTeX tables."""
    q25 = a7b["conditions"]
    a7c = a7a["conditions"]
    a8c = a8["conditions"]
    aud = a8["cam_obj_bias_audit"]

    def pct(v: float) -> str:
        return f"{v * 100:.1f}"

    tex = rf"""% Auto-generated publication-ready LaTeX tables for GeoGround-VGGT (Acts 1-8)
% Requires \usepackage{{booktabs}}

% =========================================================================
% Table 1: Cross-VLM Family Transfer (Qwen3-VL-8B vs Qwen2.5-VL-7B, N=423)
% =========================================================================
\begin{{table}}[t]
\centering
\small
\begin{{tabular}}{{lcccccc}}
\toprule
\textbf{{Model / Condition}} & \textbf{{Test VGGT}} & \textbf{{All 423}} & \textbf{{Core 329}} & \textbf{{Cam 167}} & \textbf{{Cam--Obj 86}} & \textbf{{Obj--Obj 94}} \\
\midrule
\multicolumn{{7}}{{l}}{{\textit{{Qwen3-VL-8B-Instruct (Direct; Act 6 = 2-seed mean over seeds 42 \& 123)}}}} \\
Frozen Raw & No & {pct(a6_s42['conditions']['raw']['all_423'])} & {pct(a6_s42['conditions']['raw']['core_329'])} & {pct(a6_s42['conditions']['raw']['cam_only_167'])} & {pct(a6_s42['conditions']['raw']['cam_obj_86'])} & \textbf{{{pct(a6_s42['conditions']['raw']['obj_obj_94'])}}} \\
VGGT Heuristic (Pose Text) & Text & {pct(a6_s42['conditions']['vggt_heuristic']['all_423'])} & {pct(a6_s42['conditions']['vggt_heuristic']['core_329'])} & {pct(a6_s42['conditions']['vggt_heuristic']['cam_only_167'])} & {pct(a6_s42['conditions']['vggt_heuristic']['cam_obj_86'])} & {pct(a6_s42['conditions']['vggt_heuristic']['obj_obj_94'])} \\
Act 5 SAT-Only LoRA + Pose & Text & {pct(a6_s42['conditions']['lora_plus_pose_text']['all_423'])} & {pct(a6_s42['conditions']['lora_plus_pose_text']['core_329'])} & {pct(a6_s42['conditions']['lora_plus_pose_text']['cam_only_167'])} & {pct(a6_s42['conditions']['lora_plus_pose_text']['cam_obj_86'])} & {pct(a6_s42['conditions']['lora_plus_pose_text']['obj_obj_94'])} \\
Act 6 Boot LoRA (No Test VGGT) & No & {pct(0.5*(a6_s42['conditions']['boot_lora_no_vggt']['all_423']+a6_s123['conditions']['boot_lora_no_vggt']['all_423']))} & {pct(0.5*(a6_s42['conditions']['boot_lora_no_vggt']['core_329']+a6_s123['conditions']['boot_lora_no_vggt']['core_329']))} & {pct(0.5*(a6_s42['conditions']['boot_lora_no_vggt']['cam_only_167']+a6_s123['conditions']['boot_lora_no_vggt']['cam_only_167']))} & \textbf{{{pct(0.5*(a6_s42['conditions']['boot_lora_no_vggt']['cam_obj_86']+a6_s123['conditions']['boot_lora_no_vggt']['cam_obj_86']))}}} & {pct(0.5*(a6_s42['conditions']['boot_lora_no_vggt']['obj_obj_94']+a6_s123['conditions']['boot_lora_no_vggt']['obj_obj_94']))} \\
\textbf{{Act 6 Boot LoRA + Pose Text}} & Text & \textbf{{{pct(0.5*(a6_s42['conditions']['boot_lora_pose_text']['all_423']+a6_s123['conditions']['boot_lora_pose_text']['all_423']))}}} & \textbf{{{pct(0.5*(a6_s42['conditions']['boot_lora_pose_text']['core_329']+a6_s123['conditions']['boot_lora_pose_text']['core_329']))}}} & {pct(0.5*(a6_s42['conditions']['boot_lora_pose_text']['cam_only_167']+a6_s123['conditions']['boot_lora_pose_text']['cam_only_167']))} & {pct(0.5*(a6_s42['conditions']['boot_lora_pose_text']['cam_obj_86']+a6_s123['conditions']['boot_lora_pose_text']['cam_obj_86']))} & {pct(0.5*(a6_s42['conditions']['boot_lora_pose_text']['obj_obj_94']+a6_s123['conditions']['boot_lora_pose_text']['obj_obj_94']))} \\
\textbf{{Act 8 RE10K+SAT LoRA + Pose}} & Text & {pct(a8c['re10k_wb_lora_pose_text']['subsets']['all_423'])} & {pct(a8c['re10k_wb_lora_pose_text']['subsets']['core_329'])} & \textbf{{{pct(a8c['re10k_wb_lora_pose_text']['subsets']['cam_only_167'])}}} & {pct(a8c['re10k_wb_lora_pose_text']['subsets']['cam_obj_86'])} & {pct(a8c['re10k_wb_lora_pose_text']['subsets']['obj_obj_94'])} \\
\midrule
\multicolumn{{7}}{{l}}{{\textit{{Qwen2.5-VL-7B-Instruct (Direct; Act 7b Cross-Family Transfer, seed=42)}}}} \\
Frozen Raw & No & {pct(q25['qwen25_raw']['all_423'])} & {pct(q25['qwen25_raw']['core_329'])} & {pct(q25['qwen25_raw']['cam_only_167'])} & {pct(q25['qwen25_raw']['cam_obj_86'])} & {pct(q25['qwen25_raw']['obj_obj_94'])} \\
VGGT Heuristic (Pose Text) & Text & {pct(q25['qwen25_vggt_heuristic']['all_423'])} & {pct(q25['qwen25_vggt_heuristic']['core_329'])} & {pct(q25['qwen25_vggt_heuristic']['cam_only_167'])} & {pct(q25['qwen25_vggt_heuristic']['cam_obj_86'])} & {pct(q25['qwen25_vggt_heuristic']['obj_obj_94'])} \\
Act 7b Boot LoRA (No Test VGGT) & No & {pct(q25['qwen25_boot_lora_no_vggt']['all_423'])} & {pct(q25['qwen25_boot_lora_no_vggt']['core_329'])} & {pct(q25['qwen25_boot_lora_no_vggt']['cam_only_167'])} & {pct(q25['qwen25_boot_lora_no_vggt']['cam_obj_86'])} & {pct(q25['qwen25_boot_lora_no_vggt']['obj_obj_94'])} \\
\textbf{{Act 7b Boot LoRA + Pose Text}} & Text & \textbf{{{pct(q25['qwen25_boot_lora_pose_text']['all_423'])}}} & \textbf{{{pct(q25['qwen25_boot_lora_pose_text']['core_329'])}}} & \textbf{{{pct(q25['qwen25_boot_lora_pose_text']['cam_only_167'])}}} & \textbf{{{pct(q25['qwen25_boot_lora_pose_text']['cam_obj_86'])}}} & {pct(q25['qwen25_boot_lora_pose_text']['obj_obj_94'])} \\
\bottomrule
\end{{tabular}}
\caption{{Held-out MMSI-Bench two-image accuracy (\%) across Qwen3-VL-8B and Qwen2.5-VL-7B. Zero MMSI-Bench data is used for training or tuning.}}
\label{{tab:cross_vlm}}
\end{{table}}

% =========================================================================
% Table 2: Full 1,000-Item MMSI-Bench Regression & Zero-Shot Transfer
% =========================================================================
\begin{{table}}[t]
\centering
\small
\begin{{tabular}}{{lccccccc}}
\toprule
\textbf{{Condition (Qwen3-VL-8B)}} & \textbf{{All 1000}} & \textbf{{Core 329}} & \textbf{{Unseen 577}} & \textbf{{Attr (130)}} & \textbf{{Cam--Reg (83)}} & \textbf{{Reg--Reg (81)}} & \textbf{{MSR (198)}} \\
\midrule
Frozen Raw & {pct(a7c['raw']['subsets']['all_1000'])} & {pct(a7c['raw']['subsets']['core_329'])} & {pct(a7c['raw']['subsets']['unseen_577'])} & {pct(a7c['raw']['subsets']['attributes_130'])} & {pct(a7c['raw']['subsets']['cam_reg_83'])} & {pct(a7c['raw']['subsets']['reg_reg_81'])} & \textbf{{{pct(a7c['raw']['subsets']['msr_198'])}}} \\
VGGT Heuristic & {pct(a7c['vggt_heuristic']['subsets']['all_1000'])} & {pct(a7c['vggt_heuristic']['subsets']['core_329'])} & \textbf{{{pct(a7c['vggt_heuristic']['subsets']['unseen_577'])}}} & {pct(a7c['vggt_heuristic']['subsets']['attributes_130'])} & {pct(a7c['vggt_heuristic']['subsets']['cam_reg_83'])} & \textbf{{{pct(a7c['vggt_heuristic']['subsets']['reg_reg_81'])}}} & {pct(a7c['vggt_heuristic']['subsets']['msr_198'])} \\
Act 6 Boot LoRA + Pose (s42) & \textbf{{{pct(a7c['boot_lora_pose_text_s42']['subsets']['all_1000'])}}} & {pct(a7c['boot_lora_pose_text_s42']['subsets']['core_329'])} & {pct(a7c['boot_lora_pose_text_s42']['subsets']['unseen_577'])} & \textbf{{{pct(a7c['boot_lora_pose_text_s42']['subsets']['attributes_130'])}}} & \textbf{{{pct(a7c['boot_lora_pose_text_s42']['subsets']['cam_reg_83'])}}} & \textbf{{{pct(a7c['boot_lora_pose_text_s42']['subsets']['reg_reg_81'])}}} & {pct(a7c['boot_lora_pose_text_s42']['subsets']['msr_198'])} \\
Act 6 Boot LoRA + Pose (s123) & {pct(a7c['boot_lora_pose_text_s123']['subsets']['all_1000'])} & \textbf{{{pct(a7c['boot_lora_pose_text_s123']['subsets']['core_329'])}}} & {pct(a7c['boot_lora_pose_text_s123']['subsets']['unseen_577'])} & {pct(a7c['boot_lora_pose_text_s123']['subsets']['attributes_130'])} & {pct(a7c['boot_lora_pose_text_s123']['subsets']['cam_reg_83'])} & {pct(a7c['boot_lora_pose_text_s123']['subsets']['reg_reg_81'])} & {pct(a7c['boot_lora_pose_text_s123']['subsets']['msr_198'])} \\
Act 8 RE10K+SAT LoRA + Pose & {pct(a8c['re10k_wb_lora_pose_text']['subsets']['all_1000'])} & {pct(a8c['re10k_wb_lora_pose_text']['subsets']['core_329'])} & {pct(a8c['re10k_wb_lora_pose_text']['subsets']['unseen_577'])} & {pct(a8c['re10k_wb_lora_pose_text']['subsets']['attributes_130'])} & {pct(a8c['re10k_wb_lora_pose_text']['subsets']['cam_reg_83'])} & {pct(a8c['re10k_wb_lora_pose_text']['subsets']['reg_reg_81'])} & {pct(a8c['re10k_wb_lora_pose_text']['subsets']['msr_198'])} \\
\bottomrule
\end{{tabular}}
\caption{{Full 1,000-item MMSI-Bench evaluation showing significant overall gains ($p \le 0.016$), strong zero-shot transfer to unseen \texttt{{Pos. Cam.--Reg.}}, zero forgetting on \texttt{{Attributes}}, and multi-image \texttt{{MSR}} forgetting under 2-image-only LoRA.}}
\label{{tab:full1000}}
\end{{table}}

% =========================================================================
% Table 3: Pos. Cam.-Obj. (N=86) Front/Back Calibration Audit
% =========================================================================
\begin{{table}}[t]
\centering
\small
\begin{{tabular}}{{lcccc}}
\toprule
\textbf{{Condition}} & \textbf{{Front (30)}} & \textbf{{Back (8)}} & \textbf{{Non-FB (48)}} & \textbf{{Pred (F / B / Oth) on FB-38}} \\
\midrule
Frozen Raw & {aud['raw']['front']['correct']}/30 ({pct(aud['raw']['front']['acc'])}\%) & {aud['raw']['back']['correct']}/8 ({pct(aud['raw']['back']['acc'])}\%) & {aud['raw']['other']['correct']}/48 ({pct(aud['raw']['other']['acc'])}\%) & {aud['raw']['pred_dist_on_fb38'].get('front',0)} / {aud['raw']['pred_dist_on_fb38'].get('back',0)} / {aud['raw']['pred_dist_on_fb38'].get('other',0)} \\
VGGT Heuristic & {aud['vggt_heuristic']['front']['correct']}/30 ({pct(aud['vggt_heuristic']['front']['acc'])}\%) & {aud['vggt_heuristic']['back']['correct']}/8 ({pct(aud['vggt_heuristic']['back']['acc'])}\%) & {aud['vggt_heuristic']['other']['correct']}/48 ({pct(aud['vggt_heuristic']['other']['acc'])}\%) & {aud['vggt_heuristic']['pred_dist_on_fb38'].get('front',0)} / {aud['vggt_heuristic']['pred_dist_on_fb38'].get('back',0)} / {aud['vggt_heuristic']['pred_dist_on_fb38'].get('other',0)} \\
Act 6 (SAT-only) & \textbf{{{aud['act6_boot_lora_pose_text']['front']['correct']}/30 ({pct(aud['act6_boot_lora_pose_text']['front']['acc'])}\%)}} & {aud['act6_boot_lora_pose_text']['back']['correct']}/8 ({pct(aud['act6_boot_lora_pose_text']['back']['acc'])}\%) & \textbf{{{aud['act6_boot_lora_pose_text']['other']['correct']}/48 ({pct(aud['act6_boot_lora_pose_text']['other']['acc'])}\%)}} & {aud['act6_boot_lora_pose_text']['pred_dist_on_fb38'].get('front',0)} / {aud['act6_boot_lora_pose_text']['pred_dist_on_fb38'].get('back',0)} / {aud['act6_boot_lora_pose_text']['pred_dist_on_fb38'].get('other',0)} \\
\textbf{{Act 8 (RE10K+SAT)}} & \textbf{{{aud['re10k_wb_lora_pose_text']['front']['correct']}/30 ({pct(aud['re10k_wb_lora_pose_text']['front']['acc'])}\%)}} & \textbf{{{aud['re10k_wb_lora_pose_text']['back']['correct']}/8 ({pct(aud['re10k_wb_lora_pose_text']['back']['acc'])}\%)}} & {aud['re10k_wb_lora_pose_text']['other']['correct']}/48 ({pct(aud['re10k_wb_lora_pose_text']['other']['acc'])}\%) & \textbf{{{aud['re10k_wb_lora_pose_text']['pred_dist_on_fb38'].get('front',0)} / {aud['re10k_wb_lora_pose_text']['pred_dist_on_fb38'].get('back',0)} / {aud['re10k_wb_lora_pose_text']['pred_dist_on_fb38'].get('other',0)}}} \\
\bottomrule
\end{{tabular}}
\caption{{Calibration audit on \texttt{{Pos. Cam.--Obj.}} ($N=86$; gold FB-38 = 30 front / 8 back). Natural wide-baseline RealEstate10K pairs eliminate Act 6's \texttt{{front}}-bias while preserving 60\% \texttt{{front}} accuracy.}}
\label{{tab:fb_audit}}
\end{{table}}
"""
    out_tex = TAB_DIR / "paper_tables.tex"
    out_tex.write_text(tex)
    print(f"Wrote {out_tex}")


def main() -> None:
    a4 = _load("act4_geoalign/mmsi_scored_all10.json")
    a6_s42 = _load("act6_bootstrap/act6_unified_report_seed42.json")
    a6_s123 = _load("act6_bootstrap/act6_unified_report_seed123.json")
    a7a = _load("act7a_full1000/act7a_full1000_report.json")
    a7b = _load("act7b_qwen25/act7b_qwen25_report_seed42.json")
    a8 = _load("act8_wide_baseline/act8_full1000_report_seed42.json")

    make_fig1_progression(a6_s42, a6_s123, a8, a4)
    make_fig2_full1000_categories(a7a, a8)
    make_fig3_front_back_audit(a8)
    make_fig4_cross_vlm(a6_s42, a6_s123, a7b)
    write_latex_tables(a6_s42, a6_s123, a7a, a7b, a8)
    print(f"Generated all 4 figures in {FIG_DIR} and LaTeX tables in {TAB_DIR}!")


if __name__ == "__main__":
    main()
