"""Render the paired static-camera counterfactuals and the fresh holdout outcomes."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"


def main():
    rows = json.loads((OUT / "diagnosis_rows.json").read_text())
    summary = json.loads((OUT / "holdout_summary.json").read_text())
    controls = [r for r in rows if r["static"] and r["gold_scene"] != "still"
                and r["min_iou"] >= .50 and r["oracle_clean_dx"] is not None]
    controls.sort(key=lambda r: (r["truth"] > 0, abs(r["truth"])))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.4, 5.6), gridspec_kw={"width_ratios": [1.55, 1]})
    fig.patch.set_facecolor("white")
    ax.axvspan(-5, 0, color="#fae9e6", alpha=.65)
    ax.axvline(0, color="#9d6b61", lw=1)
    ax.axvline(1, color="#74869a", lw=1, linestyle="--")
    all_values = []
    categories = [
        ("rerun_aligned_dx", "Scale-aligned v2", "#143b56", "o"),
        ("v2_true_k_aligned_dx", "V2 + verified K", "#198f8c", "D"),
        ("oracle_clean_dx", "Verified depth + K", "#bd731e", "s"),
    ]
    for i, row in enumerate(controls):
        x = np.array([row[key] / row["truth"] for key, _, _, _ in categories])
        all_values.extend(x.tolist())
        ax.plot([min(x), max(x)], [i, i], color="#ced7dd", lw=1.5, zorder=1)
        for j, (_, label, color, marker) in enumerate(categories):
            ax.scatter(x[j], i + (j - 1) * .16, c=color, marker=marker, s=33,
                       label=label if i == 0 else None, zorder=2)
    ax.set_xlim(min(-.15, min(all_values) - .12), max(1.15, max(all_values) + .12))
    ax.set_yticks(range(len(controls)), [r["id"].replace("movi-", "").upper() for r in controls])
    ax.invert_yaxis()
    ax.set_xlabel("Signed estimated motion / verified center motion")
    ax.set_title("Static cameras with verified target support", loc="left", weight="bold", fontsize=12)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3, fontsize=8)

    labels = ["v2", "Single-view depth", "Extent-aware center", "Fixed-depth rescue",
              "Calibrated focal length", "Gated focal correction"]
    keys = ["v2", "solo", "extent", "plane", "calibrated_focal", "gated_focal"]
    y = np.arange(len(keys))
    metrics = summary["arms"]
    scenes = [metrics[k]["scene"] - metrics[k]["still_right"] for k in keys]
    true_still = [metrics[k]["still_right"] for k in keys]
    bx.barh(y - .16, scenes, .29, color="#143b56", label="Correct movers (out of 36)")
    bx.barh(y + .16, true_still, .29, color="#bd731e", label="Correct stills (out of 12)")
    for i, (mover, still) in enumerate(zip(scenes, true_still)):
        bx.text(mover + .25, i - .16, str(mover), va="center")
        bx.text(still + .25, i + .16, str(still), va="center")
    bx.set_xlim(0, max(scenes) + 4)
    bx.set_yticks(y, labels)
    bx.invert_yaxis()
    bx.set_xlabel("Pairs with correct scene direction")
    bx.set_title("Fresh 48-scene holdout", loc="left", weight="bold", fontsize=12)
    bx.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.14), fontsize=8)
    for axis in (ax, bx):
        axis.spines[["right", "top", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#c5cdd3")
        axis.tick_params(axis="y", length=0)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e5ebef", linewidth=.7)
    fig.tight_layout(pad=2)
    fig.savefig(OUT / "motion_bias.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
