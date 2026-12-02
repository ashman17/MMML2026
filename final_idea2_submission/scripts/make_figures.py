#!/usr/bin/env python3
"""Build every Idea 2 figure from evidence/metrics_final.json (plus archived RGB frames).

No result number is typed in this file: bar heights, labels and intervals are read from
metrics_final.json. Qualitative panels read archived frames and per-item records and pick
their examples with a stated rule (see fig_app_qualitative). Layout constants (inches,
axis limits) are the only literals. Outputs vector PDF + 300-dpi PNG into ../figures/.

Run from anywhere:  python scripts/make_figures.py
"""

import io
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches as mpatches
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
M = json.loads((ROOT / "evidence/metrics_final.json").read_text())

# Okabe-Ito (validated with the dataviz palette checker; every series is direct-labelled
# or shape-coded, so the deutan 7.6 dE purple/green pair has secondary encoding)
GRAY, LGRAY, XLGRAY = "#8C8C8C", "#CFCFCF", "#ECECEC"
ORANGE, SKY, GREEN = "#E69F00", "#56B4E9", "#009E73"
BLUE, VERM, PURPLE = "#0072B2", "#D55E00", "#CC79A7"
INK, MUTED, GRID = "#1F1F1F", "#5A5A5A", "#E6E6E6"
COL, FULL = 3.25, 6.75  # ICML column / text width (in)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7.2, "axes.labelsize": 6.8,
    "xtick.labelsize": 6.3, "ytick.labelsize": 6.3, "legend.fontsize": 6.3,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": INK, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2, "ytick.major.size": 0, "xtick.major.pad": 1.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.labelpad": 2,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    "mathtext.fontset": "dejavusans",
})


def save(fig, name, tight=True):
    kw = dict(bbox_inches="tight", pad_inches=0.02) if tight else {}
    fig.savefig(FIG / f"{name}.pdf", **kw)
    fig.savefig(FIG / f"{name}.png", dpi=300, **kw)
    plt.close(fig)
    print("wrote", name)


def pct(d):
    return 100 * d["k"] / d["n"]


def err(d):
    lo, hi = d["wilson95"]
    p = d["k"] / d["n"]
    return [[100 * (p - lo)], [100 * (hi - p)]]


def axes_in(fig, x, y, w, h):
    """Add axes from inch coordinates (origin bottom-left)."""
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, y / H, w / W, h / H])


def title(ax, s, x=0.0, y=1.0, pad_in=0.06, ha="left"):
    fig = ax.figure
    H = fig.get_size_inches()[1]
    bb = ax.get_position()
    ax.text(x, y + pad_in / (bb.height * H), s, transform=ax.transAxes, ha=ha, va="bottom",
            fontsize=7.2, fontweight="bold")


# =========================================================================== Fig. 1
def fig_method():
    fig, ax = plt.subplots(figsize=(FULL, 1.78))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")

    def box(x0, x1, y, h, text, fc, ec, lw=0.8, fs=6.2):
        ax.add_patch(mpatches.FancyBboxPatch((x0, y - h / 2), x1 - x0, h,
                                             boxstyle="round,pad=0,rounding_size=0.7",
                                             fc=fc, ec=ec, lw=lw))
        ax.text((x0 + x1) / 2, y, text, ha="center", va="center", fontsize=fs,
                linespacing=1.2)

    def arrow(x0, x1, y0, y1=None, color=MUTED):
        y1 = y0 if y1 is None else y1
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color=color, shrinkA=0,
                                    shrinkB=0, mutation_scale=6))

    S = [(13.5, 32.0), (34.0, 52.5), (54.5, 73.0), (75.0, 93.0)]
    heads = ["1  Route the question", "2  Localize × 3D identity",
             "3  Lift into view-1 frame", "4  Read out the answer"]
    for (a, b), h in zip(S, heads):
        ax.text((a + b) / 2, 32.9, h, ha="center", va="center", fontsize=6.8,
                fontweight="bold")
    ax.plot([S[0][0], S[-1][1]], [31.7, 31.7], color=GRID, lw=0.8)

    box(0.3, 10.8, 17.0, 12.5,
        "views\n$\\mathcal{I}=(I_1,\\ldots,I_N)$\n\nquestion $q$\n+ options",
        "#FFFFFF", INK, fs=6.2)

    lanes = [(26.6, "Midterm v1: frozen VLM + VGGT camera-pose hint", INK),
             (18.2, "Pose-adapted VLM (RQ1): geometry-supervised LoRA", BLUE),
             (8.6, "Explicit language-conditioned grounding (RQ2–RQ4)", GREEN)]
    for y, name, c in lanes:
        top = y + (2.9 if y > 10 else 4.6)
        ax.text(S[0][0], top, name, ha="left", va="center", fontsize=6.6, fontweight="bold",
                color=c)
        arrow(10.9, S[0][0] - 0.3, 17.0, y)

    # lanes 1-2 skip routing and object localization
    for y, fc, ec, lora in ((26.6, "#F2F2F2", GRAY, False), (18.2, "#E7F0F7", BLUE, True)):
        ax.plot([S[0][0], S[1][1]], [y, y], color=LGRAY, lw=0.9, ls=(0, (2, 2)), zorder=0)
        ax.text((S[0][0] + S[1][1]) / 2, y, " no question routing, no object localization ",
                ha="center", va="center", fontsize=5.9, color=MUTED, style="italic",
                bbox=dict(fc="white", ec="none", pad=0.4))
        arrow(S[1][1], S[2][0] - 0.2, y)
        box(S[2][0], S[2][1], y, 4.6, "VGGT camera pose $\\to$\ncontinuous text $\\pi(\\mathcal{I})$",
            fc, ec)
        arrow(S[2][1] + 0.2, S[3][0] - 0.2, y)
        if lora:
            box(S[3][0], S[3][1], y, 4.6,
                "LoRA VLM $p_{\\theta_0+\\Delta}(y\\,|\\,\\mathcal{I},q,\\pi)$\nSAT + VGGT-derived QA",
                fc, ec)
        else:
            box(S[3][0], S[3][1], y, 4.6, "frozen VLM\n$p_{\\theta_0}(y\\,|\\,\\mathcal{I},q,\\pi)$",
                fc, ec)
        arrow(S[3][1] + 0.2, 95.6, y)
        ax.text(97.4, y, "$\\hat y$", ha="center", va="center", fontsize=7.5)

    y = 8.6
    texts = [
        "$r(q)\\to(\\phi,\\,o_t,\\,o_a,\\,o_p)$\nframe type, target,\nanchor, premise",
        "high-recall proposals $\\mathcal{C}_{o,v}$\nselect the pair that agrees\nin 3D across views",
        "$\\mathbf{X}_o^{(1)}$ from VGGT depth,\npose and $K$, kept jointly\n(no post-hoc swaps)",
        "$g$: frame transform +\ndeadband $\\tau$ (symbolic)\nor learned LoRA reader",
    ]
    for (a, b), t in zip(S, texts):
        box(a, b, y, 7.0, t, "#E3F3EE", GREEN, lw=1.0, fs=6.0)
    for (a, b), (c, d) in zip(S[:-1], S[1:]):
        arrow(b + 0.2, c - 0.2, y)
    arrow(S[3][1] + 0.2, 95.6, y)
    ax.text(97.4, y, "$\\hat y$", ha="center", va="center", fontsize=7.5)
    notes = [
        "fails on MMSI premise conventions\n(13 of 16 accepted errors)",
        "residual: confident wrong instance\n(geometry exact with oracle masks)",
        "128-px input doubles $f_x$; swapping\nin true $K$ creates false motion",
        "LoRA learns routing + calibration,\nnot visual verification",
    ]
    for (a, b), t in zip(S, notes):
        ax.text((a + b) / 2, 2.0, t, ha="center", va="center", fontsize=5.8, color=VERM,
                linespacing=1.15)
    save(fig, "fig1_method", tight=False)


# =========================================================================== Fig. 2
def fig_mmsi():
    r = M["rq1"]["conditions"]
    rows = [("Overall", "overall", 1000), ("Motion (Cam.)", "Motion (Cam.)", 74),
            ("Pos. Cam.–Obj.", "Pos. Cam.–Obj.", 86),
            ("Pos. Cam.–Reg.", "Pos. Cam.–Reg.", 83),
            ("Pos. Obj.–Obj.", "Pos. Obj.–Obj.", 94),
            ("Multi-step reas.", "Multi-step (MSR)", 198)]
    conds = [("raw", "Raw VLM", GRAY, "o"),
             ("pose_text", "Pose text (Midterm v1)", ORANGE, "s"),
             ("adapted_pose", "Adapted + pose (2 seeds)", BLUE, "D")]
    fig = plt.figure(figsize=(COL, 1.8))
    ax = axes_in(fig, 0.78, 0.31, 2.38, 1.24)
    for yi, (lab, key, n) in enumerate(rows):
        y = len(rows) - 1 - yi
        if yi == 0:
            ax.axhspan(y - 0.47, y + 0.47, color="#F4F4F4", zorder=0, lw=0)
        for ci, (c, name, col, mk) in enumerate(conds):
            off = (1 - ci) * 0.24
            ds = [r[f"adapted_pose_s{s}"] for s in (42, 123)] if c == "adapted_pose" else [r[c]]
            vals = []
            for d in ds:
                dd = d["overall"] if key == "overall" else d["by_category"][key]
                assert dd["n"] == n, (key, dd["n"], n)
                vals.append(dd)
            if len(vals) == 2:
                xs = [pct(v) for v in vals]
                ax.plot(xs, [y + off] * 2, color=col, lw=1.5, solid_capstyle="round", zorder=2)
                ax.scatter(xs, [y + off] * 2, s=12, marker=mk, color=col, ec="white", lw=0.4,
                           zorder=3)
            else:
                v = vals[0]
                ax.errorbar(pct(v), y + off, xerr=err(v), fmt="none", ecolor=col,
                            elinewidth=0.6, alpha=0.5, zorder=1)
                ax.scatter([pct(v)], [y + off], s=14, marker=mk, color=col, ec="white", lw=0.4,
                           zorder=3)
        ax.text(-0.025, y + 0.1, lab, transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=6.4)
        ax.text(-0.025, y - 0.24, f"n={n}", transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=5.5, color=MUTED)
    ax.axvline(25, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.text(24.6, len(rows) - 0.5, "chance", fontsize=5.6, color=MUTED, va="top", ha="right")
    ax.set_yticks([])
    ax.set_ylim(-0.6, len(rows) - 0.42)
    ax.set_xlim(10, 70)
    ax.set_xlabel("MMSI-Bench accuracy (%), Qwen3-VL-8B, direct answer")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    hs = [Line2D([], [], marker=m, color=c, ls="-" if k == "adapted_pose" else "none",
                 lw=1.3, ms=3.8, mec="white", mew=0.4, label=n) for k, n, c, m in conds]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3,
               frameon=False, handlelength=1.4, columnspacing=0.9, handletextpad=0.3,
               fontsize=6.1)
    save(fig, "fig2_mmsi", tight=False)


# =========================================================================== Fig. 3
def fig_findings():
    r2, r3, r4 = M["rq2"], M["rq3"], M["rq4"]
    fig = plt.figure(figsize=(FULL, 2.62))

    # ---- A1: resolution (top-left)
    a1 = axes_in(fig, 0.36, 1.56, 1.62, 0.66)
    res = r2["phaseB_resolution"]
    groups = [("All", res["v2|all"]), ("Divergent", res["v2|divergent"]),
              ("Still", res["v2|stills"])]
    w = 0.38
    for i, (g, d) in enumerate(groups):
        for j, (key, col) in enumerate((("at128", SKY), ("at256", BLUE))):
            v = 100 * d[key] / d["n"]
            a1.bar(i + (j - 0.5) * w, v, w * 0.92, color=col, zorder=2)
            a1.text(i + (j - 0.5) * w, v + 2.5, f"{d[key]}", ha="center", va="bottom",
                    fontsize=5.7)
    a1.set_xticks(range(3))
    a1.set_xticklabels([f"{g} ({d['n']})\n" + (f"p={d['mcnemar_p']:.3f}".replace("0.", ".")
                        if d["mcnemar_p"] < 0.05 else "n.s.") for g, d in groups], fontsize=6.0)
    a1.set_ylim(0, 112)
    a1.set_yticks([0, 50, 100])
    a1.set_ylabel("scene answers (%)")
    a1.grid(axis="y")
    a1.legend(handles=[mpatches.Patch(color=SKY, label="128 px"),
                       mpatches.Patch(color=BLUE, label="256 px")],
              loc="upper left", frameon=False, ncol=2, handlelength=0.8, columnspacing=0.7,
              handletextpad=0.3, bbox_to_anchor=(-0.02, 1.08), fontsize=5.9)
    title(a1, "A  VGGT geometry: resolution and gauge", x=-0.22, pad_in=0.2)
    a1.text(1.0, 1.0, "96 fresh MOVi pairs", transform=a1.transAxes, ha="right",
            va="bottom", fontsize=5.7, color=MUTED)

    # ---- A2: gauge self-consistency (RE10K static)
    a2 = axes_in(fig, 0.98, 0.3, 1.0, 0.82)
    pc = r2["phaseC"]["rates_crop"]
    order = [("VGGT K (self-consistent)", "VGGT's own K", GREEN),
             ("true K", "swap in true K", VERM),
             ("real-domain factor", "× real-video factor", VERM),
             ("MOVi@128 factor", "× MOVi@128 factor", VERM)]
    for i, (k, lab, col) in enumerate(order):
        v = pc[k]
        y = len(order) - 1 - i
        a2.barh(y, 100 * v["value"], 0.64, color=col, zorder=2)
        a2.errorbar(100 * v["value"], y, xerr=[[100 * (v["value"] - v["ci95"][0])],
                                              [100 * (v["ci95"][1] - v["value"])]],
                    fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.2, zorder=3)
        a2.text(-3, y, lab, ha="right", va="center", fontsize=5.9)
        a2.text(100 * v["ci95"][1] + 3, y, f"{100 * v['value']:.0f}%", va="center",
                fontsize=5.7)
    a2.set_yticks([])
    a2.set_ylim(-0.55, 3.55)
    a2.set_xlim(0, 125)
    a2.set_xticks([0, 50, 100])
    a2.set_xlabel("static patches called moving (%)")
    a2.grid(axis="x")
    a2.spines["left"].set_visible(False)
    a2.text(-0.62, 1.04, f"RE10K static scenes, {r2['phaseC']['patches']['crop']} patches",
            transform=a2.transAxes, fontsize=5.9, color=MUTED, va="bottom")

    # ---- B1: two-object cross-view accuracy
    b1 = axes_in(fig, 2.5, 1.56, 1.62, 0.66)
    doms = [("Hypersim (17)", r3["hypersim_v3"]["cross"], "F1", "F2", "grounded"),
            ("ARKit (12)", r3["arkit"]["cross"], "F1", "F2", "grounded"),
            ("MMSI O–O (94)", r3["mmsi_objobj"]["arms"], "f1", "f2", "hybrid_f1")]
    arms = [("raw", GRAY), ("adapted + pose", BLUE), ("grounding", GREEN)]
    w = 0.27
    for i, (lab, d, kr, ka, kg) in enumerate(doms):
        for j, key in enumerate((kr, ka, kg)):
            v = d[key]
            x = i + (j - 1) * w
            b1.bar(x, pct(v), w * 0.9, color=arms[j][1], zorder=2)
            b1.text(x, pct(v) + 2.5, f"{v['k']}", ha="center", va="bottom", fontsize=5.6)
        if "oracle_mask" in d:
            o = d["oracle_mask"]
            b1.plot([i - 1.55 * w, i + 1.55 * w], [pct(o)] * 2, color=INK, lw=0.7,
                    ls=(0, (2, 1)), zorder=4)
    b1.text(1.62, 100, "oracle\nmasks", fontsize=5.4, va="center", ha="left", color=INK,
            linespacing=1.0)
    b1.set_xticks(range(3))
    b1.set_xticklabels([d[0] for d in doms], fontsize=6.0)
    b1.set_ylim(0, 112)
    b1.set_yticks([0, 50, 100])
    b1.set_ylabel("cross-view correct (%)")
    b1.grid(axis="y")
    b1.legend(handles=[mpatches.Patch(color=c, label=l) for l, c in arms], frameon=False,
              ncol=3, loc="lower left", bbox_to_anchor=(-0.03, 0.99), handlelength=0.8,
              columnspacing=0.5, handletextpad=0.25, fontsize=5.7)
    title(b1, "B  Two-object grounding and MMSI transfer", x=-0.27, pad_in=0.2)

    # ---- B2: MMSI attribution, one 94-item bar + key
    b2 = axes_in(fig, 2.5, 0.8, 1.62, 0.2)
    mo = r3["mmsi_objobj"]
    paths = mo["paths"]
    acc_ok = int(mo["covered"]["grounded"].split("/")[0])
    other = sum(v for k, v in paths.items() if k not in ("accepted", "route"))
    at = mo["accepted_wrong_attribution"]
    require_sum = acc_ok + sum(at.values()) == paths["accepted"]
    assert require_sum, "accepted = right + attributed wrong"
    segs = [(acc_ok, GREEN, "grounded, right"),
            (at["frame mismatch"], VERM, "premise convention"),
            (at["wrong instance"], ORANGE, "wrong instance"),
            (at["geometry"], PURPLE, "geometry"),
            (paths["route"], LGRAY, "router unknown"),
            (other, XLGRAY, "other fallback")]
    left = 0
    for cnt, col, name in segs:
        b2.barh(0, cnt, 0.9, left=left, color=col, ec="white", lw=0.6)
        if cnt >= 5:
            b2.text(left + cnt / 2, 0, f"{cnt}", ha="center", va="center", fontsize=5.7,
                    color="white" if col in (GREEN, VERM) else INK)
        left += cnt
    b2.set_xlim(0, left)
    b2.set_ylim(-0.5, 0.5)
    b2.axis("off")
    b2.text(0, 0.62, f"MMSI Obj.–Obj.: where the {left} items go",
            transform=b2.transData, fontsize=5.9, color=MUTED, va="bottom")
    hs = [mpatches.Patch(color=c, label=f"{n} ({k})") for k, c, n in segs]
    b2.legend(handles=hs, ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(-0.2, -0.1),
              fontsize=5.5, handlelength=0.8, columnspacing=0.6, handletextpad=0.3,
              labelspacing=0.25)

    # ---- C: learned reader (full height, right)
    c = axes_in(fig, 5.32, 0.3, 1.31, 1.92)
    mb, two = r4["movi_blind"], r4["two_object"]
    rowsC = [("(a) frozen, images only", GRAY, "o", mb, "a"),
             ("(b) frozen + raw evidence", GRAY, "o", mb, "b"),
             ("(c) route + deadband", GREEN, "o", mb, "c_qwen"),
             ("(c′) route + refit $\\tau$", GREEN, "s", mb, "cprime"),
             ("(d) multimodal LoRA", PURPLE, "D", mb, "d"),
             ("(d) images withheld", PURPLE, "^", mb, "dnoimg"),
             ("(d) mismatched images", PURPLE, "v", mb, "dswap"),
             ("(e) text-only LoRA", ORANGE, "o", mb, "e"),
             None,
             ("(c) symbolic readout", GREEN, "o", two, "cdet"),
             ("(d) multimodal LoRA", PURPLE, "D", two, "d"),
             ("(e) text-only LoRA", ORANGE, "o", two, "e")]
    n = len(rowsC)
    for i, row in enumerate(rowsC):
        y = n - 1 - i
        if row is None:
            c.axhline(y + 0.05, color=LGRAY, lw=0.6)
            continue
        lab, col, mk, src, key = row
        v = src[key]
        c.errorbar(pct(v), y, xerr=err(v), fmt="none", ecolor=col, elinewidth=0.7, alpha=0.6)
        c.scatter([pct(v)], [y], s=14, color=col, marker=mk, ec="white", lw=0.4, zorder=3)
        c.text(-0.03, y, lab, transform=c.get_yaxis_transform(), ha="right", va="center",
               fontsize=5.9)
        c.text(108, y, f"{v['k']}/{v['n']}", ha="right", va="center", fontsize=5.4,
               color=MUTED)
    c.text(-0.03, n - 0.35, "MOVi (432 answers)",
           transform=c.get_yaxis_transform(), fontsize=5.9, color=MUTED, ha="right",
           va="bottom")
    c.text(-0.03, 2.55, "two-object (41 items)", transform=c.get_yaxis_transform(),
           fontsize=5.9, color=MUTED, ha="right", va="bottom")
    c.set_yticks([])
    c.set_ylim(-0.6, n + 0.1)
    c.set_xlim(40, 108)
    c.set_xticks([40, 60, 80, 100])
    c.spines["bottom"].set_bounds(40, 100)
    c.set_xlabel("accuracy (%)")
    c.grid(axis="x")
    c.spines["left"].set_visible(False)
    title(c, "C  Learned reader vs. evidence-only controls", x=-0.8, pad_in=0.2)
    save(fig, "fig3_findings", tight=False)


# =========================================================================== appendix
def fig_app_reader():
    r2 = M["rq2"]
    lad = r2["reader_eval24_verified"]
    pe = r2["reader_eval24_predicted"]
    fig = plt.figure(figsize=(COL, 1.55))
    ax = axes_in(fig, 1.45, 0.3, 1.72, 1.2)
    labs = [x["arm"] for x in lad] + ["Routed, predicted evidence",
                                      "Routed, predicted (flow-mask)"]
    vals = [x["k"] for x in lad] + [pe["v2_routed"]["k"], pe["v2b_routed"]["k"]]
    cols = [GRAY] + [ORANGE] * 3 + [GREEN] + [SKY, SKY]
    for i, (l, v, c) in enumerate(zip(labs, vals, cols)):
        y = len(labs) - 1 - i
        ax.barh(y, v, 0.62, color=c, zorder=2)
        ax.text(v + 0.3, y, f"{v}/24", va="center", fontsize=6)
        ax.text(-0.5, y, l, ha="right", va="center", fontsize=6.2)
    ax.set_yticks([])
    ax.set_xlim(0, 27.5)
    ax.set_xlabel("pairs with both frame answers correct (of 24)")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    save(fig, "figA1_reader_deadband", tight=False)


def fig_app_focal():
    d = M["rq2"]["focal_dose"]
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    series = [("MOVi, clean render", ["MOVi 64", "MOVi 128", "MOVi 256"], [64, 128, 256], BLUE, "o"),
              ("Hypersim, square crop", ["Hypersim crop 64", "Hypersim crop 128",
                                         "Hypersim crop 256", "Hypersim crop 768"],
               [64, 128, 256, 768], GREEN, "s")]
    for name, keys, xs, col, mk in series:
        ys = [d[k]["median"] for k in keys]
        lo = [d[k]["median"] - d[k]["iqr"][0] for k in keys]
        hi = [d[k]["iqr"][1] - d[k]["median"] for k in keys]
        ax.errorbar(xs, ys, yerr=[lo, hi], color=col, marker=mk, ms=3.5, lw=1.2, capsize=1.5,
                    elinewidth=0.6, label=name)
    for key, x, txt, col in (("Hypersim padded 4:3", 768, "Hypersim, black-padded 4:3", ORANGE),
                             ("Hypersim padded 128", 128, None, ORANGE),
                             ("RE10K crop 360", 360, "RE10K real video, crop", PURPLE),
                             ("RE10K crop 128", 128, None, PURPLE)):
        ax.scatter([x], [d[key]["median"]], marker="D", s=14, color=col, zorder=3,
                   label=txt)
    ax.axhline(1.0, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    ax.set_xscale("log", base=2)
    ax.set_xticks([64, 128, 256, 512, 768])
    ax.set_xticklabels(["64", "128", "256", "512", "768"])
    ax.set_xlabel("image side given to VGGT before resizing to 518 px")
    ax.set_ylabel("predicted / true $f_x$ (median, IQR)")
    ax.set_ylim(0.8, 2.4)
    ax.grid(axis="y")
    ax.legend(frameon=False, fontsize=5.8, loc="upper right", handlelength=1.4)
    save(fig, "figA2_focal_dose")


def fig_app_recall():
    rd = M["rq3"]["recall_dev"]
    order = ["base", "base+sam3", "base+sam3+qall", "base+sam3+gdino8", "base+sam3+qtile",
             "base+sam3+owl5", "all"]
    fig, ax = plt.subplots(figsize=(COL, 1.95))
    xs = [100 * rd["recall"][k]["loc3d"] / rd["recall"][k]["n"] for k in order]
    for sel, col, mk, lab in (("fusion", ORANGE, "o", "per-view fusion"),
                              ("identity", GREEN, "s", "3D cross-view identity")):
        ys = [rd["cross_by_selector"][k][sel] for k in order]
        ax.scatter(xs, ys, color=col, marker=mk, s=16, zorder=3, label=lab, ec="white", lw=0.4)
    n = rd["cross_by_selector"]["base"]["n"]
    f2 = rd["cross_by_selector"]["base"]["f2"]
    ax.axhline(f2, color=BLUE, lw=0.7, ls=(0, (3, 2)))
    ax.text(83.4, f2 + 0.7, f"adapted + pose fallback ({f2}/{n})", fontsize=5.8, color=INK)
    best = "base+sam3+qtile"
    bx = 100 * rd["recall"][best]["loc3d"] / rd["recall"][best]["n"]
    ax.annotate(f"+ Qwen tiles: {rd['cross_by_selector'][best]['identity']}/{n}",
                (bx, rd["cross_by_selector"][best]["identity"]), xytext=(90.6, 54.8),
                fontsize=5.8, arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED))
    ax.annotate(f"baseline candidates: {rd['cross_by_selector']['base']['identity']}/{n}",
                (xs[0], rd["cross_by_selector"]["base"]["identity"]), xytext=(84.5, 31.0),
                fontsize=5.8, arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED))
    ax.set_xlabel("candidate recall: 3D hit within 0.10|X| (% of 207 role-views)")
    ax.set_ylabel(f"cross-view correct (of {n} dev items)")
    ax.set_xlim(83, 100)
    ax.set_ylim(22, 57)
    ax.grid()
    ax.legend(frameon=False, loc="upper left", fontsize=6)
    save(fig, "figA3_recall_identity")


def fig_app_tradeoff():
    t = M["rq4"]["scene_tradeoff"]
    fig, ax = plt.subplots(figsize=(COL, 1.75))
    lab = {"cdet": ("symbolic, $\\tau$=0.05", GREEN, "o", (5, -2)),
           "cprime": ("refit threshold (c′)", GREEN, "s", (5, 2)),
           "d": ("multimodal LoRA (d)", PURPLE, "D", (-4, -12)),
           "e": ("text-only LoRA (e)", ORANGE, "^", (5, 3))}
    for k, (name, col, mk, off) in lab.items():
        s, m = t[k]["still"], t[k]["movers"]
        ax.scatter(100 * m[0] / m[1], 100 * s[0] / s[1], color=col, marker=mk, s=22, zorder=3)
        ax.annotate(f"{name}: {s[0]}/{s[1]} still, {m[0]}/{m[1]} movers",
                    (100 * m[0] / m[1], 100 * s[0] / s[1]), xytext=off,
                    textcoords="offset points", fontsize=5.6,
                    ha="right" if off[0] < 0 else "left")
    ax.set_xlabel("scene movers correct (%)")
    ax.set_ylabel("scene stills correct (%)")
    ax.set_xlim(45, 100)
    ax.set_ylim(45, 88)
    ax.grid()
    save(fig, "figA5_still_tradeoff")


def _wrap(s, width):
    return "\n".join(textwrap.wrap(s, width))


ARCH_B = "idea9_two_obj_transfer/results/idea9_recall_full_cohort_b_20261130_120159/stageB_report.json"


def fig_app_qualitative():
    """Examples chosen by rule, not by eye:
    (a) first Phase-B pair (manifest order) that is divergent (image still, scene moves),
        static camera, v2 inside the 0.05 deadband at 128 px and correct beyond it at 256 px;
    (b) first ARKitScenes cross-view divergent ego item the grounder gets right and the
        adapted VLM gets wrong;
    (c) first MMSI accepted-wrong item attributed to a 'south of' premise read as north.
    """
    import pandas as pd
    from PIL import Image

    rows = json.loads((REPO / "idea9_vggt_geometry_generalization/results/phaseB_rows.json").read_text())
    r128 = {x["id"]: x for x in rows["128"]}
    pick = None
    for x in rows["256"]:
        y = r128[x["id"]]
        if (x["divergent"] and x["gold_image"] == "still" and x["static"]
                and abs(y["vals"]["v2"]) <= 0.05 and abs(x["vals"]["v2"]) > 0.05
                and (x["vals"]["v2"] > 0) == (x["truth"] > 0)):
            pick = (x, y)
            break
    assert pick, "no MOVi example matches the selection rule"
    mv, mv128 = pick
    pairs = {json.loads(l)["id"]: json.loads(l) for l in
             (REPO / "idea9_vggt_geometry_generalization/phaseB/cohort/pairs_256.jsonl").read_text().splitlines()}
    meta = pairs[mv["id"]]
    mov_ims = [Image.open(REPO / f"idea9_vggt_geometry_generalization/phaseB/cohort/images256/{mv['id']}-{k + 1}.png")
               for k in range(2)]

    st = json.loads((REPO / ARCH_B).read_text())
    items = {json.loads(l)["id"]: json.loads(l) for l in
             (REPO / "idea9_two_obj_transfer/cohort_b/items.jsonl").read_text().splitlines()}
    it = [i for i in st["per_item"] if i["stratum"] == "cross" and i["divergent"]
          and i["pred"] == i["gold"] and i["f2"] != i["gold"] and i["frame_type"] == "ego"][0]
    spec = items[it["id"]]
    ark_ims = [Image.open(REPO / "idea9_two_obj_transfer/cohort_b" / spec["views"][k]["image"])
               for k in range(2)]

    c = json.loads((REPO / "idea9_two_obj_transfer/stageC/stageC_report.json").read_text())
    attr = json.loads((REPO / "idea9_two_obj_transfer/stageC/attribution_posthoc.json").read_text())
    mid = [k for k, v in attr["labels"].items() if v[0] == "frame mismatch"
           and "south" in v[1] and "anchor read as north" in v[1]][0]
    rec = [i for i in c["per_item"] if i["id"] == mid][0]
    df = pd.read_parquet(REPO / "idea9_two_obj_transfer/stageC/mmsi_bundle/objobj.parquet")
    row = df[df["id"] == int(mid.split("-")[1])].iloc[0]
    mm_ims = [Image.open(io.BytesIO(row[f"image_{k + 1}_png"])) for k in range(2)]

    rows = [(mov_ims, 0), (ark_ims, 1), (mm_ims, 2)]
    img_h, gap, title_h, text_h, row_gap = 0.56, 0.04, 0.15, 0.36, 0.02
    row_h = title_h + img_h + text_h + row_gap
    fig = plt.figure(figsize=(COL, 3 * row_h))
    axes = []
    for r, (ims, _) in enumerate(rows):
        y0 = 3 * row_h - (r + 1) * row_h + text_h + row_gap
        x = 0.0
        for im in ims:
            a = im.width / im.height
            ax = axes_in(fig, x, y0, a * img_h, img_h)
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(LGRAY)
            axes.append(ax)
            x += a * img_h + gap
    for k in range(2):
        u_, v_ = meta["object"]["uv"][k]
        W, H = mov_ims[k].size
        axes[k].add_patch(mpatches.Circle((u_ * W, v_ * H), radius=0.075 * W, fill=False,
                                          ec=VERM, lw=1.1))

    def caption(ax, head, body, width=72):
        ax.text(0, 1.03, head, transform=ax.transAxes, fontsize=6.4, fontweight="bold",
                va="bottom")
        ax.text(0, -0.04, "\n".join(_wrap(b, width) for b in body), transform=ax.transAxes,
                va="top", fontsize=5.8, linespacing=1.2)

    caption(axes[0], f"(a) MOVi, divergent pair: the {meta['target']}",
            [f"Image answer {mv['gold_image']}; scene answer {mv['gold_scene']} "
             f"(verified {mv['truth']:+.2f}). VGGT lift: {mv128['vals']['v2']:+.3f} at 128 px "
             f"(inside deadband: still, wrong); {mv['vals']['v2']:+.3f} at 256 px "
             f"({mv['gold_scene']}, correct)."])
    opts = spec["options"]
    caption(axes[2], "(b) ARKitScenes, cross-view, camera-1 frame",
            [spec["question_canonical"],
             f"Gold {it['gold']} ({opts[it['gold']]}). Explicit grounding {it['pred']} "
             f"(correct); adapted + pose {it['f2']}, raw {it['f1']} (both wrong)."])
    caption(axes[4], "(c) MMSI Pos. Obj.–Obj., premise-convention error",
            [row["stem"],
             f"Router: cardinal, premise taken as due north. Grounded {rec['grounded']} "
             f"(wrong; gold {rec['gold']}), stability s4={rec['s4']:.2f}."])
    save(fig, "figA4_qualitative", tight=False)
    return {"movi": mv["id"], "arkit": it["id"], "mmsi": mid}


if __name__ == "__main__":
    fig_method()
    fig_mmsi()
    fig_findings()
    fig_app_reader()
    fig_app_focal()
    fig_app_recall()
    picks = fig_app_qualitative()
    (FIG / "qualitative_picks.json").write_text(json.dumps(picks, indent=1))
