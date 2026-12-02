#!/usr/bin/env python3
"""Write the LaTeX tables of Idea 2 from evidence/metrics_final.json.

Outputs paper/generated/*.tex, which idea2_main.tex and idea2_appendix.tex \\input.
No result number is typed here.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = json.loads((ROOT / "evidence/metrics_final.json").read_text())
OUT = ROOT / "paper/generated"
OUT.mkdir(parents=True, exist_ok=True)


def pp(x):
    return f"{100 * x:+.1f}".replace("-", "$-$")


def ci(a, b):
    return f"[{100 * a:.1f}, {100 * b:.1f}]".replace("-", "$-$")


def pv(p):
    if p < 0.001:
        return "$<$.001"
    s = f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
    return s[1:] if s.startswith("0") else s


def tab_tests():
    r1, r2, r3, r4 = M["rq1"], M["rq2"], M["rq3"], M["rq4"]
    P = r1["paired"]
    mt = r1["midterm_v1"]
    rows = []
    o = mt["rows"]["Overall"]
    rows.append(("1", "Midterm v1: hints vs.\\ base", "1000",
                 f"{o['hint'] - o['base']:+.1f}", ci(*[x / 100 for x in mt["overall_ci95_pp"]]),
                 pv(o["p"])))
    for key, lab in (("boot_lora_pose_text_s42_minus_raw", "Adapted+pose vs.\\ raw (s42)"),
                     ("boot_lora_pose_text_s42_minus_vggt_heuristic", "Adapted+pose vs.\\ pose (s42)")):
        p = P[key]
        rows.append(("1", lab, str(p["n"]), pp(p["mean_diff"]), ci(p["ci95_low"], p["ci95_high"]),
                     pv(p["mcnemar_p"])))
    lad = {x["arm"]: x for x in r2["reader_eval24_verified"]}
    d = (lad["Routed + deadband"]["k"] - lad["Both-frame coords"]["k"]) / 24
    rows.append(("2", "Routed+deadband vs.\\ coords$^a$", "24", pp(d), "--",
                 pv(r2["reader_eval24_routed_vs_both_mcnemar_p"])))
    res = r2["phaseB_resolution"]["v2|all"]
    rows.append(("2", "VGGT 256 vs.\\ 128 px$^b$", str(res["n"]),
                 pp((res["at256"] - res["at128"]) / res["n"]), "--", pv(res["mcnemar_p"])))
    for key, lab in (("hypersim_v3", "Grounding vs.\\ adapted: Hypersim"),
                     ("arkit", "Grounding vs.\\ adapted: ARKit")):
        g = r3[key]["G2"]
        cr = r3[key]["cross"]
        n = cr["grounded"]["n"]
        rows.append(("3", lab, str(n), pp((cr["grounded"]["k"] - cr["F2"]["k"]) / n), ci(*g["ci95_scene_cluster"]) + "$^c$",
                     pv(g["mcnemar_p"])))
    mo = r3["mmsi_objobj"]["primary"]
    rows.append(("3", "Hybrid vs.\\ raw: MMSI Obj.--Obj.", "94", pp(mo["diff"]),
                 ci(*mo["ci95_item_bootstrap"]), pv(mo["mcnemar_p"])))
    for key, lab in (("d_vs_cdet", "LoRA (d) vs.\\ symbolic (c)"),
                     ("d_vs_cprime", "LoRA (d) vs.\\ refit (c$'$)"),
                     ("d_vs_e", "LoRA (d) vs.\\ text-only (e)")):
        p = r4["paired_movi"][key]
        rows.append(("4", lab, str(p["n"]), pp(p["diff"]), ci(*p["ci95_item_bootstrap"]),
                     pv(p["mcnemar_p"])))
    p = r4["paired_two"]["cdet_vs_d"]
    rows.append(("4", "Symbolic vs.\\ LoRA: two-object", str(p["n"]), pp(p["diff"]),
                 ci(*p["ci95_item_bootstrap"]), pv(p["mcnemar_p"])))
    lines = [r"\begin{tabular}{@{}c@{\hspace{4pt}}l@{\hspace{3pt}}r@{\hspace{4pt}}r@{\hspace{4pt}}l@{\hspace{3pt}}r@{}}",
             r"\toprule",
             r"RQ & Paired comparison & $n$ & $\Delta$ (pp) & 95\% CI & $p$ \\",
             r"\midrule"]
    last = None
    for rq, lab, n, dd, c, p in rows:
        if last is not None and rq != last:
            lines.append(r"\midrule")
        lines.append(f"{rq if rq != last else ''} & {lab} & {n} & {dd} & {c} & {p} \\\\")
        last = rq
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_tests.tex").write_text("\n".join(lines) + "\n")


def tab_mmsi_full():
    r = M["rq1"]["conditions"]
    mt = M["rq1"]["midterm_v1"]["rows"]
    mt_names = {"Motion (Cam.)": "Motion (Cam.)", "Motion (Obj.)": "Motion (Obj.)",
                "Pos. Cam.–Cam.": "Pos. Cam.--Cam.", "Pos. Cam.–Obj.": "Pos. Cam.--Obj.",
                "Pos. Cam.–Reg.": "Pos. Cam.--Reg.", "Pos. Obj.–Obj.": "Pos. Obj.--Obj.",
                "Pos. Obj.–Reg.": "Pos. Obj.--Reg.", "Pos. Reg.–Reg.": "Pos. Reg.--Reg.",
                "Attr. (Appr.)": "Attribute (Appr.)", "Attr. (Meas.)": "Attribute (Meas.)",
                "Multi-step (MSR)": "MSR"}
    cols = ["raw", "pose_text", "adapted_s42", "adapted_s123", "adapted_pose_s42", "adapted_pose_s123"]
    lines = [r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{Midterm v1 (Q2.5)} & \multicolumn{6}{c}{Qwen3-VL-8B, direct} \\",
             r"\cmidrule(lr){3-4}\cmidrule(l){5-10}",
             r"Category & $n$ & base & hint & raw & pose & ad.\,42 & ad.\,123 & ad.+p.\,42 & ad.+p.\,123 \\",
             r"\midrule"]
    o = mt["Overall"]
    vals = " & ".join(f"{100 * r[c]['overall']['acc']:.1f}" for c in cols)
    lines.append(f"Overall & 1000 & {o['base']:.1f} & {o['hint']:.1f} & {vals} \\\\")
    lines.append(r"\midrule")
    for cat, tex in mt_names.items():
        n = r["raw"]["by_category"][cat]["n"]
        m = mt[tex]
        vals = " & ".join(f"{100 * r[c]['by_category'][cat]['acc']:.1f}" for c in cols)
        lines.append(f"{cat.replace('–', '--')} & {n} & {m['base']:.1f} & {m['hint']:.1f} & {vals} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_mmsi_full.tex").write_text("\n".join(lines) + "\n")


def tab_lifts():
    A = M["rq2"]["phaseB_arms"]
    names = [("B", "deployed lift"), ("full_pred", "full lift, own $K$"),
             ("fixzbar_pred", "fixed depth, own $K$"), ("S3", "centroid ray, own $K$"),
             ("S2", "full lift, $f_x{\\times}c$"), ("S1", "fixed depth, $f_x{\\times}c$"),
             ("P", "centroid ray, $f_x{\\times}c$"), ("cent_fixzbar_trueK", "centroid ray, true $K$"),
             ("C", "2D image shift")]
    names = [(k, v) for k, v in names if k in A]
    lines = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{128 px input} & \multicolumn{4}{c}{256 px input} \\",
             r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
             r"Lift / focal & scene & div. & stills & sign$\times$ & scene & div. & stills & sign$\times$ \\",
             r" & /96 & /48 & /24 & & /96 & /48 & /24 & \\", r"\midrule"]
    for k, lab in names:
        a, b = A[k]["128"], A[k]["256"]
        lines.append(f"{lab} & {a['scene']} & {a['divergent']} & {a['still_right']} & {a['wrong_sign']} & "
                     f"{b['scene']} & {b['divergent']} & {b['still_right']} & {b['wrong_sign']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_lifts.tex").write_text("\n".join(lines) + "\n")
    return [k for k, _ in names], sorted(A)


def tab_mmsi_transfer():
    mo = M["rq3"]["mmsi_objobj"]
    a = mo["arms"]
    lab = {"hybrid_f1": "Hybrid (grounded, else raw)", "f1": "Raw Qwen3-VL-8B",
           "f1p": "Raw + pose text", "f2": "Adapted + pose", "hybrid_f2": "Hybrid (grounded, else adapted)"}
    lines = [r"\begin{tabular}{@{}lrl@{}}", r"\toprule", r"Arm ($n=94$) & Correct & Wilson 95\% \\",
             r"\midrule"]
    for k in ("hybrid_f1", "f1", "f1p", "f2", "hybrid_f2"):
        w = a[k]["wilson95"]
        lines.append(f"{lab[k]} & {a[k]['k']} & [{100 * w[0]:.1f}, {100 * w[1]:.1f}] \\\\")
    lines += [r"\midrule", r"\multicolumn{3}{@{}l}{\emph{16 accepted but wrong (post hoc):}} \\"]
    for k, v in mo["accepted_wrong_attribution"].items():
        if v:
            lines.append(f"\\quad {k} & {v} & \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_mmsi_transfer.tex").write_text("\n".join(lines) + "\n")


def tab_davis():
    d = M["rq2"]["davis"]
    lab = {"raw": "Images + question", "independent": "Independent localization",
           "fixed": "Fixed correspondence", "learned": "Learned correspondence"}
    lines = [r"\begin{tabular}{@{}lrr@{}}", r"\toprule", f"Condition & Correct / {d['n']} & Mean IoU \\\\",
             r"\midrule"]
    for k in ("raw", "independent", "fixed", "learned"):
        iou = f"{d['mean_iou'][k]:.4f}".lstrip("0") if k in d["mean_iou"] else "--"
        lines.append(f"{lab[k]} & {d['correct'][k]} & {iou} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_davis.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    tab_tests()
    tab_mmsi_full()
    print("phaseB arms:", tab_lifts())
    tab_mmsi_transfer()
    tab_davis()  # optional: Ref-DAVIS17 table (appendix uses an inline sentence)
    print("tables written to", OUT)
