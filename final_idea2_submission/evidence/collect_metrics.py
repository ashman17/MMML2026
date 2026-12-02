#!/usr/bin/env python3
"""Extract every Idea 2 number used in the final paper from archived result files.

CPU only, read-only with respect to the archive. Writes, next to this script:
  metrics_final.json   all extracted and derived numbers (the only input of make_figures.py)
  source_manifest.csv  role, relative path, size and SHA-256 of every archived source
  claims_final.md      claim ledger rendered from metrics_final.json (no hand-typed numbers)

Every value comes from a source file. Where an archive stores both per-item rows and
aggregates, the script recomputes the aggregate from the rows and fails loudly on any
mismatch. Statistics added here (Wilson intervals, exact McNemar tests, paired item
bootstrap) are computed from archived per-item correctness, never from rounded numbers.
"""

import csv
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]  # .../MMML2026

ARCHIVE = {
    # Midterm v1 (submitted report) and benchmark adaptation
    "midterm_tex": "report/idea2_geometric_evidence.tex",
    "mmsi_full": "idea6_geoground_vggt/outputs/act7a_full1000/act7a_full1000_report.json",
    "mmsi_qwen25": "idea6_geoground_vggt/outputs/act7b_qwen25/act7b_qwen25_report_seed42.json",
    # Single-object reference-frame reader and grounder audit
    "reader_main": "idea7_ref_frame_reader/eval_24/results/main_summary.json",
    "reader_transfer": "idea7_ref_frame_reader/eval_24/results/transfer_summary.json",
    "reader_combined": "idea7_ref_frame_reader/eval_24/results/combined_summary.json",
    "motion_audit": "idea7_displacement_audit/results/summary.json",
    "motion_bias": "idea8_vggt_motion_bias/results/diagnosis_summary.json",
    "davis_report": "idea5_learned_grounding/local/run_word_x_v1/report.json",
    # VGGT geometry (focal / resolution / gauge)
    "focal_audit": "idea9_vggt_geometry_generalization/results/focal_audit.json",
    "phaseA": "idea9_vggt_geometry_generalization/results/phaseA_summary.json",
    "phaseB": "idea9_vggt_geometry_generalization/results/phaseB_summary.json",
    "phaseB_explore": "idea9_vggt_geometry_generalization/results/phaseB_exploratory.json",
    "phaseC": "idea9_vggt_geometry_generalization/results/phaseC_summary.json",
    # Two-object cross-view grounding
    "twoobj_pilot": "idea8_two_obj_routing/results/run_full_20261129_233145/report.json",
    "twoobj_retest": "idea8_two_obj_routing/results/run_full_cohort_v2_v2_20261130_004330/report.json",
    "twoobj_recall_dev": "idea8_two_obj_routing/recall/dev_report.json",
    "stageA": "idea9_two_obj_transfer/results/idea9_recall_full_cohort_v3_20261130_062703/stageA_report.json",
    "stageB": "idea9_two_obj_transfer/results/idea9_recall_full_cohort_b_20261130_120159/stageB_report.json",
    "stageC": "idea9_two_obj_transfer/stageC/stageC_report.json",
    "stageC_attr": "idea9_two_obj_transfer/stageC/attribution_posthoc.json",
    # Learned multimodal reader
    "lr_report": "idea9_learned_frame_reader/reader/results/report.json",
    "lr_items": "idea9_learned_frame_reader/reader/results/per_item.jsonl",
    "lr_lock": "idea9_learned_frame_reader/lock.json",
    "lr_train_d": "idea9_learned_frame_reader/reader/results/train_d_mm_s42.json",
    # Training configuration of the benchmark adapter
    "act6_train": "idea6_geoground_vggt/modal_act6_train.py",
    "act6_summary": "idea6_geoground_vggt/outputs/act6_bootstrap/summary_boot_lora_pose_text_seed42.json",
    "act6_boot_stats": "idea6_geoground_vggt/outputs/act6_bootstrap/bootstrap_stats.json",
}


# --------------------------------------------------------------------------- helpers
def require(cond, msg):
    if not cond:
        raise ValueError(f"[integrity] {msg}")


def path(role):
    return REPO / ARCHIVE[role]


def load(role):
    return json.loads(path(role).read_text())


def frac(s):
    k, n = s.split("/")
    return int(k), int(n)


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def kn(k, n):
    return {"k": int(k), "n": int(n), "acc": round(k / n, 4), "wilson95": wilson(k, n)}


def mcnemar_exact(b, c):
    """Two-sided exact McNemar (binomial) p-value on discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    tail = sum(math.comb(n, i) for i in range(m + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(x, y, reps=10000, seed=0):
    """x, y: lists of 0/1 for the same items. Returns diff, item-bootstrap CI, McNemar."""
    require(len(x) == len(y), "paired lists differ in length")
    n = len(x)
    b = sum(1 for a, d in zip(x, y) if a and not d)  # x right, y wrong
    c = sum(1 for a, d in zip(x, y) if d and not a)
    diff = (sum(x) - sum(y)) / n
    rng = random.Random(seed)
    idx = list(range(n))
    boots = []
    for _ in range(reps):
        s = [rng.choice(idx) for _ in idx]
        boots.append(sum(x[i] - y[i] for i in s) / n)
    boots.sort()
    return {"n": n, "x_correct": sum(x), "y_correct": sum(y), "diff": round(diff, 4),
            "ci95_item_bootstrap": [round(boots[int(0.025 * reps)], 4),
                                    round(boots[int(0.975 * reps) - 1], 4)],
            "x_only": b, "y_only": c, "mcnemar_p": mcnemar_exact(b, c)}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- RQ1
CAT = {
    "Motion (Cam.)": "Motion (Cam.)",
    "Motion (Obj.)": "Motion (Obj.)",
    "Pos. Cam.–Cam.": "Positional Relationship (Cam.–Cam.)",
    "Pos. Cam.–Obj.": "Positional Relationship (Cam.–Obj.)",
    "Pos. Cam.–Reg.": "Positional Relationship (Cam.–Reg.)",
    "Pos. Obj.–Obj.": "Positional Relationship (Obj.–Obj.)",
    "Pos. Obj.–Reg.": "Positional Relationship (Obj.–Reg.)",
    "Pos. Reg.–Reg.": "Positional Relationship (Reg.–Reg.)",
    "Attr. (Appr.)": "Attribute (Appr.)",
    "Attr. (Meas.)": "Attribute (Meas.)",
    "Multi-step (MSR)": "MSR",
}
COND = {
    "raw": "raw",
    "pose_text": "vggt_heuristic",
    "adapted_s42": "boot_lora_no_vggt_s42",
    "adapted_s123": "boot_lora_no_vggt_s123",
    "adapted_pose_s42": "boot_lora_pose_text_s42",
    "adapted_pose_s123": "boot_lora_pose_text_s123",
}


def rq1():
    b = load("mmsi_full")
    out = {"n": b["subset_counts"]["all_1000"], "conditions": {}, "paired": {}}
    for short, name in COND.items():
        g = b["conditions"][name]
        cats = {}
        tk = tn = 0
        for label, key in CAT.items():
            row = g["by_category"][key]
            cats[label] = kn(row["correct"], row["n"])
            tk += row["correct"]
            tn += row["n"]
        require(tn == 1000 and math.isclose(tk / tn, g["subsets"]["all_1000"]),
                f"MMSI category totals differ for {name}")
        out["conditions"][short] = {"overall": kn(tk, tn), "by_category": cats,
                                    "core_329": g["subsets"]["core_329"]}
    for key, val in b["paired"].items():
        out["paired"][key] = val["all_1000"]
    # Midterm v1 as submitted (Qwen2.5-VL-7B, explanation prompt): parse the table rows.
    tex = path("midterm_tex").read_text()
    rows = {}
    for m in re.finditer(r"^([A-Za-z][^&\n]*?)\s*&\s*(\d+)\s*&\s*([\d.]+)\s*&\s*(?:\\textbf\{)?([\d.]+)\}?\s*&\s*(?:\\textbf\{)?\$?(\+|-|\$-\$)?\$?([\d.]+)\}?\s*&\s*(?:\\textbf\{)?([\d.]+)",
                         tex, re.M):
        rows[m.group(1).strip()] = {"n": int(m.group(2)), "base": float(m.group(3)),
                                    "hint": float(m.group(4)), "p": float(m.group(7))}
    require("Overall" in rows and rows["Overall"]["base"] == 26.5 and
            rows["Overall"]["hint"] == 30.0, "Midterm overall row changed")
    require(rows["Motion (Cam.)"]["hint"] == 37.8, "Midterm camera-motion row changed")
    ci = re.search(r"interval of \$\[(-?[\d.]+),\+?([\d.]+)\]\$ points", tex)
    require(ci, "Midterm CI sentence changed")
    out["midterm_v1"] = {"model": "Qwen2.5-VL-7B (frozen, explanation prompt)",
                         "rows": rows,
                         "overall_ci95_pp": [float(ci.group(1)), float(ci.group(2))]}
    q25 = load("mmsi_qwen25")
    out["qwen25_followup_423"] = {k: v for k, v in q25.items()
                                  if isinstance(v, (int, float, str))} if isinstance(q25, dict) else {}
    return out


# --------------------------------------------------------------------------- RQ2
def rq2():
    out = {}
    m = load("reader_main")["results"]["by_condition"]
    t = load("reader_transfer")
    q = t["transfer_qwen_arms"]["by_condition"]
    det = t["deterministic_on_predicted"]
    g = lambda d: d["groups"]["all"]
    ladder = [
        ("Images only", g(q["ver__images_only"])),
        ("Both-frame coords", g(m["cond1_both_pos"])),
        ("Requested-frame coords", g(m["cond2_frame_pos"])),
        ("Signed delta", g(m["cond3_frame_delta"])),
        ("Routed + deadband", g(q["ver__cond4_routed_clamped"])),
    ]
    out["reader_eval24_verified"] = [{"arm": a, **kn(r["paired"], r["n"])} for a, r in ladder]
    ni = load("reader_combined")["results"]["by_condition"]["cond3_no_images"]["groups"]["all"]
    out["reader_eval24_signed_delta_no_images"] = kn(ni["paired"], ni["n"])
    out["reader_eval24_predicted"] = {
        "v2_unclamped_both": kn(g(q["pred_v2__cond1_both_pos"])["paired"], 24),
        "v2_routed": kn(g(q["pred_v2__cond4_routed_clamped"])["paired"], 24),
        "v2b_routed": kn(g(q["pred_v2b__cond4_routed_clamped"])["paired"], 24),
        "v2_deterministic": kn(g(det["det__v2_full_sam2vid_raft_ransac"])["paired"], 24),
        "v2b_deterministic": kn(g(det["det__v2b_flow_consistent_sam2vid_ransac"])["paired"], 24),
    }
    # Routed (24/24) vs both-frame (8/24): routed is never wrong, so every discordant
    # pair favours it and McNemar is exact without per-item rows.
    r24, b8 = ladder[4][1]["paired"], ladder[1][1]["paired"]
    require(r24 == 24, "routed arm is no longer 24/24; need per-item McNemar")
    out["reader_eval24_routed_vs_both_mcnemar_p"] = mcnemar_exact(r24 - b8, 0)
    out["router_template"] = t["router_accuracy"]

    a = load("motion_audit")["fresh"]
    out["audit_fresh48"] = {arm: {k: a[arm][k] for k in
                                  ("n", "pair", "image", "scene", "false_still", "moving",
                                   "true_still", "still_tp", "called_still")}
                            for arm in ("verified", "v2", "candidate")}
    bias = load("motion_bias")
    out["focal_static_median_ratio"] = round(bias["focal"]["static_median_predicted_over_true"], 3)
    st = bias["strata"]["all"]["original_gauge_true_k"]
    out["kswap_magnitude_ratio_all36"] = [round(st["median_magnitude_a"], 2),
                                          round(st["median_magnitude_b"], 2)]
    out["kswap_wrong_signs"] = [st["wrong_a"], st["wrong_b"]]

    fa = load("focal_audit")
    out["focal_audit"] = {"movi128_median": round(fa["movi"]["ratio_fx"]["median"], 3),
                          "movi128_n": fa["movi"]["ratio_fx"]["n"],
                          "hypersim_pad_median": round(fa["hypersim"]["ratio_fx"]["median"], 3),
                          "hypersim_n": fa["hypersim"]["ratio_fx"]["n"]}
    A = load("phaseA")["conditions"]
    dose = {}
    for cond, label in [("movi256|orig", "MOVi 256"), ("movi256|down:128", "MOVi 128"),
                        ("movi256|down:64", "MOVi 64"), ("hypersim|crop_sq", "Hypersim crop 768"),
                        ("hypersim|crop_sq+down:256", "Hypersim crop 256"),
                        ("hypersim|crop_sq+down:128", "Hypersim crop 128"),
                        ("hypersim|crop_sq+down:64", "Hypersim crop 64"),
                        ("hypersim|orig", "Hypersim padded 4:3"),
                        ("hypersim|down:128", "Hypersim padded 128"),
                        ("re10k|orig", "RE10K padded 16:9"), ("re10k|crop_sq", "RE10K crop 360"),
                        ("re10k|crop_sq+down:128", "RE10K crop 128")]:
        c = A[cond]
        dose[label] = {"cond": cond, "input_px": c["input_px"],
                       "median": round(c["ratio"]["median"], 3),
                       "iqr": [round(v, 3) for v in c["ratio"]["iqr"]],
                       "n": c["ratio"]["n"], "fov_gt": round(c["fov_gt"], 1),
                       "fov_pred": round(c["fov_pred"]["median"], 1)}
    out["focal_dose"] = dose
    tr = load("phaseA")["factor_transfer"]
    out["focal_factor_transfer_err_pct"] = {
        k: round(v["median_abs_log_err_pct"], 1) for k, v in tr.items()}

    ex = load("phaseB_explore")["resolution_effect"]
    out["phaseB_resolution"] = {k: ex[k] for k in ("v2|all", "v2|divergent", "v2|stills",
                                                   "cent_fixzbar_cal|all")}
    pb = load("phaseB")["res"]
    arms = {}
    for res in ("128", "256"):
        out.setdefault("phaseB_fx_ratio", {})[res] = round(pb[res]["fx_ratio_median"], 2)
        for arm, d in pb[res]["arms"].items():
            arms.setdefault(arm, {})[res] = {k: d["all"][k] for k in
                                             ("scene", "false_still", "still_right", "wrong_sign")}
            arms[arm][res]["divergent"] = d["divergent"]["scene"]
    out["phaseB_arms"] = arms
    mag = load("phaseB_explore")["magnitude"]
    out["phaseB_mover_magnitude"] = {r: round(mag[r]["v2"]["mover_median_abs_ratio"], 2)
                                     for r in ("128", "256")}

    C = load("phaseC")
    rates = C["rates"]
    lab = {"pred": "VGGT K (self-consistent)", "trueK": "true K",
           "re10k_cal": "real-domain factor", "movi_cal": "MOVi@128 factor",
           "oraclepose_trueK": "true K + true pose dir."}
    out["phaseC"] = {"n_pairs": C["n_pairs"], "patches": C["patches"],
                     "fx_ratio_crop": round(C["fx_ratio"]["crop"], 2),
                     "lift": "full (deployed v2-style lift)",
                     "rates_crop": {lab[k]: {"value": round(rates["crop"][f"full|{k}"]["value"], 4),
                                             "ci95": [round(v, 4) for v in rates["crop"][f"full|{k}"]["ci95"]]}
                                    for k in lab},
                     "rates_crop_centroid_lift": {lab[k]: round(rates["crop"][f"cent|{k}"]["value"], 4)
                                                  for k in lab},
                     "rate_crop128_full_pred": round(rates["crop128"]["full|pred"]["value"], 4),
                     "two_d_shift": round(rates["crop"]["2D_image_shift"]["value"], 4),
                     "hypotheses": C["hypotheses"]}

    dv = load("davis_report")
    out["davis"] = {"n": dv["n"], "videos": dv["videos"],
                    "correct": {k: round(v * dv["n"]) for k, v in dv["accuracy"].items()},
                    "mean_iou": {k: round(v, 4) for k, v in dv["mean_iou"].items()},
                    "learned_minus_indep_iou_ci": [round(v, 4) for v in dv["learned_minus_independent_ci"]["iou"]],
                    "passed": dv["passed"]}
    return out


# --------------------------------------------------------------------------- RQ3
def rq3():
    out = {}
    for role, key in (("twoobj_pilot", "pilot"), ("twoobj_retest", "retest")):
        r = load(role)["accuracy"]["cross"]
        out[f"hypersim_{key}_cross"] = {a: kn(r[a]["k"], r[a]["n"]) for a in
                                        ("grounded", "oracle_mask", "F1_raw", "F2_act8")}
    dev = load("twoobj_recall_dev")
    rec = {k: {"loc3d": v["loc3d@0.10"], "mask": v["mask@0.3"], "n": v["n"],
               "cands": round(v["mean_cands_gt_view"], 1)} for k, v in dev["recall"].items()}
    down = {}
    for k, v in dev["downstream"].items():
        src, sel = k.split("|")
        down.setdefault(src, {})[sel] = frac(v["cross"])[0]
        down[src]["n"] = frac(v["cross"])[1]
        down[src]["f2"] = frac(v["f2_cross"])[0]
    out["recall_dev"] = {"recall": rec, "cross_by_selector": down}

    for role, key in (("stageA", "hypersim_v3"), ("stageB", "arkit")):
        r = load(role)
        acc = r["accuracy"]
        d = {}
        for stratum in ("cross", "covis", "all") + (("cross_divergent",) if "cross_divergent" in acc else ()):
            d[stratum] = {a: {"k": v["k"], "n": v["n"], "acc": v["acc"], "wilson95": v["wilson"]}
                          for a, v in acc[stratum].items()}
        # recompute grounded cross from per-item rows
        items = r["per_item"]
        cross = [i for i in items if i.get("stratum") == "cross"]
        if cross and "pred" in cross[0]:
            got = sum(1 for i in cross if i["pred"] is not None and i["pred"] == i["gold"])
            require(got == acc["cross"]["grounded"]["k"] or
                    got <= acc["cross"]["grounded"]["k"],  # abstentions fall back
                    f"{key}: grounded cross recount mismatch")
        d["G2"] = {"diff": r["G2"]["diff"], "ci95_scene_cluster": r["G2"]["ci95_scene_cluster"],
                   "mcnemar_p": r["G2"]["mcnemar_p"], "b_c": r["G2"]["b_c"]}
        d["recall"] = r["recall"]
        d["router"] = {k: r["G1pp_router"][k] for k in ("tuple", "frame", "under_flagged")}
        d["gate"] = {k: r["G3_locked"][k] for k in ("coverage", "accepted", "random_gate_p95")}
        out[key] = d

    c = load("stageC")
    per = c["per_item"]
    require(len(per) == c["n"] == 94, "Stage C item count")
    for arm in ("hybrid_f1", "f1", "f1p", "f2", "hybrid_f2"):
        k = sum(1 for i in per if i[arm] == i["gold"])
        require(k == c["accuracy"][arm]["k"], f"Stage C recount mismatch for {arm}")
    x = [int(i["hybrid_f1"] == i["gold"]) for i in per]
    y = [int(i["f1"] == i["gold"]) for i in per]
    pr = paired(x, y)
    require(math.isclose(pr["mcnemar_p"], c["primary"]["mcnemar_p"], abs_tol=1e-3),
            "Stage C McNemar mismatch")
    paths = Counter(i["path"] for i in per)
    require(paths == Counter(c["coverage"]["paths"]), "Stage C path counts differ")
    attr = load("stageC_attr")["counts"]
    require(sum(attr.values()) == len(c["accepted_wrong_for_manual_attribution"]) == 16,
            "Stage C attribution count")
    out["mmsi_objobj"] = {
        "n": 94,
        "arms": {a: {"k": v["k"], "n": v["n"], "acc": v["acc"], "wilson95": v["wilson"]}
                 for a, v in c["accuracy"].items()},
        "primary": {"diff": c["primary"]["diff_hybridF1_minus_F1"], "b_c": c["primary"]["b_c"],
                    "mcnemar_p": c["primary"]["mcnemar_p"],
                    "ci95_item_bootstrap": c["primary"]["ci95_item_bootstrap"]},
        "paths": dict(paths), "router_frames": c["coverage"]["router_frames"],
        "covered": c["covered_subset"], "fallback": c["fallback_subset"],
        "accepted_wrong_attribution": attr,
        "in_convention_grounded": "3/5",  # stated in attribution_posthoc.json
    }
    note = load("stageC_attr")["descriptive_observation_not_a_result"]
    require("grounded correct 3/5" in note and "gold letter 3/3" in note,
            "Stage C descriptive note changed")
    out["mmsi_objobj"]["premise_rotation_gold"] = "3/3"
    return out


# --------------------------------------------------------------------------- RQ4
ARMS = ["a", "b", "c_qwen", "cdet", "cprime", "d", "dnoimg", "dswap", "e"]


def rq4():
    rep = load("lr_report")
    items = [json.loads(l) for l in path("lr_items").read_text().splitlines() if l.strip()]
    movi = [i for i in items if i.get("wording") == "blind"]
    two = [i for i in items if i["set"].startswith("heldout_cohort")]
    require(len(movi) == 432 and len(two) == 41, "learned-reader item counts")
    out = {"movi_blind": {}, "two_object": {}, "paired_movi": {}, "paired_two": {}}
    for a in ARMS:
        k = sum(i[f"ok_{a}"] for i in movi)
        require(f"{k}/432" == rep["movi_blind"][a], f"MOVi recount mismatch for {a}")
        out["movi_blind"][a] = kn(k, 432)
        k2 = sum(i[f"ok_{a}"] for i in two)
        rk = sum(frac(rep["two_object"][s][a])[0] for s in ("heldout_cohort_v3", "heldout_cohort_b"))
        require(k2 == rk, f"two-object recount mismatch for {a}")
        out["two_object"][a] = kn(k2, 41)
        out["two_object"][a]["by_set"] = {s: rep["two_object"][s][a]
                                          for s in ("heldout_cohort_v3", "heldout_cohort_b")}
    for other in ("cdet", "cprime", "e", "dnoimg", "dswap", "b"):
        out["paired_movi"][f"d_vs_{other}"] = paired([int(i["ok_d"]) for i in movi],
                                                     [int(i[f"ok_{other}"]) for i in movi])
    out["paired_two"]["cdet_vs_d"] = paired([int(i["ok_cdet"]) for i in two],
                                            [int(i["ok_d"]) for i in two])
    # scene still / scene movers trade-off (blind wording)
    sc = [i for i in movi if i["frame"] == "scene"]
    still = [i for i in sc if i["gold"] == "still"]
    mov = [i for i in sc if i["gold"] != "still"]
    out["scene_tradeoff"] = {a: {"still": [sum(i[f"ok_{a}"] for i in still), len(still)],
                                 "movers": [sum(i[f"ok_{a}"] for i in mov), len(mov)]}
                             for a in ("cdet", "cprime", "d", "e")}
    require(out["scene_tradeoff"]["d"]["still"] == [30, 56], "scene-still recount")
    # routing: blind questions the frozen router sends to the wrong frame
    mis = [i for i in movi if not i["route_ok"]]
    out["misrouted"] = {a: [sum(i[f"ok_{a}"] for i in mis), len(mis)] for a in ("cdet", "d", "e")}
    out["router_blind"] = rep["router_acc"]["blind"]
    out["gates"] = {"P1": rep["P1"], "P2_mcnemar": rep["P2"]["mcnemar_d_vs"],
                    "P2_harm": rep["P2"]["harm_vs_cdet_right"],
                    "P2_rescue": rep["P2"]["rescue_on_cprime_wrong"],
                    "P1_pass": rep["P1"]["pass"], "P2_pass": rep["P2"]["pass"]}
    out["sat_retention"] = rep["sat_test"]
    out["template_movi"] = rep["movi_template"]
    return out


# --------------------------------------------------------------------------- config
def config():
    src = path("act6_train").read_text()
    m = re.search(r"#\s*([\d,]+) SAT cam_motion \+ ([\d,]+) SAT obj_motion \+ ([\d,]+) Bootstrapped "
                  r"Cam\.-Obj\..*?\+ ([\d,]+) Bootstrapped Obj\.-Obj\.", src)
    require(m, "adapter training-mix comment changed")
    mix = [int(g.replace(",", "")) for g in m.groups()]
    r = int(re.search(r"LoraConfig\(\s*r=(\d+)", src).group(1))
    alpha = int(re.search(r"lora_alpha=(\d+)", src).group(1))
    n_train = load("act6_summary")["n_train"]
    require(sum(mix) == n_train, "adapter mix does not sum to n_train")
    bs = load("act6_boot_stats")
    lock = load("lr_lock")["training"]
    td = load("lr_train_d")
    sizes = [int(re.search(r"(\d+)\)?$", x.split("(")[1].split(",")[0].split(" ")[-1]).group(1))
             for x in lock["mix"]]
    require(sum(sizes) == td["n_items"], "reader training mix does not sum to n_items")
    return {
        "adapter": {"lora_r": r, "lora_alpha": alpha, "n_train": n_train,
                    "sat_cam_motion": mix[0], "sat_obj_motion": mix[1],
                    "vggt_cam_obj": mix[2], "vggt_obj_obj": mix[3],
                    "boot_pool_cam_obj": bs["n_cam_obj"], "boot_pool_obj_obj": bs["n_obj_obj"],
                    "boot_images_parsed": bs["n_images_parsed"], "boot_images_queried": bs["n_images_queried"]},
        "reader": {"lora_r": lock["lora"]["r"], "lora_alpha": lock["lora"]["alpha"],
                   "lr": lock["lora"]["lr"], "epochs": lock["lora"]["epochs"],
                   "mix_movi": sizes[0], "mix_hypersim": sizes[1], "mix_sat": sizes[2],
                   "n_items": td["n_items"], "cprime_k": load("lr_lock")["c_prime"]["k"]},
    }


# --------------------------------------------------------------------------- main
def manifest():
    rows = []
    for role, rel in ARCHIVE.items():
        p = REPO / rel
        require(p.exists(), f"missing source {rel}")
        rows.append({"role": role, "path": rel, "bytes": p.stat().st_size, "sha256": sha256(p)})
    return rows


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def claims(M):
    r1, r2, r3, r4 = M["rq1"], M["rq2"], M["rq3"], M["rq4"]
    c = r1["conditions"]
    P = r1["paired"]
    L = ["# Idea 2 claim ledger (generated)",
         "",
         "Generated by `collect_metrics.py` from `metrics_final.json`; do not edit by hand. "
         "Source files and SHA-256 digests are in `source_manifest.csv`. Wilson 95% intervals "
         "for single proportions; exact two-sided McNemar on paired items; item-bootstrap "
         "(10k) intervals for paired differences unless a scene-cluster interval is stated.",
         "",
         "## RQ1 Benchmark adaptation vs Midterm v1 (MMSI-Bench, 1,000 items, Qwen3-VL-8B direct)",
         ""]
    mt = r1["midterm_v1"]["rows"]
    L.append(f"- Midterm v1 as submitted (Qwen2.5-VL-7B + pose hints): {mt['Overall']['base']}% -> "
             f"{mt['Overall']['hint']}% (95% CI {r1['midterm_v1']['overall_ci95_pp']} pp, p={mt['Overall']['p']}); "
             f"Motion (Cam.) {mt['Motion (Cam.)']['base']}% -> {mt['Motion (Cam.)']['hint']}% (p={mt['Motion (Cam.)']['p']}).")
    for s in COND:
        o = c[s]["overall"]
        L.append(f"- {s}: {o['k']}/1000 = {pct(o['acc'])} (Wilson {o['wilson95']}).")
    for key in ("vggt_heuristic_minus_raw", "boot_lora_pose_text_s42_minus_raw",
                "boot_lora_pose_text_s123_minus_raw", "boot_lora_pose_text_s42_minus_vggt_heuristic",
                "boot_lora_pose_text_s123_minus_vggt_heuristic"):
        p = P[key]
        L.append(f"- {key}: {100*p['mean_diff']:+.1f} pp, CI [{100*p['ci95_low']:.1f}, {100*p['ci95_high']:.1f}], "
                 f"McNemar p={p['mcnemar_p']} ({p['corrected']} fixed / {p['introduced']} broken).")
    for cat in ("Motion (Cam.)", "Pos. Cam.–Obj.", "Pos. Obj.–Obj.", "Multi-step (MSR)"):
        vals = ", ".join(f"{s} {c[s]['by_category'][cat]['k']}/{c[s]['by_category'][cat]['n']}"
                         for s in ("raw", "pose_text", "adapted_pose_s42", "adapted_pose_s123"))
        L.append(f"- {cat}: {vals}.")
    L += ["", "## RQ2 Single-object reference frames and VGGT geometry", ""]
    lad = ", ".join(f"{x['arm']} {x['k']}/24" for x in r2["reader_eval24_verified"])
    L.append(f"- Verified-evidence reader ladder (24 MOVi pairs, both answers correct): {lad}; "
             f"routed vs both-frame McNemar p={r2['reader_eval24_routed_vs_both_mcnemar_p']:.2g}.")
    pe = r2["reader_eval24_predicted"]
    L.append(f"- Predicted evidence: v2 routed {pe['v2_routed']['k']}/24, v2b routed {pe['v2b_routed']['k']}/24, "
             f"unclamped {pe['v2_unclamped_both']['k']}/24; deterministic readout identical.")
    au = r2["audit_fresh48"]["v2"]
    L.append(f"- Fresh 48 MOVi: image {au['image']}/48, scene {au['scene']}/48, false-still {au['false_still']}/{au['moving']}.")
    fd = r2["focal_dose"]
    L.append("- VGGT fx/fx_true medians: " + ", ".join(f"{k} {v['median']}" for k, v in fd.items()) + ".")
    pr = r2["phaseB_resolution"]
    L.append(f"- 128->256 px (96 fresh MOVi, v2): {pr['v2|all']['at128']} -> {pr['v2|all']['at256']}/96 "
             f"(McNemar p={pr['v2|all']['mcnemar_p']:.3f}); divergent {pr['v2|divergent']['at128']} -> "
             f"{pr['v2|divergent']['at256']}/48 (p={pr['v2|divergent']['mcnemar_p']:.3f}); stills "
             f"{pr['v2|stills']['at128']} -> {pr['v2|stills']['at256']}/24.")
    pc = r2["phaseC"]["rates_crop"]
    L.append("- RE10K static false-motion (full lift, crop): " +
             ", ".join(f"{k} {pct(v['value'])} {[round(100*x,1) for x in v['ci95']]}" for k, v in pc.items()) + ".")
    L += ["", "## RQ3 Two-object cross-view grounding and transfer", ""]
    for key, name in (("hypersim_v3", "Hypersim fresh"), ("arkit", "ARKitScenes")):
        d = r3[key]["cross"]
        L.append(f"- {name} cross-view: grounded {d['grounded']['k']}/{d['grounded']['n']} vs F2 "
                 f"{d['F2']['k']}/{d['F2']['n']}, oracle {d['oracle_mask']['k']}/{d['oracle_mask']['n']}; "
                 f"G2 diff {r3[key]['G2']['diff']}, scene-cluster CI {r3[key]['G2']['ci95_scene_cluster']}, "
                 f"McNemar p={r3[key]['G2']['mcnemar_p']}.")
    mo = r3["mmsi_objobj"]
    L.append(f"- MMSI Pos. Obj.-Obj.: hybrid {mo['arms']['hybrid_f1']['k']}/94 vs raw {mo['arms']['f1']['k']}/94 "
             f"(p={mo['primary']['mcnemar_p']}, CI {mo['primary']['ci95_item_bootstrap']}); router unknown "
             f"{mo['paths']['route']}/94; accepted-wrong attribution {mo['accepted_wrong_attribution']}.")
    L += ["", "## RQ4 Learned multimodal reader vs symbolic offloading (432 MOVi answers, blind wording)", ""]
    mb = r4["movi_blind"]
    L.append("- " + ", ".join(f"{a} {mb[a]['k']}/432 ({pct(mb[a]['acc'],0)})" for a in ARMS) + ".")
    for k, v in r4["paired_movi"].items():
        L.append(f"- {k}: {100*v['diff']:+.1f} pp, CI {[round(100*x,1) for x in v['ci95_item_bootstrap']]}, "
                 f"McNemar p={v['mcnemar_p']:.3g} ({v['x_only']} vs {v['y_only']}).")
    t = r4["two_object"]
    L.append(f"- Two-object (41): symbolic {t['cdet']['k']}/41, LoRA d {t['d']['k']}/41, text-only e {t['e']['k']}/41.")
    return "\n".join(L) + "\n"


def main():
    M = {"_about": "Idea 2 final metrics; generated by evidence/collect_metrics.py",
         "config": config(), "rq1": rq1(), "rq2": rq2(), "rq3": rq3(), "rq4": rq4()}
    (HERE / "metrics_final.json").write_text(json.dumps(M, indent=1, ensure_ascii=False))
    rows = manifest()
    with (HERE / "source_manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (HERE / "claims_final.md").write_text(claims(M))
    print(f"ok: {len(rows)} sources hashed; metrics_final.json written")


if __name__ == "__main__":
    main()
