"""Idea 9 Stage A scoring (PLAN.md). Uses idea8's locked analysis code unchanged (imported, hash-checked).

  conda run -n 11777-project python -I score_stageA.py RECALL_RUN PILOT_RUN [--cohort cohort_v3 --qdir questions_v3]
Writes <RECALL_RUN>/stageA_report.json and prints the gate summary.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
I8 = HERE.parent / "idea8_two_obj_routing"
sys.path[:0] = [str(I8), str(I8 / "cohort"), str(I8 / "recall"), str(HERE / "dev"), str(HERE)]
import analyze as A  # noqa: E402
import identity as ID  # noqa: E402
import analyze_recall as R  # noqa: E402
from router import slots_match  # noqa: E402  (same matcher as idea8 score_router.py)
import margin_dev as MD  # noqa: E402
from run_stageA import check_hashes  # noqa: E402

LOCK8 = json.loads((I8 / "lock.json").read_text())["recall"]
LOCK9 = json.loads((HERE / "lock.json").read_text())
SRCS, ALLM = set(LOCK8["sources"]), LOCK8["sam_masks"] == "all3"
T4, T1 = LOCK8["gate"]["t4"], LOCK8["gate"]["t1"]
MARGIN_T = LOCK9["margin_signal"]["t"]


def grid(path):
    m = Image.open(path).convert("L"); w, h = m.size; s = max(w, h)
    c = Image.new("L", (s, s), 0); c.paste(m, ((s - w) // 2, (s - h) // 2))
    return np.asarray(c.resize((518, 518), Image.Resampling.NEAREST)) > 127


def acc(rs, f):
    k = sum(bool(f(r)) for r in rs)
    return {"k": k, "n": len(rs), "acc": round(k / max(1, len(rs)), 3), "wilson": A.wilson(k, len(rs))}


def random_p95(rows, k, f, seed=1):
    if k == 0:
        return None
    rng = np.random.default_rng(seed)
    return round(float(np.percentile([np.mean([f(rows[i]) for i in rng.choice(len(rows), k, replace=False)]) for _ in range(10000)], 95)), 3)


def gate_block(rows, accept_fn, geo, C):
    a = [r for r in rows if accept_fn(r)]
    rej = [r for r in rows if not accept_fn(r)]
    cov = len(a) / len(rows)
    sel = acc(a, geo)["acc"] if a else float("nan")
    p95 = random_p95(rows, len(a), geo)
    out = {"coverage": f"{len(a)}/{len(rows)}", "cov": round(cov, 3), "accepted": f"{sum(map(geo, a))}/{len(a)}", "accepted_acc": sel,
           "random_gate_p95": p95, "rejected_grounded_acc": acc(rej, geo)["acc"] if rej else None}
    for fb in ("f1", "f2"):
        hyb = acc(rows, lambda r: geo(r) if accept_fn(r) else C(fb)(r))
        pg, pf = acc(rows, geo), acc(rows, C(fb))
        out[fb] = {"hybrid": f"{hyb['k']}/{hyb['n']}", "pure_grounded": f"{pg['k']}/{pg['n']}", "pure_fallback": f"{pf['k']}/{pf['n']}",
                   "rejected_fallback_acc": acc(rej, C(fb))["acc"] if rej else None,
                   "G3_pass": bool(hyb["acc"] >= pg["acc"] and hyb["acc"] >= pf["acc"] + 0.15 and sel >= 0.85 and cov >= 0.40
                                   and p95 is not None and sel > p95)}
    out["pass_either"] = out["f1"]["G3_pass"] or out["f2"]["G3_pass"]
    out["selective_pass"] = bool(sel >= 0.85 and cov >= 0.40 and p95 is not None and sel > p95)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recall_run"); ap.add_argument("pilot_run")
    ap.add_argument("--cohort", default="cohort_v3"); ap.add_argument("--qdir", default="questions_v3")
    ap.add_argument("--report", default="stageA_report.json")
    a = ap.parse_args()
    check_hashes()
    cdir, qdir = HERE / a.cohort, HERE / a.qdir
    items = {json.loads(l)["id"]: json.loads(l) for l in (cdir / "items.jsonl").read_text().splitlines()}
    paras = [json.loads(l) for l in (qdir / "paraphrases.jsonl").read_text().splitlines() if l.strip()]
    review = json.loads((qdir / "review.json").read_text()) if (qdir / "review.json").exists() else {}
    excl = set(review.get("excluded_keys", []))
    paras = [p for p in paras if f"{p['item']}#{p['k']}" not in excl]
    rec = pickle.loads((HERE / a.recall_run / "evidence.pkl").read_bytes())
    pil = pickle.loads((HERE / a.pilot_run / "evidence.pkl").read_bytes())
    items = {k: v for k, v in items.items() if k in rec["ground"] and k in pil["ground"]}  # no-op on full runs
    paras = [p for p in paras if f"{p['item']}#{p['k']}" in pil["router"]]
    rep = {"n_items_scored": len(items), "recall_run": a.recall_run, "pilot_run": a.pilot_run, "locked_config": LOCK8, "margin_signal": LOCK9["margin_signal"]}

    # ---------------- G1'' router v2 on all questions (pilot run parses all keys)
    c, fails = Counter(), []
    for p in paras:
        key = f"{p['item']}#{p['k']}"
        if p["item"].startswith("under-"):
            gold, grp = {"frame_type": "unknown", "ego_view": None, "target": None, "anchor": None, "premise": None}, "under"
        else:
            s = items[p["item"]]["spec"]
            gold, grp = {"frame_type": s["frame_type"], "ego_view": s["ego_view"], **p["surface"]}, "spec"
        m = slots_match(pil["router"][key]["parsed"], gold)
        c[f"{grp}_n"] += 1; c[f"{grp}_tuple"] += int(m["tuple"]); c[f"{grp}_frame"] += int(m["frame_type"])
        if not m["tuple"]:
            fails.append({"key": key, "q": p["question"], "pred": pil["router"][key]["parsed"], "slots": [k for k, v in m.items() if not v]})
    tw = A.wilson(c["spec_tuple"], c["spec_n"])
    g1 = {"tuple": f"{c['spec_tuple']}/{c['spec_n']}", "tuple_wilson": tw, "frame": f"{c['spec_frame']}/{c['spec_n']}",
          "under_flagged": f"{c['under_tuple']}/{c['under_n']}", "fails": fails}
    g1["G1_pass"] = bool(c["spec_tuple"] / c["spec_n"] >= 0.90 and tw[0] >= 0.80 and c["spec_frame"] / c["spec_n"] >= 0.95
                         and c["under_tuple"] / max(1, c["under_n"]) >= 0.75)
    rep["G1pp_router"] = g1
    k1_same = sum(rec["router"][f"{i}#1"]["parsed"] == pil["router"][f"{i}#1"]["parsed"] for i in items)
    rep["k1_parse_identical_across_runs"] = f"{k1_same}/{len(items)}"

    # ---------------- locked config rows
    ev = {"router": rec["router"], "f1": pil["f1"], "f1p": pil["f1p"], "f2": pil["f2"], "ground": {}}
    for iid, g in rec["ground"].items():
        g2 = dict(g); g2["cands"] = {r: [x for x in cl if R.keep(x, SRCS, ALLM)] for r, cl in g["cands"].items()}
        ev["ground"][iid] = g2
    A.SELECTOR = ID.make_selector(LOCK8["d_rel"], LOCK8["occ_tol"])
    rows = A.build_rows(ev, items, paras, "test", "dp")
    A.SELECTOR = A.select_object
    rows = MD.signals_for(rows, ev["ground"])
    geo = lambda r: r["pred"]["letter"] == r["gold"]  # noqa: E731
    orc = lambda r: r["oracle"]["letter"] == r["gold"]  # noqa: E731
    C = lambda k: (lambda r: r[k] == r["gold"])  # noqa: E731
    cross = [r for r in rows if r["stratum"] == "cross"]
    prior_scenes = {json.loads(l)["source"]["scene"] for coh in ("cohort", "cohort_v2") for l in (I8 / coh / "items.jsonl").read_text().splitlines()}
    strata = {"cross": cross, "covis": [r for r in rows if r["stratum"] == "covis"], "all": rows,
              "cross_divergent": [r for r in cross if r["divergent"]], "cross_nondivergent": [r for r in cross if not r["divergent"]],
              "cross_new_scenes": [r for r in cross if r["scene"] not in prior_scenes]}
    for ft in ("ego", "cardinal", "observer"):
        strata[f"cross_{ft}"] = [r for r in cross if r["frame_type"] == ft]
    rep["accuracy"] = {s: {"grounded": acc(rs, geo), "oracle_mask": acc(rs, orc), "F1": acc(rs, C("f1")), "F1p": acc(rs, C("f1p")),
                           "F2": acc(rs, C("f2"))} for s, rs in strata.items()}

    # ---------------- G2
    fb = "f1" if sum(map(C("f1"), cross)) > sum(map(C("f2"), cross)) else "f2"
    p, b, cc = A.mcnemar_exact(cross, geo, C(fb))
    ga, fa = acc(cross, geo)["acc"], acc(cross, C(fb))["acc"]
    ci = A.cluster_boot_diff(cross, geo, C(fb))
    ci_f2 = A.cluster_boot_diff(cross, geo, C("f2"))
    p2, b2, c2 = A.mcnemar_exact(cross, geo, C("f2"))
    rep["G2"] = {"best_fallback": fb, "grounded": acc(cross, geo), "fallback": acc(cross, C(fb)), "diff": round(ga - fa, 3),
                 "ci95_scene_cluster": ci, "mcnemar_p": round(p, 4), "b_c": [b, cc],
                 "vs_F2": {"ci95": ci_f2, "mcnemar_p": round(p2, 4), "b_c": [b2, c2]},
                 "G2_pass": bool(ga >= 0.65 and ga - fa >= 0.20 and ci[0] > 0)}

    # ---------------- G3 (locked) + secondary margin signal (separate)
    rep["G3_locked"] = gate_block(rows, lambda r: A.accept(r, T4, T1), geo, C)
    rep["margin_secondary"] = gate_block(rows, lambda r: A.accept(r, T4, T1) and r["sig"]["margin"] is not None
                                         and r["sig"]["margin"] >= MARGIN_T, geo, C)
    base = [r for r in rows if A.accept(r, T4, T1)]
    for sig in ("margin", "s1"):
        pos = [r["sig"][sig] for r in base if geo(r)]; neg = [r["sig"][sig] for r in base if not geo(r)]
        rep["margin_secondary"][f"auroc_{sig}"] = float(np.mean([(x > y) + 0.5 * (x == y) for x in pos for y in neg])) if pos and neg else None

    # ---------------- pilot fusion rule (reported): pilot extractor evidence, fusion selector, same gate
    evp = {"router": pil["router"], "f1": pil["f1"], "f1p": pil["f1p"], "f2": pil["f2"], "ground": pil["ground"]}
    rows_p = A.build_rows(evp, items, paras, "test", "dp")
    crp = [r for r in rows_p if r["stratum"] == "cross"]
    rep["pilot_fusion_reported"] = {"cross": acc(crp, geo), "all": acc(rows_p, geo), "gate": gate_block(rows_p, lambda r: A.accept(r, T4, T1), geo, C)}

    # ---------------- recall on GT role-views (locked subset)
    n = mk = lk = 0
    for iid, it in items.items():
        g = ev["ground"][iid]
        for r in ["A", "B"] + (["C"] if it["frame_type"] in ("cardinal", "observer") else []):
            v = it["gt_evidence"]["object_view"][r]
            gm = grid(cdir / f"images/{iid}/mask_{r}.png")
            cs = [x for x in g["cands"].get(r, []) if x["view"] == v]
            best = max([((np.unpackbits(x["mask_bits"])[:518 * 518].reshape(518, 518).astype(bool) & gm).sum()
                         / max(1, (np.unpackbits(x["mask_bits"])[:518 * 518].reshape(518, 518).astype(bool) | gm).sum())) for x in cs] or [0.0])
            o = g["oracle"].get(r)
            X = np.asarray(o["rep_dp"], float) if o is not None else None
            dl = min([np.linalg.norm(np.asarray(x["lift"]["rep_dp"]) - X) / np.linalg.norm(X) for x in cs if x["lift"] is not None] or [np.inf]) if X is not None else np.inf
            n += 1; mk += best >= 0.3; lk += dl <= 0.10
    rep["recall"] = {"n_role_views": n, "mask@0.3": int(mk), "loc3d@0.10": int(lk)}

    # ---------------- error attribution for cross-view misses (post-hoc, descriptive)
    sel = ID.make_selector(LOCK8["d_rel"], LOCK8["occ_tol"])
    attr = []
    for r in cross:
        if geo(r):
            continue
        it, g = items[r["id"]], ev["ground"][r["id"]]
        parsed = ev["router"][f"{r['id']}#1"]["parsed"]
        p1 = next(p for p in paras if p["item"] == r["id"] and p["k"] == 1)
        m = slots_match(parsed, {"frame_type": it["spec"]["frame_type"], "ego_view": it["spec"]["ego_view"], **p1["surface"]})
        if not m["tuple"]:
            cause = "router"
        elif r["pred"]["abstain"]:
            cause = f"abstain:{r['pred']['abstain']}"
        else:
            bad = []
            for role in ["A", "B"] + (["C"] if it["frame_type"] in ("cardinal", "observer") else []):
                pos, _ = sel(g["cands"].get(role, []), "dp", g)
                o = g["oracle"].get(role)
                if o is None or pos is None or np.linalg.norm(pos - np.asarray(o["rep_dp"])) > 0.10 * np.linalg.norm(np.asarray(o["rep_dp"])):
                    bad.append(role)
            cause = f"wrong_instance:{''.join(bad)}" if bad else ("geometry(oracle also wrong)" if not orc(r) else "readout_near_boundary")
        attr.append({"id": r["id"], "frame_type": r["frame_type"], "cause": cause, "s4": r["pred"].get("s4"), "s1": r["pred"].get("s1"),
                     "margin": r["sig"]["margin"], "oracle_ok": orc(r), "f2_ok": C("f2")(r)})
    rep["cross_miss_attribution"] = attr
    rep["per_item"] = [{"id": r["id"], "scene": r["scene"], "stratum": r["stratum"], "frame_type": r["frame_type"], "divergent": r["divergent"],
                        "gold": r["gold"], "pred": r["pred"]["letter"], "abstain": r["pred"]["abstain"], "s4": r["pred"].get("s4"),
                        "s1": r["pred"].get("s1"), "margin": r["sig"]["margin"], "oracle": r["oracle"]["letter"],
                        "f1": r["f1"], "f1p": r["f1p"], "f2": r["f2"]} for r in rows]
    out = HERE / a.recall_run / a.report
    out.write_text(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    summ = {k: rep[k] for k in ("k1_parse_identical_across_runs", "G2", "recall")}
    summ["G1pp"] = {k: v for k, v in g1.items() if k != "fails"}
    summ["acc_cross"] = rep["accuracy"]["cross"]
    summ["G3_locked"] = rep["G3_locked"]; summ["margin_secondary"] = rep["margin_secondary"]
    summ["pilot_fusion"] = {"cross": rep["pilot_fusion_reported"]["cross"]}
    summ["miss_attr"] = attr
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
