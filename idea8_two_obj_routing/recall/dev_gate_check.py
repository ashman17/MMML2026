"""Dev-only follow-up (PLAN_recall.md): G2/G3-style statistics for the configs that met the dev decision rule,
plus the baseline-reproduction sanity check on cohort_v2 (router unchanged there)."""
import json, pickle, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H)); sys.path.insert(0, str(H / "cohort")); sys.path.insert(0, str(H / "recall"))
import analyze as A, analyze_recall as R, diag_current_recall as D

RUNS = {"cohort": "results/recall_dev_cohort_20261130_030145", "cohort_v2": "results/recall_dev_cohort_v2_20261130_030145"}


def rows_for(subset, selector):
    srcs, allm = R.SUBSETS[subset]
    A.SELECTOR = R.SELECTORS[selector]
    rows = []
    for coh, (run, splits) in R.OLD.items():
        ev, items, paras = A.load(H / run, coh)
        new = pickle.loads((H / RUNS[coh] / "evidence.pkl").read_bytes())
        ev2 = {"router": new["router"], "f1": ev["f1"], "f1p": ev["f1p"], "f2": ev["f2"], "ground": {}}
        for iid, g in new["ground"].items():
            g2 = dict(g); g2["cands"] = {r: [c for c in cl if R.keep(c, srcs, allm)] for r, cl in g["cands"].items()}
            ev2["ground"][iid] = g2
        for sp in splits:
            rs = A.build_rows(ev2, items, paras, sp, "dp")
            for r in rs:
                g2 = ev2["ground"][r["id"]]; parsed = ev2["router"][r["id"] + "#1"]["parsed"]
                roles = ["A", "B"] + (["C"] if parsed["frame_type"] in ("cardinal", "observer") else [])
                r["cons"] = r["pred"]["abstain"] is None and all(R.consistent(g2["cands"].get(x, []), g2) for x in roles)
            rows += rs
    A.SELECTOR = A.select_object
    return rows


def g_stats(rows):
    geo = lambda r: r["pred"]["letter"] == r["gold"]
    C = lambda k: (lambda r: r[k] == r["gold"])
    cross = [r for r in rows if r["stratum"] == "cross"]
    out = {"cross": {k: f"{sum(map(f, cross))}/{len(cross)}" for k, f in (("grounded", geo), ("f1", C("f1")), ("f2", C("f2")))}}
    fb = "f1" if sum(map(C("f1"), cross)) >= sum(map(C("f2"), cross)) else "f2"
    out["cross"]["ci95_vs_best_fb"] = A.cluster_boot_diff(cross, geo, C(fb))
    for gname, f in (("stab", lambda r: A.accept(r, R.T4, R.T1)), ("stab_and_cons", lambda r: A.accept(r, R.T4, R.T1) and r["cons"])):
        a = [r for r in rows if f(r)]
        rng = np.random.default_rng(1)
        rand = [np.mean([geo(rows[i]) for i in rng.choice(len(rows), len(a), replace=False)]) for _ in range(10000)]
        d = {"coverage": f"{len(a)}/{len(rows)}", "accepted": f"{sum(map(geo, a))}/{len(a)}",
             "random_p95": round(float(np.percentile(rand, 95)), 3), "pure_grounded": f"{sum(map(geo, rows))}/{len(rows)}"}
        for fbk in ("f1", "f2"):
            d[f"hybrid_{fbk}"] = f"{sum(geo(r) if f(r) else C(fbk)(r) for r in rows)}/{len(rows)}"
            d[f"pure_{fbk}"] = f"{sum(map(C(fbk), rows))}/{len(rows)}"
        out[gname] = d
    return out


if __name__ == "__main__":
    rep = {}
    # sanity: baseline reproduction on cohort_v2 (same router v2 parse as the stored run)
    old = D.gt_role_table(runs=[D.DEV_RUNS[1]])
    srcs, allm = R.SUBSETS["base"]
    def load_new(run, cohort):
        ev, items, paras = A.load(H / run, cohort)
        new = pickle.loads((H / RUNS[cohort] / "evidence.pkl").read_bytes())
        for iid, g in new["ground"].items():
            g["cands"] = {r: [c for c in cl if R.keep(c, srcs, allm)] for r, cl in g["cands"].items()}
        return new, items, paras
    newt = D.gt_role_table(runs=[D.DEV_RUNS[1]], load=load_new)
    rep["sanity_cohort_v2_base_mask@0.3"] = {"stored": sum(t["mask_iou"] >= 0.3 for t in old), "rerun_base": sum(t["mask_iou"] >= 0.3 for t in newt), "n": len(old)}
    print(rep)
    for cfg in (("base+sam3+qtile", "identity"), ("all", "identity"), ("base", "fusion")):
        rows = rows_for(*cfg)
        rep["|".join(cfg)] = g_stats(rows)
        rep["|".join(cfg) + "_per_item"] = [{"id": r["id"], "stratum": r["stratum"], "gold": r["gold"], "pred": r["pred"]["letter"],
                                             "abstain": r["pred"]["abstain"], "s4": r["pred"].get("s4"), "s1": r["pred"].get("s1"),
                                             "cons": r["cons"], "f2": r["f2"]} for r in rows]
        print("|".join(cfg), json.dumps(rep["|".join(cfg)], indent=1))
    (H / "recall" / "dev_gate_check.json").write_text(json.dumps(rep, indent=1, default=float))
