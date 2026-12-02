"""Round 4 dev analysis (PLAN_recall.md). Spent dev cohorts only.

  python recall/analyze_recall.py RECALL_RUN_COHORT RECALL_RUN_COHORT_V2   -> prints tables, writes recall/dev_report.json
"""
from __future__ import annotations

import collections
import copy
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H)); sys.path.insert(0, str(H / "cohort"))
import analyze as A  # noqa: E402
import identity as ID  # noqa: E402

OLD = {"cohort": ("results/run_full_20261129_233145", ("calib", "test")),
       "cohort_v2": ("results/run_full_cohort_v2_v2_20261130_004330", ("test",))}
BASE = {"qwen", "qwen640", "gdino2"}
NEW = ["gdino8", "owl5", "qtile", "qall"]
SUBSETS = {"base": (BASE, False), "base+sam3": (BASE, True)}
SUBSETS.update({f"base+sam3+{s}": (BASE | {s}, True) for s in NEW})
SUBSETS["all"] = (BASE | set(NEW), True)
D_REL, OCC = 0.15, 0.10
T4, T1 = 0.8, -2.0


def keep(c, srcs, all_masks):
    return bool(set(c["srcs"]) & srcs) and (all_masks or c["sam_pick"])


def grid(path):
    m = Image.open(path).convert("L"); w, h = m.size; s = max(w, h)
    c = Image.new("L", (s, s), 0); c.paste(m, ((s - w) // 2, (s - h) // 2))
    return np.asarray(c.resize((518, 518), Image.Resampling.NEAREST)) > 127


# ---------------------------------------------------------------- selectors
def refuted(c, good, geo):
    X = np.asarray(c["lift"]["rep_dp"]); other = 2 if c["view"] == 1 else 1
    mates = [m for m in good if m["view"] == other and np.linalg.norm(np.asarray(m["lift"]["rep_dp"]) - X) <= D_REL * np.linalg.norm(X)]
    return (not mates) and ID.other_view_status(X, other, geo, OCC) == "visible"


def veto(cands, var, g):  # round-3 exploratory veto, fixed (0.15, 0.10)
    good = [c for c in cands if c["lift"] is not None and c["logodds"] >= -2]
    kept = [c for c in cands if c["lift"] is not None and not (c in good and refuted(c, good, g["vggt"]))]
    return A.select_object(kept if kept else cands, var)


SELECTORS = {"fusion": A.select_object, "identity": ID.make_selector(D_REL, OCC), "veto": veto}


def consistent(cands, g, roles_ok=True):
    """Round-3 consistency flag for the fusion selection of one role."""
    pos, info = A.select_object(cands, "dp")
    if pos is None:
        return False
    good = [x for x in cands if x["lift"] is not None and x["logodds"] >= -2]
    return all(not refuted(x, good, g["vggt"]) for x in cands
               if x["lift"] is not None and x["view"] in info["views"] and x["logodds"] >= 0)


# ---------------------------------------------------------------- main
def main(run_c, run_v2):
    new = {"cohort": pickle.loads((H / run_c / "evidence.pkl").read_bytes()),
           "cohort_v2": pickle.loads((H / run_v2 / "evidence.pkl").read_bytes())}
    old, items_all = {}, {}
    for coh, (run, splits) in OLD.items():
        ev, items, paras = A.load(H / run, coh)
        old[coh] = (ev, items, paras, splits)
    rep = {"recall": {}, "downstream": {}, "router_v2_dev_parse_changes": {}}

    # router: v2 on pilot questions differs from the v1 parse stored in the pilot run
    for coh, (ev, items, _, splits) in old.items():
        ch = sum(ev["router"][k]["parsed"] != new[coh]["router"][k]["parsed"] for k in new[coh]["router"] if k in ev["router"])
        rep["router_v2_dev_parse_changes"][coh] = ch

    # recall per subset
    gm_cache = {}
    for name, (srcs, allm) in SUBSETS.items():
        n = mk = lk = 0
        ncand = []
        for coh, (ev, items, _, splits) in old.items():
            for iid, it in items.items():
                if it["split"] not in splits or iid not in new[coh]["ground"]:
                    continue
                g = new[coh]["ground"][iid]
                roles = ["A", "B"] + (["C"] if it["frame_type"] in ("cardinal", "observer") else [])
                for r in roles:
                    v = it["gt_evidence"]["object_view"][r]
                    key = (coh, iid, r)
                    if key not in gm_cache:
                        gm_cache[key] = grid(H / coh / f"images/{iid}/mask_{r}.png")
                    gm = gm_cache[key]
                    cs = [c for c in g["cands"].get(r, []) if c["view"] == v and keep(c, srcs, allm)]
                    ncand.append(len(cs))
                    best = 0.0
                    for c in cs:
                        cm = np.unpackbits(c["mask_bits"])[:518 * 518].reshape(518, 518).astype(bool)
                        best = max(best, (cm & gm).sum() / max(1, (cm | gm).sum()))
                    o = g["oracle"].get(r)
                    X = np.asarray(o["rep_dp"], float) if o is not None else None
                    dl = min([np.linalg.norm(np.asarray(c["lift"]["rep_dp"]) - X) / np.linalg.norm(X)
                              for c in cs if c["lift"] is not None] or [np.inf]) if X is not None else np.inf
                    n += 1; mk += best >= 0.3; lk += dl <= 0.10
        rep["recall"][name] = {"n": n, "mask@0.3": int(mk), "loc3d@0.10": int(lk), "mean_cands_gt_view": float(np.mean(ncand))}

    # downstream per subset x selector
    for name, (srcs, allm) in SUBSETS.items():
        for sname, sel in SELECTORS.items():
            A.SELECTOR = sel
            rows = []
            for coh, (ev, items, paras, splits) in old.items():
                ev2 = {"router": new[coh]["router"], "f1": ev["f1"], "f1p": ev["f1p"], "f2": ev["f2"], "ground": {}}
                for iid, g in new[coh]["ground"].items():
                    g2 = dict(g); g2["cands"] = {r: [c for c in cl if keep(c, srcs, allm)] for r, cl in g["cands"].items()}
                    ev2["ground"][iid] = g2
                for sp in splits:
                    rs = A.build_rows(ev2, items, paras, sp, "dp")
                    for r in rs:
                        g2 = ev2["ground"][r["id"]]
                        parsed = ev2["router"][r["id"] + "#1"]["parsed"]
                        roles = ["A", "B"] + (["C"] if parsed["frame_type"] in ("cardinal", "observer") else [])
                        r["cons"] = r["pred"]["abstain"] is None and all(consistent(g2["cands"].get(x, []), g2) for x in roles)
                    rows += rs
            A.SELECTOR = A.select_object
            ok = lambda r: r["pred"]["letter"] == r["gold"]
            cr = [r for r in rows if r["stratum"] == "cross"]
            d = {"cross": f"{sum(map(ok, cr))}/{len(cr)}", "all": f"{sum(map(ok, rows))}/{len(rows)}",
                 "oracle_cross": f"{sum(r['oracle']['letter'] == r['gold'] for r in cr)}/{len(cr)}"}
            for gname, f in (("stab", lambda r: A.accept(r, T4, T1)), ("stab_and_cons", lambda r: A.accept(r, T4, T1) and r["cons"])):
                a = [r for r in rows if f(r)]
                hyb = sum(ok(r) if f(r) else (r["f2"] == r["gold"]) for r in rows)
                d[gname] = {"coverage": f"{len(a)}/{len(rows)}", "accepted": f"{sum(map(ok, a))}/{len(a)}",
                            "acc": round(sum(map(ok, a)) / max(1, len(a)), 3), "cov": round(len(a) / len(rows), 3),
                            "hybrid_f2": f"{hyb}/{len(rows)}"}
            d["f2_all"] = f"{sum(r['f2'] == r['gold'] for r in rows)}/{len(rows)}"
            d["f2_cross"] = f"{sum(r['f2'] == r['gold'] for r in cr)}/{len(cr)}"
            rep["downstream"][f"{name}|{sname}"] = d

    print("router v2 parse changes vs stored run:", rep["router_v2_dev_parse_changes"])
    print(f"\n{'subset':22s} {'mask@0.3':>9s} {'loc@0.10':>9s} {'cands':>6s}")
    for k, v in rep["recall"].items():
        print(f"{k:22s} {v['mask@0.3']:>4d}/{v['n']} {v['loc3d@0.10']:>4d}/{v['n']} {v['mean_cands_gt_view']:6.1f}")
    print(f"\n{'subset|selector':32s} {'cross':>6s} {'all':>6s}  stab(cov, acc)      stab&cons(cov, acc)")
    for k, v in rep["downstream"].items():
        print(f"{k:32s} {v['cross']:>6s} {v['all']:>6s}  {v['stab']['coverage']:>6s} {v['stab']['acc']:.2f}   "
              f"{v['stab_and_cons']['coverage']:>6s} {v['stab_and_cons']['acc']:.2f}   oracle {v['oracle_cross']}  F2 cross {v['f2_cross']}")
    (H / "recall" / "dev_report.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
