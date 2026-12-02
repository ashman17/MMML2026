"""Idea 9 (dev only, spent cohorts): choose ONE identity-margin abstention signal + threshold before cohort_v3 inference.

Locked config from idea8 lock.json["recall"] (base+sam3+qtile, identity selector, stability gate t4=0.8, t1=-2).
Candidate signals (both computed per item as min over routed roles):
  s1      : log-odds of the selected candidate (the pilot's "identity" signal; dev misses include s1 in 0.25-3)
  margin  : log-odds(selected) - max log-odds of any candidate (either view, lift ok) whose lifted point is farther
            than d_rel*|X_sel| from the selected point AND from its cross-view mate  (top-1 vs top-2 distinct instance)
Rule fixed before looking: accept iff locked stability gate AND signal >= t, t on a fixed grid.
Original choice rule (coverage >= 50% AND hybrid_F2 >= pure-grounded) is unsatisfiable on dev except for the trivial
threshold (F2 is weaker than grounded on every rejected subset), so it was REVISED after the first dev printout to:
  signal = the one with higher dev AUROC (correct vs wrong, among locked-gate-accepted items);
  t      = max dev accepted accuracy on that signal's grid subject to coverage >= 40% of all dev items (G3 floor),
           ties -> higher coverage.  Reported with the dev coverage-matched random-gate p95.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

I8 = Path(__file__).resolve().parents[2] / "idea8_two_obj_routing"
sys.path[:0] = [str(I8), str(I8 / "cohort"), str(I8 / "recall")]
import analyze as A  # noqa: E402
import identity as ID  # noqa: E402
import dev_gate_check as DG  # noqa: E402

D_REL = 0.15
GRID = {"s1": [-2.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "margin": [-1e9, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0]}


def select_with_cand(cands, g):
    """Replica of identity.make_selector(0.15, 0.10) returning the selected candidate and its mate."""
    good = [c for c in cands if c["lift"] is not None and c["logodds"] >= ID.TAU_LO]
    best = None
    for c in good:
        X = np.asarray(c["lift"]["rep_dp"], float)
        other = 2 if c["view"] == 1 else 1
        mates = [m for m in good if m["view"] == other and np.linalg.norm(np.asarray(m["lift"]["rep_dp"], float) - X) <= D_REL * np.linalg.norm(X)]
        if not mates and ID.other_view_status(X, other, g["vggt"], 0.10) == "visible":
            continue
        mate = max(mates, key=lambda m: m["logodds"]) if mates else None
        if best is None or c["logodds"] > best[0]["logodds"]:
            best = (c, mate)
    return best


def role_margin(cands, g):
    b = select_with_cand(cands, g)
    if b is None:
        return None
    c, mate = b
    X = np.asarray(c["lift"]["rep_dp"], float)
    anchors = [X] + ([np.asarray(mate["lift"]["rep_dp"], float)] if mate is not None else [])
    comp = [x["logodds"] for x in cands if x["lift"] is not None
            and all(np.linalg.norm(np.asarray(x["lift"]["rep_dp"], float) - a) > D_REL * np.linalg.norm(a) for a in anchors)]
    return c["logodds"] - (max(comp) if comp else -10.0)


def signals_for(rows, evs):
    for r in rows:
        r["sig"] = {"s1": None, "margin": None}
        if r["pred"]["abstain"] is not None:
            continue
        g = evs[r["id"]]
        roles = ["A", "B"] + (["C"] if r["pred"]["frame_type"] in ("cardinal", "observer") else [])
        ms = [role_margin(g["cands"].get(x, []), g) for x in roles]
        r["sig"]["margin"] = min(ms) if all(m is not None for m in ms) else None
        r["sig"]["s1"] = r["pred"]["s1"]
    return rows


def table(rows, f2key="f2"):
    ok = lambda r: r["pred"]["letter"] == r["gold"]  # noqa: E731
    out = []
    for sig, grid in GRID.items():
        for t in grid:
            acc = [r for r in rows if A.accept(r, 0.8, -2.0) and r["sig"][sig] is not None and r["sig"][sig] >= t]
            hyb = sum(ok(r) if r in acc else r[f2key] == r["gold"] for r in rows)
            out.append({"signal": sig, "t": t, "coverage": len(acc), "n": len(rows), "accepted_correct": sum(map(ok, acc)),
                        "acc": round(sum(map(ok, acc)) / max(1, len(acc)), 4), "hybrid_f2": hyb, "pure_grounded": sum(map(ok, rows))})
    return out


def main():
    # rebuild evidence with the locked subset (same code path as dev_gate_check.rows_for)
    rows = DG.rows_for("base+sam3+qtile", "identity")
    import pickle
    import analyze_recall as R
    srcs, allm = R.SUBSETS["base+sam3+qtile"]
    evs = {}
    for coh, run in DG.RUNS.items():
        new = pickle.loads((DG.H / run / "evidence.pkl").read_bytes())
        for iid, g in new["ground"].items():
            g2 = dict(g); g2["cands"] = {r: [c for c in cl if R.keep(c, srcs, allm)] for r, cl in g["cands"].items()}
            evs[iid] = g2
    # replica check: our selection must equal identity.make_selector's
    sel = ID.make_selector(0.15, 0.10)
    for iid, g in evs.items():
        for role, cl in g["cands"].items():
            p, _ = sel(cl, "dp", g)
            b = select_with_cand(cl, g)
            assert (p is None) == (b is None)
    rows = signals_for(rows, evs)
    tab = table(rows)
    n = len(rows)
    ok = lambda r: r["pred"]["letter"] == r["gold"]  # noqa: E731
    base = [r for r in rows if A.accept(r, 0.8, -2.0)]
    auroc = {}
    for sig in GRID:
        pos = [r["sig"][sig] for r in base if ok(r)]
        neg = [r["sig"][sig] for r in base if not ok(r)]
        auroc[sig] = float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))
    rng = np.random.default_rng(1)
    for t in tab:
        k = t["coverage"]
        t["random_p95"] = round(float(np.percentile([np.mean([ok(rows[i]) for i in rng.choice(n, k, replace=False)]) for _ in range(4000)], 95)), 4) if k else None
    sig = max(auroc, key=auroc.get)
    elig = [t for t in tab if t["signal"] == sig and t["coverage"] >= 0.4 * n]
    best = sorted(elig, key=lambda t: (-t["acc"], -t["coverage"]))[0]
    print("AUROC", auroc)
    wrong_conf = [{"id": r["id"], "stratum": r["stratum"], "s4": r["pred"]["s4"], **r["sig"]} for r in rows
                  if r["pred"]["abstain"] is None and r["pred"]["letter"] != r["gold"]]
    rep = {"n": n, "auroc": auroc, "table": tab, "chosen": best, "dev_wrong_accepted_or_not": wrong_conf}
    out = Path(__file__).resolve().parent / "margin_dev.json"
    out.write_text(json.dumps(rep, indent=1, default=float))
    for t in tab:
        print(f"{t['signal']:7s} p95 {t['random_p95']} t={t['t']:>8} cov {t['coverage']:2d}/{n}  acc {t['accepted_correct']}/{t['coverage']} = {t['acc']:.3f}  hybrid {t['hybrid_f2']}  pure {t['pure_grounded']}")
    print("chosen:", best)
    print("wrong (non-abstained):", json.dumps(wrong_conf, default=float))


if __name__ == "__main__":
    main()
