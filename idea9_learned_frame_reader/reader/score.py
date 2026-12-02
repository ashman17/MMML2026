"""Score all arms against lock.json gates. Run from MMML2026/:
  python -B idea9_learned_frame_reader/reader/score.py [--d d_mm_s42] [--e e_text_s42]

Operationalization (fixed 2026-12-01 before any result was read):
- Primary cohort: 432 held-out MOVi answers, blind wording. Two-object (cohort_v3 + ARKit, 41) is pooled for P2.
- Arm c  = Qwen-routed frame + canonical deadband clamp, read deterministically (cdet); Qwen reading the clamped
           line (c_qwen) is reported alongside. c' = the locked blind readout on the Qwen-routed frame.
- Two-object c/c': the locked symbolic letter; on abstention, fall back to arm (a)'s answer (idea8 hybrid convention).
- Unparseable outputs count as wrong.
- P1 non-inferiority: d - cdet, 95% lower bound from 10,000 record-cluster bootstrap resamples (MOVi).
- McNemar: exact two-sided binomial on discordant pairs; Holm over {c', e, dswap}.
- harm(X) = P(X wrong | cdet right); rescue(X) = P(X right | c' wrong).
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
assert ROOT.name == "MMML2026"
HERE = ROOT / "idea9_learned_frame_reader/reader"
sys.path.insert(0, str(HERE))
import prompts as P  # noqa: E402
from blind_readout import BlindReadout  # noqa: E402,F401  (needed to unpickle)

HS = ("heldout_cohort_v3", "heldout_cohort_b")


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l]


def letter(raw):
    s = str(raw).strip().strip("`*.\"' ").upper()
    return s[0] if s and s[0] in "ABCD" else None


def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    p = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * p)


def mcnemar(x, y):
    b = sum(1 for a, c in zip(x, y) if a and not c)
    c = sum(1 for a, c_ in zip(x, y) if c_ and not a)
    return {"x_only": b, "y_only": c, "p": binom_two_sided(min(b, c), b + c)}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, m, run = [0.0] * len(ps), len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def cluster_lb(diff_by_cluster, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    keys = list(diff_by_cluster)
    sums = np.array([sum(diff_by_cluster[k]) for k in keys], float)
    ns = np.array([len(diff_by_cluster[k]) for k in keys], float)
    idx = rng.integers(0, len(keys), (B, len(keys)))
    boots = sums[idx].sum(1) / ns[idx].sum(1)
    return float(np.percentile(boots, 2.5)), float(sums.sum() / ns.sum())


def frac(flags):
    return f"{sum(flags)}/{len(flags)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", default="d_mm_s42")
    ap.add_argument("--e", default="e_text_s42")
    a = ap.parse_args()
    R = HERE / "results"
    raw = {}
    for f in ("frozen.json", f"lora_{a.d}.json", f"text_{a.e}.json"):
        raw.update(json.loads((R / f).read_text()))
    cp = pickle.loads((HERE / "blind_readout_fit.pkl").read_bytes())
    rows = jl(HERE / "data/eval_movi/rows.jsonl")

    # ---------------- MOVi
    res = []
    for r in rows:
        routed = "scene" if str(raw[f"router|{r['question']}"]).strip().lower().startswith("scene") else "image"
        m = dict(r["meta"], frame=routed)
        out = {"id": r["id"], "set": r["set"], "record": f"{r['set']}:{r['record']}", "frame": r["frame"], "wording": r["wording"],
               "gold": r["gold"], "route_ok": routed == r["frame"]}
        pred = {k: P.parse(raw.get(f"{k}|{r['id']}", "")) for k in ("a", "b", "c", "d", "dnoimg", "dswap", "e")}
        pred["cdet"] = P.symbolic(r["obj"], r["cam"], routed)
        pred["cprime"] = cp.predict(m)
        pred["c_qwen"] = pred.pop("c")
        out.update({f"ok_{k}": v == r["gold"] for k, v in pred.items()})
        out["pred"] = pred
        res.append(out)
    arms = ["a", "b", "c_qwen", "cdet", "cprime", "d", "dnoimg", "dswap", "e"]

    def table(sub):
        return {k: frac([x[f"ok_{k}"] for x in sub]) for k in arms}

    blind = [x for x in res if x["wording"] == "blind"]
    tmpl = [x for x in res if x["wording"] == "template"]
    rep = {"movi_blind": table(blind), "movi_template": table(tmpl),
           "router_acc": {"blind": frac([x["route_ok"] for x in blind]), "template": frac([x["route_ok"] for x in tmpl])},
           "by_set_blind": {s: table([x for x in blind if x["set"] == s]) for s in sorted({x["set"] for x in blind})},
           "by_frame_blind": {f: table([x for x in blind if x["frame"] == f]) for f in ("image", "scene")},
           "still_blind": {f: table([x for x in blind if x["frame"] == f and x["gold"] == "still"]) for f in ("image", "scene")}}

    # ---------------- two-object
    hs = []
    for ds in HS:
        items = jl(HERE / f"data/{ds}/items.jsonl")
        for it in items:
            key = f"{ds}:{it['id']}"
            p = {k: letter(raw.get(f"{k}|{key}", "")) for k in ("a", "b", "d", "dnoimg", "dswap", "e")}
            sym = it["meta"]["symbolic"]
            p["cdet"] = p["cprime"] = sym if sym is not None else p["a"]
            p["c_qwen"] = p["cdet"]
            hs.append({"id": key, "set": ds, "record": key, "gold": it["answer"], "pred": p,
                       **{f"ok_{k}": v == it["answer"] for k, v in p.items()}})
    rep["two_object"] = {ds: {k: frac([x[f"ok_{k}"] for x in hs if x["set"] == ds]) for k in arms} for ds in HS}
    sat = jl(HERE / "data/heldout_sat_test/items.jsonl")
    rep["sat_test"] = {k: frac([letter(raw.get(f"{k}|sat:{r['id']}", "")) == r["answer"] for r in sat]) for k in ("a", "d")}

    # ---------------- gates
    by = defaultdict(list)
    for x in blind:
        by[x["record"]].append(int(x["ok_d"]) - int(x["ok_cdet"]))
    lb, est = cluster_lb(by)
    still = [x for x in blind if x["gold"] == "still"]
    by_s = defaultdict(list)
    for x in still:
        by_s[x["record"]].append(int(x["ok_d"]) - int(x["ok_cdet"]))
    lb_s, est_s = cluster_lb(by_s)
    p1_b = mcnemar([x["ok_d"] for x in blind], [x["ok_b"] for x in blind])
    rep["P1"] = {"d_minus_cdet": round(est, 4), "lb95": round(lb, 4), "still_d_minus_cdet": round(est_s, 4), "still_lb95": round(lb_s, 4),
                 "d_vs_b": p1_b, "pass": bool(lb >= -0.03 and lb_s >= -0.03 and p1_b["x_only"] > p1_b["y_only"] and p1_b["p"] < 0.05)}
    pool = blind + hs
    comps = {k: mcnemar([x["ok_d"] for x in pool], [x[f"ok_{k}"] for x in pool]) for k in ("cprime", "e", "dswap")}
    adj = holm([comps[k]["p"] for k in comps])
    for k, q in zip(comps, adj):
        comps[k]["p_holm"] = q
        comps[k]["d_better"] = comps[k]["x_only"] > comps[k]["y_only"]
    right = [x for x in pool if x["ok_cdet"]]
    harm = {k: frac([not x[f"ok_{k}"] for x in right]) for k in ("d", "cprime", "e", "dswap")}
    hv = {k: sum(not x[f"ok_{k}"] for x in right) / len(right) for k in ("d", "cprime")}
    wrong = [x for x in pool if not x["ok_cprime"]]
    rescue = {k: frac([x[f"ok_{k}"] for x in wrong]) for k in ("d", "dswap", "e", "dnoimg", "b", "a")}
    rv = {k: sum(x[f"ok_{k}"] for x in wrong) / max(1, len(wrong)) for k in ("d", "dswap")}
    rep["P2"] = {"pooled_n": len(pool), "acc": {k: frac([x[f"ok_{k}"] for x in pool]) for k in arms},
                 "mcnemar_d_vs": comps, "harm_vs_cdet_right": harm, "rescue_on_cprime_wrong": rescue,
                 "pass": bool(all(c["d_better"] and c["p_holm"] < 0.05 for c in comps.values())
                              and hv["d"] <= hv["cprime"] + 0.03 and rv["d"] > rv["dswap"])}
    rep["P3"] = {"template_vs_blind_d": [rep["movi_template"]["d"], rep["movi_blind"]["d"]],
                 "arkit_d_vs_c": [rep["two_object"]["heldout_cohort_b"]["d"], rep["two_object"]["heldout_cohort_b"]["cdet"]],
                 "sat_d_vs_frozen": [rep["sat_test"]["d"], rep["sat_test"]["a"]]}
    (R / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    (R / "per_item.jsonl").write_text("".join(json.dumps(x) + "\n" for x in res + hs))
    print(json.dumps({k: rep[k] for k in ("movi_blind", "router_acc", "two_object", "sat_test", "P1", "P2", "P3")}, indent=1))


if __name__ == "__main__":
    main()
