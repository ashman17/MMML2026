"""P3 analysis: accuracy tables, paired tests and pre-registered gates from results/eval_*.jsonl.

  python analyze.py [--e1 NAME]     # NAME = eval-set name of the P0 dev bundle (default p0dev)
Writes results/analysis.json. Gate definitions are copied from PLAN.md, nothing is tuned here.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def mcnemar_exact(b, c):
    """two-sided exact binomial test on discordant pairs (b = first arm only right, c = second only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def cluster_boot(diffs_by_cluster, reps=10000, seed=0):
    rng = random.Random(seed)
    keys = list(diffs_by_cluster)
    if not keys:
        return (float("nan"), float("nan"))
    out = []
    for _ in range(reps):
        s = [diffs_by_cluster[rng.choice(keys)] for _ in keys]
        n = sum(len(x) for x in s)
        out.append(sum(sum(x) for x in s) / n)
    out.sort()
    return (round(out[int(0.025 * reps)], 4), round(out[int(0.975 * reps) - 1], 4))


def load(arm, seed, sets):
    f = RES / f"eval_{arm}_seed{seed}_{sets}.jsonl"
    if not f.exists():
        return None
    return {(r["set"], r["item_id"]): r for r in map(json.loads, f.read_text().splitlines())}


def gate_rows(a_rows, r_rows):
    """gate: 2 images -> a, >= 3 images -> raw (PLAN.md)."""
    out = {}
    for k, r in r_rows.items():
        src = a_rows[k] if r["n_images"] == 2 else r
        out[k] = {**src, "arm": "gate"}
    return out


def acc(rows, keys):
    k = sum(int(rows[x]["correct"]) for x in keys)
    return k, len(keys)


def paired(A, B, keys, cluster="scene"):
    b = sum(1 for x in keys if A[x]["correct"] and not B[x]["correct"])
    c = sum(1 for x in keys if B[x]["correct"] and not A[x]["correct"])
    by = collections.defaultdict(list)
    for x in keys:
        by[A[x].get(cluster) or x].append(int(A[x]["correct"]) - int(B[x]["correct"]))
    ka, n = acc(A, keys)
    kb, _ = acc(B, keys)
    return {"n": n, "first": f"{ka}/{n}", "second": f"{kb}/{n}", "diff_pp": round(100 * (ka - kb) / max(n, 1), 1),
            "first_only": b, "second_only": c, "mcnemar_p": round(mcnemar_exact(b, c), 5),
            "cluster_ci": cluster_boot(by)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", default="p0dev")
    ap.add_argument("--dev_sets", default="sat_test+blink+mvdev")
    args = ap.parse_args()
    arms = {}
    for arm, seed in [("raw", 42), ("heur", 42), ("a", 42), ("a_nopose", 42), ("a", 123), ("b", 42), ("c", 42), ("b", 123), ("c", 123)]:
        for sets in (args.dev_sets, args.e1):
            rows = load(arm, seed, sets)
            if rows:
                arms.setdefault(f"{arm}_s{seed}", {}).update(rows)
    if "a_s42" in arms and "raw_s42" in arms:
        arms["gate_s42"] = gate_rows(arms["a_s42"], arms["raw_s42"])
    rep = {"accuracy": {}, "tests": {}, "gates": {}}
    sets_of = collections.defaultdict(set)
    for rows in arms.values():
        for (s, i) in rows:
            sets_of[s].add((s, i))
    groups = {s: sorted(k) for s, k in sets_of.items()}
    groups["retention"] = sorted(groups.get("sat_test", []) + groups.get("blink", []))
    if args.e1 in groups:
        any_rows = next(iter(arms.values()))
        groups["E1"] = [k for k in groups[args.e1] if any_rows.get(k, {}).get("n_images", 0) >= 3]
        groups["E1b"] = [k for k in groups[args.e1] if any_rows.get(k, {}).get("n_images", 0) == 2]
    for name, rows in arms.items():
        for g, keys in groups.items():
            ks = [k for k in keys if k in rows and rows[k]["correct"] is not None]
            if ks:
                k, n = acc(rows, ks)
                rep["accuracy"].setdefault(name, {})[g] = {"k": k, "n": n, "acc": round(k / n, 4), "wilson": wilson(k, n)}
        # per family on mvdev / E1
        for g in ("mvdev", "E1"):
            fam = collections.defaultdict(list)
            for k in groups.get(g, []):
                if k in rows:
                    fam[rows[k].get("family") or rows[k].get("qtype") or "all"].append(k)
            for f, ks in fam.items():
                kk, n = acc(rows, ks)
                rep["accuracy"][name].setdefault(f"{g}_by_family", {})[f] = f"{kk}/{n}"
    for first, second in [("b_s42", "a_s42"), ("b_s42", "raw_s42"), ("c_s42", "a_s42"), ("c_s42", "raw_s42"),
                          ("b_s123", "a_s42"), ("b_s123", "raw_s42"), ("c_s123", "a_s42"), ("c_s123", "raw_s42"),
                          ("a_s42", "raw_s42"), ("a_nopose_s42", "a_s42"), ("heur_s42", "raw_s42"),
                          ("gate_s42", "b_s42"), ("gate_s42", "a_s42"), ("gate_s42", "c_s42")]:
        if first in arms and second in arms:
            for g, keys in groups.items():
                ks = [k for k in keys if k in arms[first] and k in arms[second] and arms[first][k]["correct"] is not None]
                if ks:
                    rep["tests"][f"{first}_vs_{second}/{g}"] = paired(arms[first], arms[second], ks)
    for arm in ("b_s42", "c_s42", "b_s123", "c_s123"):
        t = rep["tests"]
        g = {}
        if f"{arm}_vs_raw_s42/E1" in t:
            x = t[f"{arm}_vs_raw_s42/E1"]
            g["G1_noninferior_point"] = x["diff_pp"] >= -3.0
            g["G1_strict_ci"] = x["cluster_ci"][0] >= -0.03
        if f"{arm}_vs_a_s42/E1" in t:
            x = t[f"{arm}_vs_a_s42/E1"]
            g["G2_beats_a"] = x["diff_pp"] > 0 and x["mcnemar_p"] < 0.05
        if f"{arm}_vs_a_s42/retention" in t:
            g["G3_retention"] = t[f"{arm}_vs_a_s42/retention"]["diff_pp"] >= -2.0
        if g:
            rep["gates"][arm] = g
    RES.mkdir(exist_ok=True)
    (RES / "analysis.json").write_text(json.dumps(rep, indent=1))
    for name, d in rep["accuracy"].items():
        print(name, {g: f"{v['k']}/{v['n']}" for g, v in d.items() if isinstance(v, dict) and "k" in v})
    for k, v in rep["gates"].items():
        print("GATES", k, v)


if __name__ == "__main__":
    main()
