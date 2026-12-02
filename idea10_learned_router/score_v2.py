"""Round 2 scoring + gates (reuses round-1 score.py functions unchanged).

  python score_v2.py v2_dev|v2_test [ARM ...]     (default arms F0 F1 L8 L2 L8v2)
Writes results/<split>_per_item.jsonl and results/<split>_report.json (score.score_split), and for v2_test adds
the PLAN_v2 gates to the report.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import schema as S
import score as SC

HERE = Path(__file__).resolve().parent
GATES_V2 = {"V1a_min_acc": 0.90, "V1b_p": 0.05, "V2_cued_slack_pp": 5.0, "V2_fa_slack_pp": 5.0,
            "V3_margin_pp": 10.0, "V3_p": 0.05, "V4_slack_pp": 3.0}


def gates_v2(split: str) -> dict:
    data = SC.jl(HERE / f"data/{split}.jsonl")
    per = defaultdict(dict)
    for r in SC.jl(HERE / f"results/{split}_per_item.jsonl"):
        per[r["id"]][r["arm"]] = r
    cf = [r for r in data if r["stratum"] == "cue_free"]
    cued = [r for r in data if r["stratum"] == "cued"]
    ab_u = [r for r in data if r["stratum"] == "abstain" and not r["contested"]]
    ans = [r for r in data if r["stratum"] != "abstain"]
    ex = lambda arm, rows: [bool(per[r["id"]][arm]["exact"]) for r in rows]  # noqa: E731
    fa = lambda arm: sum(per[r["id"]][arm]["pred"]["frame"] not in S.ABSTAIN for r in ab_u) / len(ab_u)  # noqa: E731
    g = {}
    a = ex("L8v2", cf)
    g["V1a"] = dict(k=sum(a), n=len(a), acc=round(sum(a) / len(a), 4), wilson=SC.wilson(sum(a), len(a)), pass_=sum(a) / len(a) >= GATES_V2["V1a_min_acc"])
    b = ex("L8", cf)
    m = SC.mcnemar(a, b)
    g["V1b"] = dict(L8v2=sum(a), L8=sum(b), n=len(a), mcnemar=m, cluster_ci_pp=[round(100 * v, 2) for v in SC.cluster_boot(a, b, [r["scene"] for r in cf])],
                    pass_=sum(a) > sum(b) and m["p"] < GATES_V2["V1b_p"])
    c2, c1 = ex("L8v2", cued), ex("L8", cued)
    fa2, fa1 = fa("L8v2"), fa("L8")
    g["V2"] = dict(cued_L8v2=sum(c2), cued_L8=sum(c1), n_cued=len(cued), fa_L8v2=round(fa2, 4), fa_L8=round(fa1, 4), n_abstain_u=len(ab_u),
                   pass_=(sum(c2) - sum(c1)) / len(cued) >= -GATES_V2["V2_cued_slack_pp"] / 100 and fa2 <= fa1 + GATES_V2["V2_fa_slack_pp"] / 100)
    x2, xf = ex("L8v2", data), ex("F1", data)
    m = SC.mcnemar(x2, xf)
    d = 100 * (sum(x2) - sum(xf)) / len(data)
    g["V3"] = dict(L8v2=sum(x2), F1=sum(xf), n=len(data), diff_pp=round(d, 2), mcnemar=m,
                   cluster_ci_pp=[round(100 * v, 2) for v in SC.cluster_boot(x2, xf, [r["scene"] for r in data])],
                   pass_=d >= GATES_V2["V3_margin_pp"] and m["p"] < GATES_V2["V3_p"])
    e2, e1 = [bool(per[r["id"]]["L8v2"]["e2e"]) for r in ans], [bool(per[r["id"]]["L8"]["e2e"]) for r in ans]
    d = 100 * (sum(e2) - sum(e1)) / len(ans)
    g["V4"] = dict(L8v2=sum(e2), L8=sum(e1), n=len(ans), diff_pp=round(d, 2), mcnemar=SC.mcnemar(e2, e1), pass_=d >= -GATES_V2["V4_slack_pp"])
    g["primary_pass"] = g["V1a"]["pass_"] and g["V1b"]["pass_"] and g["V2"]["pass_"]
    return g


if __name__ == "__main__":
    split = sys.argv[1]
    arms = sys.argv[2:] or ["F0", "F1", "L8", "L2", "L8v2"]
    rep = SC.score_split(split, arms)
    for arm, m in rep["metrics"].items():
        line = [f"{arm}: exact {m['exact|all']['k']}/{m['exact|all']['n']}"]
        for st in ("cue_free", "cued", "abstain"):
            if f"exact|stratum:{st}" in m:
                line.append(f"{st} {m[f'exact|stratum:{st}']['k']}/{m[f'exact|stratum:{st}']['n']}")
        line.append(f"FA(u) {m['false_accept|abstain_uncontested']['k']}/{m['false_accept|abstain_uncontested']['n']}")
        line.append(f"false-abstain {m['false_abstain|answerable']['k']}/{m['false_abstain|answerable']['n']}")
        line.append(f"e2e {m['e2e|answerable']['k']}/{m['e2e|answerable']['n']}")
        print(" | ".join(line))
    if split == "v2_test" and all(a in rep["metrics"] for a in ("L8", "L8v2", "F1")):
        rep["gates_v2"] = gates_v2(split)
        (HERE / f"results/{split}_report.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep["gates_v2"], indent=1))
