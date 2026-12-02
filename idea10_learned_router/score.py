"""Score router outputs: exact parse, per-slot, abstention calibration, end-to-end oracle answers; gates on test.

  python score.py dev|test|legacy_r [ARM ...]   (reads data/<split>.jsonl and results/<split>_<arm>.json)

Writes results/<split>_per_item.jsonl (one row per item x arm) and results/<split>_report.json.
Statistics: Wilson 95% for proportions; exact two-sided McNemar on paired items; scene-cluster bootstrap
(10,000 resamples of scenes) for paired differences. Gate thresholds below are frozen by lock.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import prompts as P
import schema as S

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "idea8_two_obj_routing"))
import router_v2 as RV2  # noqa: E402

ARMS = ("F0", "F1", "L8", "L2")
GATES = {
    "G1_exact_margin_pp": 10.0, "G1_p": 0.05,           # primary: L8 vs comparator, exact parse, all test items
    "G2_fa_le_comparator": True,                         # primary: false-accept (uncontested abstain items) <= comparator
    "G2_false_abstain_slack_pp": 5.0,                    #   and false-abstain on answerable <= comparator + 5 pp
    "G3_conv_margin_pp": 10.0, "G3_p": 0.05,             # secondary: convention stratum
    "G4_p": 0.05,                                        # secondary: end-to-end oracle answers, L8 > comparator
    "G5_canonical_slack_pp": 5.0,                        # secondary: canonical stratum, L8 >= F0 - 5 pp
}
B_BOOT = 10000


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    n10 = sum(x and not y for x, y in zip(a, b))
    n01 = sum(y and not x for x, y in zip(a, b))
    n = n10 + n01
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p": 1.0}
    k = min(n10, n01)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"a_only": n10, "b_only": n01, "p": p}


def cluster_boot(a, b, clusters, B=B_BOOT, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0:
        return [None, None]
    cl = np.asarray(clusters)
    uniq = sorted(set(clusters), key=str)
    idx = {c: np.where(cl == c)[0] for c in uniq}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(B):
        pick = np.concatenate([idx[uniq[j]] for j in rng.integers(0, len(uniq), len(uniq))])
        diffs.append(a[pick].mean() - b[pick].mean())
    return [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)]


def parse_arm(arm: str, raw: str) -> tuple[dict, bool]:
    if arm == "F0":
        r = RV2.parse_reply(raw)
        return S.from_router_v2(r), r["parse_ok"]
    if arm == "F1":
        return S.parse_json_reply(raw, pre=P.f1_to_schema)
    return S.parse_json_reply(raw)


def e2e(row, pred) -> bool | None:
    """Oracle-mask end-to-end answer: None for abstain-gold items."""
    if row.get("gold_answer") is None:
        return None
    if not S.executable(pred):
        return False
    q = S.resolve(pred, row["obj_phrases"])
    if q is None:
        return False
    if (q["frame"] == "observer" and q["pivot"] == q["anchor"]) or (q["frame"] == "cardinal" and q["pivot"] == q["pivot_ref"]) \
            or q["target"] == q["anchor"]:
        return False  # degenerate frame
    try:
        lab, _ = S.readout(q, row["X"], row["up"], {int(k): v for k, v in row["cam_fwd"].items()})
    except (KeyError, ValueError, ZeroDivisionError):
        return False
    return lab == row["gold_answer"]


def score_split(split: str, arms: list[str]):
    data = jl(HERE / f"data/{split}.jsonl")
    per = defaultdict(dict)
    meta = {}
    for arm in arms:
        f = HERE / f"results/{split}_{arm}.json"
        if not f.exists():
            continue
        res = json.loads(f.read_text())
        meta[arm] = {k: v for k, v in res.items() if k != "rows"}
        raw = {r["key"]: r["raw"] for r in res["rows"]}
        for row in data:
            pred, ok = parse_arm(arm, raw[row["id"]])
            gold = S.normalize(row["gold_parse"])
            sc = S.score(pred, gold, row["role_phrases"])
            per[row["id"]][arm] = dict(pred=pred, json_ok=ok, exact=sc["exact"], slots=sc,
                                       e2e=e2e(row, pred) if split != "legacy_r" else None, raw=raw[row["id"]])
    arms = [a for a in arms if a in meta]
    out_rows = []
    for row in data:
        for arm in arms:
            r = per[row["id"]][arm]
            out_rows.append(dict(id=row["id"], arm=arm, stratum=row["stratum"], kind=row["kind"], scene=row["scene"],
                                 contested=row["contested"], question=row["question"], gold=row["gold_parse"],
                                 gold_answer=row.get("gold_answer"), **r))
    (HERE / f"results/{split}_per_item.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out_rows))

    def col(arm, f, rows):
        return [f(per[r["id"]][arm], r) for r in rows]

    ans = [r for r in data if not S.normalize(r["gold_parse"])["frame"] in S.ABSTAIN]
    abst = [r for r in data if S.normalize(r["gold_parse"])["frame"] in S.ABSTAIN]
    abst_u = [r for r in abst if not r["contested"]]
    subsets = {"all": data, "answerable": ans, "abstain": abst, "abstain_uncontested": abst_u}
    for st in sorted({r["stratum"] for r in data}):
        subsets[f"stratum:{st}"] = [r for r in data if r["stratum"] == st]
    for fr in ("ego", "cardinal", "observer"):
        subsets[f"frame:{fr}"] = [r for r in ans if r["gold_parse"]["frame"] == fr]
    rep = {"split": split, "n": len(data), "arms": meta, "metrics": {}, "slots": {}, "abstain_kinds": {}}
    exact = lambda p, r: bool(p["exact"])  # noqa: E731
    for arm in arms:
        m = {}
        for name, rows in subsets.items():
            k = sum(col(arm, exact, rows))
            m[f"exact|{name}"] = dict(k=k, n=len(rows), acc=round(k / max(1, len(rows)), 4), wilson=wilson(k, len(rows)))
        fa = sum(col(arm, lambda p, r: not p["pred"]["frame"] in S.ABSTAIN, abst_u))
        fa_all = sum(col(arm, lambda p, r: not p["pred"]["frame"] in S.ABSTAIN, abst))
        fab = sum(col(arm, lambda p, r: p["pred"]["frame"] in S.ABSTAIN, ans))
        m["false_accept|abstain_uncontested"] = dict(k=fa, n=len(abst_u), rate=round(fa / max(1, len(abst_u)), 4), wilson=wilson(fa, len(abst_u)))
        m["false_accept|abstain_all"] = dict(k=fa_all, n=len(abst), rate=round(fa_all / max(1, len(abst)), 4), wilson=wilson(fa_all, len(abst)))
        m["false_abstain|answerable"] = dict(k=fab, n=len(ans), rate=round(fab / max(1, len(ans)), 4), wilson=wilson(fab, len(ans)))
        m["json_ok"] = sum(col(arm, lambda p, r: p["json_ok"], data))
        if split != "legacy_r":
            k = sum(col(arm, lambda p, r: bool(p["e2e"]), ans))
            m["e2e|answerable"] = dict(k=k, n=len(ans), acc=round(k / max(1, len(ans)), 4), wilson=wilson(k, len(ans)))
            for st in sorted({r["stratum"] for r in ans}):
                rows = [r for r in ans if r["stratum"] == st]
                k = sum(col(arm, lambda p, r: bool(p["e2e"]), rows))
                m[f"e2e|stratum:{st}"] = dict(k=k, n=len(rows), acc=round(k / max(1, len(rows)), 4))
        rep["metrics"][arm] = m
        sl = Counter()
        tot = Counter()
        for r in ans:
            for kk, v in per[r["id"]][arm]["slots"].items():
                if kk in ("abstain_gold", "abstain_pred", "exact"):
                    continue
                sl[kk] += bool(v)
                tot[kk] += 1
        rep["slots"][arm] = {kk: f"{sl[kk]}/{tot[kk]}" for kk in tot}
        ak = defaultdict(lambda: [0, 0])
        for r in abst:
            ak[r["kind"]][0] += per[r["id"]][arm]["pred"]["frame"] in S.ABSTAIN
            ak[r["kind"]][1] += 1
        rep["abstain_kinds"][arm] = {kk: f"{v[0]}/{v[1]}" for kk, v in sorted(ak.items())}
    # paired comparisons
    pairs = [(a, b) for a in arms for b in arms if a < b]
    rep["paired"] = {}
    for a, b in pairs:
        for name in ("all", "answerable", "stratum:convention", "stratum:canonical", "stratum:paraphrase", "abstain"):
            rows = subsets.get(name, [])
            if not rows:
                continue
            xa, xb = col(a, exact, rows), col(b, exact, rows)
            d = dict(diff_pp=round(100 * (sum(xa) - sum(xb)) / len(rows), 2), mcnemar=mcnemar(xa, xb))
            if split != "legacy_r":
                d["cluster_ci_pp"] = [None if v is None else round(100 * v, 2) for v in cluster_boot(xa, xb, [r["scene"] for r in rows])]
            rep["paired"][f"exact|{name}|{a}-{b}"] = d
        if split != "legacy_r":
            xa, xb = col(a, lambda p, r: bool(p["e2e"]), ans), col(b, lambda p, r: bool(p["e2e"]), ans)
            rep["paired"][f"e2e|answerable|{a}-{b}"] = dict(diff_pp=round(100 * (sum(xa) - sum(xb)) / len(ans), 2), mcnemar=mcnemar(xa, xb),
                                                            cluster_ci_pp=[round(100 * v, 2) for v in cluster_boot(xa, xb, [r["scene"] for r in ans])])
    if split == "test":
        rep["gates"] = gates(rep, per, subsets, ans)
    (HERE / f"results/{split}_report.json").write_text(json.dumps(rep, indent=1))
    return rep


def gates(rep, per, subsets, ans):
    lock = json.loads((HERE / "lock.json").read_text())
    C = lock["comparator"]  # frozen arm with the higher DEV exact-parse accuracy (fixed in lock.json)
    M = rep["metrics"]
    g = {"comparator": C}
    if "L8" not in M or C not in M:
        return g

    def pair(name, a, b, f=lambda p, r: bool(p["exact"])):
        rows = subsets[name] if name != "e2e" else ans
        xa = [f(per[r["id"]][a], r) for r in rows]
        xb = [f(per[r["id"]][b], r) for r in rows]
        return 100 * (sum(xa) - sum(xb)) / len(rows), mcnemar(xa, xb)["p"]

    d, p = pair("all", "L8", C)
    g["G1"] = dict(diff_pp=round(d, 2), p=p, pass_=d >= GATES["G1_exact_margin_pp"] and p < GATES["G1_p"])
    fa_l, fa_c = M["L8"]["false_accept|abstain_uncontested"]["rate"], M[C]["false_accept|abstain_uncontested"]["rate"]
    fab_l, fab_c = M["L8"]["false_abstain|answerable"]["rate"], M[C]["false_abstain|answerable"]["rate"]
    g["G2"] = dict(fa_L8=fa_l, fa_comp=fa_c, false_abstain_L8=fab_l, false_abstain_comp=fab_c,
                   pass_=fa_l <= fa_c and fab_l <= fab_c + GATES["G2_false_abstain_slack_pp"] / 100)
    d, p = pair("stratum:convention", "L8", C)
    g["G3"] = dict(diff_pp=round(d, 2), p=p, pass_=d >= GATES["G3_conv_margin_pp"] and p < GATES["G3_p"])
    d, p = pair("e2e", "L8", C, lambda q, r: bool(q["e2e"]))
    g["G4"] = dict(diff_pp=round(d, 2), p=p, pass_=d > 0 and p < GATES["G4_p"])
    if "F0" in M:
        a_l, a_0 = M["L8"]["exact|stratum:canonical"]["acc"], M["F0"]["exact|stratum:canonical"]["acc"]
        g["G5"] = dict(L8=a_l, F0=a_0, pass_=a_l >= a_0 - GATES["G5_canonical_slack_pp"] / 100)
    g["primary_pass"] = g["G1"]["pass_"] and g["G2"]["pass_"]
    return g


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


if __name__ == "__main__":
    split = sys.argv[1]
    arms = sys.argv[2:] or list(ARMS)
    rep = score_split(split, arms)
    for arm, m in rep["metrics"].items():
        line = [f"{arm}: exact {m['exact|all']['k']}/{m['exact|all']['n']}"]
        for st in ("canonical", "convention", "paraphrase", "abstain", "legacy"):
            if f"exact|stratum:{st}" in m:
                line.append(f"{st} {m[f'exact|stratum:{st}']['k']}/{m[f'exact|stratum:{st}']['n']}")
        line.append(f"FA(u) {m['false_accept|abstain_uncontested']['k']}/{m['false_accept|abstain_uncontested']['n']}")
        line.append(f"false-abstain {m['false_abstain|answerable']['k']}/{m['false_abstain|answerable']['n']}")
        if "e2e|answerable" in m:
            line.append(f"e2e {m['e2e|answerable']['k']}/{m['e2e|answerable']['n']}")
        print(" | ".join(line))
    if "gates" in rep:
        print(json.dumps(rep["gates"], indent=1))
