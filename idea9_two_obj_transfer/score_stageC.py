"""Idea 9 Stage C scoring (STAGE_C_PROPOSAL.md §4–5). Two steps, in order:

  python -I score_stageC.py predict RECALL_RUN PILOT_RUN   # predictions for every arm -> stageC/predictions.json, hash -> lock.json
  python -I score_stageC.py score                          # only now reads MMSI gold answers; one scoring pass

Primary arm hybrid-F1: grounded letter if routed + options map + locked gate accepts; else F1 (raw Qwen3-VL-8B).
Success (pre-registered): hybrid-F1 - F1 >= +0.10 and exact McNemar p < 0.05 on the 94 items.
"""
from __future__ import annotations

import hashlib
import json
import math
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
I8 = ROOT / "idea8_two_obj_routing"
sys.path[:0] = [str(I8), str(I8 / "cohort"), str(I8 / "recall"), str(HERE / "stageC"), str(HERE)]
import analyze as A  # noqa: E402
import identity as ID  # noqa: E402
import analyze_recall as R  # noqa: E402
import adapter as AD  # noqa: E402
from run_stageC import guard, load_bundle, MMSI  # noqa: E402

LOCK8 = json.loads((I8 / "lock.json").read_text())["recall"]
SRCS, ALLM, T4, T1 = set(LOCK8["sources"]), LOCK8["sam_masks"] == "all3", LOCK8["gate"]["t4"], LOCK8["gate"]["t1"]
PRED = HERE / "stageC" / "predictions.json"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731


def predict(recall_run, pilot_run):
    guard()
    assert not PRED.exists(), "predictions already written (one pass only)"
    items = load_bundle()
    rec = pickle.loads((HERE / recall_run / "evidence.pkl").read_bytes())
    pil = pickle.loads((HERE / pilot_run / "evidence.pkl").read_bytes())
    A.SELECTOR = ID.make_selector(LOCK8["d_rel"], LOCK8["occ_tol"])
    out = []
    for it in items:
        iid = it["id"]
        g = dict(rec["ground"][iid])
        g["cands"] = {r: [x for x in cl if R.keep(x, SRCS, ALLM)] for r, cl in g["cands"].items()}
        parsed = rec["router"][f"{iid}#1"]["parsed"]
        rng = np.random.default_rng(int(hashlib.sha256(iid.encode()).hexdigest()[:8], 16))
        p = AD.grounded_letter(A, it["options"], g, parsed, "dp", rng)
        acc = p["abstain"] is None and p["s4"] >= T4 and (p["s1"] if p["s1"] is not None else -1e9) >= T1
        path = "accepted" if acc else ("gate_reject" if p["abstain"] is None else p["abstain"])
        f1, f2 = pil["f1"][iid]["pred"], pil["f2"][iid]["pred"]
        out.append({"id": iid, "frame_type": parsed.get("frame_type"), "path": path, "grounded": p["letter"],
                    "s4": p.get("s4"), "s1": p.get("s1"), "f1": f1, "f1p": pil["f1p"][iid]["pred"], "f2": f2,
                    "hybrid_f1": p["letter"] if acc else f1, "hybrid_f2": p["letter"] if acc else f2,
                    "router_parse": parsed})
    PRED.write_text(json.dumps({"recall_run": recall_run, "pilot_run": pilot_run, "items": out}, indent=1, default=str))
    lp = HERE / "lock.json"
    L = json.loads(lp.read_text())
    L["stageC"]["predictions_sha256"] = sha(PRED)
    lp.write_text(json.dumps(L, indent=1))
    print("paths:", Counter(r["path"] for r in out), "frames:", Counter(r["frame_type"] for r in out))
    print("predictions hashed:", L["stageC"]["predictions_sha256"])


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)


def boot(a, b, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(a, float) - np.asarray(b, float)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return [round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


def score():
    import pyarrow.parquet as pq
    L = guard()
    assert sha(PRED) == L["stageC"]["predictions_sha256"], "predictions changed after hashing"
    P = json.loads(PRED.read_text())["items"]
    tbl = pq.read_table(MMSI, columns=["id", "answer"]).to_pylist()
    gold = {f"mmsi-{r['id']}": str(r["answer"]).strip().upper() for r in tbl}
    for r in P:
        r["gold"] = gold[r["id"]]
    ok = lambda r, k: int(r[k] == r["gold"])  # noqa: E731
    n = len(P)
    arms = ("hybrid_f1", "hybrid_f2", "f1", "f1p", "f2")
    accs = {k: {"k": sum(ok(r, k) for r in P), "n": n, "acc": round(sum(ok(r, k) for r in P) / n, 3), "wilson": A.wilson(sum(ok(r, k) for r in P), n)} for k in arms}
    b = sum(ok(r, "hybrid_f1") and not ok(r, "f1") for r in P)
    c = sum(ok(r, "f1") and not ok(r, "hybrid_f1") for r in P)
    diff = (accs["hybrid_f1"]["k"] - accs["f1"]["k"]) / n
    p = mcnemar(b, c)
    cov = [r for r in P if r["path"] == "accepted"]
    fb = [r for r in P if r["path"] != "accepted"]
    rep = {
        "n": n, "accuracy": accs,
        "primary": {"diff_hybridF1_minus_F1": round(diff, 3), "mcnemar_p": round(p, 4), "b_c": [b, c],
                    "ci95_item_bootstrap": boot([ok(r, "hybrid_f1") for r in P], [ok(r, "f1") for r in P]),
                    "SUCCESS": bool(diff >= 0.10 and p < 0.05)},
        "hybrid_f2_vs_f2": {"diff": round((accs["hybrid_f2"]["k"] - accs["f2"]["k"]) / n, 3),
                            "mcnemar_p": round(mcnemar(sum(ok(r, "hybrid_f2") and not ok(r, "f2") for r in P),
                                                       sum(ok(r, "f2") and not ok(r, "hybrid_f2") for r in P)), 4)},
        "coverage": {"accepted": len(cov), "cov": round(len(cov) / n, 3), "paths": dict(Counter(r["path"] for r in P)),
                     "router_frames": dict(Counter(r["frame_type"] for r in P))},
        "covered_subset": {"grounded": f"{sum(ok(r, 'grounded') for r in cov)}/{len(cov)}", "f1": f"{sum(ok(r, 'f1') for r in cov)}/{len(cov)}",
                           "f2": f"{sum(ok(r, 'f2') for r in cov)}/{len(cov)}",
                           "grounded_ge_60pct": bool(cov and sum(ok(r, 'grounded') for r in cov) / len(cov) >= 0.60)},
        "fallback_subset": {"f1": f"{sum(ok(r, 'f1') for r in fb)}/{len(fb)}", "f2": f"{sum(ok(r, 'f2') for r in fb)}/{len(fb)}"},
        "sanity_vs_idea6": {"f1_published": 0.309, "f2_published": [0.223, 0.255],
                            "f1_within_6pts": abs(accs["f1"]["acc"] - 0.309) <= 0.06,
                            "f2_within_6pts": 0.223 - 0.06 <= accs["f2"]["acc"] <= 0.255 + 0.06},
        "accepted_wrong_for_manual_attribution": [r["id"] for r in cov if not ok(r, "grounded")][:25],
        "per_item": P,
    }
    out = HERE / "stageC" / "stageC_report.json"
    assert not out.exists(), "already scored (one pass only)"
    out.write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != "per_item"}, indent=1, default=str))


if __name__ == "__main__":
    predict(sys.argv[2], sys.argv[3]) if sys.argv[1] == "predict" else score()
