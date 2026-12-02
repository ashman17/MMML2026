"""Dev ceiling of the new frames, with no router: gold spec + cached evidence (predicted candidates and oracle masks).
Covers every gold-bearing dev variant (dev/specs.jsonl). No GPU. Writes results/dev_frames_ceiling.json with
per-item rows. Facing variants are skipped (no GT facing yet).
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
P1 = HERE.parent
ROOT = P1.parent
sys.path.insert(0, str(P1))
import pipeline_v3 as P  # noqa: E402
import stats  # noqa: E402

EVID = {"i8c": ROOT / "idea8_two_obj_routing/results/recall_dev_cohort_20261130_030145/evidence.pkl",
        "i8v2": ROOT / "idea8_two_obj_routing/results/recall_dev_cohort_v2_20261130_030145/evidence.pkl",
        "i9v3": ROOT / "idea9_two_obj_transfer/results/idea9_recall_full_cohort_v3_20261130_062703/evidence.pkl",
        "i9b": ROOT / "idea9_two_obj_transfer/results/idea9_recall_full_cohort_b_20261130_120159/evidence.pkl"}


def load_evidence():
    return {k: pickle.loads(p.read_bytes())["ground"] for k, p in EVID.items()}


def main():
    ev = load_evidence()
    rows = [json.loads(l) for l in (HERE / "specs.jsonl").read_text().splitlines()]
    out = []
    for r in rows:
        if not r["has_gold"]:
            continue
        g = ev[r["cohort"]].get(r["item"])
        if g is None:
            continue
        pr = {"A": "A", "B": "B", "C": "C"}
        p = P.readout(r["spec"], g, r["options"], pr, r["id"], "pred")
        o = P.readout(r["spec"], g, r["options"], pr, r["id"], "oracle")
        out.append({"id": r["id"], "convention": r["convention"], "scene": r["scene"], "stratum": r["stratum"], "gold": r["gold"],
                    "pred": p.get("letter_text"), "abstain": p.get("abstain"), "s4": p.get("s4"), "s1": p.get("s1"),
                    "accept": P.stability_accept(p), "oracle": o.get("letter_text")})
    by = defaultdict(list)
    for x in out:
        by[x["convention"]].append(x)
    summ = {}
    for conv, xs in sorted(by.items()) + [("ALL", out)]:
        acc = [x for x in xs if x["accept"]]
        summ[conv] = {"grounded": stats.kn(sum(x["pred"] == x["gold"] for x in xs), len(xs)),
                      "oracle": stats.kn(sum(x["oracle"] == x["gold"] for x in xs), len(xs)),
                      "stability_accepted": stats.kn(sum(x["pred"] == x["gold"] for x in acc), len(acc)),
                      "coverage": stats.kn(len(acc), len(xs))}
    (P1 / "results").mkdir(exist_ok=True)
    (P1 / "results/dev_frames_ceiling.json").write_text(json.dumps({"summary": summ, "rows": out}, indent=1))
    for k, v in summ.items():
        print(f"{k:28s} grounded {v['grounded']['str']:>9s}  oracle {v['oracle']['str']:>9s}  "
              f"accepted {v['stability_accepted']['str']:>9s}  cov {v['coverage']['str']}")


if __name__ == "__main__":
    main()
