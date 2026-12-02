"""C1 tests for stageC/adapter.py (no MMSI access).

  python -I stageC/test_adapter.py replay            # Stage A/B items through the adapter == locked rows
  python -I stageC/test_adapter.py blind dev|test    # blind option wordings: per-line parse accuracy + item-level replay
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I9 = HERE.parent
I8 = I9.parent / "idea8_two_obj_routing"
sys.path[:0] = [str(I8), str(I8 / "cohort"), str(I8 / "recall"), str(HERE)]
import analyze as A  # noqa: E402
import identity as ID  # noqa: E402
import analyze_recall as R  # noqa: E402
import adapter as AD  # noqa: E402

LOCK8 = json.loads((I8 / "lock.json").read_text())["recall"]
SRCS, ALLM, T4, T1 = set(LOCK8["sources"]), LOCK8["sam_masks"] == "all3", LOCK8["gate"]["t4"], LOCK8["gate"]["t1"]
RUNS = {"cohort_v3": ("questions_v3", "idea9_recall_full_cohort_v3_20261130_062703"),
        "cohort_b": ("questions_b", "idea9_recall_full_cohort_b_20261130_120159")}


def load(cohort):
    qdir, run = RUNS[cohort]
    items = {json.loads(l)["id"]: json.loads(l) for l in (I9 / cohort / "items.jsonl").read_text().splitlines()}
    paras = [json.loads(l) for l in (I9 / qdir / "paraphrases.jsonl").read_text().splitlines() if l.strip()]
    rec = pickle.loads((I9 / "results" / run / "evidence.pkl").read_bytes())
    ground = {}
    for iid, g in rec["ground"].items():
        g2 = dict(g)
        g2["cands"] = {r: [x for x in cl if R.keep(x, SRCS, ALLM)] for r, cl in g["cands"].items()}
        ground[iid] = g2
    return items, paras, rec["router"], ground


def rng_for(iid):
    return np.random.default_rng(int(hashlib.sha256(iid.encode()).hexdigest()[:8], 16))


def mmsi_question(stem, opts):
    return f"{stem}\nOptions: " + ", ".join(f"{k}: {v}" for k, v in opts.items())


def run_items(cohort, option_text=lambda it, k, v: v):
    """Returns per-item (locked_row_letter, adapter_letter, adapter_abstain, accepted, gold)."""
    items, paras, router, ground = load(cohort)
    A.SELECTOR = ID.make_selector(LOCK8["d_rel"], LOCK8["occ_tol"])
    ev = {"router": router, "ground": ground, "f1": {i: {"pred": None} for i in items},
          "f1p": {i: {"pred": None} for i in items}, "f2": {i: {"pred": None} for i in items}}
    rows = {r["id"]: r for r in A.build_rows(ev, items, paras, "test", "dp")}
    q1 = {p["item"]: p["question"] for p in paras if p["k"] == 1}
    out = []
    for iid, it in items.items():
        opts = {k: option_text(it, k, v) for k, v in it["options"].items()}
        stem, o2 = AD.split_question(mmsi_question(q1[iid], opts))
        assert stem == q1[iid] and o2 == {k: v.strip().rstrip(",;.").strip() for k, v in opts.items()}, (stem, o2)
        p = AD.grounded_letter(A, o2, ground[iid], router[f"{iid}#1"]["parsed"], "dp", rng_for(iid))
        acc = p["abstain"] is None and p["s4"] >= T4 and (p["s1"] if p["s1"] is not None else -1e9) >= T1
        lr = rows[iid]
        out.append({"id": iid, "stratum": it["stratum"], "locked": lr["pred"]["letter"], "locked_acc": A.accept(lr, T4, T1),
                    "adapter": p["letter"], "abstain": p["abstain"], "accepted": acc, "gold": it["gold_letter"]})
    A.SELECTOR = A.select_object
    return out


def replay():
    ok = True
    for cohort in RUNS:
        res = run_items(cohort)
        same = sum(r["locked"] == r["adapter"] and r["locked_acc"] == r["accepted"] for r in res)
        corr = sum(r["adapter"] == r["gold"] for r in res)
        cross = [r for r in res if r["stratum"] == "cross"]
        print(f"{cohort}: identical to locked rows {same}/{len(res)}; adapter correct {corr}/{len(res)}; "
              f"cross {sum(r['adapter'] == r['gold'] for r in cross)}/{len(cross)}; abstain {Counter(r['abstain'] for r in res)}")
        ok &= same == len(res)
    return ok


def blind(split):
    lines = [json.loads(l) for l in (HERE / "blind_options" / f"{split}.jsonl").read_text().splitlines() if l.strip()]
    stats, fails = Counter(), []
    for x in lines:
        fr, lab = x["frame"], x["label"]
        if fr == "none":
            got = {f: AD.parse_option(x["text"], f) for f in ("ego", "observer", "cardinal")}
            good = all(v is None for v in got.values())
            stats["none_n"] += 1; stats["none_rejected"] += good
            if not good:
                fails.append((fr, lab, x["text"], {k: (sorted(v) if isinstance(v, frozenset) else v) for k, v in got.items() if v}))
            continue
        got = AD.parse_option(x["text"], fr)
        if fr == "cardinal":
            want = lab
        else:
            base = F_EGO if fr == "ego" else F_OBS
            want = frozenset(q for q in base if all(w in q for w in lab.replace(" and ", " ").replace("-", " ").split()))
        good = got == want
        stats[f"{fr}_n"] += 1; stats[f"{fr}_ok"] += good
        stats[f"{fr}_unparsed"] += got is None
        if not good:
            fails.append((fr, lab, x["text"], sorted(got) if isinstance(got, frozenset) else got))
    print(json.dumps(dict(stats), indent=0))
    for f in fails:
        print("FAIL", f)
    # item-level replay with blind wordings of the full-quadrant / compass labels
    by = {}
    for x in lines:
        if x["frame"] in ("ego", "observer", "cardinal") and (x["frame"] == "cardinal" or " " in x["label"] or "-" in x["label"]):
            by.setdefault((x["frame"], x["label"]), []).append(x["text"])
    for cohort in RUNS:
        def opt_text(it, k, v):
            c = by.get((it["frame_type"], v))
            return c[int(hashlib.sha256(f"{it['id']}{k}".encode()).hexdigest()[:6], 16) % len(c)] if c else v
        res = run_items(cohort, opt_text)
        same = sum(r["locked"] == r["adapter"] for r in res)
        print(f"blind-{split} item replay {cohort}: identical letters {same}/{len(res)}; abstain {Counter(r['abstain'] for r in res)}")
    return stats, fails


F_EGO, F_OBS = AD.F.EGO, AD.F.OBS

if __name__ == "__main__":
    if sys.argv[1] == "replay":
        sys.exit(0 if replay() else 1)
    blind(sys.argv[2])
