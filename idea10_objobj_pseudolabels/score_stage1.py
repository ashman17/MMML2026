"""Stage 1: label quality of the one-pass (O) and grounder (G) labelers against Hypersim GT.

  python score_stage1.py TAG [PAIRS_JSONL]    -> results/stage1_TAG.json (summary) + results/stage1_TAG_rows.jsonl

Per tuple and labeler, outcome in {correct, wrong_geometry, wrong_identity, ambiguous_name}; see PLAN.md §4.
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import labels as L  # noqa: E402  (sets sys.path for frames_v3 and idea8)
import frames_v3 as FV  # noqa: E402
import gt_hypersim as GT  # noqa: E402
import p5stats as S  # noqa: E402


def load_run(tag):
    recs = {}
    for p in sorted((HERE / "results" / "label_runs" / tag).glob("batch_*.pkl")):
        recs.update(pickle.loads(p.read_bytes())["pairs"])
    return recs


def g_match(rec, name, gt):
    ch = rec["ground"][name]["chosen"]
    ms = [(c["view"],) + GT.match_mask(c["mask_bits"], gt.Ig[c["view"]]) for c in ch]
    if not ms or any(m[1] is None or m[2] < 0.5 for m in ms):
        return {"iid": None, "status": "bad_mask"}
    if len({m[1] for m in ms}) > 1:
        return {"iid": None, "status": "identity_split", "iids": [m[1] for m in ms]}
    return {"iid": ms[0][1], "status": "ok", "frac": min(m[2] for m in ms)}


def o_match(rec, name, gt):
    e = rec["onepass"][name][0]
    iid, frac = GT.match_box(e["box"], gt.Ig[e["view"]])
    if iid is None or frac < 0.5:
        return {"iid": None, "status": "bad_mask"}
    return {"iid": iid, "status": "ok", "frac": frac}


def outcome(objs, matches, gt, name_of):
    for o in objs:
        if matches[o]["iid"] is None:
            return "wrong_identity", None
    for o in objs:
        if gt.name_valid(name_of(o), matches[o]["iid"]) is False:
            return "wrong_identity", None
    X = {o: gt.center(matches[o]["iid"]) for o in objs}
    if any(gt.ambiguous(matches[o]["iid"]) for o in objs):
        return "ambiguous_name", X
    return "check", X


def score_tuple(row, matches, gt, lab):
    out, X = outcome(row["objs"], matches, gt, lambda o: o)
    if X is None:
        return {"outcome": out}
    geo = gt.geo(X)
    try:
        ans, m, th = L.readout({"spec": row["spec"], "conv": row["conv"]}, geo, row["options"])
    except FV.FrameError:
        return {"outcome": "gt_degenerate"}
    unm = any(GT.compatible(o) is None for o in row["objs"])
    inst_ok = ans == row[lab]["ans"]
    if out == "ambiguous_name":
        return {"outcome": out, "inst_correct": inst_ok, "gt_ans": ans, "gt_margin": round(m, 2)}
    return {"outcome": "correct" if inst_ok else "wrong_geometry", "inst_correct": inst_ok, "gt_ans": ans,
            "gt_margin": round(m, 2), "unmapped_name": unm}


def main(tag, pairs_path="data/label_stage1.jsonl"):
    pairs = {json.loads(l)["pair_id"]: json.loads(l) for l in (HERE / pairs_path).read_text().splitlines() if l.strip()}
    recs = load_run(tag)
    rows_out, orig_out, name_out = [], [], []
    for pid, rec in recs.items():
        if pid not in pairs or pairs[pid]["source"] != "hypersim":
            continue
        pr = pairs[pid]
        gt = GT.PairGT(pr["scene"], pr["frames"])
        rows, meta = L.label_pair(rec)
        gm = {n: g_match(rec, n, gt) for n in rec["names"] if n in rec["ground"] and rec["ground"][n]["pos"] is not None}
        om = {n: o_match(rec, n, gt) for n in rec["names"] if rec["onepass"].get(n)}
        for n in rec["names"]:
            name_out.append({"pair_id": pid, "name": n, "G": gm.get(n), "O": om.get(n),
                             "G_cls": gt.cls_name(gm[n]["iid"]) if gm.get(n, {}).get("iid") is not None else None,
                             "O_cls": gt.cls_name(om[n]["iid"]) if om.get(n, {}).get("iid") is not None else None,
                             "mapped": GT.compatible(n) is not None})
        for r in rows:
            r = {**r, "scene": pr["scene"]}
            r["G"]["gt"] = score_tuple(r, gm, gt, "G")
            if r["O"] is not None:
                r["O"]["gt"] = score_tuple(r, om, gt, "O") if all(o in om for o in r["objs"]) else {"outcome": "no_match"}
            r["spec"] = json.loads(json.dumps(r["spec"]))
            rows_out.append(r)
        for o in L.original_replay(rec):
            v = o["view"]
            mt = GT.match_box(o["box_t"], gt.Ig[v])
            ma = GT.match_box(o["box_a"], gt.Ig[v])
            m = {"t": {"iid": mt[0] if mt[1] >= 0.5 else None}, "a": {"iid": ma[0] if ma[1] >= 0.5 else None}}
            nm = {"t": o["target"], "a": o["anchor"]}
            res, X = outcome(["t", "a"], m, gt, lambda k: nm[k])
            inst = None
            if X is not None:
                d = gt.cam1_cv(X["t"]) - gt.cam1_cv(X["a"])
                lab = ("north" if d[2] > 0 else "south") + ("east" if d[0] > 0 else "west")
                inst = lab == o["label"]
                if res == "check":
                    res = "correct" if inst else "wrong_geometry"
            orig_out.append({**{k: v_ for k, v_ in o.items() if not k.startswith("box")}, "scene": pr["scene"], "outcome": res,
                             "inst_correct": inst})

    def acc(rs, key):
        oc = Counter(key(r) for r in rs)
        k = oc["correct"]
        n_chk = oc["correct"] + oc["wrong_geometry"] + oc["wrong_identity"]
        n_all = n_chk + oc["ambiguous_name"]
        ki = sum(1 for r in rs if key(r) in ("correct", "ambiguous_name") and key(r, "inst_correct"))
        return {"counts": dict(oc), "acc_excl_ambig": S.fmt(k, n_chk), "acc_ambig_wrong": S.fmt(k, n_all),
                "acc_instance_relative": S.fmt(ki, n_all)}

    def strata(rs, key):
        out = {"all": acc(rs, key)}
        for s in ("cross", "covis"):
            out[s] = acc([r for r in rs if r["stratum"] == s], key)
        for c in L.CONVENTIONS:
            out[c] = acc([r for r in rs if r["conv"] == c], key)
        return out

    G_all = [r for r in rows_out if r["G"]["margin_ok"]]
    G_acc = [r for r in rows_out if r["G"]["accepted"]]
    O_all = [r for r in rows_out if r["O"] is not None]
    O_m = [r for r in O_all if r["O"]["margin_ok"]]
    gk = lambda r, f="outcome": r["G"]["gt"].get(f)  # noqa: E731
    ok = lambda r, f="outcome": r["O"]["gt"].get(f)  # noqa: E731
    # paired on G-accepted tuples where O also labels and neither is ambiguous / unmatched
    paired = [r for r in G_acc if r["O"] is not None and gk(r) != "ambiguous_name" and ok(r) not in ("ambiguous_name", "no_match")
              and gk(r) != "gt_degenerate" and ok(r) != "gt_degenerate"]
    a = [gk(r) == "correct" for r in paired]
    b = [ok(r) == "correct" for r in paired]
    n10, n01, p = S.mcnemar_exact(a, b)
    diff, ci = S.cluster_boot_diff(a, b, [r["scene"] for r in paired]) if paired else (None, None)
    ia = [gk(r, "inst_correct") is True for r in paired]
    ib = [ok(r, "inst_correct") is True for r in paired]
    summ = {
        "tag": tag, "n_pairs": len({r["pair_id"] for r in rows_out}), "n_scenes": len({r["scene"] for r in rows_out}),
        "n_tuples_G_resolved": len(rows_out), "n_G_margin_ok": len(G_all), "n_G_accepted": len(G_acc),
        "accepted_fraction_of_margin_ok": S.fmt(len(G_acc), len(G_all)),
        "accepted_fraction_by_stratum": {s: S.fmt(sum(r["G"]["accepted"] for r in G_all if r["stratum"] == s),
                                                  sum(1 for r in G_all if r["stratum"] == s)) for s in ("cross", "covis")},
        "accepted_fraction_by_conv": {c: S.fmt(sum(r["G"]["accepted"] for r in G_all if r["conv"] == c),
                                               sum(1 for r in G_all if r["conv"] == c)) for c in L.CONVENTIONS},
        "original_replay": acc(orig_out, lambda r, f="outcome": r.get(f)),
        "O_new_conventions_all": strata(O_all, ok), "O_new_conventions_margin_ok": strata(O_m, ok),
        "G_all_margin_ok": strata(G_all, gk), "G_accepted": strata(G_acc, gk),
        "paired_G_acc_vs_O": {"n": len(paired), "G": S.fmt(sum(a), len(a)), "O": S.fmt(sum(b), len(b)),
                              "G_only": n10, "O_only": n01, "mcnemar_p": p, "diff": diff, "scene_cluster_ci95": ci},
        "paired_instance_relative_secondary": {"note": "same paired tuples; correct w.r.t. each labeler's own matched instances",
                                               "G": S.fmt(sum(ia), len(ia)), "O": S.fmt(sum(ib), len(ib)),
                                               "mcnemar": S.mcnemar_exact(ia, ib)},
        "names": {"n": len(name_out), "mapped": sum(n["mapped"] for n in name_out),
                  "G_status": dict(Counter((n["G"] or {}).get("status", "unresolved") for n in name_out)),
                  "O_status": dict(Counter((n["O"] or {}).get("status", "no_lift") for n in name_out))},
    }
    if paired:
        ga = sum(a) / len(a)
        summ["gate_L1"] = {"G_acc_ge_0.85": ga >= 0.85, "diff_ge_0.10": (sum(a) - sum(b)) / len(a) >= 0.10, "p_lt_0.05": p < 0.05}
        summ["gate_L1"]["pass"] = all(summ["gate_L1"].values())
        summ["gate_L2_accept_ge_0.40"] = len(G_acc) / max(1, len(G_all)) >= 0.40
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"stage1_{tag}.json").write_text(json.dumps(summ, indent=1, default=str))

    def clean(r):
        return json.loads(json.dumps(r, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
    with (HERE / "results" / f"stage1_{tag}_rows.jsonl").open("w") as f:
        for r in rows_out:
            f.write(json.dumps(clean(r)) + "\n")
    with (HERE / "results" / f"stage1_{tag}_orig_rows.jsonl").open("w") as f:
        for r in orig_out:
            f.write(json.dumps(clean(r)) + "\n")
    with (HERE / "results" / f"stage1_{tag}_names.jsonl").open("w") as f:
        for r in name_out:
            f.write(json.dumps(clean(r)) + "\n")
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main(*sys.argv[1:])
