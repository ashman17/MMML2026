"""idea10 P6 system composition and scoring (local, CPU).

  python score.py explicit SPLIT          # explicit-route table from the runs listed in results/SPLIT_runs.json
  python score.py select                  # dev only: fix the combination rules (PLAN.md §4) -> results/dev_rules.json
  python score.py report SPLIT            # all pre-registered arms + stats -> results/SPLIT_report.json (+ per-item rows)

results/SPLIT_runs.json = {"route": dir, "verify": dir, "extract": dir, "orient": dir|"-", "vlm": dir, "vlm_rerun": dir|null}
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import common as C
import build_inputs as B

RES = C.HERE / "results"
ROUTER_RULES = ["v3", "l8", "v3>l8", "l8>v3"]  # ">" = first router's explicit answer if accepted, else the second's
ADAPTERS = ["orig", "c"]


def runs(split):
    return json.loads((RES / f"{split}_runs.json").read_text())


# ----------------------------------------------------------------------------- explicit route (P1 pipeline, locked)
def explicit_table(split: str) -> dict:
    """{item: {router: {...}}}: P1 readout on P1 evidence; stability gate (s4 >= .8, s1 >= -2) and frame-fit gate
    (clause audit + verifier p_yes >= tau, tau = P1's locked 0.95). 'accept' = both gates pass."""
    import analyze as A8
    import framefit as FF
    import frames_v3 as F
    import orientation as O
    import pipeline_v3 as PL
    import router_v3 as R3
    tau = json.loads((C.P1 / "lock.json").read_text())["system"]["framefit_tau"]
    R = runs(split)
    items = {it["id"]: it for it in C.load_items(split)}
    el = B.eligible(split, R["route"])
    ev = pickle.loads((C.HERE / R["extract"] / "evidence.pkl").read_bytes())["ground"]
    pv = json.loads((C.HERE / R["verify"] / "verify.json").read_text())["verify"]
    ores = json.loads((C.HERE / R["orient"] / "orient.json").read_text())["orient"] if R.get("orient", "-") != "-" else {}

    def facings_for(k, spec, g):
        out = {}
        for ph in F.required_facings(spec):
            pos, info = PL.SELECT(PL.locked_cands(g["cands"].get(ph, [])), "dp", g)
            if pos is None:
                continue
            up, _ = A8.fit_up(np.concatenate([g["clouds"][1]["dp"], g["clouds"][2]["dp"]], 0).astype(float), np.random.default_rng(0))
            pts = np.concatenate(info["pts"], 0)
            v = info["views"][0]
            R21, t21 = np.asarray(g["pose"]["R21"]), np.asarray(g["pose"]["t21"])
            cc = np.zeros(3) if v == 1 else -R21.T @ t21
            fwd = np.array([0, 0, 1.0]) if v == 1 else R21.T @ np.array([0, 0, 1.0])
            e = O.estimate(pts, up, cc, fwd, ores.get(f"{k}|{ph}", {}).get("letter"))
            if e["facing"] is not None:
                out[ph] = e["facing"]
        return out

    out = {}
    for iid, specs in el.items():
        it = items[iid]
        dirs = C.directional_options(it["options"])
        out[iid] = {}
        for r, s in specs.items():
            ent = {"spec": s, "render": R3.render(s)}
            if iid not in ev:
                ent.update(abstain="no_evidence", accept=False)
                out[iid][r] = ent
                continue
            g = ev[iid]
            res = PL.readout(s, g, dirs, {ph: ph for ph in F.required_objects(s)}, iid, "pred", facings_for(iid, s, g))
            a = FF.audit(it["question"], {"spec": s})
            py = pv.get(f"{iid}|{R3.render(s)}", {}).get("p_yes")
            ans = res.get("letter_text")
            ent.update(abstain=res.get("abstain"), letter="ABCD"[dirs.index(ans)] if ans is not None else None,
                       s4=res.get("s4"), s1=res.get("s1"), stab=PL.stability_accept(res), audit=a["pass"],
                       audit_fails=a["fails"], p_yes=py, fit=bool(a["pass"] and py is not None and py >= tau))
            ent["accept"] = bool(ent["stab"] and ent["fit"] and ent["letter"] is not None)
            out[iid][r] = ent
    return out


# ----------------------------------------------------------------------------- VLM predictions
def vlm_preds(vdir: str) -> dict:
    """{arm: {item: letter|None}}"""
    out = {}
    for a in ("raw", "orig", "c"):
        p = C.HERE / vdir / f"{a}.json"
        if p.exists():
            out[a] = {r["item_id"]: r["pred"] for r in json.loads(p.read_text())["rows"]}
    return out


# ----------------------------------------------------------------------------- composition
def explicit_pick(ex_item: dict | None, rule: str):
    """(letter, router) from the explicit route under a router rule, or (None, None) if nothing accepted."""
    if not ex_item:
        return None, None
    for r in rule.split(">"):
        e = ex_item.get(r)
        if e and e.get("accept"):
            return e["letter"], r
    return None, None


def compose(items, ex, vp, router_rule: str | None, adapter2: str, adapter3: str):
    """Per-item (letter, source). Order: explicit (2-image items, both gates accept) -> adapter by image count ->
    raw if the adapter's reply had no parseable letter."""
    out = {}
    for it in items:
        iid = it["id"]
        if router_rule is not None:
            L, r = explicit_pick(ex.get(iid), router_rule)
            if L is not None:
                out[iid] = (L, f"explicit:{r}")
                continue
        ad = adapter2 if it["n_images"] == 2 else adapter3
        L = vp[ad].get(iid)
        if L is None:
            out[iid] = (vp["raw"].get(iid), "raw_fallback")
        else:
            out[iid] = (L, ad)
    return out


ARMS = {  # name: (router_rule, adapter for 2-image items, adapter for >= 3-image items); FULL filled from dev_rules
    "RAW": None, "ORIG": None, "C": None,
    "P1_ALONE": ("v3", "orig", "orig"),
    "P2_ALONE": ("l8", "orig", "orig"),
}


def arm_preds(items, ex, vp, rules):
    P = {"RAW": {i["id"]: (vp["raw"].get(i["id"]), "raw") for i in items},
         "ORIG": {i["id"]: (vp["orig"].get(i["id"]), "orig") for i in items},
         "C": {i["id"]: (vp["c"].get(i["id"]), "c") for i in items}}
    for name, cfg in ARMS.items():
        if cfg is not None:
            P[name] = compose(items, ex, vp, *cfg)
    if rules:
        P["FULL"] = compose(items, ex, vp, rules["router_rule"], rules["adapter2"], rules["adapter3"])
        # SECONDARY, added after the dev run (PLAN Addendum D1): same as FULL but the explicit answer is used whenever
        # the stability gate accepts; the frame-fit gate (audit + verifier) is ignored.
        P["FULL_STAB"] = compose(items, stab_only(ex), vp, rules["router_rule"], rules["adapter2"], rules["adapter3"])
    return P


def stab_only(ex: dict) -> dict:
    out = {}
    for k, v in ex.items():
        out[k] = {r: {**e, "accept": bool(e.get("stab") and e.get("letter") is not None)} for r, e in v.items()}
    return out


# ----------------------------------------------------------------------------- dev rule selection (PLAN §4)
def select():
    items = C.load_items("dev")
    gold = {i["id"]: i["gold_letter"] for i in items}
    ex = explicit_table("dev")
    vp = vlm_preds(runs("dev")["vlm"])
    acc = lambda P, ids: sum(P[i][0] == gold[i] for i in ids)  # noqa: E731
    two = [i["id"] for i in items if i["n_images"] == 2]
    many = [i["id"] for i in items if i["n_images"] >= 3]
    # step 1: adapters, judged as fallback under no explicit route (independent of the router choice)
    s1 = {}
    for bucket, ids in (("2", two), ("3+", many)):
        sc = {a: acc(compose(items, ex, vp, None, a, a), ids) for a in ADAPTERS}
        best = max(ADAPTERS, key=lambda a: (sc[a], a == "orig"))  # tie -> orig
        s1[bucket] = {"scores": {a: f"{sc[a]}/{len(ids)}" for a in ADAPTERS}, "chosen": best}
    a2, a3 = s1["2"]["chosen"], s1["3+"]["chosen"]
    # step 2: router rule, judged on the whole dev set with the chosen adapters; ties -> earlier in ROUTER_RULES
    sc = {r: acc(compose(items, ex, vp, r, a2, a3), [i["id"] for i in items]) for r in ROUTER_RULES}
    noexp = acc(compose(items, ex, vp, None, a2, a3), [i["id"] for i in items])
    best_r = max(ROUTER_RULES, key=lambda r: (sc[r], -ROUTER_RULES.index(r)))
    rules = {"adapter2": a2, "adapter3": a3, "router_rule": best_r, "step1_adapters": s1,
             "step2_router_rules": {r: f"{sc[r]}/{len(items)}" for r in ROUTER_RULES}, "no_explicit": f"{noexp}/{len(items)}",
             "vlm_run": runs("dev")["vlm"]}
    (RES / "dev_rules.json").write_text(json.dumps(rules, indent=1))
    print(json.dumps(rules, indent=1))
    return rules


# ----------------------------------------------------------------------------- report
def _stats():
    import stats as S  # P1 stats.py (read-only): Wilson, exact McNemar, scene-cluster bootstrap
    return S


def report(split):
    S = _stats()
    items = C.load_items(split)
    gold = {i["id"]: i["gold_letter"] for i in items}
    R = runs(split)
    ex = explicit_table(split)
    vp = vlm_preds(R["vlm"])
    rules = json.loads((RES / "dev_rules.json").read_text())
    P = arm_preds(items, ex, vp, rules)
    ids = [i["id"] for i in items]
    scenes = {i["id"]: i["scene"] for i in items}
    ok = {a: {i: P[a][i][0] == gold[i] for i in ids} for a in P}
    rep = {"split": split, "runs": R, "rules": {k: rules[k] for k in ("router_rule", "adapter2", "adapter3")}}

    def subsets():
        yield "all", ids
        for t in ("cam_cam", "cam_obj", "obj_obj", "multi"):
            yield f"type:{t}", [i["id"] for i in items if i["type"] == t]
        for s in ("cross", "covis"):
            yield f"stratum:{s}", [i["id"] for i in items if i.get("stratum") == s]
        yield "n_images:2", [i["id"] for i in items if i["n_images"] == 2]
        yield "n_images:3+", [i["id"] for i in items if i["n_images"] >= 3]
        for st in sorted({i["subtype"] for i in items}):
            yield f"subtype:{st}", [i["id"] for i in items if i["subtype"] == st]

    rep["accuracy"] = {name: {a: S.kn(sum(ok[a][i] for i in sub), len(sub)) for a in P} for name, sub in subsets()}

    def pair(a, b, sub):
        x, y = [ok[a][i] for i in sub], [ok[b][i] for i in sub]
        return {"diff_pp": round(100 * (sum(x) - sum(y)) / max(1, len(sub)), 1), "k": f"{sum(x)}/{len(sub)} vs {sum(y)}/{len(sub)}",
                "mcnemar": S.mcnemar_exact(x, y), "ci95_scene_cluster_pp": [round(100 * v, 1) for v in
                                                                           S.cluster_boot_diff([scenes[i] for i in sub], x, y)]}

    tests = {}
    for a in P:
        for b in ("RAW", "ORIG"):
            if a != b:
                tests[f"{a}_vs_{b}"] = {name: pair(a, b, sub) for name, sub in subsets() if not name.startswith("subtype:")}
    for x, y in (("FULL", "C"), ("FULL_STAB", "FULL"), ("FULL_STAB", "C")):
        tests[f"{x}_vs_{y}"] = {name: pair(x, y, sub) for name, sub in subsets() if not name.startswith("subtype:")}
    rep["tests"] = tests
    # pre-registered primary family: FULL vs ORIG and FULL vs RAW on all items, Holm at .05
    p1, p2 = tests["FULL_vs_ORIG"]["all"]["mcnemar"]["p"], tests["FULL_vs_RAW"]["all"]["mcnemar"]["p"]
    srt = sorted([("FULL_vs_ORIG", p1), ("FULL_vs_RAW", p2)], key=lambda t: t[1])
    holm, stop = {}, False
    for j, (n, p) in enumerate(srt):
        rej = (not stop) and p < 0.05 / (2 - j)
        stop = stop or not rej
        holm[n] = {"p": p, "holm_reject": rej}
    rep["primary_holm"] = holm

    # explicit route diagnostics
    exd = {}
    exs = stab_only(ex)
    for rr, EX in [(r, ex) for r in ROUTER_RULES] + [(f"{r}|stability_only", exs) for r in ROUTER_RULES]:
        ex_ = EX
        rr_ = rr.split("|")[0]
        acc_ids = [i for i in ids if explicit_pick(ex_.get(i), rr_)[0] is not None]
        exd[rr] = {"coverage": S.kn(len(acc_ids), len(ids)),
                   "accepted_correct": S.kn(sum(explicit_pick(ex_[i], rr_)[0] == gold[i] for i in acc_ids), len(acc_ids)),
                   "by_type": {t: f"{sum(explicit_pick(ex_[i], rr_)[0] == gold[i] for i in acc_ids if i in [x['id'] for x in items if x['type'] == t])}/"
                                  f"{sum(1 for i in acc_ids if i in [x['id'] for x in items if x['type'] == t])}"
                               for t in ("cam_cam", "cam_obj", "obj_obj", "multi")},
                   "fallback_on_same_items": {a: S.kn(sum(ok[a][i] for i in acc_ids), len(acc_ids)) for a in ("RAW", "ORIG", "C")}}
    rep["explicit"] = {"eligible": len(ex), "by_rule": exd}
    rep["sources"] = {a: dict(sorted(defaultdict(int, {s: sum(1 for i in ids if P[a][i][1] == s) for s in {P[a][j][1] for j in ids}}).items()))
                      for a in P}

    # rerun noise (same arm, same inputs, same job configuration, second run)
    if R.get("vlm_rerun"):
        vp2 = vlm_preds(R["vlm_rerun"])
        noise = {}
        for a in vp2:
            same = sum(vp[a][i] == vp2[a][i] for i in ids)
            k1, k2 = sum(vp[a][i] == gold[i] for i in ids), sum(vp2[a][i] == gold[i] for i in ids)
            noise[a] = {"identical": f"{same}/{len(ids)}", "flips": len(ids) - same, "acc_run1": f"{k1}/{len(ids)}",
                        "acc_run2": f"{k2}/{len(ids)}", "acc_diff_pp": round(100 * (k1 - k2) / len(ids), 1)}
        rep["rerun_noise"] = noise

    rows = []
    for it in items:
        i = it["id"]
        rows.append({"id": i, "scene": it["scene"], "type": it["type"], "subtype": it["subtype"], "stratum": it.get("stratum"),
                     "n_images": it["n_images"], "source": it["source"], "gold_letter": gold[i],
                     **{f"{a}_pred": P[a][i][0] for a in P}, **{f"{a}_src": P[a][i][1] for a in P},
                     **{f"{a}_ok": ok[a][i] for a in P},
                     "explicit": {r: {k: v for k, v in e.items() if k in ("render", "abstain", "letter", "s4", "s1", "stab", "audit",
                                                                          "audit_fails", "p_yes", "fit", "accept")}
                                  for r, e in (ex.get(i) or {}).items()}})
    rep["rows"] = rows
    out = RES / f"{split}_report.json"
    out.write_text(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    summ = {a: rep["accuracy"]["all"][a]["str"] for a in P}
    print(json.dumps({"accuracy_all": summ, "primary_holm": holm, "explicit_v3": exd["v3"]["accepted_correct"]["str"],
                      "noise": rep.get("rerun_noise")}, indent=1, default=str))
    return rep


def explicit_noise():
    """Dev only: explicit route pass 1 vs pass 2 (routing, extraction, verifier, facing all rerun), and FULL /
    P1_ALONE / P2_ALONE composed with each pass (VLM run 1 vs run 2)."""
    global runs
    items = C.load_items("dev")
    gold = {i["id"]: i["gold_letter"] for i in items}
    base = json.loads((RES / "dev_runs.json").read_text())
    p2 = json.loads((RES / "dev_explicit_p2.json").read_text())
    orig_runs = runs
    runs = lambda s: base  # noqa: E731
    ex1, vp1 = explicit_table("dev"), vlm_preds(base["vlm"])
    runs = lambda s: {**base, **p2}  # noqa: E731
    ex2, vp2 = explicit_table("dev"), vlm_preds(base["vlm_rerun"])
    runs = orig_runs
    rules = json.loads((RES / "dev_rules.json").read_text())
    P1, P2 = arm_preds(items, ex1, vp1, rules), arm_preds(items, ex2, vp2, rules)
    keys = sorted(set(ex1) | set(ex2))
    per_router = {}
    for r in ("v3", "l8"):
        same = sum(((ex1.get(k) or {}).get(r) or {}).get("accept") == ((ex2.get(k) or {}).get(r) or {}).get("accept")
                   and ((ex1.get(k) or {}).get(r) or {}).get("letter") == ((ex2.get(k) or {}).get(r) or {}).get("letter")
                   for k in keys)
        per_router[r] = f"{same}/{len(keys)} eligible items identical (accept flag and letter)"
    arms = {a: {"identical": f"{sum(P1[a][i][0] == P2[a][i][0] for i in gold)}/{len(gold)}",
                "acc_pass1": f"{sum(P1[a][i][0] == gold[i] for i in gold)}/{len(gold)}",
                "acc_pass2": f"{sum(P2[a][i][0] == gold[i] for i in gold)}/{len(gold)}"} for a in P1}
    out = {"explicit_items": per_router, "eligible_pass1": len(ex1), "eligible_pass2": len(ex2), "arms": arms,
           "changed_items": {a: [i for i in gold if P1[a][i][0] != P2[a][i][0]] for a in P1}}
    (RES / "dev_noise.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"explicit": lambda s: print(json.dumps(explicit_table(s), indent=1, default=str)[:4000]), "select": select,
     "report": report, "noise": explicit_noise}[cmd](*args)
