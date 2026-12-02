"""Dev scoring for routers (A0 v2, A1 v2+regex, A2 v3), the frame-fit gate, and the pipeline arms on cached evidence.

  conda run -n 11777-project python -I idea10_convention_router/dev/score_dev.py ROUTE_RUN [--verify VERIFY_RUN] [--tau T]
  conda run -n 11777-project python -I idea10_convention_router/dev/score_dev.py ROUTE_RUN --make-pairs   # writes dev/verify_pairs.jsonl

ROUTE_RUN = results/<tag> holding route.json from modal_text.py (versions v2,v3).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P1 = HERE.parent
sys.path.insert(0, str(P1))
sys.path.insert(0, str(HERE))
import router_v3 as R  # noqa: E402
import framefit as FF  # noqa: E402
import mismatch as MM  # noqa: E402
import stats  # noqa: E402
import frames_v3 as F  # noqa: E402

TAU_GRID = [round(0.05 * i, 2) for i in range(1, 20)]


def load_gold():
    gold = {json.loads(l)["key"]: json.loads(l) for l in (HERE / "gold.jsonl").read_text().splitlines()}
    qs = {json.loads(l)["key"]: json.loads(l)["question"] for l in (HERE / "questions.jsonl").read_text().splitlines()}
    return gold, qs


def arm_specs(key, q, rt):
    v2 = rt["v2"].get(key, {}).get("parsed") if "v2" in rt else None
    v3 = rt["v3"].get(key, {}).get("parsed") if "v3" in rt else None
    return {"A0": R.from_v2(v2) if v2 else None, "A1": MM.a1_spec(q, v2) if v2 else None,
            "A2": v3.get("spec") if v3 else None}, v3


def routing(gold, qs, rt):
    rows = []
    for k, g in gold.items():
        specs, v3 = arm_specs(k, qs[k], rt)
        r = {"key": k, "label": g["label"], "convention": g["convention"]}
        for a, s in specs.items():
            r[a] = R.route_correct({"spec": s}, g["label"], g["spec_surface"])
        r["v3_frame"] = v3.get("frame") if v3 else None
        r["v3_guard"] = v3.get("guard") if v3 else None
        rows.append(r)
    out = {}
    for a in ("A0", "A1", "A2"):
        spec_rows = [r for r in rows if r["label"] not in R.ABSTAIN]
        abst = [r for r in rows if r["label"] in R.ABSTAIN]
        out[a] = {"executable": stats.kn(sum(r[a] for r in spec_rows), len(spec_rows)),
                  "abstain": stats.kn(sum(r[a] for r in abst), len(abst)),
                  "by_convention": {c: stats.kn(sum(r[a] for r in rows if r["convention"] == c),
                                                sum(r["convention"] == c for r in rows))
                                    for c in sorted({r["convention"] for r in rows})}}
    return out, rows


def make_pairs(gold, qs, rt):
    """Verifier pairs: (i) router v3 parse, (ii) gold spec, (iii) one perturbed gold spec, (iv) router v2/A1 spec."""
    rng = np.random.default_rng(0)
    pairs, meta = [], []
    for k, g in gold.items():
        if g["label"] in R.ABSTAIN:
            continue
        q = qs[k]
        gs = g["spec_surface"]
        others = sorted(set(g["role_surface"].values()))
        cands = [("gold", gs, True)]
        pt = MM.perturb(gs, rng, others)
        if pt:
            cands.append((f"perturb:{pt[0]}", pt[1], False))
        specs, _ = arm_specs(k, q, rt)
        for a in ("A0", "A1", "A2"):
            s = specs[a]
            if s is not None:
                cands.append((f"router:{a}", s, R.equivalent(s, gs)))
        seen = set()
        for kind, s, correct in cands:
            canon = R.render(s)
            if canon in seen:
                continue
            seen.add(canon)
            key = f"{k}|{kind}"
            pairs.append({"key": key, "prompt": FF.verify_prompt(q, {"spec": s})})
            meta.append({"key": key, "item": k, "kind": kind, "correct": bool(correct), "spec": s, "convention": g["convention"]})
    (HERE / "verify_pairs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
    (HERE / "verify_meta.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meta))
    print(len(pairs), "pairs;", Counter(m["kind"].split(":")[0] + ("+" if m["correct"] else "-") for m in meta))


def gate_eval(gold, qs, vres=None):
    meta = [json.loads(l) for l in (HERE / "verify_meta.jsonl").read_text().splitlines()]
    pv = (vres or {}).get("verify", {})
    rows = []
    for m in meta:
        a = FF.audit(qs[m["item"]], {"spec": m["spec"]})
        rows.append({**m, "audit": a["pass"], "fails": a["fails"], "p_yes": pv.get(m["key"], {}).get("p_yes")})
    pos = [r for r in rows if r["correct"]]
    neg = [r for r in rows if not r["correct"]]
    res = {"audit_only": {"accept_correct": stats.kn(sum(r["audit"] for r in pos), len(pos)),
                          "reject_mismatch": stats.kn(sum(not r["audit"] for r in neg), len(neg))},
           "audit_fail_reasons_on_correct": Counter(f.split(":")[0] for r in pos for f in r["fails"]).most_common(),
           "audit_reject_by_kind": {k: stats.kn(sum(not r["audit"] for r in neg if r["kind"] == k), sum(r["kind"] == k for r in neg))
                                    for k in sorted({r["kind"] for r in neg})}}
    if pv:
        curve = []
        for t in TAU_GRID:
            acc = lambda r: r["audit"] and r["p_yes"] is not None and r["p_yes"] >= t  # noqa: E731
            curve.append({"tau": t, "accept_correct": stats.kn(sum(acc(r) for r in pos), len(pos))["acc"],
                          "reject_mismatch": stats.kn(sum(not acc(r) for r in neg), len(neg))["acc"],
                          "verifier_only_reject_mismatch": stats.kn(sum((r["p_yes"] or 0) < t for r in neg), len(neg))["acc"]})
        ok = [c for c in curve if c["accept_correct"] >= 0.85]
        tau = max(ok, key=lambda c: (c["tau"], c["reject_mismatch"]))["tau"] if ok else None
        res["curve"], res["tau_selected"] = curve, tau
    return res, rows


def bind_roles(spec, role_surface):
    out = {}
    for ph in F.required_objects(spec) + F.required_facings(spec):
        hit = [r for r, sur in role_surface.items() if R.same_phrase(ph, sur)]
        if hit:
            out[ph] = hit[0]
    return out


def facing_estimates():
    p = P1 / "results/dev_orientation.json"
    if not p.exists():
        return {}
    return {o["key"]: o for o in json.loads(p.read_text())}


def pipeline_arms(gold, qs, rt, vres, tau):
    """Readout per arm on cached evidence for gold-bearing dev questions. Returns per-item rows."""
    from frames_ceiling import load_evidence
    import pipeline_v3 as PL
    ev = load_evidence()
    fest = facing_estimates()
    pv = (vres or {}).get("verify", {})
    canon_p = {}
    if (HERE / "verify_meta.jsonl").exists():
        for l in (HERE / "verify_meta.jsonl").read_text().splitlines():
            m = json.loads(l)
            canon_p[(m["item"], R.render(m["spec"]))] = pv.get(m["key"], {}).get("p_yes")
    rows = []
    for k, g in gold.items():
        if not g["has_gold"]:
            continue
        gg = ev[g["cohort"]].get(g["item"])
        if gg is None:
            continue
        specs, v3 = arm_specs(k, qs[k], rt)
        specs["oracle_spec"] = g["spec_surface"]
        row = {"key": k, "convention": g["convention"], "scene": g["scene"], "stratum": g["stratum"], "gold": g["gold"]}
        for arm, sp in specs.items():
            if sp is None:
                row[arm] = {"abstain": "route", "ok": False}
                continue
            pr = bind_roles(sp, g["role_surface"])
            fac = {}
            for ph in F.required_facings(sp):
                est = fest.get(f"{g['cohort']}:{g['item']}")
                if pr.get(ph) == "C" and est is not None and est.get("facing_vec") is not None:
                    fac[ph] = np.asarray(est["facing_vec"])
            try:
                r = PL.readout(sp, gg, g["options"], pr, k, "pred", fac)
            except Exception as e:  # noqa: BLE001
                r = {"abstain": f"error:{type(e).__name__}", "letter_text": None}
            ent = {"abstain": r.get("abstain"), "ans": r.get("letter_text"), "ok": r.get("letter_text") == g["gold"],
                   "stab": PL.stability_accept(r), "s4": r.get("s4")}
            if arm == "A2":
                a = FF.audit(qs[k], {"spec": sp})
                py = canon_p.get((k, R.render(sp)))
                ent.update(audit=a["pass"], p_yes=py, fit=bool(a["pass"] and py is not None and tau is not None and py >= tau))
            row[arm] = ent
        rows.append(row)
    return rows


def summarize_arms(rows):
    out = {}
    def blk(sel, ok):
        return stats.kn(sum(ok(r) for r in sel), len(sel))
    n = len(rows)
    for arm in ("A0", "A1", "A2", "oracle_spec"):
        acc = [r for r in rows if r[arm].get("stab")]
        out[arm] = {"correct_all": blk(rows, lambda r: r[arm]["ok"]), "stab_coverage": stats.kn(len(acc), n),
                    "stab_accepted_acc": blk(acc, lambda r: r[arm]["ok"])}
    a3 = [r for r in rows if r["A2"].get("stab") and r["A2"].get("fit")]
    out["A3"] = {"coverage": stats.kn(len(a3), n), "accepted_acc": blk(a3, lambda r: r["A2"]["ok"])}
    out["by_convention_A3"] = {}
    for c in sorted({r["convention"] for r in rows}):
        rs = [r for r in rows if r["convention"] == c]
        acc = [r for r in rs if r["A2"].get("stab") and r["A2"].get("fit")]
        out["by_convention_A3"][c] = {"n": len(rs), "A0_ok": sum(r["A0"]["ok"] for r in rs), "A1_ok": sum(r["A1"]["ok"] for r in rs),
                                      "A2_ok": sum(r["A2"]["ok"] for r in rs), "A3_cov": len(acc), "A3_ok": sum(r["A2"]["ok"] for r in acc)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("route_run")
    ap.add_argument("--verify")
    ap.add_argument("--make-pairs", action="store_true")
    ap.add_argument("--tau", type=float)
    ap.add_argument("--arms", action="store_true")
    a = ap.parse_args()
    gold, qs = load_gold()
    rt = json.loads((P1 / a.route_run / "route.json").read_text())["router"]
    gold = {k: v for k, v in gold.items() if k in rt.get("v3", rt.get("v2", {}))}
    if a.make_pairs:
        make_pairs(gold, qs, rt)
        return
    rep, rrows = routing(gold, qs, rt)
    vres = json.loads((P1 / a.verify / "verify.json").read_text()) if a.verify else None
    grep, grows = gate_eval(gold, qs, vres) if (HERE / "verify_meta.jsonl").exists() else ({}, [])
    arms, arow = ({}, [])
    if a.arms:
        tau = a.tau if a.tau is not None else grep.get("tau_selected")
        arow = pipeline_arms(gold, qs, rt, vres, tau)
        arms = summarize_arms(arow)
        arms["tau_used"] = tau
    out = P1 / a.route_run / "dev_score.json"
    out.write_text(json.dumps({"routing": rep, "gate": grep, "arms": arms, "routing_rows": rrows, "gate_rows": grows,
                               "arm_rows": arow}, indent=1, default=str))
    if arms:
        print(json.dumps({k: v for k, v in arms.items() if k != "by_convention_A3"}, indent=1, default=str))
    for arm, v in rep.items():
        print(arm, "executable", v["executable"]["str"], "abstain", v["abstain"]["str"])
    print(json.dumps({k: v for k, v in grep.items() if k != "curve"}, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
