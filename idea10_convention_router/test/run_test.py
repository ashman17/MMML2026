"""idea10 P1 held-out test: local steps around the Modal calls, and the one-time scoring (PLAN gates G1-G3).

Order (each Modal step is run once; reruns are recorded in RESEARCH_REPORT.md):
  python -I test/run_test.py check                       # lock + freeze hashes
  modal run modal_text.py  --job route  --qfile test/questions.jsonl --tag test_route
  python -I test/run_test.py extract_payload ROUTE_RUN   # phrases = union of router v2 + v3 parses; GT masks for the oracle arm
  modal run modal_extract.py --payload test/extract_payload.pkl --tag test_extract
  python -I test/run_test.py verify_pairs ROUTE_RUN      # G3 pairs (locked) + router-parse pairs for the A3 gate
  modal run modal_text.py  --job verify --qfile test/verify_pairs_all.jsonl --tag test_verify
  python -I test/run_test.py orient_payload ROUTE_RUN EXTRACT_RUN
  modal run modal_text.py  --job orient --qfile test/orient_payload.jsonl --tag test_orient
  python -I test/run_test.py vlm_payload EXTRACT_RUN
  modal run modal_vlm.py --payload test/vlm_payload.pkl --tag test_vlm
  python -I test/run_test.py score ROUTE_RUN EXTRACT_RUN VERIFY_RUN ORIENT_RUN VLM_RUN
All payloads are answer-free (images, question text, options for F1/F2, GT masks for the oracle arm only).
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

T = Path(__file__).resolve().parent
P1 = T.parent
I8 = P1.parent / "idea8_two_obj_routing"
sys.path[:0] = [str(P1), str(P1 / "dev"), str(I8)]
import frames_v3 as F  # noqa: E402
import router_v3 as R  # noqa: E402
import framefit as FF  # noqa: E402
import mismatch as MM  # noqa: E402
import stats  # noqa: E402

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
LOCK = json.loads((P1 / "lock.json").read_text())
TAU = LOCK["system"]["framefit_tau"]


def check():
    for f, h in LOCK["system"]["files"].items():
        if f == "PLAN.md":
            continue  # addenda appended after the system lock; the test lock records the current hash
        assert sha(P1 / f) == h, f"system file changed after lock: {f}"
    for f, h in LOCK["system"]["upstream_read_only"].items():
        assert sha(P1.parent / f) == h, f"upstream changed: {f}"
    if "test" in LOCK:
        for f, h in LOCK["test"]["files"].items():
            assert sha(T / f) == h, f"test file changed after lock: {f}"
        assert sha(P1 / "modal_extract.py") == LOCK["test"]["modal_extract_py_sha256"]
    fz = json.loads((T / "build/freeze.json").read_text())
    assert sha(T / "items.jsonl") == fz["items_jsonl_sha256"], "items changed after freeze"
    print("hashes ok")


def load():
    items = {json.loads(l)["id"]: json.loads(l) for l in (T / "items.jsonl").read_text().splitlines()}
    gold = {json.loads(l)["key"]: json.loads(l) for l in (T / "gold.jsonl").read_text().splitlines()}
    qs = {json.loads(l)["key"]: json.loads(l)["question"] for l in (T / "questions.jsonl").read_text().splitlines()}
    return items, gold, qs


def route_specs(run):
    rt = json.loads((P1 / run / "route.json").read_text())["router"]
    return rt


def extract_payload(run):
    check()
    items, gold, qs = load()
    rt = route_specs(run)
    out = []
    for iid, it in items.items():
        if iid not in gold:
            continue
        phrases = set()
        v2 = rt["v2"][iid]["parsed"]
        for k in ("target", "anchor", "premise"):
            if v2.get(k):
                phrases.add(v2[k])
        s3 = rt["v3"][iid]["parsed"].get("spec")
        if s3:
            phrases |= set(F.required_objects(s3) + F.required_facings(s3))
        out.append({"id": iid, "img1": (T / it["views"][0]["image"]).read_bytes(), "img2": (T / it["views"][1]["image"]).read_bytes(),
                    "phrases": {p: p for p in sorted(phrases)},
                    "oracle_masks": {r: (v, (T / f"images/{iid}/mask_{r}.png").read_bytes()) for r, v in it["gt_evidence"]["object_view"].items()}})
    (T / "extract_payload.pkl").write_bytes(pickle.dumps({"items": out}))
    print(len(out), "items;", sum(len(o["phrases"]) for o in out), "phrases")


def verify_pairs(run):
    check()
    items, gold, qs = load()
    rt = route_specs(run)
    pairs = [json.loads(l) for l in (T / "verify_pairs.jsonl").read_text().splitlines()]
    meta = [json.loads(l) for l in (T / "verify_meta.jsonl").read_text().splitlines()]
    have = {(m["item"], R.render(m["spec"])) for m in meta}
    for k, g in gold.items():
        s = rt["v3"][k]["parsed"].get("spec")
        if s is None or (k, R.render(s)) in have:
            continue
        key = f"{k}|router:A2"
        pairs.append({"key": key, "prompt": FF.verify_prompt(qs[k], {"spec": s})})
        meta.append({"key": key, "item": k, "kind": "router:A2", "correct": None, "spec": s, "convention": g["convention"]})
    (T / "verify_pairs_all.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
    (T / "verify_meta_all.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meta))
    print(len(pairs), "pairs")


def _bind(spec, role_surface):
    out = {}
    for ph in F.required_objects(spec) + F.required_facings(spec):
        hit = [r for r, s in role_surface.items() if R.same_phrase(ph, s)]
        if hit:
            out[ph] = hit[0]
    return out


def orient_payload(route_run, ext_run):
    """Crops of the selected candidate for every facing phrase in a router v3 parse (prediction route, no GT)."""
    from PIL import Image
    import pipeline_v3 as PL
    from orientation_payload import crop
    items, gold, qs = load()
    rt = route_specs(route_run)
    ev = pickle.loads((P1 / ext_run / "evidence.pkl").read_bytes())["ground"]
    rows = []
    for k in gold:
        s = rt["v3"][k]["parsed"].get("spec") if k in rt["v3"] else None
        if not s or k not in ev:
            continue
        for ph in F.required_facings(s):
            cl = PL.locked_cands(ev[k]["cands"].get(ph, []))
            pos, info = PL.SELECT(cl, "dp", ev[k])
            if pos is None:
                continue
            v = info["views"][0]
            c = min((c for c in cl if c["view"] == v and c["lift"] is not None),
                    key=lambda c: float(np.linalg.norm(np.asarray(c["lift"]["rep_dp"]) - pos)))
            img = Image.open(T / items[k]["views"][v - 1]["image"]).convert("RGB")
            buf = io.BytesIO()
            crop(img, c["box"]).save(buf, "PNG")
            rows.append({"key": f"{k}|{ph}", "png_b64": base64.b64encode(buf.getvalue()).decode(), "obj": ph, "view": v})
    (T / "orient_payload.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "crops")


def vlm_payload(ext_run):
    import idea6_compat as C
    items, gold, qs = load()
    ev = pickle.loads((P1 / ext_run / "evidence.pkl").read_bytes())["ground"]
    rows, images = [], {}
    for k, g in gold.items():
        if g["gold"] is None:
            continue
        it = items[k]
        images[k] = [(T / v["image"]).read_bytes() for v in it["views"]]
        p = ev[k]["vggt"]
        rows.append({"key": k, "item": k, "question": qs[k], "options": it["options"],
                     "pose_text": C.format_vggt_heuristic_hint(p["R21"], p["t21"])})
    (T / "vlm_payload.pkl").write_bytes(pickle.dumps({"images": images, "rows": rows}))
    print(len(rows), "rows")


def score(route_run, ext_run, verify_run, orient_run, vlm_run):
    import orientation as O
    import pipeline_v3 as PL
    import analyze as A8
    check()
    items, gold, qs = load()
    rt = route_specs(route_run)
    ev = pickle.loads((P1 / ext_run / "evidence.pkl").read_bytes())["ground"]
    pv = json.loads((P1 / verify_run / "verify.json").read_text())["verify"]
    meta = [json.loads(l) for l in (T / "verify_meta_all.jsonl").read_text().splitlines()]
    canon_p = {(m["item"], R.render(m["spec"])): pv.get(m["key"], {}).get("p_yes") for m in meta}
    ores = json.loads((P1 / orient_run / "orient.json").read_text())["orient"] if orient_run != "-" else {}
    vlm = json.loads((P1 / vlm_run / "vlm.json").read_text())
    rep = {"lock_tau": TAU, "runs": [route_run, ext_run, verify_run, orient_run, vlm_run]}

    # ---------------- G1 routing (blind wordings)
    rrows = []
    for k, g in gold.items():
        v2 = rt["v2"][k]["parsed"]
        specs = {"A0": R.from_v2(v2), "A1": MM.a1_spec(qs[k], v2), "A2": rt["v3"][k]["parsed"].get("spec")}
        rrows.append({"key": k, "label": g["label"], "convention": g["convention"],
                      **{a: R.route_correct({"spec": s}, g["label"], g["spec_surface"]) for a, s in specs.items()}})
    ex = [r for r in rrows if r["label"] not in R.ABSTAIN]
    ab = [r for r in rrows if r["label"] in R.ABSTAIN]
    g1 = {a: {"executable": stats.kn(sum(r[a] for r in ex), len(ex)), "abstain": stats.kn(sum(r[a] for r in ab), len(ab))}
          for a in ("A0", "A1", "A2")}
    e2 = g1["A2"]["executable"]
    g1["G1_pass"] = bool(e2["acc"] >= 0.90 and e2["wilson"][0] >= 0.80 and g1["A2"]["abstain"]["acc"] >= 0.75)
    g1["by_convention_A2"] = {c: stats.kn(sum(r["A2"] for r in rrows if r["convention"] == c), sum(r["convention"] == c for r in rrows))
                              for c in sorted({r["convention"] for r in rrows})}
    rep["G1_routing"] = g1

    # ---------------- G3 frame-fit gate on deliberately mismatched pairs
    grows = []
    for m in meta:
        if m["correct"] is None:
            continue
        a = FF.audit(qs[m["item"]], {"spec": m["spec"]})
        py = pv.get(m["key"], {}).get("p_yes")
        grows.append({**m, "audit": a["pass"], "p_yes": py, "accept": bool(a["pass"] and py is not None and py >= TAU)})
    pos = [r for r in grows if r["correct"]]
    neg = [r for r in grows if not r["correct"]]
    g3 = {"accept_correct": stats.kn(sum(r["accept"] for r in pos), len(pos)),
          "reject_mismatch": stats.kn(sum(not r["accept"] for r in neg), len(neg)),
          "reject_by_kind": {k: stats.kn(sum(not r["accept"] for r in neg if r["kind"] == k), sum(r["kind"] == k for r in neg))
                             for k in sorted({r["kind"] for r in neg})}}
    g3["G3_pass"] = bool(g3["reject_mismatch"]["acc"] >= 0.80 and g3["accept_correct"]["acc"] >= 0.80)
    rep["G3_framefit"] = g3

    # ---------------- facing estimates (prediction route) per (item, phrase)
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
            letter = ores.get(f"{k}|{ph}", {}).get("letter")
            e = O.estimate(pts, up, cc, fwd, letter)
            if e["facing"] is not None:
                out[ph] = e["facing"]
        return out

    # ---------------- pipeline arms
    arows = []
    for k, g in gold.items():
        if g["gold"] is None or k not in ev:
            continue
        gg = ev[k]
        it = items[k]
        opts = [it["options"][L] for L in "ABCD"]
        v2 = rt["v2"][k]["parsed"]
        specs = {"A0": R.from_v2(v2), "A1": MM.a1_spec(qs[k], v2), "A2": rt["v3"][k]["parsed"].get("spec")}
        row = {"key": k, "scene": g["scene"], "stratum": g["stratum"], "convention": g["convention"], "gold": g["gold"],
               "gold_letter": g["gold_letter"]}
        for arm, sp in specs.items():
            if sp is None:
                row[arm] = {"abstain": "route", "ok": False, "stab": False}
                continue
            pr = {ph: ph for ph in F.required_objects(sp)}
            r = PL.readout(sp, gg, opts, pr, k, "pred", facings_for(k, sp, gg))
            ent = {"abstain": r.get("abstain"), "ans": r.get("letter_text"), "ok": r.get("letter_text") == g["gold"],
                   "stab": PL.stability_accept(r), "s4": r.get("s4"), "s1": r.get("s1")}
            if arm == "A2":
                a = FF.audit(qs[k], {"spec": sp})
                py = canon_p.get((k, R.render(sp)))
                ent.update(audit=a["pass"], audit_fails=a["fails"], p_yes=py, fit=bool(a["pass"] and py is not None and py >= TAU))
            row[arm] = ent
        # oracle arm: gold spec, GT masks, GT facing
        gs = it["spec_roles"]
        fac = {"C": np.asarray(it["gt_evidence"]["facing"]["C"])} if "facing" in it["gt_evidence"] else {}
        # GT facing is in GT camera-1 coords; VGGT camera-1 frame shares orientation with it
        ro = PL.readout(gs, gg, opts, {r_: r_ for r_ in ("A", "B", "C")}, k, "oracle", fac)
        row["oracle"] = {"ans": ro.get("letter_text"), "ok": ro.get("letter_text") == g["gold"], "abstain": ro.get("abstain")}
        row["F1"] = vlm["f1"][k]["pred"] == g["gold_letter"]
        row["F2"] = vlm["f2"][k]["pred"] == g["gold_letter"]
        row["A3_acc"] = bool(row["A2"].get("stab") and row["A2"].get("fit"))
        arows.append(row)
    n = len(arows)
    arms = {}
    for a in ("A0", "A1", "A2"):
        acc = [r for r in arows if r[a].get("stab")]
        arms[a] = {"correct_all": stats.kn(sum(r[a]["ok"] for r in arows), n), "stab_coverage": stats.kn(len(acc), n),
                   "stab_accepted_acc": stats.kn(sum(r[a]["ok"] for r in acc), len(acc))}
    acc3 = [r for r in arows if r["A3_acc"]]
    arms["A3"] = {"coverage": stats.kn(len(acc3), n), "accepted_acc": stats.kn(sum(r["A2"]["ok"] for r in acc3), len(acc3))}
    arms["oracle"] = stats.kn(sum(r["oracle"]["ok"] for r in arows), n)
    arms["F1"] = stats.kn(sum(r["F1"] for r in arows), n)
    arms["F2"] = stats.kn(sum(r["F2"] for r in arows), n)
    rep["arms"] = arms

    # ---------------- G2: A3-accepted vs better of F1/F2 on the same items
    a3 = [r["A2"]["ok"] for r in acc3]
    f1 = [r["F1"] for r in acc3]
    f2 = [r["F2"] for r in acc3]
    best = "F1" if sum(f1) >= sum(f2) else "F2"
    fb = f1 if best == "F1" else f2
    mc = stats.mcnemar_exact(a3, fb)
    g2 = {"best_baseline": best, "A3_accepted": stats.kn(sum(a3), len(a3)), "baseline_on_same": stats.kn(sum(fb), len(fb)),
          "F1_on_same": stats.kn(sum(f1), len(f1)), "F2_on_same": stats.kn(sum(f2), len(f2)),
          "diff_pp": round(100 * (sum(a3) - sum(fb)) / max(1, len(a3)), 1), "mcnemar": mc,
          "ci95_scene_cluster": stats.cluster_boot_diff([r["scene"] for r in acc3], a3, fb) if acc3 else None,
          "coverage": arms["A3"]["coverage"]}
    g2["G2_pass"] = bool(acc3 and g2["diff_pp"] >= 20 and mc["p"] < 0.05 and arms["A3"]["coverage"]["acc"] >= 0.40)
    rep["G2_accepted"] = g2

    # ---------------- reported: hybrids, per convention, strata
    hyb = {}
    for base in ("F1", "F2"):
        h3 = [(r["A2"]["ok"] if r["A3_acc"] else r[base]) for r in arows]
        h0 = [(r["A0"]["ok"] if r["A0"].get("stab") else r[base]) for r in arows]
        hyb[base] = {"hybrid_A3": stats.kn(sum(h3), n), "hybrid_A0": stats.kn(sum(h0), n), "pure": stats.kn(sum(r[base] for r in arows), n),
                     "A3_vs_A0": {"mcnemar": stats.mcnemar_exact(h3, h0), "ci95_scene_cluster": stats.cluster_boot_diff([r["scene"] for r in arows], h3, h0)},
                     "A3_vs_pure": {"mcnemar": stats.mcnemar_exact(h3, [r[base] for r in arows]),
                                    "ci95_scene_cluster": stats.cluster_boot_diff([r["scene"] for r in arows], h3, [r[base] for r in arows])}}
    rep["hybrids"] = hyb
    per = defaultdict(lambda: defaultdict(int))
    for r in arows:
        for key in (r["convention"], f"stratum:{r['stratum']}"):
            d = per[key]
            d["n"] += 1
            for a in ("A0", "A1", "A2"):
                d[f"{a}_ok"] += int(r[a]["ok"])
            d["A3_cov"] += int(r["A3_acc"])
            d["A3_ok"] += int(r["A3_acc"] and r["A2"]["ok"])
            d["oracle_ok"] += int(r["oracle"]["ok"])
            d["F1_ok"] += int(r["F1"])
            d["F2_ok"] += int(r["F2"])
    rep["per_convention"] = {k: dict(v) for k, v in sorted(per.items())}
    rep["routing_rows"], rep["gate_rows"], rep["arm_rows"] = rrows, grows, arows
    out = T / "results"
    out.mkdir(exist_ok=True)
    (out / "test_report.json").write_text(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    summ = {k: rep[k] for k in ("G1_routing", "G3_framefit", "G2_accepted", "arms", "hybrids")}
    summ["G1_routing"] = {k: v for k, v in g1.items() if k != "by_convention_A2"}
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"check": check, "extract_payload": extract_payload, "verify_pairs": verify_pairs, "orient_payload": orient_payload,
     "vlm_payload": vlm_payload, "score": score}[cmd](*args)
