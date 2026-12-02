"""Local readout, gate calibration (calib split only) and gate evaluation (test split, after lock).

  python analyze.py calibrate RESULTS_DIR   -> writes gate + variant into lock.json (reads calib items only)
  python analyze.py evaluate  RESULTS_DIR   -> requires the lock; scores G1, G2, G3 on test; writes report json

Pre-registered decision rules implemented here (fixed before any model output was inspected):
  * object instance: per routed phrase, candidates from both views; a view "has" the object if its best
    crop-verify log-odds >= 0.  Present in both views -> fuse the two camera-1 positions (mean) and record
    their disagreement.  Present in neither -> take the global argmax (identity confidence stays low).
  * up vector: RANSAC plane on the camera-1 scene cloud, normal within 30 deg of camera-1 up (-y);
    fallback (0,-1,0) if < 5% inliers.
  * readout: frames.readout on the ROUTED frame type and phrases; nearest option for compass.
  * router "unknown" or a missing required phrase -> abstain (fallback).
  * gate: accept iff stability s4 >= t4 AND identity s1 >= t1, (t4, t1) from a fixed grid, maximizing
    calib accepted accuracy subject to coverage >= 50%; ties -> higher coverage -> lower thresholds.
  * lifting variant (dp | ph): higher calib geometric accuracy; tie -> dp (Idea 7 default).
"""
from __future__ import annotations

import hashlib
import json
import math
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "cohort"))
import frames as F  # noqa: E402
import router as RT  # noqa: E402

SELECTOR = None  # set below; identity.make_selector(...) replaces it for round 3
T4_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
T1_GRID = [-math.inf, -2.0, 0.0, 2.0, 4.0]
N_PERTURB = 50
PRESENT_LOGODDS = 0.0


def load(results_dir: Path, cohort: str = "cohort"):
    ev = pickle.loads((results_dir / "evidence.pkl").read_bytes())
    items = {json.loads(l)["id"]: json.loads(l) for l in (HERE / cohort / "items.jsonl").read_text().splitlines()}
    paras = [json.loads(l) for l in (HERE / "router_eval/paraphrases.jsonl").read_text().splitlines() if l.strip()]
    return ev, items, paras


# ----------------------------------------------------------------------------- geometry readout
def fit_up(cloud: np.ndarray, rng) -> tuple[np.ndarray, float]:
    cam_up = np.array([0.0, -1.0, 0.0])
    if len(cloud) < 100:
        return cam_up, 0.0
    scale = float(np.median(np.linalg.norm(cloud, axis=1)))
    tol = 0.015 * scale
    best_n, best_in = None, None
    for _ in range(400):
        p = cloud[rng.choice(len(cloud), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n / np.linalg.norm(n)
        if n @ cam_up < 0:
            n = -n
        if math.degrees(math.acos(np.clip(n @ cam_up, -1, 1))) > 30:
            continue
        inl = np.abs((cloud - p[0]) @ n) < tol
        if best_in is None or inl.sum() > best_in.sum():
            best_n, best_in = n, inl
    if best_in is None or best_in.mean() < 0.05:
        return cam_up, 0.0 if best_in is None else float(best_in.mean())
    q = cloud[best_in]
    _, _, vt = np.linalg.svd(q - q.mean(0))
    n = vt[-1]
    n = n if n @ cam_up > 0 else -n
    return n / np.linalg.norm(n), float(best_in.mean())


def select_object(cands: list[dict], variant: str, g: dict | None = None):
    """Return (position, info) for one role from its candidate list, or (None, info)."""
    good = [c for c in cands if c["lift"] is not None]
    if not good:
        return None, {"s1": -10.0, "views": [], "disagree": None, "pts": []}
    per_view = {}
    for c in good:
        if c["view"] not in per_view or c["logodds"] > per_view[c["view"]]["logodds"]:
            per_view[c["view"]] = c
    present = [c for c in per_view.values() if c["logodds"] >= PRESENT_LOGODDS]
    use = present if present else [max(per_view.values(), key=lambda c: c["logodds"])]
    reps = [np.asarray(c["lift"][f"rep_{variant}"], float) for c in use]
    pos = np.mean(reps, 0)
    dis = float(np.linalg.norm(reps[0] - reps[1])) if len(reps) == 2 else None
    return pos, {"s1": min(c["logodds"] for c in use), "views": [c["view"] for c in use], "disagree": dis,
                 "pts": [np.asarray(c["lift"][f"pts_{variant}"], float) for c in use],
                 "iqr": max(c["lift"]["iqr_rel"] for c in use)}


SELECTOR = select_object


def oracle_object(lf: dict, variant: str):
    if lf is None:
        return None, None
    return np.asarray(lf[f"rep_{variant}"], float), {"pts": [np.asarray(lf[f"pts_{variant}"], float)], "views": [lf["view"]]}


def route_ok(parsed: dict) -> bool:
    ft = parsed["frame_type"]
    if ft == "unknown" or not parsed.get("target") or not parsed.get("anchor"):
        return False
    if ft in ("cardinal", "observer") and not parsed.get("premise"):
        return False
    return not (ft == "ego" and parsed.get("ego_view") not in (1, 2))


def item_readout(it: dict, g: dict, parsed: dict, variant: str, arm: str, rng) -> dict:
    """arm: 'pred' (routed phrases, predicted masks) or 'oracle' (GT masks, GT frame spec)."""
    opts = it["options"]
    letters = sorted(opts)
    olist = [opts[k] for k in letters]
    if arm == "oracle":
        ft, ego_view = it["frame_type"], it["spec"]["ego_view"]
    else:
        if not route_ok(parsed):
            return {"abstain": "route", "letter": None}
        ft, ego_view = parsed["frame_type"], parsed.get("ego_view")
    roles = ["A", "B"] + (["C"] if ft in ("cardinal", "observer") else [])
    X, info = {}, {}
    for r in roles:
        if arm == "oracle":
            X[r], info[r] = oracle_object(g["oracle"].get(r), variant)
        else:
            X[r], info[r] = SELECTOR(g["cands"].get(r, []), variant, g)
        if X[r] is None:
            return {"abstain": f"no_{r}", "letter": None}
    cloud = np.concatenate([g["clouds"][1][variant], g["clouds"][2][variant]], 0).astype(float)
    up, s5 = fit_up(cloud, rng)
    R21, t21 = np.asarray(g["pose"]["R21"]), np.asarray(g["pose"]["t21"])
    fwd = np.array([0.0, 0.0, 1.0]) if ego_view in (None, 1) else R21.T @ np.array([0.0, 0.0, 1.0])
    ans = F.readout(ft, X["A"], X["B"], X.get("C"), fwd, up, olist)
    letter = letters[olist.index(ans)] if ans in olist else None
    # stability under perturbation
    c2 = -R21.T @ t21
    agree = 0
    for _ in range(N_PERTURB):
        Xp = {}
        for r in roles:
            reps = []
            for pts, view in zip(info[r]["pts"], info[r]["views"]):
                b = np.median(pts[rng.integers(0, len(pts), len(pts))], 0)
                if view == 2:
                    ax = rng.normal(size=3)
                    ax /= np.linalg.norm(ax)
                    ang = math.radians(rng.uniform(-1.5, 1.5))
                    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                    Rj = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
                    b = Rj @ (b - c2) + c2
                reps.append(b)
            Xp[r] = np.mean(reps, 0)
        ax = rng.normal(size=3)
        ax -= (ax @ up) * up
        ax /= np.linalg.norm(ax)
        ang = math.radians(rng.uniform(-3, 3))
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        upj = (np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K) @ up
        agree += int(F.readout(ft, Xp["A"], Xp["B"], Xp.get("C"), fwd, upj, olist) == ans)
    med = g["pose"]["med_depth1"]
    dis = [info[r].get("disagree") for r in roles if info[r].get("disagree") is not None]
    return {
        "abstain": None, "letter": letter, "answer": ans, "frame_type": ft,
        "s1": min(info[r].get("s1", 10.0) for r in roles) if arm == "pred" else None,
        "s2": g["pose"]["pose_diag"].get("reproj_inlier_frac"), "s3": max(info[r].get("iqr", 0) for r in roles) if arm == "pred" else None,
        "s4": agree / N_PERTURB, "s5": s5, "s6": (max(dis) / med) if dis else None,
        "views": {r: info[r]["views"] for r in roles},
    }


def build_rows(ev, items, paras, split: str, variant: str):
    rows = []
    for iid, it in items.items():
        if it["split"] != split or iid not in ev["ground"]:
            continue
        parsed = ev["router"][f"{iid}#1"]["parsed"]
        rng = np.random.default_rng(int(hashlib.sha256(iid.encode()).hexdigest()[:8], 16))
        pred = item_readout(it, ev["ground"][iid], parsed, variant, "pred", rng)
        orc = item_readout(it, ev["ground"][iid], parsed, variant, "oracle", rng)
        rows.append({
            "id": iid, "scene": it["source"]["scene"], "stratum": it["stratum"], "frame_type": it["frame_type"],
            "divergent": it["divergent"], "gold": it["gold_letter"], "pred": pred, "oracle": orc,
            "f1": ev["f1"][iid]["pred"], "f1p": ev["f1p"][iid]["pred"], "f2": ev["f2"][iid]["pred"],
        })
    return rows


def accept(r, t4, t1):
    p = r["pred"]
    return p["abstain"] is None and p["s4"] >= t4 and (p["s1"] if p["s1"] is not None else -1e9) >= t1


# ----------------------------------------------------------------------------- calibrate
def calibrate(results_dir: Path):
    lock_p = HERE / "lock.json"
    lock = json.loads(lock_p.read_text())
    if "gate" in lock:
        raise SystemExit("gate already locked; refusing to recalibrate")
    ev, items, paras = load(results_dir)
    var_acc = {}
    for variant in ("dp", "ph"):
        rows = build_rows(ev, items, paras, "calib", variant)
        var_acc[variant] = sum(r["pred"]["letter"] == r["gold"] for r in rows)
    variant = "ph" if var_acc["ph"] > var_acc["dp"] else "dp"
    rows = build_rows(ev, items, paras, "calib", variant)
    n = len(rows)
    best = None
    for t4 in T4_GRID:
        for t1 in T1_GRID:
            acc_rows = [r for r in rows if accept(r, t4, t1)]
            cov = len(acc_rows) / n
            if cov < 0.5:
                continue
            a = sum(r["pred"]["letter"] == r["gold"] for r in acc_rows) / len(acc_rows)
            key = (a, cov, -t4, -t1 if math.isfinite(t1) else 1e9)
            if best is None or key > best[0]:
                best = (key, t4, t1, a, cov)
    if best is None:  # no operating point reaches 50% coverage: accept everything routed
        best = ((0, 0, 0, 0), 0.0, -math.inf, float("nan"), float("nan"))
    lock["variant"] = variant
    lock["variant_calib_correct"] = var_acc
    lock["gate"] = {"t4": best[1], "t1": best[2] if math.isfinite(best[2]) else "-inf",
                    "calib_accepted_acc": best[3], "calib_coverage": best[4], "n_calib": n}
    lock["evidence_sha256"] = hashlib.sha256((results_dir / "evidence.pkl").read_bytes()).hexdigest()
    lock["gate_locked_before_test_scoring"] = True
    lock_p.write_text(json.dumps(lock, indent=1))
    print(json.dumps({k: lock[k] for k in ("variant", "variant_calib_correct", "gate")}, indent=1))


# ----------------------------------------------------------------------------- evaluate
def wilson(k, n):
    if n == 0:
        return [0.0, 0.0]
    p, z = k / n, 1.959964
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 3), round(c + h, 3)]


def cluster_boot_diff(rows, fa, fb, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for r in rows:
        by[r["scene"]].append(r)
    scenes = list(by)
    diffs = []
    for _ in range(B):
        samp = [r for s in rng.choice(scenes, len(scenes)) for r in by[s]]
        diffs.append(np.mean([fa(r) for r in samp]) - np.mean([fb(r) for r in samp]))
    return [round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3)]


def mcnemar_exact(rows, fa, fb):
    b = sum(fa(r) and not fb(r) for r in rows)
    c = sum(fb(r) and not fa(r) for r in rows)
    n = b + c
    if n == 0:
        return 1.0, b, c
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p), b, c


def score_router(ev, paras):
    excl = set(json.loads((HERE / "router_eval/scoring_notes.json").read_text())["excluded_from_scoring"])
    specs = {json.loads(l)["item"]: json.loads(l) for l in (HERE / "router_eval/specs.jsonl").read_text().splitlines()}
    res = {"llm": Counter(), "rule": Counter()}
    rows = []
    for p in paras:
        if p["item"] in excl:
            continue
        key = f"{p['item']}#{p['k']}"
        if key not in ev["router"]:
            continue
        if p["item"].startswith("under-"):
            gold = {"frame_type": "unknown", "ego_view": None, "target": None, "anchor": None, "premise": None}
        else:
            s = specs[p["item"]]
            gold = {"frame_type": s["frame_type"], "ego_view": s["ego_view"], **p["surface"]}
        for name, pred in (("llm", ev["router"][key]["parsed"]), ("rule", RT.rule_route(p["question"]))):
            m = RT.slots_match(pred, gold)
            grp = "under" if gold["frame_type"] == "unknown" else "spec"
            res[name][f"{grp}_n"] += 1
            res[name][f"{grp}_tuple"] += int(m["tuple"])
            res[name][f"{grp}_frame"] += int(m["frame_type"])
            if name == "llm":
                rows.append({"key": key, "gold": gold, "pred": pred, "match": m})
    out = {}
    for name, c in res.items():
        out[name] = {
            "tuple": f"{c['spec_tuple']}/{c['spec_n']}", "tuple_wilson": wilson(c["spec_tuple"], c["spec_n"]),
            "frame": f"{c['spec_frame']}/{c['spec_n']}", "under_flagged": f"{c['under_tuple']}/{c['under_n']}",
            "tuple_rate": c["spec_tuple"] / max(1, c["spec_n"]), "frame_rate": c["spec_frame"] / max(1, c["spec_n"]),
            "under_rate": c["under_tuple"] / max(1, c["under_n"]),
        }
    out["G1_pass"] = bool(out["llm"]["tuple_rate"] >= 0.90 and out["llm"]["tuple_wilson"][0] >= 0.80
                          and out["llm"]["frame_rate"] >= 0.95 and out["llm"]["under_rate"] >= 0.75)
    return out, rows


def evaluate(results_dir: Path, retest: bool = False):
    lock = json.loads((HERE / "lock.json").read_text())
    if "gate" not in lock:
        raise SystemExit("run calibrate first")
    ev, items, paras = load(results_dir, "cohort_v2" if retest else "cohort")
    if not retest:
        assert hashlib.sha256((results_dir / "evidence.pkl").read_bytes()).hexdigest() == lock["evidence_sha256"]
    variant = lock["variant"]
    t4 = lock["gate"]["t4"]
    t1 = -math.inf if lock["gate"]["t1"] == "-inf" else lock["gate"]["t1"]
    g1, router_rows = ({"note": "scored separately by score_router.py"}, []) if retest else score_router(ev, paras)
    rows = build_rows(ev, items, paras, "test", variant)
    cross = [r for r in rows if r["stratum"] == "cross"]
    C = lambda key: (lambda r: r[key] == r["gold"])  # noqa: E731
    geo = lambda r: r["pred"]["letter"] == r["gold"]  # noqa: E731
    orc = lambda r: r["oracle"]["letter"] == r["gold"]  # noqa: E731

    def acc(rs, f):
        k = sum(bool(f(r)) for r in rs)
        return {"k": k, "n": len(rs), "acc": round(k / max(1, len(rs)), 3), "wilson": wilson(k, len(rs))}

    rep = {"lock": {k: lock[k] for k in ("variant", "gate")}, "G1_router": g1}
    strata = {"cross": cross, "covis": [r for r in rows if r["stratum"] == "covis"], "all_test": rows,
              "cross_divergent": [r for r in cross if r["divergent"]], "cross_nondivergent": [r for r in cross if not r["divergent"]]}
    for ft in ("ego", "cardinal", "observer"):
        strata[f"cross_{ft}"] = [r for r in cross if r["frame_type"] == ft]
    if retest:  # sensitivity: scenes never in the pilot's test split
        old_test = {json.loads(l)["source"]["scene"] for l in (HERE / "cohort/items.jsonl").read_text().splitlines() if json.loads(l)["split"] == "test"}
        strata["cross_fresh_scenes"] = [r for r in cross if r["scene"] not in old_test]
        strata["all_fresh_scenes"] = [r for r in rows if r["scene"] not in old_test]
    rep["accuracy"] = {s: {"grounded": acc(rs, geo), "oracle_mask": acc(rs, orc), "F1_raw": acc(rs, C("f1")),
                           "F1p_pose_text": acc(rs, C("f1p")), "F2_act8": acc(rs, C("f2"))} for s, rs in strata.items()}
    best_fb = "f1" if acc(cross, C("f1"))["k"] >= acc(cross, C("f2"))["k"] else "f2"
    p, b, c = mcnemar_exact(cross, geo, C(best_fb))
    g2 = {"best_fallback": best_fb, "grounded_acc": acc(cross, geo)["acc"], "fallback_acc": acc(cross, C(best_fb))["acc"],
          "diff_ci95_scene_cluster": cluster_boot_diff(cross, geo, C(best_fb)), "mcnemar_p": round(p, 4), "b_c": [b, c]}
    g2["G2_pass"] = bool(g2["grounded_acc"] >= 0.65 and g2["grounded_acc"] - g2["fallback_acc"] >= 0.20 and g2["diff_ci95_scene_cluster"][0] > 0)
    rep["G2_grounding"] = g2
    # G3 on all test items (cross + covis), both fallbacks
    g3 = {}
    for fb in ("f1", "f2"):
        acc_set = [r for r in rows if accept(r, t4, t1)]
        rej = [r for r in rows if not accept(r, t4, t1)]
        hyb = lambda r: (geo(r) if accept(r, t4, t1) else C(fb)(r))  # noqa: E731
        cov = len(acc_set) / len(rows)
        sel_acc = acc(acc_set, geo)["acc"] if acc_set else float("nan")
        # coverage-matched random gate over routed items
        rng = np.random.default_rng(1)
        rand = []
        for _ in range(10000):
            idx = rng.choice(len(rows), len(acc_set), replace=False)
            rand.append(np.mean([geo(rows[i]) for i in idx]) if len(idx) else 0)
        g3[fb] = {
            "coverage": round(cov, 3), "accepted_acc": round(sel_acc, 3), "n_accepted": len(acc_set),
            "hybrid": acc(rows, hyb), "pure_grounded": acc(rows, geo), "pure_fallback": acc(rows, C(fb)),
            "rejected_grounded_acc": acc(rej, geo)["acc"] if rej else None, "rejected_fallback_acc": acc(rej, C(fb))["acc"] if rej else None,
            "random_gate_p95_acc": round(float(np.percentile(rand, 95)), 3),
        }
        h, pg, pf = g3[fb]["hybrid"]["acc"], g3[fb]["pure_grounded"]["acc"], g3[fb]["pure_fallback"]["acc"]
        g3[fb]["G3_pass"] = bool(h >= pg and h >= pf + 0.15 and sel_acc >= 0.85 and cov >= 0.40 and sel_acc > g3[fb]["random_gate_p95_acc"])
    # risk-coverage curve on stability alone (diagnostic)
    routed = [r for r in rows if r["pred"]["abstain"] is None]
    curve = []
    for th in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        a = [r for r in routed if r["pred"]["s4"] >= th]
        curve.append({"t4": th, "coverage": round(len(a) / len(rows), 3), "acc": round(np.mean([geo(r) for r in a]), 3) if a else None})
    g3["stability_risk_coverage"] = curve
    rep["G3_abstention"] = g3
    rep["abstain_reasons"] = dict(Counter(r["pred"]["abstain"] or "routed" for r in rows))
    rep["per_item"] = [{k: (v if k not in ("pred", "oracle") else {kk: vv for kk, vv in v.items() if kk != "views"}) for k, v in r.items()} for r in rows]
    rep["router_rows"] = router_rows
    out = results_dir / "report.json"
    out.write_text(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    summary = {k: rep[k] for k in ("lock", "G2_grounding")}
    summary["G1"] = {k: v for k, v in g1.items()}
    summary["G3"] = {fb: {k: v for k, v in g3[fb].items()} for fb in ("f1", "f2")}
    summary["acc_cross"] = rep["accuracy"]["cross"]
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    if sys.argv[1] == "retest":
        evaluate(Path(sys.argv[2]), retest=True)
    else:
        {"calibrate": calibrate, "evaluate": evaluate}[sys.argv[1]](Path(sys.argv[2]))
