"""Offline scoring of the P4 sweep (PLAN.md §4-§6). No model is run here.

  python -I idea10_vggt_input_hygiene/src/score_sweep.py dev_smoke|dev_full|test_full [--select]

Writes results/rows_<tag>.json (one row per view set x arm x pair) and results/summary_<tag>.json.
--select (dev_full only) applies the pre-registered selection rule and prints the rule to lock.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P4 = HERE.parent
ROOT = P4.parent
sys.path.insert(0, str(HERE))
import p4common as C  # noqa: E402

STRATA = ("arkit-portrait", "arkit-landscape", "re10k")       # gated strata (real, mixed aspect)
FM_THR = 0.05
YAW_MIN, COMP_MIN = 5.0, 0.3
B = 5000


# ------------------------------------------------------------------ ground truth
def gt_sets():
    gt = {}
    for q in json.loads((P4 / "data" / "arkit" / "sets_used.json").read_text()):
        rec = json.loads((P4 / "data" / "arkit" / "sets" / q["video_id"] / "set.json").read_text())
        gt[rec["id"]] = dict(domain="arkit", stratum=f"arkit-{rec['orient']}", unit=rec["visit_id"], split=rec["split"],
                             K=[np.asarray(v["K"]) for v in rec["views"]],
                             cams=[(np.asarray(v["R_c2w"]), np.asarray(v["centre"])) for v in rec["views"]])
    re = json.loads((P4 / "data" / "re10k" / "sets.json").read_text())
    for s in re["sets"]:
        from PIL import Image
        W, H = Image.open(P4 / "data" / "re10k" / "frames" / f"{s['id']}_0.jpg").size
        Ks, cams = [], []
        for c in s["cams"]:
            fx, fy, cx, cy = c[:4]
            Ks.append(np.array([[fx * W, 0, cx * W - 0.5], [0, fy * H, cy * H - 0.5], [0, 0, 1.0]]))
            E = np.asarray(c[6:18]).reshape(3, 4)
            R = E[:, :3].T
            cams.append((R, -R @ E[:, 3]))
        gt[s["id"]] = dict(domain="re10k", stratum="re10k", unit=s["id"], split=s["split"], K=Ks, cams=cams)
    for p in json.loads((P4 / "data" / "hypersim" / "pairs.json").read_text())["pairs"]:
        K = np.asarray(p["K"], float)
        R21, t21 = np.asarray(p["R_21"], float), np.asarray(p["t_21"], float)
        # express as (R c2w, centre) with camera 1 = world
        cams = [(np.eye(3), np.zeros(3)), (R21.T, -R21.T @ t21)]
        gt[p["id"]] = dict(domain="hypersim", stratum="hypersim", unit=p["scene"], split=p["split"], K=[K, K], cams=cams)
    return gt


# ------------------------------------------------------------------ rows
def rows_for(rec, g):
    w, h = rec["src_size"]
    out = []
    for arm, a in rec["arms"].items():
        geom, rest = arm.split("@")
        L, vm = rest.split("|")
        tf = C.transform(geom, int(L), w, h)
        assert (tf["W"], tf["H"]) == (a["W"], a["H"])
        for run in a["runs"]:
            idx = run["views"]
            for jj, k in enumerate(idx[1:], start=1):
                Rp, tp = C.rel_from_ext(run["ext"], 0, jj)
                Rg, tg = C.rel_from_c2w(*g["cams"][0], *g["cams"][k])
                Kp1, Kp2 = np.asarray(run["K"][0]), np.asarray(run["K"][jj])
                Kg1, Kg2 = C.map_K(g["K"][0], tf), C.map_K(g["K"][k], tf)
                lf = [0.5 * (math.log(Kp[0, 0] / Kg[0, 0]) + math.log(Kp[1, 1] / Kg[1, 1])) for Kp, Kg in ((Kp1, Kg1), (Kp2, Kg2))]
                sp, sg = C.pose_summary(Rp, tp), C.pose_summary(Rg, tg)
                signs = {}
                if abs(sg["yaw_deg"]) >= YAW_MIN:
                    signs["yaw"] = int(np.sign(sp["yaw_deg"]) == np.sign(sg["yaw_deg"]))
                for comp in ("right", "forward"):
                    if abs(sg[comp]) >= COMP_MIN * sg["dist"]:
                        signs[comp] = int(np.sign(sp[comp]) == np.sign(sg[comp]))
                pr = run["pairs"][str(k)]
                s = 5.0 / pr["med_z"]
                dxs = [C.lift_dx(Kp1, Kp2, Rp, tp, p[0], p[1], p[2], p[3], p[4], p[5], s) for p in pr["patches"]]
                out.append(dict(id=rec["id"], unit=g["unit"], domain=g["domain"], stratum=g["stratum"], split=g["split"],
                                arm=arm, geom=geom, L=int(L), views=vm, k=k,
                                gt_rot=C.rot_err_deg(np.eye(3), Rg), gt_dist=float(np.linalg.norm(tg)),
                                rot_err=C.rot_err_deg(Rp, Rg),
                                tdir_err=C.angle_deg(C.centre_in_first(Rp, tp), C.centre_in_first(Rg, tg)),
                                logf=float(np.mean(lf)), signs=signs,
                                fm=[int(abs(d) > FM_THR) for d in dxs], dx=[round(d, 5) for d in dxs]))
    return out


# ------------------------------------------------------------------ summaries
def stat_fns():
    return {
        "rot_med": lambda R: float(np.median([r["rot_err"] for r in R])),
        "tdir_med": lambda R: float(np.nanmedian([r["tdir_err"] for r in R])),
        "abslogf_med": lambda R: float(np.median([abs(r["logf"]) for r in R])),
        "f_ratio_med": lambda R: float(np.exp(np.median([r["logf"] for r in R]))),
        "fm_rate": lambda R: float(np.mean([x for r in R for x in r["fm"]])) if any(r["fm"] for r in R) else float("nan"),
        "hint_acc": lambda R: float(np.mean([v for r in R for v in r["signs"].values()])) if any(r["signs"] for r in R) else float("nan"),
    }


def strat_mean(rows, fn):
    """Mean over the three gated strata of a per-stratum statistic (equal weight per aspect class)."""
    vals = [fn([r for r in rows if r["stratum"] == s]) for s in STRATA if any(r["stratum"] == s for r in rows)]
    return float(np.mean(vals)) if vals else float("nan")


def cluster_boot(rows_by_unit, units, fn, rng, n=B):
    out = []
    for _ in range(n):
        pick = rng.choice(len(units), len(units), replace=True)
        R = [r for i in pick for r in rows_by_unit[units[i]]]
        out.append(fn(R))
    return out


def summarize(rows, rng):
    arms = sorted({r["arm"] for r in rows})
    S = stat_fns()
    gated = [r for r in rows if r["stratum"] in STRATA]
    summ = {}
    for arm in arms:
        R = [r for r in gated if r["arm"] == arm]
        e = dict(n_pairs=len(R), n_sets=len({r["id"] for r in R}), n_patches=sum(len(r["fm"]) for r in R),
                 strat_mean={k: strat_mean(R, f) for k, f in S.items()},
                 by_stratum={s: dict(n_pairs=sum(r["stratum"] == s for r in R),
                                     **{k: f([r for r in R if r["stratum"] == s]) for k, f in S.items()
                                        if any(r["stratum"] == s for r in R)}) for s in STRATA})
        H = [r for r in rows if r["arm"] == arm and r["stratum"] == "hypersim"]
        if H:
            e["hypersim"] = dict(n_pairs=len(H), **{k: f(H) for k, f in S.items()})
        summ[arm] = e
    return summ


def ratio_ci(rows, arm_a, arm_b, key, rng):
    """Scene-cluster bootstrap of strat_mean(stat, arm_a) / strat_mean(stat, arm_b) on the gated strata."""
    fn = stat_fns()[key]
    gated = [r for r in rows if r["stratum"] in STRATA and r["arm"] in (arm_a, arm_b)]
    by_unit = {}
    for r in gated:
        by_unit.setdefault(r["unit"], []).append(r)
    units = sorted(by_unit)

    def f(R):
        a = strat_mean([r for r in R if r["arm"] == arm_a], fn)
        b = strat_mean([r for r in R if r["arm"] == arm_b], fn)
        return a / b if b > 0 else float("nan")
    point = f(gated)
    bs = np.array(cluster_boot(by_unit, units, f, rng))
    return dict(point=point, ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))], n_units=len(units))


def diff_ci(rows, arm_a, arm_b, key, rng):
    fn = stat_fns()[key]
    gated = [r for r in rows if r["stratum"] in STRATA and r["arm"] in (arm_a, arm_b)]
    by_unit = {}
    for r in gated:
        by_unit.setdefault(r["unit"], []).append(r)
    units = sorted(by_unit)

    def f(R):
        return strat_mean([r for r in R if r["arm"] == arm_a], fn) - strat_mean([r for r in R if r["arm"] == arm_b], fn)
    bs = np.array(cluster_boot(by_unit, units, f, rng))
    return dict(point=f(gated), ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))], n_units=len(units))


def select_rule(summ):
    """PLAN.md §5: argmin of stratum-mean median rotation error over the nine 2-view arms; near-ties (within 3%)
    broken by stratum-mean median translation-direction error."""
    two = {a: s for a, s in summ.items() if a.endswith("|2")}
    best = min(two, key=lambda a: two[a]["strat_mean"]["rot_med"])
    near = [a for a in two if two[a]["strat_mean"]["rot_med"] <= 1.03 * two[best]["strat_mean"]["rot_med"]]
    pick = min(near, key=lambda a: (two[a]["strat_mean"]["tdir_med"], two[a]["strat_mean"]["rot_med"]))
    return dict(argmin=best, near_ties=sorted(near), locked_rule=pick)


def main():
    tag = sys.argv[1]
    data = json.loads((P4 / "results" / f"sweep_{tag}.json").read_text())
    gt = gt_sets()
    rows = [r for rec in data["results"] for r in rows_for(rec, gt[rec["id"]])]
    (P4 / "results" / f"rows_{tag}.json").write_text(json.dumps(rows))
    rng = np.random.default_rng(0)
    summ = summarize(rows, rng)
    cur = C.arm_key(*C.CURRENT, "2")
    out = dict(tag=tag, n_rows=len(rows), current_arm=cur, arms=summ)
    if "--select" in sys.argv:
        out["selection"] = select_rule(summ)
    lock = json.loads((P4 / "lock.json").read_text()) if (P4 / "lock.json").exists() else {}
    rule = lock.get("locked_rule") or out.get("selection", {}).get("locked_rule")
    if rule and rule in summ:
        out["vs_current"] = {k: ratio_ci(rows, rule, cur, k, rng) for k in ("rot_med", "tdir_med", "abslogf_med")}
        out["vs_current"]["fm_rate_diff"] = diff_ci(rows, rule, cur, "fm_rate", rng)
        out["vs_current"]["hint_acc_diff"] = diff_ci(rows, rule, cur, "hint_acc", rng)
        nrule = rule.replace("|2", "|N")
        if nrule in summ:
            out["nview_vs_2view"] = {k: ratio_ci(rows, nrule, rule, k, rng) for k in ("rot_med", "tdir_med")}
            # like-for-like: the same pairs read from the 2-view and N-view runs
    (P4 / "results" / f"summary_{tag}.json").write_text(json.dumps(out, indent=1))
    print(f"{'arm':18s} {'pairs':>5s} {'rot':>6s} {'tdir':>6s} {'f':>5s} {'|logf|':>6s} {'FM':>5s} {'hint':>5s} | "
          + " ".join(f"{s[:14]:>14s}" for s in STRATA))
    for arm, e in sorted(summ.items(), key=lambda kv: kv[1]["strat_mean"]["rot_med"]):
        m = e["strat_mean"]
        print(f"{arm:18s} {e['n_pairs']:5d} {m['rot_med']:6.2f} {m['tdir_med']:6.2f} {m['f_ratio_med']:5.2f} {m['abslogf_med']:6.3f} "
              f"{m['fm_rate']:5.3f} {m['hint_acc']:5.3f} | "
              + " ".join(f"{e['by_stratum'][s].get('rot_med', float('nan')):14.2f}" for s in STRATA))
    for k in ("selection", "vs_current", "nview_vs_2view"):
        if k in out:
            print(k, json.dumps(out[k]))


if __name__ == "__main__":
    main()
