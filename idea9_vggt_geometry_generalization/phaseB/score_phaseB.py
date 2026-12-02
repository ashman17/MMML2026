"""Phase B offline scoring (CPU). Arm geometry is copied verbatim from joint_dev.py (frozen hash in PLAN.md);
`--check-dev` proves the copy reproduces joint_dev_rows.json on the 48 dev scenes before any Phase B scoring.

Usage: python -B phaseB/score_phaseB.py --check-dev
       python -B phaseB/score_phaseB.py            # scores runs/r128 and runs/r256
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
IDEA9 = HERE.parent
ROOT = IDEA9.parent
MB = ROOT / "idea8_vggt_motion_bias"
C_FIT = json.loads((MB / "results/focal_calibration.json").read_text())["factor"]
EPS = 0.05
K_TRUE = np.array([[1.09375 * 518, 0, 259], [0, 1.09375 * 518, 259], [0, 0, 1.0]])


# ---------------- verbatim from joint_dev.py ----------------
def rays(K, yx, fscale):
    fx, fy = K[0, 0] * fscale, K[1, 1] * fscale
    return np.column_stack(((yx[:, 1] - K[0, 2]) / fx, (yx[:, 0] - K[1, 2]) / fy, np.ones(len(yx))))


def endpoints(case, fscale=1.0, depth_key="joint", K_override=None):
    out = []
    for k, key in enumerate(("first", "second")):
        yx = case[key].astype(int)
        K = case["K"][k] if K_override is None else K_override
        if not len(yx):
            return None
        r = rays(K, yx, fscale)
        z = case[depth_key][k][yx[:, 0], yx[:, 1]].astype(float)
        out.append((np.median(r, 0), float(np.median(z))))
    (r1, z1), (r2, z2) = out
    s = 5.0 / float(case["med_z"])
    return r1, z1 * s, r2, z2 * s / float(case["alpha"])


def lift_dx(ep, cam, mode, anchor="z1"):
    r1, z1, r2, z2 = ep
    R, t = np.asarray(cam["R_21"]), np.asarray(cam["t_21"])
    P1 = z1 * r1
    P2 = (z2 * r2 - t) @ R
    if mode == "full":
        return float(P2[0] - P1[0]), P1, P2
    Za = z1 if anchor == "z1" else 0.5 * (z1 + P2[2])
    o, d = -t @ R, r2 @ R
    if d[2] <= 0.25:
        return None, P1, P2
    s = (Za - o[2]) / d[2]
    if s <= 0:
        return None, P1, P2
    Q2 = o + s * d
    return float(Q2[0] - Za * r1[0]), P1, P2
# -------------------------------------------------------------


def direction(dx, eps=EPS):
    return "still" if abs(dx) <= eps else ("right" if dx > 0 else "left")


def fixed_delta(points, camera):
    R, t = np.asarray(camera["R_21"]), np.asarray(camera["t_21"])
    return float(((points[1] - t) @ R - points[0])[0])


def arm_values(case, pred):
    """The frozen arms of PLAN.md (P, S1, S2, S3, B) plus oracle/pred variants and the 2D control."""
    cam = pred["camera"]
    v2 = fixed_delta(np.asarray(pred["object"]["xyz_camera"]), cam)
    du = float(pred["object"]["uv"][1][0] - pred["object"]["uv"][0][0])
    vals = dict(v2=v2, image_du=du)
    ep_p, ep_c, ep_t = endpoints(case, 1.0), endpoints(case, C_FIT), endpoints(case, K_override=K_TRUE)
    names = ["full_pred", "full_cal", "fixzbar_pred", "fixzbar_cal", "fixzbar_trueK",
             "cent_fixzbar_pred", "cent_fixzbar_cal", "cent_fixzbar_trueK"]
    if ep_p is None:
        vals.update({n: v2 for n in names})
        return vals

    def get(ep, mode, anchor="z1"):
        dx, *_ = lift_dx(ep, cam, mode, anchor)
        return v2 if dx is None else dx
    vals["full_pred"] = get(ep_p, "full")
    vals["full_cal"] = get(ep_c, "full")
    vals["fixzbar_pred"] = get(ep_p, "fixed", "zbar")
    vals["fixzbar_cal"] = get(ep_c, "fixed", "zbar")
    vals["fixzbar_trueK"] = get(ep_t, "fixed", "zbar")

    def cent_ep(fscale, K_override=None):
        out = []
        for k, ((u, v), rect) in enumerate(zip(pred["object"]["uv"], case["rects"])):
            K = case["K"][k] if K_override is None else K_override
            x = rect[0] + u * (rect[2] - rect[0]) - .5
            y = rect[1] + v * (rect[3] - rect[1]) - .5
            out.append(rays(K, np.array([[y, x]]), fscale)[0])
        return out
    for tag, fs, Ko, ep in (("pred", 1.0, None, ep_p), ("cal", C_FIT, None, ep_c), ("trueK", 1.0, K_TRUE, ep_t)):
        c1, c2 = cent_ep(fs, Ko)
        vals[f"cent_fixzbar_{tag}"] = get((c1, ep[1], c2, ep[3]), "fixed", "zbar")
    return vals


def load(run_dir):
    preds = {}
    reports = sorted(run_dir.glob("batch-*.json"))
    for p in reports:
        preds.update(json.loads(p.read_text())["predictions"])
    cases = {}
    for rid in preds:
        with np.load(run_dir / f"{rid}.npz") as z:
            cases[rid] = {k: z[k] for k in z.files}
    return preds, cases, [json.loads(p.read_text()) for p in reports]


def check_dev():
    """The copied arms must reproduce joint_dev_rows.json exactly on the dev cohort."""
    ref = json.loads((IDEA9 / "results/joint_dev_rows.json").read_text())
    preds, cases, _ = load(MB / "runs/diagnosis")
    worst = 0.0
    for rid, pred in preds.items():
        vals = arm_values(cases[rid], pred)
        for a in ("v2", "full_cal", "fixzbar_cal", "fixzbar_pred", "cent_fixzbar_pred", "cent_fixzbar_cal", "cent_fixzbar_trueK"):
            worst = max(worst, abs(vals[a] - ref[rid][a]))
    print(f"dev replay: {len(preds)} scenes, max |diff| vs joint_dev_rows = {worst:.2e}")
    assert worst < 1e-9
    return worst


ARMS = {"P": "cent_fixzbar_cal", "S1": "fixzbar_cal", "S2": "full_cal", "S3": "cent_fixzbar_pred", "B": "v2"}
EXTRA = ("full_pred", "fixzbar_pred", "fixzbar_trueK", "cent_fixzbar_trueK")


def answers(rows, key):
    if key == "C":
        return {r["id"]: direction(r["vals"]["image_du"], 0.02) for r in rows}
    return {r["id"]: direction(r["vals"][key]) for r in rows}


def summarize(rows, key, base="v2"):
    pr, bs = answers(rows, key), answers(rows, base)
    mov = [r for r in rows if r["gold_scene"] != "still"]
    st = [r for r in rows if r["gold_scene"] == "still"]
    sgn = (lambda r: r["vals"]["image_du"] if key == "C" else r["vals"][key])
    return dict(
        n=len(rows), scene=sum(pr[r["id"]] == r["gold_scene"] for r in rows),
        false_still=sum(pr[r["id"]] == "still" for r in mov), movers=len(mov),
        still_right=sum(pr[r["id"]] == "still" for r in st), stills=len(st),
        wrong_sign=sum(sgn(r) * r["truth"] < 0 for r in mov),
        new_wrong_sign=sorted(r["id"] for r in mov if r["vals"][base] * r["truth"] >= 0 and sgn(r) * r["truth"] < 0),
        wins=sum(bs[r["id"]] != r["gold_scene"] and pr[r["id"]] == r["gold_scene"] for r in rows),
        losses=sum(bs[r["id"]] == r["gold_scene"] and pr[r["id"]] != r["gold_scene"] for r in rows),
    )


def gates(rows, key, base="v2"):
    A, B = summarize(rows, key, base), summarize(rows, base, base)
    p = binomtest(A["wins"], A["wins"] + A["losses"], 0.5).pvalue if A["wins"] + A["losses"] else 1.0
    div = [r for r in rows if r["divergent"]]
    acc = lambda k: (sum(answers(div, k)[r["id"]] == r["gold_scene"] for r in div) / len(div)) if div else float("nan")
    g = dict(
        G1=dict(delta=A["scene"] - B["scene"], wins=A["wins"], losses=A["losses"], mcnemar_p=p,
                pass_=bool(A["scene"] - B["scene"] >= 6 and p < 0.05)),
        G2=dict(new_wrong=len(A["new_wrong_sign"]), wrong=A["wrong_sign"], base_wrong=B["wrong_sign"],
                pass_=len(A["new_wrong_sign"]) <= 2 and A["wrong_sign"] <= B["wrong_sign"]),
        G3=dict(still=A["still_right"], base_still=B["still_right"], pass_=A["still_right"] >= B["still_right"] - 1),
        G4=dict(n=len(div), arm=acc(key), base=acc(base), C=acc("C"),
                pass_=bool(div) and acc(key) - acc("C") >= 0.25 and acc(key) >= acc(base)),
    )
    g["all_pass"] = all(v["pass_"] for v in g.values() if isinstance(v, dict))
    return g


def build_rows(res):
    man = [json.loads(l) for l in (HERE / f"cohort/pairs_{res}.jsonl").read_text().splitlines() if l]
    lock = json.loads((HERE / "cohort/freeze.json").read_text())
    preds, cases, reports = load(HERE / f"runs/r{res}")
    assert set(preds) == {r["id"] for r in man} and len(man) == 96
    assert all(rep["manifest"] == lock[f"pairs_{res}"] for rep in reports)
    rows = []
    for r in man:
        truth = fixed_delta(np.asarray(r["object"]["xyz_camera"]), r["camera"])
        case, pred = cases[r["id"]], preds[r["id"]]
        fx = [float(K[0, 0]) for K in case["K"]]
        rows.append(dict(id=r["id"], gold_scene=r["gold"]["scene"], gold_image=r["gold"]["image"], truth=truth,
                         static=not r["verification"]["camera_moving"], divergent=r["gold"]["scene"] != r["gold"]["image"],
                         band=r["verification"]["band"], lift=pred["diagnostics"]["lift_source"],
                         fx_ratio=[f / K_TRUE[0, 0] for f in fx], vals=arm_values(case, pred)))
    return rows, reports


def main():
    check_dev()
    if "--check-dev" in sys.argv:
        return
    out = {"plan_sha256": hashlib.sha256((IDEA9 / "PLAN.md").read_bytes()).hexdigest(), "res": {}}
    all_rows = {}
    for res in (128, 256):
        rows, reports = build_rows(res)
        all_rows[res] = rows
        strata = {"all": rows, "static": [r for r in rows if r["static"]], "moving": [r for r in rows if not r["static"]],
                  "divergent": [r for r in rows if r["divergent"]], "non_divergent": [r for r in rows if not r["divergent"]]}
        for b in ("still", "small", "moderate", "large"):
            strata[f"band_{b}"] = [r for r in rows if r["band"] == b]
        R = dict(worker_seconds=sum(rep["worker_seconds"] for rep in reports),
                 request_seconds=sum(rep["request_seconds"] for rep in reports),
                 app_ids=sorted({rep["app_id"] for rep in reports}),
                 fx_ratio_median=float(np.median([f for r in rows for f in r["fx_ratio"]])),
                 fx_ratio_iqr=[float(np.percentile([f for r in rows for f in r["fx_ratio"]], q)) for q in (25, 75)],
                 arms={}, gates={})
        for name, key in [*ARMS.items(), *[(e, e) for e in EXTRA], ("C", "C")]:
            R["arms"][name] = {s: summarize(v, key) for s, v in strata.items() if v}
        R["gates"]["P_vs_B"] = gates(rows, ARMS["P"])
        R["gates"]["S3_vs_B"] = gates(rows, ARMS["S3"])
        out["res"][res] = R
    p128 = summarize(all_rows[128], ARMS["P"])["scene"]
    s256 = summarize(all_rows[256], ARMS["S3"])["scene"]
    out["prediction_S3at256_within4_of_Pat128"] = dict(P128=p128, S3_256=s256, holds=abs(s256 - p128) <= 4)
    (IDEA9 / "results/phaseB_summary.json").write_text(json.dumps(out, indent=1, default=float))
    (IDEA9 / "results/phaseB_rows.json").write_text(json.dumps({res: rows for res, rows in all_rows.items()}, indent=1, default=float))

    for res, R in out["res"].items():
        print(f"\n=== {res}px  fx ratio {R['fx_ratio_median']:.2f}  worker {R['worker_seconds']:.0f}s")
        print(f"{'arm':20s} {'scene':>6s} {'fStill':>7s} {'stillOK':>7s} {'wrong':>5s} {'newW':>4s} {'W/L':>6s} | {'static':>6s} {'moving':>6s} {'diverg':>6s}")
        for name, s in R["arms"].items():
            A = s["all"]
            print(f"{name:20s} {A['scene']:>3d}/96 {A['false_still']:>3d}/{A['movers']} {A['still_right']:>3d}/{A['stills']} "
                  f"{A['wrong_sign']:>5d} {len(A['new_wrong_sign']):>4d} {A['wins']:>2d}/{A['losses']:<3d} | "
                  f"{s['static']['scene']:>3d}/{s['static']['n']} {s['moving']['scene']:>3d}/{s['moving']['n']} "
                  f"{s['divergent']['scene']:>3d}/{s['divergent']['n']}")
        for g, v in R["gates"].items():
            print(g, json.dumps(v, default=float))
    print(json.dumps(out["prediction_S3at256_within4_of_Pat128"]))


if __name__ == "__main__":
    main()
