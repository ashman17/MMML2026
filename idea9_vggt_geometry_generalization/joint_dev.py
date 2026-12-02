"""DEV ONLY: Fixed-depth x Focal-calibration interaction on the Idea 8 MOVi diagnosis cohort (48 scenes).

Everything here reads saved VGGT outputs (runs/diagnosis/*.npz + batch JSON) and the Idea 8 dev
truth rows. It never reads runs/holdout. Nothing in idea8_* is written (run with python -B).

Geometry. For each view k, pooled endpoint = (median ray x/z, median ray y/z, median depth z) over v2's
exact lifting samples. View 2 is mapped into camera 1 with v2's pose (R_21, t_21), then:
  full   : P2' = (z2 * ray2 - t) @ R,  P1 = z1 * ray1                  (pooled-ray analogue of v2)
  fixed  : intersect the view-2 ray (origin -t@R, dir ray2@R) with the plane Z = Z_anchor;
           P1 = Z_anchor * ray1.  Z_anchor in {z1, zbar=(z1+z2')/2}.
For a static camera `fixed/zbar` == the angular term  zbar * d(X/Z)  of
  dX = zbar d(X/Z) + mean(X/Z) dZ ,
i.e. it drops the per-object depth-jitter term entirely.
Focal calibration rescales fx (and fy) by c = 0.4586 (Idea 8 fit on 12 disjoint static MOVi-D pairs).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MB = ROOT / "idea8_vggt_motion_bias"
C_FIT = json.loads((MB / "results/focal_calibration.json").read_text())["factor"]
EPS = 0.05

rows = {r["id"]: r for r in json.loads((MB / "results/diagnosis_corrections_rows.json").read_text())}
preds = {}
for p in sorted((MB / "runs/diagnosis").glob("batch-*.json")):
    preds.update(json.loads(p.read_text())["predictions"])
assert set(rows) == set(preds) and len(rows) == 48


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


def decompose(P1, P2):
    zbar = 0.5 * (P1[2] + P2[2])
    a = zbar * (P2[0] / P2[2] - P1[0] / P1[2])
    b = 0.5 * (P1[0] / P1[2] + P2[0] / P2[2]) * (P2[2] - P1[2])
    return a, b


def direction(dx):
    return "still" if abs(dx) <= EPS else ("right" if dx > 0 else "left")


def score(vals, ids=None):
    ids = ids or list(rows)
    R = [rows[i] for i in ids]
    mov = [r for r in R if r["gold_scene"] != "still"]
    st = [r for r in R if r["gold_scene"] == "still"]
    pr = {r["id"]: direction(vals[r["id"]]) for r in R}
    err = [abs(vals[r["id"]] - r["truth"]) / abs(r["truth"]) for r in mov]
    mag = [vals[r["id"]] / r["truth"] for r in mov]
    base = {r["id"]: direction(r["v2"]) for r in R}
    return dict(
        n=len(R), scene=sum(pr[r["id"]] == r["gold_scene"] for r in R),
        false_still=sum(pr[r["id"]] == "still" for r in mov), movers=len(mov),
        still_right=sum(pr[r["id"]] == "still" for r in st), stills=len(st),
        wrong_sign=sum(vals[r["id"]] * r["truth"] < 0 for r in mov),
        new_wrong_sign=sorted(r["id"] for r in mov if r["v2"] * r["truth"] >= 0 and vals[r["id"]] * r["truth"] < 0),
        wins=sorted(r["id"] for r in R if base[r["id"]] != r["gold_scene"] and pr[r["id"]] == r["gold_scene"]),
        losses=sorted(r["id"] for r in R if base[r["id"]] == r["gold_scene"] and pr[r["id"]] != r["gold_scene"]),
        norm_abs_err_mean=float(np.mean(err)), norm_abs_err_median=float(np.median(err)),
        median_mag_ratio=float(np.median(mag)),
    )


K_TRUE = np.array([[1.09375 * 518, 0, 259], [0, 1.09375 * 518, 259], [0, 0, 1.0]])
arms = {k: {} for k in [
    "v2", "full_pred", "full_cal", "full_trueK",
    "fixz1_pred", "fixzbar_pred", "fixz1_cal", "fixzbar_cal", "fixzbar_trueK",
    "rescue_fixz1_pred", "rescue_fixzbar_cal",
    "dgate_cal", "ugate_cal", "solo_fixzbar_cal",
    "cent_fixzbar_pred", "cent_fixzbar_cal", "cent_fixzbar_trueK", "veto_fixzbar_cal", "veto_cent_fixzbar_cal",
]}
diag = {}
for rid, r in rows.items():
    pred = preds[rid]
    cam = pred["camera"]
    with np.load(MB / "runs/diagnosis" / f"{rid}.npz") as z:
        case = {k: z[k] for k in z.files}
    v2 = r["v2"]
    arms["v2"][rid] = v2
    ep_p = endpoints(case, 1.0)
    ep_c = endpoints(case, C_FIT)
    ep_t = endpoints(case, K_override=K_TRUE)
    ep_s = endpoints(case, C_FIT, depth_key="solo") if case["solo"].size else None
    if ep_p is None:  # no support: keep v2 everywhere
        for a in arms:
            arms[a][rid] = v2
        continue
    def get(ep, mode, anchor="z1"):
        dx, P1, P2 = lift_dx(ep, cam, mode, anchor)
        return (v2 if dx is None else dx), P1, P2
    arms["full_pred"][rid], P1p, P2p = get(ep_p, "full")
    arms["full_cal"][rid], P1c, P2c = get(ep_c, "full")
    arms["full_trueK"][rid], *_ = get(ep_t, "full")
    arms["fixz1_pred"][rid], *_ = get(ep_p, "fixed", "z1")
    arms["fixzbar_pred"][rid], *_ = get(ep_p, "fixed", "zbar")
    arms["fixz1_cal"][rid], *_ = get(ep_c, "fixed", "z1")
    arms["fixzbar_cal"][rid], *_ = get(ep_c, "fixed", "zbar")
    arms["fixzbar_trueK"][rid], *_ = get(ep_t, "fixed", "zbar")
    # rescue-only variants (touch v2 stills only, like Idea 8's fixed-depth rescue, but no extent gate)
    arms["rescue_fixz1_pred"][rid] = arms["fixz1_pred"][rid] if abs(v2) <= EPS else v2
    arms["rescue_fixzbar_cal"][rid] = arms["fixzbar_cal"][rid] if abs(v2) <= EPS else v2
    # decomposition gate (label-free): drop the depth term only when it dominates the ray term
    a, b = decompose(P1c, P2c)
    arms["dgate_cal"][rid] = arms["fixzbar_cal"][rid] if abs(b) > abs(a) else arms["full_cal"][rid]
    # uncertainty gate: depth-term magnitude implied by sample depth dispersion vs ray shift
    zs = []
    for k, key in enumerate(("first", "second")):
        yx = case[key].astype(int)
        zz = case["joint"][k][yx[:, 0], yx[:, 1]].astype(float)
        zs.append(1.4826 * np.median(np.abs(zz - np.median(zz))) / max(np.median(zz), 1e-6))
    rel_sig = float(np.hypot(*zs))  # relative depth noise of the difference
    zbar = 0.5 * (P1c[2] + P2c[2])
    xz = 0.5 * abs(P1c[0] / P1c[2] + P2c[0] / P2c[2])
    arms["ugate_cal"][rid] = arms["fixzbar_cal"][rid] if xz * rel_sig * zbar > abs(a) else arms["full_cal"][rid]
    if ep_s is not None:
        d, *_ = get(ep_s, "fixed", "zbar")
        arms["solo_fixzbar_cal"][rid] = d
    else:
        arms["solo_fixzbar_cal"][rid] = arms["fixzbar_cal"][rid]
    # centroid-ray angular lift: SAM-centroid rays (as Idea 8's plane rescue) + pooled depth anchor zbar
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
        d, *_ = get((c1, ep[1], c2, ep[3]), "fixed", "zbar")
        arms[f"cent_fixzbar_{tag}"][rid] = d
    # label-free still veto: predicted static camera AND image centroid shift inside the 2D deadband
    veto = r["predicted_static"] and abs(r["image_du"]) <= 0.02
    arms["veto_fixzbar_cal"][rid] = 0.0 if veto else arms["fixzbar_cal"][rid]
    arms["veto_cent_fixzbar_cal"][rid] = 0.0 if veto else arms["cent_fixzbar_cal"][rid]
    ap, bp = decompose(P1p, P2p)
    diag[rid] = dict(static=r["static"], gold=r["gold_scene"], truth=r["truth"], v2=v2,
                     ray_term_pred=ap, depth_term_pred=bp, ray_term_cal=a, depth_term_cal=b,
                     depth_dominates=abs(b) > abs(a), rel_depth_sigma=rel_sig,
                     ray_term_sign_ok=(ap * r["truth"] > 0) if r["gold_scene"] != "still" else None,
                     full_sign_ok=(arms["full_pred"][rid] * r["truth"] > 0) if r["gold_scene"] != "still" else None)

static_ids = [i for i in rows if rows[i]["static"]]
moving_ids = [i for i in rows if not rows[i]["static"]]
out = {"c_fit": C_FIT, "eps": EPS, "arms": {}}
for a, vals in arms.items():
    out["arms"][a] = {"all": score(vals), "static": score(vals, static_ids), "moving": score(vals, moving_ids)}
movers = [d for d in diag.values() if d["gold"] != "still"]
out["decomposition_movers"] = {
    "n": len(movers),
    "depth_term_dominates": sum(d["depth_dominates"] for d in movers),
    "ray_term_sign_correct": sum(bool(d["ray_term_sign_ok"]) for d in movers),
    "full_sign_correct": sum(bool(d["full_sign_ok"]) for d in movers),
    "static": {"n": sum(d["static"] for d in movers),
               "ray_term_sign_correct": sum(bool(d["ray_term_sign_ok"]) for d in movers if d["static"]),
               "full_sign_correct": sum(bool(d["full_sign_ok"]) for d in movers if d["static"]),
               "depth_term_dominates": sum(d["depth_dominates"] for d in movers if d["static"])},
}
(HERE / "results/joint_dev_summary.json").write_text(json.dumps(out, indent=1, default=float))
(HERE / "results/joint_dev_rows.json").write_text(json.dumps(
    {rid: {**diag.get(rid, {}), **{a: arms[a][rid] for a in arms}} for rid in rows}, indent=1, default=float))

hdr = f"{'arm':22s} {'scene':>6s} {'fStill':>7s} {'stillOK':>8s} {'wrong':>6s} {'newW':>5s} {'W/L':>6s} {'nAE':>6s} {'mag':>6s} | {'static sc':>9s} {'st wrong':>8s} | {'moving sc':>9s}"
print(hdr)
for a, s in out["arms"].items():
    A, S, M = s["all"], s["static"], s["moving"]
    print(f"{a:22s} {A['scene']:>3d}/48 {A['false_still']:>3d}/{A['movers']} {A['still_right']:>4d}/{A['stills']} {A['wrong_sign']:>6d} "
          f"{len(A['new_wrong_sign']):>5d} {len(A['wins']):>2d}/{len(A['losses']):<2d} {A['norm_abs_err_mean']:6.2f} {A['median_mag_ratio']:6.2f} | "
          f"{S['scene']:>4d}/{S['n']:<4d} {S['wrong_sign']:>8d} | {M['scene']:>4d}/{M['n']}")
print(json.dumps(out["decomposition_movers"], indent=1, default=int))
