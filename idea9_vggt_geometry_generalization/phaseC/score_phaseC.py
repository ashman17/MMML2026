"""Phase C offline scoring: false horizontal motion on static RE10K patches (PLAN.md Amendment 2)."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
IDEA9 = HERE.parent
sys.path.insert(0, str(IDEA9 / "phaseB"))
from score_phaseB import C_FIT, EPS, lift_dx, rays  # frozen joint_dev geometry (verified copy)

RE10K_FACTOR = 1 / 1.309955319863756  # Phase A re10k|crop_sq median fx ratio
S = 518
tag = "smoke" if "--smoke" in sys.argv else "full"
data = json.loads((HERE / f"phaseC_{tag}.json").read_text())


def true_K(rec):
    W, H = rec["src_size"]
    s = min(W, H)
    Ks = []
    for c in rec["cams"]:
        fx, fy, cx, cy = c[:4]
        k = S / s
        Ks.append(np.array([[fx * W * k, 0, (cx * W - (W - s) / 2) * k - .5],
                            [0, fy * H * k, (cy * H - (H - s) / 2) * k - .5], [0, 0, 1.0]]))
    return Ks


def gt_pose(rec, t_norm):
    E = [np.asarray(c[6:18]).reshape(3, 4) for c in rec["cams"]]
    R = E[1][:, :3] @ E[0][:, :3].T
    t = E[1][:, 3] - R @ E[0][:, 3]
    n = np.linalg.norm(t)
    return R, (t / n * t_norm if n > 1e-9 else t)


def patch_dx(p, Ks, fscale, cam, s, geom):
    yx1, yx2 = np.asarray(p["yx1"], float), np.asarray(p["yx2"], float)
    r1 = np.median(rays(Ks[0], yx1, fscale), 0)
    r2 = np.median(rays(Ks[1], yx2, fscale), 0)
    z1, z2 = float(np.median(p["z1"])) * s, float(np.median(p["z2"])) * s
    if geom == "cent":
        r1 = rays(Ks[0], yx1.mean(0, keepdims=True), fscale)[0]
        r2 = rays(Ks[1], yx2.mean(0, keepdims=True), fscale)[0]
    mode = "full" if geom == "full" else "fixed"
    dx, *_ = lift_dx((r1, z1, r2, z2), cam, mode, "zbar")
    if dx is None:  # degenerate fixed-depth intersection: fall back to the full lift (as arms fall back to v2)
        dx, *_ = lift_dx((r1, z1, r2, z2), cam, "full")
    return dx


GEOMS = ("full", "fixzbar", "cent")
FOCALS = ("pred", "movi_cal", "re10k_cal", "trueK")
rows = []
for rec in data["results"]:
    for cond, c in rec["conds"].items():
        s = 5.0 / c["med_z"]
        Kp = [np.asarray(k) for k in c["K"]]
        cam = dict(R_21=c["R_21"], t_21=(np.asarray(c["t_21"]) * s).tolist())
        Rg, tg = gt_pose(rec, np.linalg.norm(cam["t_21"]))
        cam_gt = dict(R_21=Rg.tolist(), t_21=tg.tolist())
        Kt = true_K(rec)
        for p in c["patches"]:
            row = dict(id=rec["id"], cond=cond, rot=rec["rot_deg"], origin=p["origin"], n=len(p["yx1"]),
                       du=float(np.mean(np.asarray(p["yx2"])[:, 1] - np.asarray(p["yx1"])[:, 1])) / S)
            for g in GEOMS:
                for f in FOCALS:
                    Ks, fs = {"pred": (Kp, 1.0), "movi_cal": (Kp, C_FIT), "re10k_cal": (Kp, RE10K_FACTOR), "trueK": (Kt, 1.0)}[f]
                    row[f"{g}|{f}"] = patch_dx(p, Ks, fs, cam, s, g)
                row[f"{g}|oraclepose_trueK"] = patch_dx(p, Kt, 1.0, cam_gt, s, g)
            rows.append(row)

ARM_KEYS = [k for k in rows[0] if "|" in k]
NAMED = {"B-style": "full|pred", "P": "cent|movi_cal", "S3": "cent|pred"}
rng = np.random.default_rng(0)


def cluster_boot(cond, fn, n=5000):
    ids = sorted({r["id"] for r in rows if r["cond"] == cond})
    by = {i: [r for r in rows if r["cond"] == cond and r["id"] == i] for i in ids}
    point = fn([r for i in ids for r in by[i]])
    bs = []
    for _ in range(n):
        pick = rng.choice(len(ids), len(ids))
        bs.append(fn([r for k in pick for r in by[ids[k]]]))
    return dict(value=point, ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


rate = lambda key: (lambda R: float(np.mean([abs(r[key]) > EPS for r in R])))
diff = lambda a, b: (lambda R: float(np.mean([abs(r[a]) > EPS for r in R]) - np.mean([abs(r[b]) > EPS for r in R])))

out = dict(app_id=data.get("app_id"), worker_seconds=data["worker_seconds"], request_seconds=data.get("request_seconds"),
           n_pairs=len(data["results"]), chunks_read=data["chunks_read"],
           patches={c: sum(r["cond"] == c for r in rows) for c in ("crop", "crop128")},
           pairs_without_patches={c: sum(1 for rec in data["results"] if not rec["conds"][c]["patches"]) for c in ("crop", "crop128")},
           fx_ratio={c: float(np.median([np.asarray(rec["conds"][c]["K"])[k][0, 0] / true_K(rec)[k][0, 0]
                                         for rec in data["results"] for k in range(2)])) for c in ("crop", "crop128")},
           rates={}, median_abs_dx={}, hypotheses={})
for cond in ("crop", "crop128"):
    R = [r for r in rows if r["cond"] == cond]
    out["rates"][cond] = {k: cluster_boot(cond, rate(k)) for k in ARM_KEYS}
    out["rates"][cond]["2D_image_shift"] = dict(value=float(np.mean([abs(r["du"]) > 0.02 for r in R])))
    out["median_abs_dx"][cond] = {k: float(np.median([abs(r[k]) for r in R])) for k in ARM_KEYS}
out["hypotheses"]["H1_P_minus_S3_crop"] = cluster_boot("crop", diff(NAMED["P"], NAMED["S3"]))
out["hypotheses"]["H2_S3_minus_Bstyle_crop"] = cluster_boot("crop", diff(NAMED["S3"], NAMED["B-style"]))
# H3 is across conditions: pair patches present in both
both = {(r["id"], tuple(r["origin"])): r for r in rows if r["cond"] == "crop"}
paired = [(both[(r["id"], tuple(r["origin"]))], r) for r in rows if r["cond"] == "crop128" and (r["id"], tuple(r["origin"])) in both]
ids = sorted({a["id"] for a, _ in paired})
by = {i: [(a, b) for a, b in paired if a["id"] == i] for i in ids}
k = NAMED["B-style"]
f = lambda P: float(np.mean([abs(b[k]) > EPS for a, b in P]) - np.mean([abs(a[k]) > EPS for a, b in P]))
bs = [f([x for j in rng.choice(len(ids), len(ids)) for x in by[ids[j]]]) for _ in range(5000)]
out["hypotheses"]["H3_Bstyle_crop128_minus_crop"] = dict(value=f(paired), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n_patches=len(paired))
for h, v in out["hypotheses"].items():
    v["supported"] = bool((v["ci95"][0] > 0))

(IDEA9 / "results").mkdir(exist_ok=True)
if tag == "full":
    (IDEA9 / "results/phaseC_summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("n_pairs", "chunks_read", "patches", "pairs_without_patches", "fx_ratio", "worker_seconds")}))
for cond in ("crop", "crop128"):
    print(f"\n{cond}: false-motion rate (|dx|>{EPS}); 2D image shift >0.02: {out['rates'][cond]['2D_image_shift']['value']:.2f}")
    print(f"{'geometry':10s}" + "".join(f"{f:>24s}" for f in (*FOCALS, "oraclepose_trueK")))
    for g in GEOMS:
        cells = []
        for fk in (*FOCALS, "oraclepose_trueK"):
            v = out["rates"][cond][f"{g}|{fk}"]
            cells.append(f"{v['value']:.2f} [{v['ci95'][0]:.2f},{v['ci95'][1]:.2f}] m{out['median_abs_dx'][cond][f'{g}|{fk}']:.3f}")
        print(f"{g:10s}" + "".join(f"{c:>24s}" for c in cells))
for h, v in out["hypotheses"].items():
    print(h, f"{v['value']:+.3f} CI[{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] supported={v['supported']}")
