"""Offline scoring of Phase A focal ratios (CPU)."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
out = json.loads((HERE / "phaseA_full.json").read_text())
cam = {r["scene_name"]: r for r in csv.DictReader(open(ROOT / "idea8_two_obj_routing/data/hypersim_meta/metadata_camera_parameters.csv"))}
re_meta = {m["id"]: m for m in out["re10k"]}
movi_f = {}
for d in (HERE / "movi256").glob("[de]-*"):
    m = json.loads((d / "meta.json").read_text())
    movi_f[d.name] = m["camera/focal_length"][0] / m["camera/sensor_width"][0]

rows = []
for r in out["results"]:
    for k in range(2):
        W, H = r["src_size"][k]
        if r["domain"] == "hypersim":
            f_src = float(cam[out["hypersim_scene"][r["id"]]]["M_proj_00"]) * W / 2
            group = out["hypersim_scene"][r["id"]]
        elif r["domain"] == "movi256":
            f_src = movi_f[r["id"]] * W
            group = r["id"]
        else:
            f_src = re_meta[r["id"]]["intr_norm"][k][0] * W
            group = re_meta[r["id"]]["key"]
        w, h = r["size"][k]
        gt = f_src * r["scale"][k] * 518 / max(w, h)
        fov_gt = math.degrees(2 * math.atan(w / 2 / (f_src * r["scale"][k])))
        rows.append(dict(domain=r["domain"], cond=r["cond"], id=r["id"], view=k, group=group, input_px=f"{w}x{h}",
                         fx_pred=r["fx"][k], fx_gt=gt, ratio=r["fx"][k] / gt, fov_gt=fov_gt,
                         fov_pred=math.degrees(2 * math.atan(w * 518 / max(w, h) / 2 / r["fx"][k]))))


def summ(v):
    v = np.asarray(v)
    return dict(n=int(v.size), median=float(np.median(v)), iqr=[float(np.percentile(v, 25)), float(np.percentile(v, 75))])


res = {"app_id": out["app_id"], "worker_seconds": out["worker_seconds"], "request_seconds": out["request_seconds"],
       "conditions": {}, "paired": {}, "factor_transfer": {}}
for dom in ("hypersim", "movi256", "re10k"):
    for cond in sorted({r["cond"] for r in rows if r["domain"] == dom}):
        R = [r for r in rows if r["domain"] == dom and r["cond"] == cond]
        res["conditions"][f"{dom}|{cond}"] = dict(
            input_px=R[0]["input_px"], fov_gt=summ([r["fov_gt"] for r in R])["median"],
            fov_pred=summ([r["fov_pred"] for r in R]), ratio=summ([r["ratio"] for r in R]),
            cv_log_ratio=float(np.std(np.log([r["ratio"] for r in R]))), frac_over_1=float(np.mean([r["ratio"] > 1 for r in R])))


def paired(dom, a, b):
    A = {(r["id"], r["view"]): r["ratio"] for r in rows if r["domain"] == dom and r["cond"] == a}
    B = {(r["id"], r["view"]): r["ratio"] for r in rows if r["domain"] == dom and r["cond"] == b}
    d = np.array([math.log(B[k] / A[k]) for k in A])
    rng = np.random.default_rng(0)
    boot = [np.median(rng.choice(d, d.size)) for _ in range(2000)]
    return dict(n=int(d.size), median_ratio_multiplier=float(np.exp(np.median(d))),
                ci95=[float(np.exp(np.percentile(boot, 2.5))), float(np.exp(np.percentile(boot, 97.5)))],
                frac_increase=float((d > 0).mean()))


for dom, a, b in [("hypersim", "orig", "crop_sq"), ("hypersim", "orig", "down:128"),
                  ("hypersim", "crop_sq", "crop_sq+down:256"), ("hypersim", "crop_sq", "crop_sq+down:128"),
                  ("hypersim", "crop_sq", "crop_sq+down:64"), ("movi256", "orig", "down:128"), ("movi256", "orig", "down:64"),
                  ("re10k", "orig", "crop_sq"), ("re10k", "crop_sq", "crop_sq+down:128")]:
    res["paired"][f"{dom}: {a} -> {b}"] = paired(dom, a, b)

# Per-domain factor: fit (median) on one half of groups, test on the other; also cross-domain transfer.
def half(g):
    return int(hashlib.sha256(g.encode()).hexdigest(), 16) % 2

native = {"hypersim": "orig", "movi256": "orig", "re10k": "orig", "movi256@128": "down:128"}
fits = {}
for name, cond in native.items():
    dom = name.split("@")[0]
    R = [r for r in rows if r["domain"] == dom and r["cond"] == cond]
    fit = float(np.median([r["ratio"] for r in R if half(r["group"]) == 0]))
    test = [r["ratio"] for r in R if half(r["group"]) == 1]
    fits[name] = (fit, test)
for src, (f, _) in fits.items():
    for dst, (_, test) in fits.items():
        res["factor_transfer"][f"{src} -> {dst}"] = dict(
            factor=f, median_abs_log_err_pct=float(100 * np.median(np.abs(np.log(np.asarray(test) / f)))), n_test=len(test))

(HERE.parent / "results").mkdir(exist_ok=True)
(HERE.parent / "results/phaseA_summary.json").write_text(json.dumps(res, indent=1))
with open(HERE.parent / "results/phaseA_rows.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{'domain|cond':34s} {'input':>9s} {'FoVgt':>6s} {'FoVpred':>7s} {'ratio':>6s} {'IQR':>13s} {'sd(log)':>7s}")
for k, c in res["conditions"].items():
    print(f"{k:34s} {c['input_px']:>9s} {c['fov_gt']:6.1f} {c['fov_pred']['median']:7.1f} {c['ratio']['median']:6.2f} "
          f"[{c['ratio']['iqr'][0]:.2f},{c['ratio']['iqr'][1]:.2f}] {c['cv_log_ratio']:7.3f}  n={c['ratio']['n']}")
print()
for k, p in res["paired"].items():
    print(f"{k:45s} x{p['median_ratio_multiplier']:.2f} CI[{p['ci95'][0]:.2f},{p['ci95'][1]:.2f}] up {p['frac_increase']:.0%} n={p['n']}")
print()
for k, t in res["factor_transfer"].items():
    print(f"{k:32s} factor {t['factor']:.3f}  held-out median |log err| {t['median_abs_log_err_pct']:.1f}%  n={t['n_test']}")
