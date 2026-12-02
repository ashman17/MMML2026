"""Zero-cost CPU audit of VGGT's predicted focal length vs ground truth on already-saved outputs.

Reads (read-only):
  ../idea8_vggt_motion_bias/runs/diagnosis/*.npz      (VGGT K on the 518 grid, MOVi 128x128 upscaled)
  ../idea8_vggt_motion_bias/offline_truth/*.npz        (simulator focal, in image widths)
  ../idea8_vggt_motion_bias/results/focal_calibration.json  (12 extra static MOVi-D pairs, normalized focal)
  ../idea8_two_obj_routing/results/run_vggt_only_*/evidence.pkl  (VGGT K, 79 Hypersim pairs, 1024x768 padded)
  ../idea8_two_obj_routing/data/hypersim_meta/metadata_camera_parameters.csv (true M_proj per scene)
The Idea 8 MOVi holdout (runs/holdout) is deliberately NOT read.
"""
import csv
import glob
import json
import math
import os
import pickle
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MB = ROOT / "idea8_vggt_motion_bias"
TR = ROOT / "idea8_two_obj_routing"


def fov_deg(f_norm_half):  # f expressed in units of half-width
    return math.degrees(2 * math.atan(1.0 / f_norm_half))


def summ(r):
    r = np.asarray(r, float)
    return {"n": int(r.size), "median": float(np.median(r)), "iqr": [float(np.percentile(r, 25)), float(np.percentile(r, 75))],
            "min": float(r.min()), "max": float(r.max()), "frac_over_1": float((r > 1).mean())}


rows = []
# --- MOVi diagnosis cohort (dev): 48 pairs, D (static cam) + E (moving cam)
for f in sorted(glob.glob(str(MB / "runs/diagnosis/*.npz"))):
    sid = Path(f).stem
    d = np.load(f)
    t = np.load(MB / "offline_truth" / f"{sid}.npz")
    K = d["K"]
    W = 518.0  # square grid, full content (128x128 -> 518x518)
    fx_gt = float(t["focal"]) * W
    for k in range(2):
        rows.append({"domain": "movi", "subset": "diag-" + sid.split("-")[1], "id": sid, "view": k,
                     "native_res": "128x128", "fov_gt_deg": fov_deg(2 * float(t["focal"])),
                     "fx_pred": float(K[k, 0, 0]), "fy_pred": float(K[k, 1, 1]), "fx_gt": fx_gt,
                     "ratio_fx": float(K[k, 0, 0]) / fx_gt, "ratio_fy": float(K[k, 1, 1]) / fx_gt,
                     "fov_pred_deg": math.degrees(2 * math.atan(W / 2 / float(K[k, 0, 0])))})

# --- MOVi focal-fit pairs (12 static MOVi-D, scene-disjoint): normalized focal only
fc = json.loads((MB / "results/focal_calibration.json").read_text())
man = json.loads((MB / "results/focal_calibration_manifest.json").read_text())
for pf, m in zip(fc["predicted_focals"], man):
    for k, fp in enumerate(pf):
        rows.append({"domain": "movi", "subset": "focalfit-d", "id": "fit-" + m["scene"], "view": k, "native_res": "128x128",
                     "fov_gt_deg": fov_deg(2 * m["focal_widths"]), "fx_pred": fp * 518, "fy_pred": float("nan"),
                     "fx_gt": m["focal_widths"] * 518, "ratio_fx": fp / m["focal_widths"], "ratio_fy": float("nan"),
                     "fov_pred_deg": math.degrees(2 * math.atan(0.5 / fp))})

# --- Hypersim: 79 pairs (cohort 48 + cohort_v2 31)
cam = {}
with open(TR / "data/hypersim_meta/metadata_camera_parameters.csv") as fh:
    for r in csv.DictReader(fh):
        cam[r["scene_name"]] = r
items = {}
for c in ("cohort", "cohort_v2"):
    for l in (TR / c / "items.jsonl").read_text().splitlines():
        it = json.loads(l)
        items[it["id"]] = it
ev = pickle.load(open(sorted(glob.glob(str(TR / "results/run_vggt_only_*/evidence.pkl")))[-1], "rb"))["vggt"]
for iid, v in sorted(ev.items()):
    it = items[iid]
    sc = it["source"]["scene"]
    p00, p11 = float(cam[sc]["M_proj_00"]), float(cam[sc]["M_proj_11"])
    p02, p12 = float(cam[sc]["M_proj_02"]), float(cam[sc]["M_proj_12"])
    for k in range(2):
        rect = np.asarray(v["rect"][k])
        cw, ch = rect[2] - rect[0], rect[3] - rect[1]
        fx_gt = p00 * cw / 2
        fy_gt = p11 * ch / 2
        K = v["intr"][k]
        rows.append({"domain": "hypersim", "subset": "cohort_v2" if iid.startswith("h8r") else "cohort", "id": iid, "view": k,
                     "scene": sc, "native_res": "1024x768", "fov_gt_deg": fov_deg(p00), "tiltshift": abs(p02) + abs(p12) > 1e-6,
                     "fx_pred": float(K[0, 0]), "fy_pred": float(K[1, 1]), "fx_gt": fx_gt, "fy_gt": fy_gt,
                     "ratio_fx": float(K[0, 0]) / fx_gt, "ratio_fy": float(K[1, 1]) / fy_gt,
                     "fov_pred_deg": math.degrees(2 * math.atan(cw / 2 / float(K[0, 0])))})

out = {"note": "ratio = VGGT predicted focal / true focal on the same 518 grid (>1 = predicted FoV too narrow)"}
for dom in ("movi", "hypersim"):
    R = [r for r in rows if r["domain"] == dom]
    out[dom] = {"ratio_fx": summ([r["ratio_fx"] for r in R]),
                "fov_gt_deg": summ([r["fov_gt_deg"] for r in R]), "fov_pred_deg": summ([r["fov_pred_deg"] for r in R])}
    fy = [r["ratio_fy"] for r in R if not math.isnan(r["ratio_fy"])]
    out[dom]["ratio_fy"] = summ(fy)
    out[dom]["by_subset"] = {s: summ([r["ratio_fx"] for r in R if r["subset"] == s]) for s in sorted({r["subset"] for r in R})}
    # within-pair consistency: |log(fx_v1/fx_v2)|
    pairs = {}
    for r in R:
        pairs.setdefault(r["id"], []).append(r["fx_pred"])
    out[dom]["within_pair_abs_log_ratio_median"] = float(np.median([abs(math.log(a / b)) for a, b in pairs.values()]))
    # scene-level spread: how much predicted fx varies while true fx is constant
    out[dom]["pred_fov_cv"] = float(np.std([r["fov_pred_deg"] for r in R]) / np.mean([r["fov_pred_deg"] for r in R]))
H = [r for r in rows if r["domain"] == "hypersim"]
out["hypersim"]["n_tiltshift_views"] = int(sum(r["tiltshift"] for r in H))
out["hypersim"]["n_scenes"] = len({r["scene"] for r in H})

(HERE / "results").mkdir(exist_ok=True)
(HERE / "results/focal_audit.json").write_text(json.dumps(out, indent=1))
with open(HERE / "results/focal_audit_rows.csv", "w", newline="") as fh:
    keys = sorted({k for r in rows for k in r})
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
print(json.dumps(out, indent=1))
