"""Score dev baselines (PLAN.md "Dev baselines"). Wilson 95% CIs, exact two-sided McNemar, scene-cluster bootstrap.

  python -I score.py results/dev_full
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "idea6_geoground_vggt"))
from mmsi_eval_utils import parse_answer_letter  # noqa: E402  (idea6 parser, read-only import)

ARMS = ("raw", "boot_lora_pose_text_s42")


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def cluster_boot(rows, B=10000, seed=0):
    by = defaultdict(list)
    for r in rows:
        by[r["scene"]].append(r["P"] - r["R"])
    sc = list(by)
    if not sc:
        return [None, None]
    rng = np.random.default_rng(seed)
    sums = np.array([sum(by[s]) for s in sc], float)
    ns = np.array([len(by[s]) for s in sc], float)
    idx = rng.integers(0, len(sc), size=(B, len(sc)))
    d = sums[idx].sum(1) / ns[idx].sum(1)
    return [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]


def block(rows):
    n = len(rows)
    kR, kP = sum(r["R"] for r in rows), sum(r["P"] for r in rows)
    b = sum(1 for r in rows if r["P"] and not r["R"])
    c = sum(1 for r in rows if r["R"] and not r["P"])
    return {"n": n, "raw": f"{kR}/{n}", "raw_wilson": wilson(kR, n), "adapter": f"{kP}/{n}", "adapter_wilson": wilson(kP, n),
            "diff_pp": round(100 * (kP - kR) / n, 1) if n else None, "fixed_by_adapter": b, "broken_by_adapter": c,
            "mcnemar_p": round(mcnemar(b, c), 5), "scene_cluster_ci_diff": cluster_boot(rows)}


def main(rdir):
    rdir = HERE / rdir if not Path(rdir).is_absolute() else Path(rdir)
    items = {json.loads(l)["id"]: json.loads(l) for l in (HERE / "dev" / "items.jsonl").read_text().splitlines()}
    preds = {a: {json.loads(l)["id"]: json.loads(l) for l in (rdir / f"preds_{a}.jsonl").read_text().splitlines()} for a in ARMS}
    rows = []
    for iid, p in preds["raw"].items():
        it = items[iid]
        row = {"id": iid, "type": it["type"], "subtype": it["subtype"], "source": it["source"], "scene": it["scene"],
               "stratum": it["stratum"], "n_images": len(it["images"]), "gold": it["gold_letter"]}
        for a, k in zip(ARMS, ("R", "P")):
            letter, _ = parse_answer_letter(preds[a][iid]["response_text"])
            row[f"pred_{a}"] = letter
            row[f"resp_{a}"] = preds[a][iid]["response_text"]
            row[k] = int(letter == it["gold_letter"])
        rows.append(row)
    rep = {"overall": block(rows)}
    for key in ("type", "subtype", "source", "stratum"):
        rep[f"by_{key}"] = {v: block([r for r in rows if str(r[key]) == v]) for v in sorted({str(r[key]) for r in rows})}
    obj = [r for r in rows if r["type"] in ("cam_obj", "obj_obj") or r["subtype"] in ("mv_objcam", "mv_ego", "mv_premise_dir", "mv_facing", "mv_observer", "mv_closest_cam")]
    rep["object_items_cross_vs_covis"] = {s: block([r for r in obj if r["stratum"] == s]) for s in ("cross", "covis")}
    t = rep["by_type"]
    d = lambda k: (t[k]["diff_pp"] if k in t else None)  # noqa: E731
    rep["proxy_validity"] = {
        "V1_cam_obj_adapter_minus_raw_gt_0": {"diff_pp": d("cam_obj"), "holds": d("cam_obj") is not None and d("cam_obj") > 0},
        "V2_obj_obj_adapter_minus_raw_lt_0": {"diff_pp": d("obj_obj"), "holds": d("obj_obj") is not None and d("obj_obj") < 0},
        "V3_multi_adapter_minus_raw_lt_0": {"diff_pp": d("multi"), "holds": d("multi") is not None and d("multi") < 0},
        "reported_cam_cam": {"diff_pp": d("cam_cam")},
        "unparsed": {a: sum(1 for r in rows if r[f"pred_{a}"] is None) for a in ARMS}}
    rep["proxy_validity"]["all_hold"] = all(rep["proxy_validity"][k]["holds"] for k in
                                            ("V1_cam_obj_adapter_minus_raw_gt_0", "V2_obj_obj_adapter_minus_raw_lt_0", "V3_multi_adapter_minus_raw_lt_0"))
    (rdir / "scores.json").write_text(json.dumps(rep, indent=1))
    (rdir / "per_item.json").write_text(json.dumps(rows, indent=1))
    for k in ("cam_cam", "cam_obj", "obj_obj", "multi"):
        if k in t:
            print(f"{k:8s} raw {t[k]['raw']:>7s}  adapter {t[k]['adapter']:>7s}  diff {t[k]['diff_pp']:+.1f}pp  McNemar p={t[k]['mcnemar_p']}")
    o = rep["overall"]
    print(f"overall  raw {o['raw']}  adapter {o['adapter']}  diff {o['diff_pp']:+.1f}pp p={o['mcnemar_p']}")
    print(json.dumps(rep["proxy_validity"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
