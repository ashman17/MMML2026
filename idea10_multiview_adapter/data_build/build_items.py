"""P3 step 4 (local CPU): turn VGGT N-view geometry + Qwen boxes into multi-view training/dev items.

  python -I build_items.py            # needs ../data/vggt/*.npz and ../data/detections.jsonl
Writes ../data/mv_items_train.jsonl, ../data/mv_items_dev.jsonl, ../results/pseudolabel_audit.json

Answers come only from VGGT (+ Qwen boxes lifted with VGGT points), as in idea6 Act 6. The ARKit
trajectory is used afterwards to audit the camera-only answers (rotation / translation / aggregate).
"""
from __future__ import annotations

import collections
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P3 = HERE.parent
sys.path[:0] = [str(P3), str(HERE)]
import mv_common as M  # noqa: E402
from arkit_fetch import load_traj  # noqa: E402

SEED = 20261201
PER_SET = {"rotation": 2, "translation": 2, "cam_obj": 2, "obj_obj": 2, "aggregate": 1}
TARGET = {"rotation": 700, "translation": 700, "cam_obj": 900, "obj_obj": 700, "aggregate": 600}  # 3,600 train


def parse_dets(text):  # = idea6 modal_act6_bootstrap._parse_detections
    m = re.search(r"\[.*\]", text.strip(), re.DOTALL)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return []
    out, seen = [], set()
    for o in arr if isinstance(arr, list) else []:
        if not isinstance(o, dict):
            continue
        lbl = re.sub(r"\s+", " ", str(o.get("label", "")).strip().lower())
        box = o.get("bbox_2d")
        if not lbl or len(lbl) > 40 or lbl in seen or not isinstance(box, list) or len(box) != 4:
            continue
        try:
            x1, y1, x2, y2 = [float(v) for v in box]
        except Exception:  # noqa: BLE001
            continue
        if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
            continue
        if not 0.01 <= (x2 - x1) * (y2 - y1) / 1e6 <= 0.55:
            continue
        seen.add(lbl)
        out.append({"label": lbl, "bbox_2d": [x1, y1, x2, y2]})
    return out[:3]


def objects_for_set(g, dets_by_view):
    lifted = []
    for v, dets in dets_by_view.items():
        for d in dets:
            X = M.lift_box(d["bbox_2d"], g["pts"][v], g["conf"][v])
            if X is not None:
                lifted.append({"label": d["label"], "view": v, "X1": X})
    by = collections.defaultdict(list)
    for o in lifted:
        by[o["label"]].append(o)
    objs = []
    for lbl, os_ in by.items():
        Xs = np.stack([o["X1"] for o in os_])
        spread = float(np.max(np.linalg.norm(Xs - Xs.mean(0), axis=1)))
        unique = len(os_) == 1 or spread <= 0.15 * float(np.linalg.norm(Xs.mean(0)))
        for o in os_:  # one record per sighting; label consistency decides usability
            objs.append({"label": lbl, "view": o["view"], "X1": o["X1"].tolist(), "unique": unique})
    return objs


def gt_poses(traj, ts):
    """ARKit trajectory -> cam1->camk (R, t) in OpenCV camera axes."""
    d = {f"{t:.3f}": (R, c) for t, R, c in traj}
    Rc = [d[t][0] for t in ts]
    cc = [d[t][1] for t in ts]
    Rs = [Rc[k].T @ Rc[0] for k in range(len(ts))]
    tss = [Rc[k].T @ (cc[0] - cc[k]) for k in range(len(ts))]
    return np.array(Rs), np.array(tss)


def answer_with(Rs, ts, it):
    """Recompute the camera-only answer of item `it` (same views) under poses (Rs, ts)."""
    f = it["family"]
    if f in ("rotation", "translation"):
        i, j = it["views"][0] - 1, it["views"][1] - 1
        s = M.pose_summary(*M.rel(Rs, ts, i, j))
        if f == "rotation":
            return "turned right" if s["yaw_deg"] > 0 else "turned left"
        c = {"right": s["right"], "forward": s["forward"]}
        ax = max(c, key=lambda k: abs(c[k]))
        return {("right", True): "right", ("right", False): "left", ("forward", True): "forward", ("forward", False): "backward"}[(ax, c[ax] > 0)]
    if f in ("nearest", "extreme_turn"):
        i = it["views"][0] - 1
        others = [k for k in range(len(Rs)) if k != i]
        if f == "nearest":
            k = min(others, key=lambda k: np.linalg.norm(M.centre(Rs, ts, k) - M.centre(Rs, ts, i)))
        else:
            side = "right" if "right" in it["q"].split("\n")[0] else "left"
            yaw = {k: M.pose_summary(*M.rel(Rs, ts, i, k))["yaw_deg"] for k in others}
            k = (max if side == "right" else min)(others, key=yaw.get)
        return f"Image {k + 1}"
    return None


def main():
    sets = [json.loads(l) for l in (P3 / "data" / "viewsets.jsonl").read_text().splitlines()]
    dets = collections.defaultdict(dict)
    for l in (P3 / "data" / "detections.jsonl").read_text().splitlines():
        r = json.loads(l)
        dets[r["set_id"]][r["view"]] = parse_dets(r["text"])
    rng = random.Random(SEED)
    pools = {"train": collections.defaultdict(list), "dev": collections.defaultdict(list)}
    audit = collections.defaultdict(lambda: [0, 0])
    n_used, traj_cache = 0, {}
    for s in sets:
        f = P3 / "data" / "vggt" / f"{s['set_id']}.npz"
        if not f.exists() or s["set_id"] not in dets:
            continue
        z = np.load(f)
        g = {k: z[k].astype(np.float64) for k in ("R", "t", "pts", "conf")}
        Rs, ts = g["R"], g["t"]
        objs = objects_for_set(g, dets[s["set_id"]])
        if s["scene"] not in traj_cache:
            traj_cache[s["scene"]] = load_traj(s["scene"])
        gR, gt = gt_poses(traj_cache[s["scene"]], s["ts"])
        made = []
        for fam, k in PER_SET.items():
            seen = set()
            for _ in range(k * 4):
                if len([m for m in made if m["_fam"] == fam]) >= k:
                    break
                it = {"rotation": lambda: M.q_rotation(Rs, ts, rng), "translation": lambda: M.q_translation(Rs, ts, rng),
                      "cam_obj": lambda: M.q_cam_obj(Rs, ts, objs, rng), "obj_obj": lambda: M.q_obj_obj(Rs, ts, objs, rng),
                      "aggregate": lambda: M.q_aggregate(Rs, ts, rng)}[fam]()
                if it is None:
                    continue
                key = (it["family"], tuple(it["views"]), it["gold_text"], it["q"].split("\n")[0][:40])
                if key in seen:
                    continue
                seen.add(key)
                it["_fam"] = fam
                made.append(it)
        for j, it in enumerate(made):
            gt_ans = answer_with(gR, gt, it)
            if gt_ans is not None:
                audit[(s["split"], it["family"])][0] += int(gt_ans == it["gold_text"])
                audit[(s["split"], it["family"])][1] += 1
            row = {"item_id": f"{s['set_id']}_{j}", "set_id": s["set_id"], "scene": s["scene"], "split": s["split"],
                   "ts": s["ts"], "n_views": s["n_views"], "family": it["family"], "views": it["views"],
                   "q": it["q"], "gold": it["gold"], "gold_text": it["gold_text"], "gt_answer": gt_ans,
                   "R": np.round(Rs, 6).tolist(), "t": np.round(ts, 6).tolist()}
            pools[s["split"]][it["_fam"]].append(row)
        n_used += 1
    # train: balanced to TARGET (fill shortfalls from the largest remaining families); dev: everything
    train, left = [], []
    for fam, n in TARGET.items():
        p = pools["train"][fam]
        rng.shuffle(p)
        train += p[:n]
        left += p[n:]
    rng.shuffle(left)
    train += left[: max(0, sum(TARGET.values()) - len(train))]
    rng.shuffle(train)
    dev = [r for fam in PER_SET for r in pools["dev"][fam]]
    for name, rows in (("train", train), ("dev", dev)):
        (P3 / "data" / f"mv_items_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    rep = {"sets_used": n_used,
           "available_train": {f: len(v) for f, v in pools["train"].items()},
           "train_n": len(train), "train_family": dict(collections.Counter(r["family"] for r in train)),
           "train_n_views": dict(collections.Counter(r["n_views"] for r in train)),
           "dev_n": len(dev), "dev_family": dict(collections.Counter(r["family"] for r in dev)),
           "train_scenes": len({r["scene"] for r in train}), "dev_scenes": len({r["scene"] for r in dev}),
           "audit_vggt_vs_arkit_gt": {f"{a}/{b}": f"{k}/{n}" for (a, b), (k, n) in sorted(audit.items())},
           "train_gold_letter": dict(collections.Counter(r["gold"] for r in train))}
    (P3 / "results").mkdir(exist_ok=True)
    (P3 / "results" / "pseudolabel_audit.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
