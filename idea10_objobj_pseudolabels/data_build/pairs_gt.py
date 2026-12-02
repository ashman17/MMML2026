"""Addendum A3: more train-split view pairs for the GT arm (CPU only; GT visibility only, no model).

  python data_build/pairs_gt.py   -> data/pairs_gt.jsonl

Same pools, splits and pair rules as pools.py (roll <= 30, translation >= 0.5 m or yaw >= 15, yaw <= 120;
Hypersim: >= 2 linking instances; ARKit: overlap >= 0.15), restricted to the TRAIN split, plus: the pair must
have >= 2 objects that build_idev.objects_from accepts (seen, unique by confusable group). Up to 8 pairs per
Hypersim scene and 3 per ARKit video (all train videos), no frame reused within a scene, seeded hash order.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
P5 = HERE.parent
sys.path[:0] = [str(HERE), str(P5)]
import pools as PO  # noqa: E402
import build_idev as BI  # noqa: E402

K = {"hypersim": 8, "arkit": 3}


def n_unique_hs(scene, fa, fb, cams, vis, cls, names):
    cls_of = {i: names.get(c, "").strip().lower() for i, c in cls.items()}
    cls_of = {i: c for i, c in cls_of.items() if c in BI.HS_CLASSES}
    px = {1: {i: s["px"] for i, s in vis[fa].items()}, 2: {i: s["px"] for i, s in vis[fb].items()}}
    tc = {1: {i: s["touch"] for i, s in vis[fa].items()}, 2: {i: s["touch"] for i, s in vis[fb].items()}}
    objs, _ = BI.objects_from(cls_of, px, tc, 2)
    return len(objs)


def hs_job(scene):
    names = PO.HC.nyu40()
    cand = PO.hs_pairs(scene, names)
    if not cand:
        return []
    cams, bb, vis, cls = PO.HC.load_scene(scene, PO.hs_frames(scene))
    good = [p for p in cand if n_unique_hs(scene, p["frames"][0], p["frames"][1], cams, vis, cls, names) >= 2]
    return PO.pick(good, K["hypersim"])


def ak_job(args):
    v, fold = args
    PO.BB.FOLD[v] = fold
    try:
        cand = PO.ak_pairs(v)
        kc = PO.BB.load_cache(v)
        boxes = PO.BB.load_boxes(v)
        vt, _ = PO.BB.vis_table(v, kc, boxes)
        cls_of = {o: b["label"] for o, b in boxes.items() if b["label"] in PO.BB.CLASSES}
        good = []
        for p in cand:
            js = [kc["ts"].index(t) for t in p["frames"]]
            px = {k + 1: {o: s["px"] for o, s in vt[j].items()} for k, j in enumerate(js)}
            tc = {k + 1: {o: (s["touch"] or not s["center_in"]) for o, s in vt[j].items()} for k, j in enumerate(js)}
            if len(BI.objects_from(cls_of, px, tc, 2)[0]) >= 2:
                good.append(p)
        return PO.pick(good, K["arkit"])
    except Exception as e:
        return repr(e)


def main():
    pools = json.loads((P5 / "data/pools.json").read_text())
    import csv
    meta = {m["video_id"]: m for m in csv.DictReader((PO.I9 / "data_arkit/raw/metadata.csv").open())}
    hs = [s for s, sp in pools["hypersim"].items() if sp == "train"]
    ak = [v for v, sp in pools["arkit"].items() if sp == "train"]
    rows = []
    with ProcessPoolExecutor(8) as ex:
        for s, ps in zip(hs, ex.map(hs_job, hs)):
            rows += [{**p, "split": "train"} for p in ps]
            print(s, len(ps), flush=True)
        for v, ps in zip(ak, ex.map(ak_job, [(v, meta[v]["fold"]) for v in ak])):
            if isinstance(ps, str):
                print(v, "ERR", ps)
                continue
            rows += [{**p, "split": "train", "fold": meta[v]["fold"]} for p in ps]
            print(v, len(ps), flush=True)
    for r in rows:
        r["pair_id"] = f"{r['source'][:2]}-{r['scene']}-{r['frames'][0]}-{r['frames'][1]}"
    rows.sort(key=lambda r: PO.hkey(r["pair_id"]))
    (P5 / "data/pairs_gt.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    from collections import Counter
    print(len(rows), Counter(r["source"] for r in rows))


if __name__ == "__main__":
    main()
