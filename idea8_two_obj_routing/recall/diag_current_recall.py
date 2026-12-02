"""Dev-only: candidate recall of the CURRENT extractor (Qwen 2D boxes + 640 retry + GDINO top-2) per GT role.

For every dev item and every role of its GT spec, in the GT object view:
  box recall  = some candidate box has IoU >= thr with the GT mask's bounding box
  mask recall = some candidate SAM mask has IoU >= thr with the GT mask (518 grid)
Failure taxonomy at 0.3: phrase (routed phrase != spec name), detect (no box), segment (box ok, mask not).
"""
import collections, json, pickle, sys
from pathlib import Path
import numpy as np
from PIL import Image
H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H)); sys.path.insert(0, str(H / "cohort"))
import analyze as A

DEV_RUNS = [("results/run_full_20261129_233145", "cohort", ("calib", "test")),
            ("results/run_full_cohort_v2_v2_20261130_004330", "cohort_v2", ("test",))]
ROLE_KEY = {"A": "anchor", "B": "target", "C": "premise"}


def grid(m):
    w, h = m.size; s = max(w, h); c = Image.new("L", (s, s), 0); c.paste(m, ((s - w) // 2, (s - h) // 2))
    return np.asarray(c.resize((518, 518), Image.Resampling.NEAREST)) > 127


def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / max(u, 1e-9)


def gt_role_table(ev_key="cands", runs=DEV_RUNS, load=None):
    """Yields one dict per (item, role) with best box/mask IoU and the source of the best mask."""
    out = []
    for run, cohort, splits in runs:
        ev, items, _ = A.load(H / run, cohort) if load is None else load(run, cohort)
        for iid, it in items.items():
            if it["split"] not in splits or iid not in ev["ground"]:
                continue
            g = ev["ground"][iid]
            roles = ["A", "B"] + (["C"] if it["frame_type"] in ("cardinal", "observer") else [])
            for r in roles:
                v = it["gt_evidence"]["object_view"][r]
                m = Image.open(H / cohort / f"images/{iid}/mask_{r}.png").convert("L")
                ma = np.asarray(m) > 127; ys, xs = np.nonzero(ma); W, Hh = m.size
                gbox = [xs.min() / W, ys.min() / Hh, (xs.max() + 1) / W, (ys.max() + 1) / Hh]
                gm = grid(m)
                bb, bm, src = 0.0, 0.0, None
                for c in g[ev_key].get(r, []):
                    if c["view"] != v:
                        continue
                    bb = max(bb, box_iou(c["box"], gbox))
                    cm = np.unpackbits(c["mask_bits"])[:518 * 518].reshape(518, 518).astype(bool)
                    iou = (cm & gm).sum() / max(1, (cm | gm).sum())
                    if iou > bm:
                        bm, src = iou, c["src"]
                out.append({"id": iid, "cohort": cohort, "role": r, "stratum": it["stratum"], "view": v,
                            "spec_name": it["spec"][ROLE_KEY[r]], "phrase": g["phrases"].get(r),
                            "px": it["diagnostics"]["mask_px"][r], "box_iou": bb, "mask_iou": bm, "src": src,
                            "n_cand_view": sum(c["view"] == v for c in g[ev_key].get(r, []))})
    return out


if __name__ == "__main__":
    T = gt_role_table()
    n = len(T)
    for thr in (0.3, 0.5):
        print(f"thr {thr}: box recall {sum(t['box_iou'] >= thr for t in T)}/{n}   mask recall {sum(t['mask_iou'] >= thr for t in T)}/{n}")
    cat = collections.Counter()
    for t in T:
        if t["mask_iou"] >= 0.3:
            cat["ok"] += 1
        elif (t["phrase"] or "").strip().lower() != t["spec_name"].lower():
            cat["phrase_differs"] += 1
        elif t["box_iou"] < 0.3:
            cat["detect_miss"] += 1
        else:
            cat["segment_miss"] += 1
    print(dict(cat))
    print("mask-recall by size tercile:")
    px = np.array([t["px"] for t in T]); qs = np.quantile(px, [1 / 3, 2 / 3])
    for lo, hi, nm in ((0, qs[0], "small"), (qs[0], qs[1], "mid"), (qs[1], 1e12, "large")):
        S = [t for t in T if lo <= t["px"] < hi]
        print(f"  {nm:5s} ({lo:.0f}-{hi:.0f}px) {sum(t['mask_iou'] >= 0.3 for t in S)}/{len(S)}")
    print("best-mask source among hits:", collections.Counter(t["src"] for t in T if t["mask_iou"] >= 0.3))
    print("candidates per role-view:", collections.Counter(t["n_cand_view"] for t in T))
    print("\nmisses:")
    for t in T:
        if t["mask_iou"] < 0.3:
            print(f"  {t['id']:14s} {t['role']} v{t['view']} {t['stratum']:5s} spec={t['spec_name']!r:22s} phrase={t['phrase']!r:24s} px={t['px']:6d} box={t['box_iou']:.2f} mask={t['mask_iou']:.2f} n={t['n_cand_view']}")


def loc3d_table(runs=DEV_RUNS, rel=0.15):
    """3D localization recall: some candidate (GT view) lifts within rel * |oracle| of the oracle-mask lift."""
    out = []
    for run, cohort, splits in runs:
        ev, items, _ = A.load(H / run, cohort)
        for iid, it in items.items():
            if it["split"] not in splits or iid not in ev["ground"]:
                continue
            g = ev["ground"][iid]
            roles = ["A", "B"] + (["C"] if it["frame_type"] in ("cardinal", "observer") else [])
            for r in roles:
                o = g["oracle"].get(r)
                if o is None:
                    out.append(None); continue
                X = np.asarray(o["rep_dp"], float)
                v = it["gt_evidence"]["object_view"][r]
                d = [np.linalg.norm(np.asarray(c["lift"]["rep_dp"], float) - X) / np.linalg.norm(X)
                     for c in g["cands"].get(r, []) if c["lift"] is not None and c["view"] == v]
                out.append(min(d) if d else np.inf)
    return out
