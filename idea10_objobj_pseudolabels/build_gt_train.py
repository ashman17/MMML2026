"""Addendum A2: GT-labelled object-object training items (arm D) and the shuffled-label control (arm D_shuf).

  python build_gt_train.py poses_in    -> data/gt_train/pose_in.jsonl (train pairs, for modal_label.py::poses)
  python build_gt_train.py build       -> data/train_items/objobj_GT900.jsonl, objobj_GTSHUF900.jsonl, data/gt_train/report.json

Objects/gold: build_idev rules (GT, unique names, margin >= 15 deg, distances >= 0.5 m). Train-split pairs only.
Wording: build_train TRAINING templates. Pose text: VGGT R2/t2 from data/gt_train/poses.json.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_idev as BI  # noqa: E402
import build_train as BT  # noqa: E402

N_TARGET, PER_PAIR, MIN_N = 900, 6, 600
OUT = HERE / "data" / "gt_train"


def hk(s):
    return hashlib.sha256(f"p5-gttrain|{s}".encode()).hexdigest()


def train_pairs():
    """Union of data/pairs.jsonl (train split) and data/pairs_gt.jsonl (Addendum A3), by pair_id."""
    out = {}
    for f in ("data/pairs.jsonl", "data/pairs_gt.jsonl"):
        if (HERE / f).exists():
            for l in (HERE / f).read_text().splitlines():
                if l.strip():
                    p = json.loads(l)
                    if p["split"] == "train":
                        out.setdefault(p["pair_id"], p)
    return list(out.values())


def img_paths(p):
    e = "jpg" if p["source"] == "hypersim" else "png"
    return [f"data/images/{p['pair_id']}/view1.{e}", f"data/images/{p['pair_id']}/view2.{e}"]


def poses_in():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [{"id": p["pair_id"], "image_paths": img_paths(p)} for p in train_pairs()]
    assert all((HERE / q).exists() for r in rows for q in r["image_paths"]), "missing images"
    (OUT / "pose_in.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows))


def family(opts):
    return tuple(sorted(opts))


def build():
    poses = json.loads((OUT / "poses.json").read_text())
    cand = []
    for pr in train_pairs():
        try:
            geo, vis, cams_c = BI.hs_pair(pr) if pr["source"] == "hypersim" else BI.ak_pair(pr)
        except Exception as e:
            print(pr["pair_id"], "ERR", repr(e))
            continue
        for it in BI.make_items(pr, geo, vis, cams_c, None):
            if it["type"] != "obj_obj":
                continue
            it.update(pair=pr, _k=hk(pr["pair_id"] + json.dumps(it["spec"], sort_keys=True)))
            cand.append(it)
    cand.sort(key=lambda r: r["_k"])
    cap = {c: round(N_TARGET * s) for c, s in BT.SHARE.items()}
    picks, picked, per_pair, cell, ans = [], set(), Counter(), Counter(), Counter()
    for strict in (True, False):
        for i, it in enumerate(cand):
            c = it["conv"]
            if i in picked or per_pair[it["pair"]["pair_id"]] >= PER_PAIR or cell[c] >= cap[c]:
                continue
            if strict and cell[(c, it["stratum"])] >= cap[c] // 2:
                continue
            if ans[(c, it["gold"]["answer"])] >= 1.15 * cap[c] / 4:
                continue
            picks.append(it)
            picked.add(i)
            per_pair[it["pair"]["pair_id"]] += 1
            cell[c] += 1
            cell[(c, it["stratum"])] += 1
            ans[(c, it["gold"]["answer"])] += 1
    assert len(picks) >= MIN_N, f"only {len(picks)} GT items (< {MIN_N}): stop and ask"
    # shuffled control: permute answer meanings within (convention, option family)
    groups = defaultdict(list)
    for j, it in enumerate(picks):
        groups[(it["conv"], family(it["options"]))].append(j)
    shuf = {}
    rng = random.Random(20261201)
    for g, idx in sorted(groups.items()):
        answers = [picks[j]["gold"]["answer"] for j in idx]
        rng.shuffle(answers)
        shuf.update({j: a for j, a in zip(idx, answers)})
    dst = HERE / "data" / "train_items"
    dst.mkdir(parents=True, exist_ok=True)
    ext = {"hypersim": "jpg", "arkit": "png"}
    with (dst / "objobj_GT900.jsonl").open("w") as fd, (dst / "objobj_GTSHUF900.jsonl").open("w") as fs:
        for j, it in enumerate(picks):
            pr = it["pair"]
            seed = int(it["_k"][:8], 16)
            stem, opts, omap = BT.word({"spec": it["spec"], "conv": it["conv"], "options": it["options"]}, random.Random(seed))
            q = stem + "\nOptions: " + ", ".join(f"{'ABCD'[i]}: {omap[o]}" for i, o in enumerate(opts))
            base = {"pair_id": pr["pair_id"], "source": pr["source"], "scene": pr["scene"], "conv": it["conv"],
                    "stratum": it["stratum"], "q_text": q, "margin_deg": it["gold"]["margin_deg"],
                    "img1": f"images/{pr['pair_id']}/view1.{ext[pr['source']]}", "img2": f"images/{pr['pair_id']}/view2.{ext[pr['source']]}",
                    "R2": poses[pr["pair_id"]]["R2"], "t2": poses[pr["pair_id"]]["t2"]}
            fd.write(json.dumps({**base, "label_ans": it["gold"]["answer"], "gold": "ABCD"[opts.index(it["gold"]["answer"])]}) + "\n")
            fs.write(json.dumps({**base, "label_ans": shuf[j], "true_ans": it["gold"]["answer"],
                                 "gold": "ABCD"[opts.index(shuf[j])]}) + "\n")
    rep = {"n_candidates": len(cand), "n_items": len(picks), "n_pairs": len(per_pair), "n_scenes": len({p["pair"]["scene"] for p in picks}),
           "by_conv": Counter(p["conv"] for p in picks), "by_stratum": Counter(p["stratum"] for p in picks),
           "by_source": Counter(p["pair"]["source"] for p in picks),
           "by_conv_stratum": {f"{k[0]}|{k[1]}": v for k, v in Counter((p["conv"], p["stratum"]) for p in picks).items()},
           "shuf_label_unchanged": sum(shuf[j] == picks[j]["gold"]["answer"] for j in range(len(picks)))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    {"poses_in": poses_in, "build": build}[sys.argv[1]]()
