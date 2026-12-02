"""Build Hypersim/ARKit two-object reader items from cohort items + converted evidence (hypersim/convert.py).

  python3 -I idea9_learned_frame_reader/reader/build_hypersim.py NAME ITEMS_DIR EVIDENCE_JSON [--train] [--aug K]

--train enables training-only variation: cardinal premise direction rotated (50%; gold/options rotated with it),
template wording, real look-alike swaps (25%, from the role's alternative candidates), modality dropout,
and K extra GT-perturbed copies per item (synthetic evidence: GT positions/boxes + noise; no swaps).
Held-out sets (no --train) use the item's canonical question and the real evidence unchanged.
Answer = option letter.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
COMPASS = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"]
ROLE_NAME = {"A": "anchor", "B": "target", "C": "reference"}
IMG_MAX = 448
P_ROT, P_SWAP, P_NO_IMAGE, P_NO_EVIDENCE = 0.5, 0.25, 0.15, 0.10
TEMPL = {
    "ego": ["From the viewpoint of the camera that took image {v}, where is the {B} relative to the {A}?",
            "Seen from where image {v} was taken, is the {B} to the left or right of the {A}, and nearer or farther?",
            "Using the camera of image {v} as the viewer, describe where the {B} lies compared with the {A}."],
    "cardinal": ["The {C} is directly {d} of the {A}. In which direction is the {B} from the {A}?",
                 "Assume the {C} lies due {d} of the {A}. What compass direction points from the {A} to the {B}?",
                 "If the {A}-to-{C} direction is {d}, which way is the {B} from the {A}?"],
    "observer": ["Suppose you stand at the {A}, facing the {C}. Where is the {B} relative to you?",
                 "You are at the {A} looking toward the {C}. Is the {B} in front of or behind you, and on which side?",
                 "Standing by the {A} and facing the {C}, where would the {B} be?"],
}


def v3(x):
    return "(" + ", ".join(f"{float(c):+.3f}" for c in x) + ")"


def box1000(b):
    return "(" + ", ".join(str(int(round(1000 * float(c)))) for c in b) + ")"


def evidence_block(ev, roles):
    lines = ["Automatic 3D grounder output (may be noisy or wrong). 3D positions are in camera 1's frame "
             "(+x right, +y down, +z forward; arbitrary scale).",
             f"- estimated up direction: {v3(ev['up'])}",
             f"- camera 2: position {v3(ev['cam2_center'])}, viewing direction {v3(ev['cam2_forward'])}"]
    for r in roles:
        e = ev["roles"].get(r)
        if not e or not e["found"]:
            lines.append(f"- {ROLE_NAME[r]} '{e['phrase'] if e else '?'}': not found")
            continue
        seen = "; ".join(f"image {p['view']} box {box1000(p['box'])} conf {p['logodds']:+.1f}" for p in e["picks"])
        lines.append(f"- {ROLE_NAME[r]} '{e['phrase']}': {seen}; 3D position {v3(e['xyz'])}")
    return "\n".join(lines)


def rotate(label, k):
    return COMPASS[(COMPASS.index(label) + k) % 8]


QFILE = {}


def question(it, rng, train):
    s = it["spec"]
    if not train:
        return QFILE.get(it["id"], it["question_canonical"]), it["options"], it["gold_letter"]
    ft, k = it["frame_type"], 0
    opts = dict(it["options"])
    if ft == "cardinal" and rng.random() < P_ROT:
        k = rng.randrange(1, 8)
        opts = {L: rotate(o, k) for L, o in opts.items()}
    q = rng.choice(TEMPL[ft]).format(A=s["anchor"], B=s["target"], C=s["premise"], v=s["ego_view"], d=COMPASS[k])
    return q, opts, it["gold_letter"]  # rotating every option keeps the gold letter


def prompt(q, opts, ev, roles):
    o = "\n".join(f"{L}. {opts[L]}" for L in sorted(opts))
    body = (evidence_block(ev, roles) + "\n") if ev is not None else ""
    return f"{body}{q}\nOptions:\n{o}\nAnswer with the option letter only."


def swap(ev, rng):
    """Replace one role's selection by a real look-alike candidate (alternative) of the same role."""
    rs = [r for r, e in ev["roles"].items() if e.get("found") and e.get("alts")]
    if not rs:
        return None, None
    ev = json.loads(json.dumps(ev))
    r = rng.choice(rs)
    a = rng.choice(ev["roles"][r]["alts"])
    ev["roles"][r].update(xyz=a["xyz"], picks=[{k: a[k] for k in ("view", "box", "logodds", "xyz", "src")}])
    return ev, r


def synthetic(it, item_dir, rng):
    """GT-perturbed evidence: GT camera-1 positions/pose/up, random gauge scale, relative noise; GT-mask boxes."""
    g = it["gt_evidence"]
    X = {r: np.asarray(v, float) for r, v in g["X"].items()}
    s = rng.uniform(0.6, 1.5) / max(np.median([x[2] for x in X.values()]), 1e-3)
    R21, t21 = np.asarray(g["R_21"], float), np.asarray(g["t_21"], float) * s
    up = np.asarray(g["up"], float) + np.array([rng.gauss(0, 0.04) for _ in range(3)])
    roles = {}
    for r, x in X.items():
        xs = x * s
        xs = xs + np.array([rng.gauss(0, 0.08) for _ in range(3)]) * np.linalg.norm(xs)
        m = np.asarray(Image.open(item_dir / f"images/{it['id']}/mask_{r}.png")) > 127
        ys, xx = np.nonzero(m)
        h, w = m.shape
        b = [xx.min() / w, ys.min() / h, (xx.max() + 1) / w, (ys.max() + 1) / h]
        b = [min(max(c + rng.gauss(0, 0.01), 0.0), 1.0) for c in b]
        roles[r] = {"phrase": it["spec"][{"A": "anchor", "B": "target", "C": "premise"}[r]], "found": True,
                    "xyz": xs.round(4).tolist(),
                    "picks": [{"view": g["object_view"][r], "box": b, "logodds": round(rng.uniform(-1, 15), 1), "xyz": xs.round(4).tolist()}],
                    "alts": []}
    return {"roles": roles, "up": (up / np.linalg.norm(up)).round(4).tolist(), "cam2_center": (-R21.T @ t21).round(4).tolist(),
            "cam2_forward": (R21.T @ np.array([0, 0, 1.0])).round(4).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("items_dir"); ap.add_argument("evidence")
    ap.add_argument("--train", action="store_true"); ap.add_argument("--aug", type=int, default=0)
    ap.add_argument("--append", action="store_true", help="add to an existing dataset dir instead of replacing it")
    ap.add_argument("--qfile", default="", help="held-out: blind paraphrases (k=1) that the evidence was routed from")
    a = ap.parse_args()
    if a.qfile:
        QFILE.update({p["item"]: p["question"] for p in map(json.loads, Path(a.qfile).read_text().splitlines()) if p.get("k") == 1})
    src = Path(a.items_dir)
    items = [json.loads(l) for l in (src / "items.jsonl").read_text().splitlines() if l]
    evs = json.loads(Path(a.evidence).read_text())
    out = HERE / "data" / a.name
    if out.exists() and not a.append:
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(hashlib.sha256(a.name.encode()).hexdigest()[:8], 16))
    rows = []
    for it in items:
        if it["id"] not in evs:
            continue
        ev = evs[it["id"]]
        imgs = []
        for j, v in enumerate(it["views"], 1):
            dst = out / "images" / f"{it['id']}-{j}.jpg"
            if not dst.exists():
                im = Image.open(src / v["image"]).convert("RGB")
                im.thumbnail((IMG_MAX, IMG_MAX), Image.Resampling.BICUBIC)
                im.save(dst, quality=92)
            imgs.append(f"images/{dst.name}")
        roles = ["A", "B"] + (["C"] if it["frame_type"] in ("cardinal", "observer") else [])
        copies = [("real", ev)] + ([("synthetic", None)] * a.aug if a.train else [])
        for n, (kind, e) in enumerate(copies):
            if kind == "synthetic":
                e = synthetic(it, src, rng)
            q, opts, gold = question(it, rng, a.train)
            corr = "none"
            if a.train and kind == "real" and rng.random() < P_SWAP:
                e2, r = swap(e, rng)
                if e2 is not None:
                    e, corr = e2, f"lookalike_{r}"
            mod = "full"
            if a.train:
                u = rng.random()
                mod = "no_image" if u < P_NO_IMAGE else ("no_evidence" if u < P_NO_IMAGE + P_NO_EVIDENCE else "full")
            rows.append(dict(id=f"{it['id']}:{kind}{n}", images=[] if mod == "no_image" else imgs, img_max=IMG_MAX,
                             text=prompt(q, opts, None if mod == "no_evidence" else e, roles), answer=gold,
                             meta=dict(item=it["id"], kind=kind, frame_type=it["frame_type"], stratum=it["stratum"],
                                       divergent=it["divergent"], corruption=corr, modality=mod,
                                       symbolic=ev["symbolic"]["letter"] if kind == "real" and corr == "none" and (not a.train or q == it["question_canonical"]) else None,
                                       symbolic_abstain=ev["symbolic"]["abstain"], f1=ev.get("f1"), f2=ev.get("f2"))))
    mode = "a" if a.append else "w"
    with open(out / "items.jsonl", mode) as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    from collections import Counter
    print(len(rows), "rows ->", out, dict(Counter(r["meta"]["kind"] for r in rows)), dict(Counter(r["meta"]["corruption"] for r in rows)))


if __name__ == "__main__":
    main()
