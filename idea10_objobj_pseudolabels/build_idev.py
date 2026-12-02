"""Internal dev set (choosing the winner W only; never used for a gate). GT-labelled, internal-dev scenes only.

  python build_idev.py   -> data/idev/items.jsonl (+ data/idev/report.json)

Objects: GT instances of named classes, "seen" (>= 4000 px, not touching the border) in >= 1 view, unique by
confusable group (no other instance of the group with >= 100 px in either view). Gold = frames_v3 on GT centres;
margin >= 15 deg; planar distances >= 0.5 m. Wording: DEV templates (different from build_train.py templates).
Types: object-object (ego / rel_premise / cam_premise / observer) and camera-object (quadrant of X from camera k).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MMML = HERE.parent
sys.path.insert(0, str(HERE))
import labels as L  # noqa: E402
import frames_v3 as FV  # noqa: E402
import gt_hypersim as GT  # noqa: E402

sys.path.insert(0, str(MMML / "idea9_two_obj_transfer" / "stageB"))
import build_b as BB  # noqa: E402

SEEN_PX, ABSENT_PX, AMBIG_PX = 4000, 20, 100
MIN_MARGIN, MIN_DIST = 15.0, 0.5
PER_PAIR = 8
TARGET_OO, TARGET_CO = 100, 40
GROUPS = [{"cabinet", "dresser", "nightstand", "night stand", "shelves", "bookshelf", "shelf"}, {"table", "desk"},
          {"chair", "stool"}, {"stove", "oven"}, {"washer", "dishwasher"}, {"sofa"}, {"television", "tv_monitor"}]
HS_NAME = {"television": "TV", "nightstand": "night stand", "refrigerator": "refrigerator", "shelves": "shelves"}
HS_CLASSES = {"cabinet", "bed", "chair", "sofa", "table", "bookshelf", "picture", "counter", "desk", "shelves", "curtain",
              "dresser", "pillow", "refrigerator", "television", "towel", "box", "whiteboard", "nightstand", "toilet", "sink",
              "lamp", "bathtub", "bag", "door", "window"}

D_EGO = ["Picture the scene as the camera of Image {k} sees it. Is the {B} to the left or right of the {A}, and closer or farther?",
         "For the camera that captured Image {k}, which side of the {A} is the {B} on, and is it in front of or behind the {A}?",
         "Where is the {B} with respect to the {A} when viewed from the Image {k} camera?"]
D_CAM = ["Suppose north is the direction Image {k}'s camera was facing, rotated so that it faces {d}. In which direction is the {B} relative to the {A}?",
         "Image {k} was shot looking {d}. Going from the {A}, in which direction is the {B}?",
         "Say the camera for Image {k} faced {d}. What direction is the {B} from the {A}?"]
D_REL = ["Treat the {C} as being {d} of the {A}. Then where is the {B} with respect to the {A}?",
         "The {C} can be found {d} of the {A}. From the {A}, which direction leads to the {B}?",
         "Knowing that the {C} is {d} of the {A}, what direction is the {B} from the {A}?"]
D_OBS0 = ["Suppose you are standing next to the {A} looking at the {C}. Where is the {B} from where you stand?",
          "Position yourself at the {A}, eyes toward the {C}. Where does the {B} lie?"]
D_OBS180 = ["Suppose you are standing next to the {A}, looking away from the {C}. Where is the {B} from where you stand?",
            "Position yourself at the {A}, with the {C} behind you. Where does the {B} lie?"]
D_CO = ["When Image {k} was taken, where was the {X} relative to the camera?",
        "Relative to the position and facing of the camera in Image {k}, where is the {X}?"]
OPT_EGO = {"left and nearer": "left and nearer", "left and farther": "left and farther",
           "right and nearer": "right and nearer", "right and farther": "right and farther"}
OPT_QUAD = {"front-left": "front-left", "front-right": "front-right", "back-left": "back-left", "back-right": "back-right"}


def hk(s):
    return hashlib.sha256(f"p5-idev|{s}".encode()).hexdigest()


def group_of(c):
    for g in GROUPS:
        if c in g:
            return g
    return {c}


def objects_from(cls_of, px_of, touch_of, nview):
    """cls_of: {id: class}; px_of[v][id]; returns {name: id} for unique, seen objects and visibility."""
    seen = {}
    for i, c in cls_of.items():
        vs = [v for v in range(1, nview + 1) if px_of[v].get(i, 0) >= SEEN_PX and not touch_of[v].get(i, True)]
        if vs:
            seen[i] = vs
    out, vis = {}, {}
    for i, vs in seen.items():
        c = cls_of[i]
        g = group_of(c)
        if any(j != i and cls_of.get(j) in g and max(px_of[v].get(j, 0) for v in range(1, nview + 1)) >= AMBIG_PX for j in cls_of):
            continue
        absent = [v for v in range(1, nview + 1) if px_of[v].get(i, 0) < ABSENT_PX]
        out[c] = i
        vis[c] = {"seen": vs, "absent": absent}
    return out, vis


def stratum(vis, A, B):
    if set(vis[A]["seen"]) & set(vis[B]["seen"]):
        return "covis"
    if set(vis[A]["seen"]) <= set(vis[B]["absent"]) and set(vis[B]["seen"]) <= set(vis[A]["absent"]):
        return "cross"
    return None


def make_items(pr, geo, vis, cams_c, rng):
    names = sorted(vis)
    items = []
    for it in L.enumerate_specs(names, "idev|" + pr["pair_id"]):
        objs = it["objs"]
        st = stratum(vis, objs[0], objs[1])
        if st is None:
            continue
        if any(np.linalg.norm(FV.ground(geo["X"][o] - geo["X"][objs[0]], geo["up"])) < MIN_DIST for o in objs[1:]):
            continue
        try:
            opts = L.options_for(it, geo)
            g = FV.gold(it["spec"], geo, opts)
        except FV.FrameError:
            continue
        if g["margin_deg"] < MIN_MARGIN:
            continue
        items.append({"type": "obj_obj", "conv": it["conv"], "stratum": st, "spec": it["spec"], "options": opts, "gold": g})
    for X in names:
        for k in (1, 2):
            gc = {**geo, "X": {**geo["X"], "_cam": cams_c[k]}}
            spec = {"frame": "observer", "target": X, "anchor": None, "north": None,
                    "observer": {"at": "_cam", "facing": {"kind": "camera", "view": k}, "turn": 0}}
            if np.linalg.norm(FV.ground(gc["X"][X] - cams_c[k], geo["up"])) < MIN_DIST:
                continue
            g = FV.gold(spec, gc, list(OPT_QUAD))
            if g["margin_deg"] < MIN_MARGIN:
                continue
            st = "cross" if k in vis[X]["absent"] else ("covis" if k in vis[X]["seen"] else None)
            if st is None:
                continue
            items.append({"type": "cam_obj", "conv": "cam_obj", "stratum": st, "spec": spec, "options": list(OPT_QUAD), "gold": g})
    return items


def word(it, rng):
    sp, c = it["spec"], it["conv"]
    if c == "cam_obj":
        stem, omap = rng.choice(D_CO).format(k=sp["observer"]["facing"]["view"], X=sp["target"]), OPT_QUAD
    elif c == "ego":
        stem, omap = rng.choice(D_EGO).format(k=sp["ego_view"], A=sp["anchor"], B=sp["target"]), OPT_EGO
    elif c == "cam_premise":
        stem = rng.choice(D_CAM[1:]).format(k=sp["north"]["view"], d=sp["north"]["direction"], A=sp["anchor"], B=sp["target"])
        omap = {o: o.capitalize() for o in it["options"]}
    elif c == "rel_premise":
        stem = rng.choice(D_REL).format(C=sp["north"]["subject"], d=sp["north"]["direction"], A=sp["anchor"], B=sp["target"])
        omap = {o: o.capitalize() for o in it["options"]}
    else:
        tpl = D_OBS0 if sp["observer"]["turn"] == 0 else D_OBS180
        stem = rng.choice(tpl).format(A=sp["observer"]["at"], B=sp["target"], C=sp["observer"]["facing"]["object"])
        omap = OPT_QUAD
    opts = list(it["options"])
    rng.shuffle(opts)
    L_ = "ABCD"
    q = stem + "\nOptions: " + ", ".join(f"{L_[i]}: {omap[o]}" for i, o in enumerate(opts))
    return q, L_[opts.index(it["gold"]["answer"])]


def hs_pair(pr):
    gt = GT.PairGT(pr["scene"], pr["frames"])
    cls_of = {i: gt.cls_name(i) for i in gt.cls}
    cls_of = {i: c for i, c in cls_of.items() if c in HS_CLASSES}
    px = {k + 1: {i: st["px"] for i, st in gt.vis[f].items()} for k, f in enumerate(pr["frames"])}
    tc = {k + 1: {i: st["touch"] for i, st in gt.vis[f].items()} for k, f in enumerate(pr["frames"])}
    objs, vis = objects_from(cls_of, px, tc, 2)
    objs = {HS_NAME.get(c, c): i for c, i in objs.items()}
    vis = {HS_NAME.get(c, c): v for c, v in vis.items()}
    geo = gt.geo({n: gt.center(i) for n, i in objs.items()})
    cams_c = {k: np.asarray(c[1], float) for k, c in gt.cams.items()}
    return geo, vis, cams_c


def ak_pair(pr):
    BB.FOLD[pr["scene"]] = pr["fold"]
    kc = BB.load_cache(pr["scene"])
    boxes = BB.load_boxes(pr["scene"])
    vis_t, _ = BB.vis_table(pr["scene"], kc, boxes)
    js = [kc["ts"].index(t) for t in pr["frames"]]
    cls_of = {o: b["label"] for o, b in boxes.items() if b["label"] in BB.CLASSES}
    px = {k + 1: {o: st["px"] for o, st in vis_t[j].items()} for k, j in enumerate(js)}
    tc = {k + 1: {o: (st["touch"] or not st["center_in"]) for o, st in vis_t[j].items()} for k, j in enumerate(js)}
    objs, vis = objects_from(cls_of, px, tc, 2)
    nm = lambda c: BB.NAME.get(c, c)  # noqa: E731
    objs = {nm(c): i for c, i in objs.items()}
    vis = {nm(c): v for c, v in vis.items()}
    geo = {"X": {n: np.asarray(boxes[i]["c"], float) for n, i in objs.items()},
           "cams": {k + 1: np.asarray(kc["cams"][j][0])[:, 2] for k, j in enumerate(js)}, "up": np.array([0.0, 0.0, 1.0])}
    cams_c = {k + 1: np.asarray(kc["cams"][j][1], float) for k, j in enumerate(js)}
    return geo, vis, cams_c


def main():
    pairs = [json.loads(l) for l in (HERE / "data/pairs.jsonl").read_text().splitlines() if l.strip()]
    pairs = [p for p in pairs if p["split"] == "idev"]
    cand = []
    for pr in pairs:
        try:
            geo, vis, cams_c = hs_pair(pr) if pr["source"] == "hypersim" else ak_pair(pr)
        except Exception as e:
            print(pr["pair_id"], "ERR", repr(e))
            continue
        for it in make_items(pr, geo, vis, cams_c, None):
            it["pair_id"], it["scene"], it["source"] = pr["pair_id"], pr["scene"], pr["source"]
            it["_k"] = hk(pr["pair_id"] + json.dumps(it["spec"], sort_keys=True))
            cand.append(it)
    cand.sort(key=lambda r: r["_k"])
    picks, per_pair, cnt = [], Counter(), Counter()
    tgt = {"obj_obj": TARGET_OO, "cam_obj": TARGET_CO}
    for strict in (True, False):
        for it in cand:
            if it.get("_picked") or per_pair[it["pair_id"]] >= PER_PAIR or cnt[it["type"]] >= tgt[it["type"]]:
                continue
            if strict and cnt[(it["type"], it["stratum"])] >= tgt[it["type"]] // 2:
                continue
            if strict and it["type"] == "obj_obj" and cnt[(it["conv"],)] >= TARGET_OO * 0.3:
                continue
            it["_picked"] = True
            picks.append(it)
            per_pair[it["pair_id"]] += 1
            cnt[it["type"]] += 1
            cnt[(it["type"], it["stratum"])] += 1
            cnt[(it["conv"],)] += 1
    out = HERE / "data" / "idev"
    out.mkdir(parents=True, exist_ok=True)
    ext = {"hypersim": "jpg", "arkit": "png"}
    with (out / "items.jsonl").open("w") as f:
        for n, it in enumerate(picks):
            rng = random.Random(int(it["_k"][:8], 16))
            q, gold = word(it, rng)
            e = ext[it["source"]]
            f.write(json.dumps({"id": f"idev-{n:03d}", "type": it["type"], "conv": it["conv"], "stratum": it["stratum"],
                                "pair_id": it["pair_id"], "scene": it["scene"], "source": it["source"], "question": q, "gold": gold,
                                "gold_answer": it["gold"]["answer"], "margin_deg": it["gold"]["margin_deg"],
                                "image_paths": [f"data/images/{it['pair_id']}/view1.{e}", f"data/images/{it['pair_id']}/view2.{e}"]}) + "\n")
    rep = {"n_candidates": len(cand), "n_items": len(picks), "by": {str(k): v for k, v in Counter(
        (p["type"], p["stratum"], p["source"]) for p in picks).items()}, "conv": Counter(p["conv"] for p in picks)}
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
