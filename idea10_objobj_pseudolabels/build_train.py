"""Build the P5 object-object training files (G900, G1800, O900) from labeler runs.

  python build_train.py TAG [TAG ...]   -> data/train_items/objobj_{G900,G1800,O900}.jsonl + data/train_items/report.json

Eligible tuple: grounder label gate-accepted (s4 >= 0.8, s1 >= -2, margin >= 11.5 deg, separation rule) AND the
one-pass labeler has positions for every object (so O900 can label the identical tuple).
Sampling (seeded hash order): <= 8 tuples per pair; conventions ego 30 / rel_premise 25 / cam_premise 20 /
observer 25 %; within each convention half cross-view (shortfall filled with co-visible); answer counts per
convention capped at 1.15x uniform. G900 is the first 900 picks, G1800 continues the same order (G900 subset).
Wording: hand-written TRAINING templates (below), never used for evaluation.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import labels as L  # noqa: E402

SHARE = {"ego": 0.30, "rel_premise": 0.25, "cam_premise": 0.20, "observer": 0.25}
PER_PAIR = 8

T_EGO = [
    "From the viewpoint of the camera that took Image {k}, where is the {B} relative to the {A}?",
    "Looking from where Image {k} was taken, is the {B} left or right of the {A}, and is it nearer or farther away?",
    "Seen from the position of the Image {k} camera, how is the {B} placed with respect to the {A}?",
    "Take the perspective of whoever photographed Image {k}. Where does the {B} sit compared with the {A}?",
    "Relative to the {A}, where would the {B} appear from camera {k}'s point of view?",
    "Using the camera of Image {k} as the reference, describe where the {B} is compared to the {A}.",
]
O_EGO = [
    {"left and nearer": "left and nearer", "left and farther": "left and farther", "right and nearer": "right and nearer", "right and farther": "right and farther"},
    {"left and nearer": "to the left, closer to the camera", "left and farther": "to the left, farther from the camera",
     "right and nearer": "to the right, closer to the camera", "right and farther": "to the right, farther from the camera"},
    {"left and nearer": "left side, in front of it", "left and farther": "left side, behind it",
     "right and nearer": "right side, in front of it", "right and farther": "right side, behind it"},
]
T_CAM = [
    "Assume Image {k} was taken facing {d}. In which direction is the {B} from the {A}?",
    "The camera that took Image {k} was pointing {d}. Which direction is the {B} from the {A}?",
    "Suppose the view in Image {k} looks toward the {d}. Where is the {B} located relative to the {A}, by compass direction?",
    "If the photographer of Image {k} was facing {d}, what is the direction from the {A} to the {B}?",
    "Treat the viewing direction of Image {k} as {d}. In which compass direction does the {B} lie from the {A}?",
    "Given that Image {k} faces {d}, which way is the {B} from the {A}?",
]
T_REL = [
    "The {C} is {d} of the {A}. In which direction is the {B} from the {A}?",
    "Suppose the {C} lies to the {d} of the {A}. Which direction is the {B} from the {A}?",
    "Given that the {C} is located {d} of the {A}, where is the {B} relative to the {A}?",
    "Take it as known that the {C} sits {d} of the {A}. What is the compass direction from the {A} to the {B}?",
    "If the {C} is {d} from the {A}, which way would you go from the {A} to reach the {B}?",
    "With the {C} {d} of the {A}, in what direction does the {B} lie from the {A}?",
]
T_OBS0 = [
    "Imagine standing at the {A} and facing the {C}. Where is the {B} relative to you?",
    "You are at the {A}, looking toward the {C}. Where is the {B}?",
    "Picture yourself at the {A}, turned to face the {C}. In which direction is the {B} from you?",
    "Stand by the {A} so that the {C} is straight ahead. Where would the {B} be?",
    "From the {A}, facing the {C}, describe where the {B} is.",
    "If you stood at the {A} with the {C} directly in front of you, where would the {B} be?",
]
T_OBS180 = [
    "Imagine standing at the {A} with your back to the {C}. Where is the {B} relative to you?",
    "You are at the {A}, facing directly away from the {C}. Where is the {B}?",
    "Picture yourself at the {A}, turned so the {C} is behind you. In which direction is the {B}?",
    "Stand by the {A} so that the {C} is directly behind you. Where would the {B} be?",
    "From the {A}, facing away from the {C}, describe where the {B} is.",
    "If you stood at the {A} with the {C} at your back, where would the {B} be?",
]
O_OBS = [
    {"front-left": "front-left", "front-right": "front-right", "back-left": "back-left", "back-right": "back-right"},
    {"front-left": "in front of you, to the left", "front-right": "in front of you, to the right",
     "back-left": "behind you, to the left", "back-right": "behind you, to the right"},
]


def hk(s):
    return hashlib.sha256(f"p5-train|{s}".encode()).hexdigest()


def word(row, rng):
    sp, c = row["spec"], row["conv"]
    A, B = sp["anchor"] or sp["observer"]["at"], sp["target"]
    if c == "ego":
        stem = rng.choice(T_EGO).format(k=sp["ego_view"], A=A, B=B)
        omap = rng.choice(O_EGO)
    elif c == "cam_premise":
        stem = rng.choice(T_CAM).format(k=sp["north"]["view"], d=sp["north"]["direction"], A=A, B=B)
        omap = {o: o.capitalize() for o in row["options"]}
    elif c == "rel_premise":
        stem = rng.choice(T_REL).format(C=sp["north"]["subject"], d=sp["north"]["direction"], A=A, B=B)
        omap = {o: o.capitalize() for o in row["options"]}
    else:
        C = sp["observer"]["facing"]["object"]
        stem = rng.choice(T_OBS0 if sp["observer"]["turn"] == 0 else T_OBS180).format(A=A, B=B, C=C)
        omap = rng.choice(O_OBS)
    opts = list(row["options"])
    rng.shuffle(opts)
    return stem, opts, omap


def to_item(row, lab, rng_seed, pair, pose):
    rng = random.Random(rng_seed)
    stem, opts, omap = word(row, rng)
    letters = "ABCD"
    gold = letters[opts.index(row[lab]["ans"])]
    q = stem + "\nOptions: " + ", ".join(f"{letters[i]}: {omap[o]}" for i, o in enumerate(opts))
    img = {"hypersim": "images/{p}/view{k}.jpg", "arkit": "images/{p}/view{k}.png"}
    if pair["source"] == "sat":
        i1, i2 = f"sat/{pair['gidx']}_1.png", f"sat/{pair['gidx']}_2.png"
    else:
        i1, i2 = img[pair["source"]].format(p=pair["pair_id"], k=1), img[pair["source"]].format(p=pair["pair_id"], k=2)
    return {"pair_id": pair["pair_id"], "source": pair["source"], "conv": row["conv"], "stratum": row["stratum"],
            "label_ans": row[lab]["ans"], "q_text": q, "gold": gold, "img1": i1, "img2": i2,
            "R2": pose["R2c"].tolist(), "t2": pose["t2c"].tolist()}


def main(*tags):
    pairs = {}
    for f in ("data/pairs.jsonl", "data/sat_pairs.jsonl"):
        for l in (HERE / f).read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                pairs[r["pair_id"]] = r
    recs = {}
    for t in tags:
        for p in sorted((HERE / "results" / "label_runs" / t).glob("batch_*.pkl")):
            recs.update(pickle.loads(p.read_bytes())["pairs"])
    elig, n_rows = [], 0
    for pid, rec in recs.items():
        if pairs[pid]["split"] != "train":
            continue
        rows, _ = L.label_pair(rec)
        n_rows += len(rows)
        for r in rows:
            if r["G"]["accepted"] and r["O"] is not None:
                elig.append({**r, "pose": rec["pose"]})
    elig.sort(key=lambda r: hk(f"{r['pair_id']}|{json.dumps(r['spec'], sort_keys=True)}"))
    target = 1800
    cap_conv = {c: round(target * s) for c, s in SHARE.items()}
    picks, picked, per_pair, cell, ans = [], set(), Counter(), Counter(), Counter()
    for strict in (True, False):
        for i, r in enumerate(elig):
            if i in picked or per_pair[r["pair_id"]] >= PER_PAIR:
                continue
            c = r["conv"]
            if cell[c] >= cap_conv[c]:
                continue
            if strict and cell[(c, r["stratum"])] >= cap_conv[c] // 2:
                continue
            if ans[(c, r["G"]["ans"])] >= 1.15 * cap_conv[c] / 4:
                continue
            picks.append(r)
            picked.add(i)
            per_pair[r["pair_id"]] += 1
            cell[c] += 1
            cell[(c, r["stratum"])] += 1
            ans[(c, r["G"]["ans"])] += 1
    out = HERE / "data" / "train_items"
    out.mkdir(parents=True, exist_ok=True)
    sets = {"G900": [(r, "G") for r in picks[:900]], "G1800": [(r, "G") for r in picks[:1800]], "O900": [(r, "O") for r in picks[:900]]}
    for name, lst in sets.items():
        with (out / f"objobj_{name}.jsonl").open("w") as f:
            for r, lab in lst:
                seed = int(hk(r["pair_id"] + json.dumps(r["spec"], sort_keys=True))[:8], 16)
                f.write(json.dumps(to_item(r, lab, seed, pairs[r["pair_id"]], r["pose"])) + "\n")
    rep = {"n_pairs": len(recs), "n_rows": n_rows, "n_eligible": len(elig), "n_picked": len(picks),
           "G900": {"conv": Counter(r["conv"] for r, _ in sets["G900"]), "stratum": Counter(r["stratum"] for r, _ in sets["G900"]),
                    "source": Counter(pairs[r["pair_id"]]["source"] for r, _ in sets["G900"])},
           "G1800": {"conv": Counter(r["conv"] for r, _ in sets["G1800"]), "stratum": Counter(r["stratum"] for r, _ in sets["G1800"]),
                     "source": Counter(pairs[r["pair_id"]]["source"] for r, _ in sets["G1800"])},
           "O900_label_differs_from_G": sum(r["O"]["ans"] != r["G"]["ans"] for r, _ in sets["O900"])}
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
