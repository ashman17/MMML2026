"""Build answer-free evaluation specs (dev + test) from the idea8/idea9 two-object cohorts (Hypersim + ARKitScenes).

Each cohort item supplies real object names and ground-truth 3D positions (gt_evidence). A spec picks a frame,
role assignment and premise convention, computes the oracle gold answer with schema.readout (kept out of the
blind author's brief), and renders a plain-language, answer-free brief for the blind wording author.

Splits are by SCENE (seeded hash); ARKitScenes scenes are all test. Usage:
  python build_specs.py            -> specs/dev_specs.jsonl, specs/test_specs.jsonl, specs/scene_split.json
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import schema as S

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COHORTS = {
    "i8_cohort": ROOT / "idea8_two_obj_routing/cohort/items.jsonl",
    "i8_cohort_v2": ROOT / "idea8_two_obj_routing/cohort_v2/items.jsonl",
    "i9_cohort_v3": ROOT / "idea9_two_obj_transfer/cohort_v3/items.jsonl",
    "i9_cohort_b": ROOT / "idea9_two_obj_transfer/cohort_b/items.jsonl",
}
SEED = 20261201
MIN_MARGIN = 12.0  # degrees from the nearest label boundary (oracle answer must be unambiguous)
TEST_FRAC_HYPERSIM = 0.55
QUOTA = {"test": {"canonical": 60, "convention": 100, "paraphrase": 50, "abstain": 70},
         "dev": {"canonical": 30, "convention": 50, "paraphrase": 25, "abstain": 35}}
SCENE_CAP = {"test": 12, "dev": 12}
PER_ITEM_FRAME = 3  # max specs per (item, frame)  # max answerable specs per scene
PLAIN_STYLES = ["plain", "casual", "formal", "terse", "verbose"]
HARD_STYLES = ["distractor", "pronoun", "reordered", "story"]
EXTRA_OBJECTS = ["rug", "plant", "clock", "mirror", "trash can", "vase", "ottoman", "radiator", "coat rack",
                 "laundry basket", "fan", "speaker", "stool", "curtain", "nightstand", "bench"]
STYLE_TEXT = {
    "plain": "Plain, direct question.",
    "casual": "Casual, conversational tone.",
    "formal": "Formal, precise wording.",
    "terse": "As short as possible while keeping every fact.",
    "verbose": "Long-winded, with some hedging or filler that does not change the meaning.",
    "distractor": "Add one irrelevant clause that mentions the {x} (it must not change what is asked).",
    "pronoun": "After first naming an object, refer back to it at least once with a pronoun such as 'it' or 'that one'.",
    "reordered": "Put the actual question first and the setup facts after it.",
    "story": "Embed the question in a short everyday scenario (one or two sentences of context).",
}


def h(s: str) -> float:
    return int(hashlib.sha256(f"{SEED}|{s}".encode()).hexdigest()[:12], 16) / 16 ** 12


def load_items():
    items = []
    for tag, p in COHORTS.items():
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            it = json.loads(line)
            src = it["source"]
            names = {"A": it["spec"]["anchor"], "B": it["spec"]["target"]}
            if it["spec"].get("premise"):
                names["C"] = it["spec"]["premise"]
            g = it["gt_evidence"]
            R21 = np.asarray(g["R_21"], float)
            items.append(dict(uid=f"{tag}:{it['id']}", cohort=tag, dataset=src["dataset"], scene=f"{src['dataset']}:{src['scene']}",
                              names={k: v.lower() for k, v in names.items()}, X=g["X"], up=g["up"],
                              cam_fwd={1: [0.0, 0.0, 1.0], 2: (R21.T @ np.array([0.0, 0.0, 1.0])).tolist()}))
    return items


def scene_split(items):
    scenes = sorted({i["scene"] for i in items})
    split = {}
    for s in scenes:
        split[s] = "test" if s.startswith("ARKitScenes") or h(s) < TEST_FRAC_HYPERSIM else "dev"
    return split


# ----------------------------------------------------------------------------- answerable spec candidates


def cand_specs(it):
    """All (parse, kind, form) candidates for one item, with oracle answers. parse uses object KEYS."""
    out = []
    keys = sorted(it["X"])
    for t, a in itertools.permutations(keys, 2):
        for v in (1, 2):
            out.append(({"frame": "ego", "target": t, "anchor": a, "ego_view": v}, "ego", None))
    if len(keys) == 3:
        for t, a, c in itertools.permutations(keys, 3):
            for d in S.COMPASS:
                for ref in (a, t):
                    for form in ("straight", "inverted", "vector"):
                        kind = "card_north" if (d == "north" and ref == a and form == "straight") else "card_conv"
                        out.append(({"frame": "cardinal", "target": t, "anchor": a, "pivot": c, "pivot_ref": ref, "pivot_dir": d}, kind, form))
            for d in S.REL:
                out.append(({"frame": "observer", "target": t, "anchor": a, "pivot": c, "pivot_dir": d},
                            "obs_front" if d == "front" else "obs_conv", None))
    res = []
    for p, kind, form in out:
        full = {k: None for k in S.KEYS} | p
        lab, margin = S.readout(full, it["X"], it["up"], {int(k): v for k, v in it["cam_fwd"].items()})
        if margin >= MIN_MARGIN:
            res.append(dict(parse=full, kind=kind, form=form, answer=lab, margin=round(margin, 1)))
    return res


def premise_sentence(p, n, form):
    piv, ref, d = n[p["pivot"]], n[p["pivot_ref"]], p["pivot_dir"]
    if form == "straight":
        return f"the {piv} is due {d} of the {ref}"
    if form == "inverted":
        return f"the {ref} is due {S.opposite(d)} of the {piv}"
    return f"walking in a straight line from the {ref} to the {piv} means heading {d}"


OBS_FACT = {
    "front": "they are facing the {c}",
    "back": "the {c} is directly behind them (their back is turned to it)",
    "left": "the {c} is directly to their left",
    "right": "the {c} is directly to their right",
}


def brief_answerable(p, n, form):
    t, a = n[p["target"]], n[p["anchor"]]
    if p["frame"] == "ego":
        return (f"Two photos of one room. Ask where the {t} is relative to the {a}, as seen from the camera that took "
                f"photo {p['ego_view']} (left or right of it, and nearer to or farther from that camera). "
                f"The photo must be identified unambiguously (first/second, photo 1/2, image 1/2, etc.).")
    if p["frame"] == "cardinal":
        return (f"A room is given an imaginary compass. Fact to state: {premise_sentence(p, n, form)}. "
                f"Ask for the compass direction (north, northeast, ...) of the {t} as seen from the {a}. "
                f"Keep the stated fact's meaning exactly (you may reword it, but do not swap which object is "
                f"north/south/... of which).")
    c = n[p["pivot"]]
    return (f"A person stands at the {a}; {OBS_FACT[p['pivot_dir']].format(c=c)}. Ask where the {t} is relative to "
            f"that person (in front or behind, and to the left or right). You may address the reader as 'you' "
            f"or describe a third person.")


# ----------------------------------------------------------------------------- abstention specs

ABSTAIN_KINDS = {
    # under-specified -> gold frame "unknown"
    "u_ego_no_view": ("unknown", "Ask where the {t} is relative to the {a} 'from the camera's point of view' or 'as the photographer saw it', "
                      "but do NOT say which of the two photos is meant (the question must be ambiguous between them)."),
    "u_card_no_premise": ("unknown", "Ask for the compass direction (north, east, ...) of the {t} from the {a}, but give NO information "
                          "that fixes where north is (no object is said to be north/south/... of anything)."),
    "u_obs_no_stand": ("unknown", "Say that someone is facing the {c} and ask where the {t} is relative to them (front/back, left/right), "
                       "but do NOT say where the person is standing."),
    "u_obs_no_facing": ("unknown", "Say that someone is standing at the {a} and ask whether the {t} is on their left or right, "
                        "but do NOT say which way they are facing or what is in front of/behind them."),
    "u_pronoun": ("unknown", "Ask where 'it' (or 'that thing') is relative to the {a} as seen from the camera of photo {v}, "
                  "without ever saying what 'it' refers to. No earlier sentence may name the object."),
    "u_third_photo": ("unknown", "There are only two photos. Ask where the {t} is relative to the {a} as seen from the camera of a "
                      "THIRD or fourth photo (one that does not exist)."),
    # unsupported by the pipeline -> gold frame "unsupported"
    "n_object_facing": ("unsupported", "State which compass direction the {a} itself FACES (its front side points, e.g., west) and ask "
                        "for the compass direction of the {t} from the {a}. No other object is said to be north/south/... of anything."),
    "n_intrinsic": ("unsupported", "Ask whether the {t} is to the {a}'s own left or right, as defined by the way the {a} itself is "
                    "oriented (its front), not by any camera or person."),
    "n_compound": ("unsupported", "Combine two conventions: state that the {c} is due north of the {a}, then say a person stands at "
                   "the {a} facing east (a compass direction, not an object), and ask whether the {t} is on their left or right."),
    "n_distance": ("unsupported", "Ask how far apart the {t} and the {a} are (a distance, in meters or steps), not a direction."),
    "n_between": ("unsupported", "Ask whether the {t} lies between the {a} and the {c}."),
    "n_count_size": ("unsupported", "Ask which is larger, the {t} or the {a}, or how many {t}s are in the room."),
}


def main():
    rng = random.Random(SEED)
    items = load_items()
    split = scene_split(items)
    specs = {"dev": [], "test": []}
    for sp in ("dev", "test"):
        pool = [i for i in items if split[i["scene"]] == sp]
        per_scene = Counter()
        cands = []
        for it in pool:
            for c in cand_specs(it):
                cands.append((it, c))
        rng.shuffle(cands)
        bykind = defaultdict(list)
        for it, c in cands:
            bykind[c["kind"]].append((it, c))
        used = set()
        per_frame = Counter()

        def take(kinds, n, stratum, styles):
            got = 0
            # round-robin over kinds so frames/conventions are balanced
            idx = {k: 0 for k in kinds}
            while got < n:
                progressed = False
                for k in kinds:
                    lst = bykind[k]
                    while idx[k] < len(lst):
                        it, c = lst[idx[k]]
                        idx[k] += 1
                        key = (it["uid"], json.dumps(c["parse"], sort_keys=True))
                        items_in_scene = per_scene[it["scene"]]
                        # one spec per (item, frame) to spread items; cap per scene
                        ik = (it["uid"], c["parse"]["frame"])
                        if key in used or per_frame[ik] >= PER_ITEM_FRAME or items_in_scene >= SCENE_CAP[sp]:
                            continue
                        used.add(key); per_frame[ik] += 1
                        per_scene[it["scene"]] += 1
                        n_ = it["names"]
                        style = rng.choice(styles)
                        extra = [x for x in EXTRA_OBJECTS if x not in n_.values()]
                        x = rng.choice(extra)
                        gold = {k: (n_[v] if k in ("target", "anchor", "pivot", "pivot_ref") and v else v) for k, v in c["parse"].items()}
                        specs[sp].append(dict(
                            id=f"{sp}-{len(specs[sp]):03d}", split=sp, stratum=stratum, kind=c["kind"], form=c["form"],
                            item=it["uid"], scene=it["scene"], dataset=it["dataset"], style=style,
                            style_text=STYLE_TEXT[style].format(x=x), brief=brief_answerable(c["parse"], n_, c["form"]),
                            gold_parse=gold, obj_keys=c["parse"], names=n_, gold_answer=c["answer"], margin=c["margin"]))
                        got += 1
                        progressed = True
                        break
                    if got >= n:
                        break
                if not progressed:
                    raise SystemExit(f"{sp}/{stratum}: ran out of candidates at {got}/{n}")

        q = QUOTA[sp]
        take(["ego", "card_north", "obs_front"], q["canonical"], "canonical", PLAIN_STYLES)
        take(["card_conv", "card_conv", "obs_conv"], q["convention"], "convention", PLAIN_STYLES)
        take(["ego", "card_north", "card_conv", "obs_front", "obs_conv"], q["paraphrase"], "paraphrase", HARD_STYLES)
        # abstention specs: names from 3-object items of this split
        tri = [i for i in pool if len(i["X"]) == 3]
        kinds = list(ABSTAIN_KINDS)
        for j in range(q["abstain"]):
            k = kinds[j % len(kinds)]
            it = rng.choice(tri)
            t, a, c = rng.sample(sorted(it["X"]), 3)
            n_ = it["names"]
            frame, text = ABSTAIN_KINDS[k]
            style = rng.choice(PLAIN_STYLES + ["story", "reordered"])
            specs[sp].append(dict(
                id=f"{sp}-{len(specs[sp]):03d}", split=sp, stratum="abstain", kind=k, form=None, item=it["uid"],
                scene=it["scene"], dataset=it["dataset"], style=style, style_text=STYLE_TEXT[style],
                brief=text.format(t=n_[t], a=n_[a], c=n_[c], v=rng.choice([1, 2])),
                gold_parse={kk: None for kk in S.KEYS} | {"frame": frame}, obj_keys=None, names=n_,
                gold_answer=None, margin=None))
    (HERE / "specs").mkdir(exist_ok=True)
    for sp in ("dev", "test"):
        (HERE / "specs" / f"{sp}_specs.jsonl").write_text("".join(json.dumps(s) + "\n" for s in specs[sp]))
    (HERE / "specs/scene_split.json").write_text(json.dumps(
        {"seed": SEED, "split": split, "items": {i["uid"]: split[i["scene"]] for i in items}}, indent=1))
    for sp in ("dev", "test"):
        c = Counter((s["stratum"], s["kind"]) for s in specs[sp])
        print(sp, len(specs[sp]), "scenes", len({s["scene"] for s in specs[sp]}), dict(sorted(c.items())))
        print("  frames", Counter(s["gold_parse"]["frame"] for s in specs[sp]), "datasets", Counter(s["dataset"] for s in specs[sp]))


if __name__ == "__main__":
    main()
