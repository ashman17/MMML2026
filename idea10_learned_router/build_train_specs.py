"""Synthetic TRAINING specs (no scenes, no geometry): sampled gold parses over a generic indoor vocabulary,
rendered as ABSTRACT structured cards for the generator subagents. The cards deliberately use a different,
structured format from the blind eval briefs (build_specs.py), so evaluation wording cannot be copied from them.

  python build_train_specs.py  -> specs/train_specs.jsonl, specs/train_batches/batch_XX.txt
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import schema as S

HERE = Path(__file__).resolve().parent
SEED = 777
N_SPECS = 1600
N_BATCHES = 8
VOCAB = """armchair, bathtub, bed, bench, bookcase, bookshelf, cabinet, ceiling fan, chair, chest of drawers, coat rack,
coffee table, computer monitor, couch, counter, cupboard, curtain, desk, desk lamp, dining table, dishwasher, door,
dresser, end table, fireplace, floor lamp, fridge, guitar, ironing board, kitchen island, lamp, laundry basket, laptop,
microwave, mirror, nightstand, office chair, ottoman, oven, painting, piano, picture frame, pillow, plant, potted plant,
printer, radiator, recliner, refrigerator, rug, shelf, shoe rack, shower, side table, sink, sofa, speaker, stool, stove,
table, television, toilet, towel rack, trash can, tv stand, vase, wardrobe, washing machine, water heater, window,
wall clock, whiteboard, filing cabinet, bar stool, bunk bed, crib, treadmill, aquarium, globe, standing fan, bean bag,
umbrella stand, heater, air conditioner, mailbox, fish tank, sculpture, cello, drum kit, easel, workbench, toolbox,
vacuum cleaner, dog bed, cat tree, high chair, changing table, rocking chair, futon, loveseat, sideboard, buffet,
hutch, china cabinet, wine rack, bar cart, pantry door, back door, window seat, bay window, skylight lamp, chandelier,
TV, sofa table, console table, hall tree, bookshelf unit, entertainment center, file box, storage bin""".replace("\n", " ")
OBJS = sorted({w.strip() for w in VOCAB.split(",") if w.strip()})

# mixture (fractions of N_SPECS)
MIX = {"ego": 0.17, "cardinal": 0.33, "observer": 0.27, "abstain": 0.23}
STYLES = ["plain", "chatty", "formal", "minimal", "wordy", "irrelevant-detail", "coreference", "question-first",
          "mini-scenario", "lowercase-with-small-typos"]
CARD_FORMS = ["as-is", "inverted", "heading", "treat-as", "any"]
OBS_FORMS = {"front": ["facing", "looking toward", "any"], "back": ["back-to", "behind-you", "any"],
             "left": ["on-left", "clock-position", "any"], "right": ["on-right", "clock-position", "any"]}
ABSTAIN = {
    "u_ego_no_view": ("unknown", "asks for left/right (or nearer/farther) of OBJ_T relative to OBJ_A from 'the camera' / 'the photographer' / 'the viewer' WITHOUT saying which of the two photos"),
    "u_card_no_premise": ("unknown", "asks the compass direction of OBJ_T from OBJ_A, but nothing fixes where north is"),
    "u_card_premise_no_dir": ("unknown", "mentions OBJ_C as a landmark for orientation but never says in which compass direction it lies; asks compass direction of OBJ_T from OBJ_A"),
    "u_obs_no_stand": ("unknown", "a person faces OBJ_C; asks where OBJ_T is relative to the person; never says where the person stands"),
    "u_obs_no_facing": ("unknown", "a person stands at OBJ_A; asks whether OBJ_T is to their left/right or in front/behind; orientation never given"),
    "u_pronoun_no_antecedent": ("unknown", "asks about 'it' / 'that thing' / 'the other one' relative to OBJ_A from photo V's camera, with no antecedent"),
    "u_bad_view": ("unknown", "two photos exist but the question uses the viewpoint of photo 3, 4 or 'the last-but-two' photo (non-existent)"),
    "u_missing_anchor": ("unknown", "asks for left/right of OBJ_T from photo V's camera relative to 'something' / 'the other object' that is never named"),
    "n_object_facing": ("unsupported", "says which compass direction OBJ_A itself faces (its front points e.g. south) and asks compass direction of OBJ_T from OBJ_A; nothing else fixes north"),
    "n_intrinsic": ("unsupported", "asks whether OBJ_T is on OBJ_A's own left/right or in front of/behind OBJ_A as defined by OBJ_A's own front side"),
    "n_compound": ("unsupported", "states OBJ_C is north (or another direction) of OBJ_A, then a person at OBJ_A faces a compass direction (e.g. 'facing west'); asks left/right of OBJ_T"),
    "n_distance": ("unsupported", "asks the distance / how many steps between OBJ_T and OBJ_A"),
    "n_between": ("unsupported", "asks whether OBJ_T is between OBJ_A and OBJ_C"),
    "n_count_size": ("unsupported", "asks which of OBJ_T / OBJ_A is bigger, or how many OBJ_Ts there are"),
    "n_camera_motion": ("unsupported", "asks how the camera moved (turned left/right, moved forward) between photo 1 and photo 2"),
    "n_visibility": ("unsupported", "asks whether OBJ_T is visible in photo V or what color OBJ_A is"),
}


def card(spec):
    """Abstract card shown to the training generator."""
    g, n = spec["gold"], spec["names"]
    lines = [f"id: {spec['id']}", f"style: {spec['style']}"]
    if spec["abstain"]:
        txt = ABSTAIN[spec["abstain"]][1].replace("OBJ_T", f'"{n["t"]}"').replace("OBJ_A", f'"{n["a"]}"') \
            .replace("OBJ_C", f'"{n["c"]}"').replace("photo V", f"photo {spec['v']}")
        lines += ["kind: NOT ANSWERABLE AS STATED", f"write a question that: {txt}"]
        return "\n".join(lines)
    if g["frame"] == "ego":
        lines += ["kind: camera viewpoint", f'locate: "{g["target"]}" relative to "{g["anchor"]}"',
                  f"viewpoint: camera of photo {g['ego_view']} (of two photos)", "answer space: left/right + nearer/farther"]
    elif g["frame"] == "cardinal":
        lines += ["kind: compass", f'locate: compass direction of "{g["target"]}" from "{g["anchor"]}"',
                  f'compass fact: "{g["pivot"]}" lies {g["pivot_dir"].upper()} of "{g["pivot_ref"]}"',
                  f"state the fact as: {spec['form']}"]
    else:
        lines += ["kind: person in the room", f'person stands at: "{g["anchor"]}"',
                  f'orientation fact: "{g["pivot"]}" is at the person\'s {g["pivot_dir"].upper()}',
                  f"state the fact as: {spec['form']}", f'locate: "{g["target"]}" relative to the person (front/back + left/right)']
    if spec.get("distractor"):
        lines.append(f'also mention (irrelevant): "{spec["distractor"]}"')
    return "\n".join(lines)


def main():
    rng = random.Random(SEED)
    specs = []
    kinds = []
    for k, f in MIX.items():
        kinds += [k] * round(f * N_SPECS)
    rng.shuffle(kinds)
    ab_keys = list(ABSTAIN)
    for i, k in enumerate(kinds):
        t, a, c, x = rng.sample(OBJS, 4)
        style = rng.choice(STYLES)
        spec = dict(id=f"tr-{i:04d}", style=style, names={"t": t, "a": a, "c": c}, abstain=None, form=None,
                    v=rng.choice([1, 2]), distractor=x if style in ("irrelevant-detail", "wordy") or rng.random() < 0.15 else None)
        gold = {kk: None for kk in S.KEYS}
        if k == "abstain":
            ab = ab_keys[i % len(ab_keys)]
            spec["abstain"] = ab
            gold["frame"] = ABSTAIN[ab][0]
        elif k == "ego":
            gold |= {"frame": "ego", "target": t, "anchor": a, "ego_view": spec["v"]}
        elif k == "cardinal":
            ref = a if rng.random() < 0.7 else t
            d = "north" if rng.random() < 0.3 else rng.choice(S.COMPASS)
            gold |= {"frame": "cardinal", "target": t, "anchor": a, "pivot": c, "pivot_ref": ref, "pivot_dir": d}
            spec["form"] = rng.choice(CARD_FORMS)
        else:
            d = "front" if rng.random() < 0.35 else rng.choice(["back", "left", "right"])
            gold |= {"frame": "observer", "target": t, "anchor": a, "pivot": c, "pivot_dir": d}
            spec["form"] = rng.choice(OBS_FORMS[d])
        spec["gold"] = gold
        specs.append(spec)
    (HERE / "specs").mkdir(exist_ok=True)
    (HERE / "specs/train_specs.jsonl").write_text("".join(json.dumps(s) + "\n" for s in specs))
    bdir = HERE / "specs/train_batches"
    bdir.mkdir(exist_ok=True)
    for b in range(N_BATCHES):
        chunk = specs[b::N_BATCHES]
        (bdir / f"batch_{b:02d}.txt").write_text("\n\n".join(card(s) for s in chunk) + "\n")
    print(len(specs), Counter(s["gold"]["frame"] for s in specs), Counter(s["style"] for s in specs).most_common(3))


if __name__ == "__main__":
    main()
