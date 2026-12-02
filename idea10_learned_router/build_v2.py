"""Round 2 (answer-space-cue fix): fresh eval specs with CUE-FREE wording + cue-free training cards.

Round 1 found that L8 rejects answerable questions that never name the answer space ("where is the TV relative
to this person?"), because every training card and blind brief named it. Round 2:
  * training: 500 new synthetic specs whose cards tell the generator NOT to spell out the possible answers;
  * eval: fresh specs from the SAME dev/test scene split, excluding every (item, parse) already used in round 1,
    worded by NEW blind authors; most briefs forbid naming the answer space.

  python build_v2.py  -> specs/v2_{dev,test}_specs.jsonl, specs/train_cf_specs.jsonl, specs/train_cf_batches/*.txt
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import build_specs as B
import build_train_specs as T
import schema as S

HERE = Path(__file__).resolve().parent
SEED = 20261202
CUE_FREE_NOTE = ("Do NOT spell out the possible answers: no 'left or right', 'nearer or farther', 'in front or behind', "
                 "'which compass direction (north, east, ...)' or similar lists. Just ask where it is / which way it is / "
                 "how it is positioned, as people often do.")
QUOTA = {  # answerable cue-free by kind, answerable cued (any kind), abstain (cue-free briefs)
    "test": {"cf": {"ego": 14, "card_north": 13, "obs_front": 13, "card_conv": 50, "obs_conv": 30}, "cued": 40, "abstain": 40},
    "dev": {"cf": {"ego": 8, "card_north": 7, "obs_front": 7, "card_conv": 18, "obs_conv": 10}, "cued": 15, "abstain": 20},
}


def cf_brief(p, n, form):
    t, a = n[p["target"]], n[p["anchor"]]
    if p["frame"] == "ego":
        return (f"Two photos of one room. Ask where the {t} is relative to the {a}, as seen from the camera that took "
                f"photo {p['ego_view']}. The photo must be identified unambiguously (first/second, photo 1/2, image 1/2, etc.). "
                + CUE_FREE_NOTE)
    if p["frame"] == "cardinal":
        return (f"A room is given an imaginary compass. Fact to state: {B.premise_sentence(p, n, form)}. "
                f"Ask which way the {t} is from the {a} under that compass. Keep the stated fact's meaning exactly "
                f"(you may reword it, but do not swap which object is north/south/... of which). " + CUE_FREE_NOTE)
    c = n[p["pivot"]]
    return (f"A person stands at the {a}; {B.OBS_FACT[p['pivot_dir']].format(c=c)}. Ask where the {t} is relative to "
            f"that person. You may address the reader as 'you' or describe a third person. " + CUE_FREE_NOTE)


def build_eval():
    rng = random.Random(SEED)
    items = B.load_items()
    split = json.loads((HERE / "specs/scene_split.json").read_text())["split"]
    used = set()
    for sp in ("dev", "test"):
        for s in (json.loads(l) for l in (HERE / f"specs/{sp}_specs.jsonl").read_text().splitlines() if l):
            if s["obj_keys"]:
                used.add((s["item"], json.dumps(s["obj_keys"], sort_keys=True)))
    out = {}
    for sp in ("dev", "test"):
        pool = [i for i in items if split[i["scene"]] == sp]
        cands = [(it, c) for it in pool for c in B.cand_specs(it)
                 if (it["uid"], json.dumps(c["parse"], sort_keys=True)) not in used]
        rng.shuffle(cands)
        bykind = defaultdict(list)
        for it, c in cands:
            bykind[c["kind"]].append((it, c))
        per_frame, per_scene, taken, specs = Counter(), Counter(), set(), []

        def take(kind, cue_free):
            for it, c in bykind[kind]:
                key = (it["uid"], json.dumps(c["parse"], sort_keys=True))
                ik = (it["uid"], c["parse"]["frame"])
                if key in taken or per_frame[ik] >= 4 or per_scene[it["scene"]] >= 16:
                    continue
                taken.add(key); per_frame[ik] += 1; per_scene[it["scene"]] += 1
                n_ = it["names"]
                gold = {k: (n_[v] if k in ("target", "anchor", "pivot", "pivot_ref") and v else v) for k, v in c["parse"].items()}
                style = rng.choice(B.PLAIN_STYLES + B.HARD_STYLES)
                extra = [x for x in B.EXTRA_OBJECTS if x not in n_.values()]
                specs.append(dict(
                    id=f"{sp[0]}2-{len(specs):03d}", split=f"v2_{sp}", stratum="cue_free" if cue_free else "cued",
                    kind=c["kind"], form=c["form"], item=it["uid"], scene=it["scene"], dataset=it["dataset"], style=style,
                    style_text=B.STYLE_TEXT[style].format(x=rng.choice(extra)),
                    brief=cf_brief(c["parse"], n_, c["form"]) if cue_free else B.brief_answerable(c["parse"], n_, c["form"]),
                    gold_parse=gold, obj_keys=c["parse"], names=n_, gold_answer=c["answer"], margin=c["margin"]))
                return True
            raise SystemExit(f"{sp}: out of {kind} candidates")

        q = QUOTA[sp]
        for kind, k in q["cf"].items():
            for _ in range(k):
                take(kind, True)
        kinds = ["ego", "card_north", "obs_front", "card_conv", "obs_conv"]
        for j in range(q["cued"]):
            take(kinds[j % len(kinds)], False)
        tri = [i for i in pool if len(i["X"]) == 3]
        ab = list(B.ABSTAIN_KINDS)
        for j in range(q["abstain"]):
            k = ab[j % len(ab)]
            it = rng.choice(tri)
            t, a, c = rng.sample(sorted(it["X"]), 3)
            n_ = it["names"]
            frame, text = B.ABSTAIN_KINDS[k]
            style = rng.choice(B.PLAIN_STYLES + ["story", "reordered"])
            specs.append(dict(
                id=f"{sp[0]}2-{len(specs):03d}", split=f"v2_{sp}", stratum="abstain", kind=k, form=None, item=it["uid"],
                scene=it["scene"], dataset=it["dataset"], style=style, style_text=B.STYLE_TEXT[style],
                brief=text.format(t=n_[t], a=n_[a], c=n_[c], v=rng.choice([1, 2])) + " " + CUE_FREE_NOTE,
                gold_parse={kk: None for kk in S.KEYS} | {"frame": frame}, obj_keys=None, names=n_, gold_answer=None, margin=None))
        rng.shuffle(specs)  # interleave strata so the author cannot infer stratum from position
        for i, s in enumerate(specs):
            s["id"] = f"{sp[0]}2-{i:03d}"
        out[sp] = specs
        (HERE / f"specs/v2_{sp}_specs.jsonl").write_text("".join(json.dumps(s) + "\n" for s in specs))
        print(sp, len(specs), dict(Counter(s["stratum"] for s in specs)), dict(Counter(s["kind"] for s in specs if s["stratum"] != "abstain")),
              "scenes", len({s["scene"] for s in specs}))
    return out


def build_train_cf(n=500, batches=4):
    rng = random.Random(SEED + 1)
    mix = {"ego": 0.2, "cardinal": 0.3, "observer": 0.3, "abstain": 0.2}
    kinds = [k for k, f in mix.items() for _ in range(round(f * n))]
    rng.shuffle(kinds)
    ab_keys = list(T.ABSTAIN)
    specs = []
    for i, k in enumerate(kinds):
        t, a, c, x = rng.sample(T.OBJS, 4)
        style = rng.choice(T.STYLES)
        spec = dict(id=f"tc-{i:04d}", style=style, names={"t": t, "a": a, "c": c}, abstain=None, form=None,
                    v=rng.choice([1, 2]), distractor=x if rng.random() < 0.15 else None)
        gold = {kk: None for kk in S.KEYS}
        if k == "abstain":
            spec["abstain"] = ab_keys[i % len(ab_keys)]
            gold["frame"] = T.ABSTAIN[spec["abstain"]][0]
        elif k == "ego":
            gold |= {"frame": "ego", "target": t, "anchor": a, "ego_view": spec["v"]}
        elif k == "cardinal":
            ref = a if rng.random() < 0.6 else t
            gold |= {"frame": "cardinal", "target": t, "anchor": a, "pivot": c, "pivot_ref": ref, "pivot_dir": rng.choice(S.COMPASS)}
            spec["form"] = rng.choice(T.CARD_FORMS)
        else:
            d = rng.choice(S.REL)
            gold |= {"frame": "observer", "target": t, "anchor": a, "pivot": c, "pivot_dir": d}
            spec["form"] = rng.choice(T.OBS_FORMS[d])
        spec["gold"] = gold
        specs.append(spec)
    (HERE / "specs/train_cf_specs.jsonl").write_text("".join(json.dumps(s) + "\n" for s in specs))
    bdir = HERE / "specs/train_cf_batches"
    bdir.mkdir(exist_ok=True)
    for b in range(batches):
        cards = []
        for s in specs[b::batches]:
            card = T.card(s).replace("answer space: left/right + nearer/farther\n", "")
            card = card.replace(' relative to the person (front/back + left/right)', ' relative to the person')
            cards.append(card + "\nanswer options: DO NOT mention them (no 'left or right', 'front or behind', 'nearer or farther', compass-word lists)")
        (bdir / f"cf_batch_{b:02d}.txt").write_text("\n\n".join(cards) + "\n")
    print("train_cf", len(specs), Counter(s["gold"]["frame"] for s in specs))


if __name__ == "__main__":
    build_eval()
    build_train_cf()
