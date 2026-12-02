"""Dev specs (idea10 P1) over the 120 SPENT cohort items (idea8 cohort, cohort_v2; idea9 cohort_v3, cohort_b).

Re-uses each item's images, its three named objects (A anchor, B target, C third object) and its GT geometry. It also
re-uses the cached grounding evidence from the earlier runs, since every variant names only A, B and C. Each item yields
convention variants with gold recomputed by frames_v3 (with GT positions). Abstention variants (unknown / unsupported)
and router-only variants are also produced; facing-premise variants have no gold until GT facings exist.

Outputs (dev/):
  specs.jsonl         one row per variant: id, item, cohort, scene, convention, spec (roles A/B/C), names, options, gold,
                      margin, label (frame | unknown | unsupported), has_gold
  writer_specs.jsonl  answer-free rows for the wording agent: id, objects, a plain-language description of the frame
  build_report.json   counts

  conda run -n 11777-project python -I idea10_convention_router/dev/build_dev_specs.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P1 = HERE.parent
ROOT = P1.parent
sys.path.insert(0, str(P1))
import frames_v3 as F  # noqa: E402

COHORTS = {"i8c": ROOT / "idea8_two_obj_routing/cohort", "i8v2": ROOT / "idea8_two_obj_routing/cohort_v2",
           "i9v3": ROOT / "idea9_two_obj_transfer/cohort_v3", "i9b": ROOT / "idea9_two_obj_transfer/cohort_b"}
C8 = F.COMPASS
EGO = ["left and nearer", "left and farther", "right and nearer", "right and farther"]
OBS = ["front-left", "front-right", "back-left", "back-right"]
MIN_MARGIN = 15.0      # deg from every option boundary
MIN_DIST = 0.5         # ground distance of query and premise vectors (GT units)
SEED = "idea10-p1-dev"


def h(s: str) -> int:
    return int(hashlib.sha256(f"{SEED}|{s}".encode()).hexdigest()[:12], 16)


def geo_of(it):
    g = it["gt_evidence"]
    R = np.asarray(g["R_21"], float)
    return {"up": g["up"], "X": g["X"], "cams": {1: np.array([0, 0, 1.0]), 2: R.T @ np.array([0, 0, 1.0])}}


def compass_options(theta):
    """4-option family (cardinal or intercardinal) with the larger margin, as in idea10_proxy_bench."""
    best = None
    for fam in (C8[0::2], C8[1::2]):
        ans, m = F.choose(theta, fam)
        if best is None or m > best[2]:
            best = (fam, ans, m)
    return best


def premise_len(spec, geo):
    N = spec.get("north")
    if N and N["kind"] == "relation":
        up = F._up(geo)
        return float(np.linalg.norm(F.ground(F._X(geo, N["subject"]) - F._X(geo, N["reference"]), up)))
    if spec["frame"] == "observer" and spec["observer"]["facing"]["kind"] == "toward":
        up = F._up(geo)
        O = spec["observer"]
        return float(np.linalg.norm(F.ground(F._X(geo, O["facing"]["object"]) - F._X(geo, O["at"]), up)))
    return np.inf


def describe(spec, names) -> str:
    """Plain-language, answer-free description for the wording agent (roles replaced by object names)."""
    n = lambda r: names[r]  # noqa: E731
    t, a = n(spec["target"]), (n(spec["anchor"]) if spec.get("anchor") else None)
    def north_txt(N):
        if N["kind"] == "relation":
            return f"PREMISE: the {n(N['subject'])} is {N['direction']} of the {n(N['reference'])}."
        if N["kind"] == "facing":
            return f"PREMISE: the {n(N['subject'])} faces {N['direction']} (its front points {N['direction']})."
        return f"PREMISE: image {N['view']} was taken with the camera facing {N['direction']}."
    if spec["frame"] == "ego":
        return (f"FRAME: the viewpoint of the camera that took image {spec['ego_view']}. ASK: is the {t} to the left or "
                f"right of the {a}, and nearer to or farther from that camera than the {a}?")
    if spec["frame"] == "cardinal":
        return f"{north_txt(spec['north'])} ASK: in which compass direction is the {t} from the {a}?"
    O = spec["observer"]
    fc = O["facing"]
    face = {"toward": lambda: f"facing the {n(fc['object'])}",
            "object_facing": lambda: f"facing the same way the {n(fc['object'])} faces",
            "compass": lambda: f"facing {fc['direction']}",
            "camera": lambda: f"facing the same way the camera of image {fc['view']} was pointing"}[fc["kind"]]()
    turn = {0: "", 90: " Then the person turns 90 degrees to their right.", 180: " Then the person turns around.",
            270: " Then the person turns 90 degrees to their left."}[O["turn"]]
    pre = north_txt(spec["north"]) + " " if spec.get("north") else ""
    if O["turn"] == 180 and fc["kind"] == "toward" and h(json.dumps(spec)) % 2:
        face, turn = f"with their back to the {n(fc['object'])}", ""
    ask = (f"where is the {t} relative to the person (front/back and left/right)?" if a is None else
           f"from the person's point of view, is the {t} in front of or behind the {a}, and to its left or right?")
    return f"{pre}FRAME: a person stands at the {n(O['at'])}, {face}.{turn} ASK: {ask}"


def variants(it, geo):
    """Candidate convention variants for one item (before margin filtering)."""
    has_c = "C" in geo["X"]
    iid = it["id"]
    out = []
    for k in (1, 2):
        out.append(("ego", {"frame": "ego", "target": "B", "anchor": "A", "ego_view": k}))
    if has_c:
        dirs = [C8[(h(iid + "d") + 3 * j) % 8] for j in range(3)]
        for d in dirs:
            out.append((f"card_rel_{'north' if d == 'north' else 'other'}",
                        {"frame": "cardinal", "target": "B", "anchor": "A",
                         "north": {"kind": "relation", "subject": "C", "reference": "A", "direction": d}}))
        d = C8[(h(iid + "r")) % 8]
        out.append(("card_rel_reversed", {"frame": "cardinal", "target": "B", "anchor": "A",
                                          "north": {"kind": "relation", "subject": "A", "reference": "C", "direction": d}}))
        d = C8[(h(iid + "q")) % 8]
        out.append(("card_rel_query_from_premise", {"frame": "cardinal", "target": "B", "anchor": "C",
                                                    "north": {"kind": "relation", "subject": "C", "reference": "A", "direction": d}}))
        for turn in (0, 90, 180, 270):
            out.append((f"obs_toward_turn{turn}", {"frame": "observer", "target": "B", "anchor": None, "north": None,
                                                   "observer": {"at": "A", "facing": {"kind": "toward", "object": "C"}, "turn": turn}}))
        out.append(("obs_at_premise", {"frame": "observer", "target": "B", "anchor": None, "north": None,
                                       "observer": {"at": "C", "facing": {"kind": "toward", "object": "A"}, "turn": 0}}))
        d1, d2 = C8[h(iid + "c1") % 8], C8[h(iid + "c2") % 4 * 2]
        out.append(("obs_compass", {"frame": "observer", "target": "B", "anchor": None,
                                    "north": {"kind": "relation", "subject": "C", "reference": "A", "direction": d1},
                                    "observer": {"at": "A", "facing": {"kind": "compass", "direction": d2}, "turn": 0}}))
        out.append(("card_facing", {"frame": "cardinal", "target": "B", "anchor": "A",
                                    "north": {"kind": "facing", "subject": "C", "direction": C8[h(iid + "f") % 8]}}))
        out.append(("obs_object_facing", {"frame": "observer", "target": "B", "anchor": None, "north": None,
                                          "observer": {"at": "A", "facing": {"kind": "object_facing", "object": "C"}, "turn": 0}}))
    for k in (1, 2):
        out.append((f"card_camera", {"frame": "cardinal", "target": "B", "anchor": "A",
                                     "north": {"kind": "camera", "view": k, "direction": C8[h(iid + f"cam{k}") % 8]}}))
    out.append(("obs_camera", {"frame": "observer", "target": "B", "anchor": None, "north": None,
                               "observer": {"at": "A", "facing": {"kind": "camera", "view": 1 + h(iid + "oc") % 2}, "turn": 0}}))
    return out


ABSTAIN = [  # (label, convention, description template); {B},{A},{C} are object names
    ("unsupported", "uns_vertical", "ASK: is the {B} higher up than the {A} (vertical relation)?"),
    ("unsupported", "uns_distance", "ASK: which is closer to the {A}: the {B} or the {C}?"),
    ("unsupported", "uns_between", "ASK: is the {B} located between the {A} and the {C}?"),
    ("unsupported", "uns_clock", "PREMISE: from the {A}, the {C} is at 12 o'clock. ASK: at which clock position is the {B} from the {A}?"),
    ("unsupported", "uns_two_premises", "PREMISE 1: the {C} is east of the {A}. PREMISE 2: a person at the {A} faces the {C}. "
                                        "ASK: in which compass direction is the {B} from the {A}, and is it on the person's left or right?"),
    ("unknown", "unk_no_image", "FRAME: 'from the camera's perspective' with NO specific image identified. ASK: is the {B} left or right of the {A}?"),
    ("unknown", "unk_no_premise", "FRAME: compass directions, but NO premise fixing north is given. ASK: in which compass direction is the {B} from the {A}?"),
    ("unknown", "unk_no_standing", "FRAME: a person faces the {C}, but WHERE the person stands is not said. ASK: is the {B} to their left or right?"),
    ("unknown", "unk_no_facing", "FRAME: a person stands at the {A}, but which way they face is not said. ASK: is the {B} on their left or right?"),
    ("unknown", "unk_pronoun_anchor", "ASK: where is the {B} relative to 'it' (a pronoun with no antecedent), as seen from image 1?"),
]


def main():
    rows, wrows, cnt, drop = [], [], Counter(), Counter()
    for coh, cdir in COHORTS.items():
        for line in (cdir / "items.jsonl").read_text().splitlines():
            it = json.loads(line)
            geo = geo_of(it)
            names = {"B": it["spec"]["target"], "A": it["spec"]["anchor"], "C": it["spec"].get("premise")}
            base = {"item": it["id"], "cohort": coh, "scene": it["source"]["scene"], "dataset": it["source"]["dataset"],
                    "stratum": it["stratum"], "names": names, "n_images": 2}
            for conv, spec in variants(it, geo):
                vid = f"{coh}:{it['id']}:{conv}:{h(json.dumps(spec)) % 10**6:06d}"
                row = dict(base, id=vid, convention=conv, label=spec["frame"], spec=spec)
                needs_facing = bool(F.required_facings(spec))
                if needs_facing:
                    row.update(options=None, gold=None, margin=None, has_gold=False)
                else:
                    try:
                        th = F.query_bearing(spec, geo)
                    except F.FrameError as e:
                        drop[f"frame_error:{conv}"] += 1
                        continue
                    if spec["frame"] == "cardinal":
                        opts, ans, m = compass_options(th)
                    else:
                        opts = EGO if spec["frame"] == "ego" else OBS
                        ans, m = F.choose(th, opts)
                    qd = float(np.linalg.norm(F.query_vector(spec, geo)))
                    if m < MIN_MARGIN or qd < MIN_DIST or premise_len(spec, geo) < MIN_DIST:
                        drop[f"margin_or_dist:{conv}"] += 1
                        continue
                    row.update(options=list(opts), gold=ans, margin=round(m, 2), has_gold=True)
                rows.append(row)
                cnt[conv] += 1
                wrows.append({"id": vid, "objects": sorted({names[r] for r in F.required_objects(spec) + F.required_facings(spec)}),
                              "n_images": 2, "description": describe(spec, names)})
            if names["C"]:
                for label, conv, tmpl in ABSTAIN:
                    if h(it["id"] + conv) % 3:   # one third of items per abstention kind
                        continue
                    vid = f"{coh}:{it['id']}:{conv}"
                    rows.append(dict(base, id=vid, convention=conv, label=label, spec=None, options=None, gold=None,
                                     margin=None, has_gold=False))
                    wrows.append({"id": vid, "objects": sorted(v for v in names.values() if v), "n_images": 2,
                                  "description": tmpl.format(**names)})
                    cnt[conv] += 1
    (HERE / "specs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (HERE / "writer_specs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in wrows))
    rep = {"n_variants": len(rows), "by_convention": dict(sorted(cnt.items())), "dropped": dict(sorted(drop.items())),
           "with_gold": sum(r["has_gold"] for r in rows), "scenes": sorted({r["scene"] for r in rows}),
           "gold_letters_note": "options are shuffled per wording at question-assembly time (seeded)"}
    (HERE / "build_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "scenes"}, indent=1), "\nscenes:", len(rep["scenes"]))


if __name__ == "__main__":
    main()
