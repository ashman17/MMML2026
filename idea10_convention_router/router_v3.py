"""Router v3 (idea10 P1): text-only Qwen3-VL-8B parse of a two-object spatial question into the generalized
frame schema of frames_v3.py, plus an explicit "unsupported" label.

LLM-facing schema: one FLAT JSON object (flat keys are easier for an 8B model than nesting):

  frame         "ego" | "cardinal" | "observer" | "unsupported" | "unknown"
  target        object whose location is asked about
  anchor        object the target is located from; null in observer frames when the question asks
                "relative to you / the person" (then the standing object is the origin)
  ego_view      ego only: image number k (1, 2, 3, ...)
  -- how north is fixed (cardinal frames, and observer frames that face a compass direction) --
  north_kind    "relation" ("<north_subject> is <north_dir> of <north_ref>")
                | "facing" ("<north_subject> faces <north_dir>")
                | "camera" ("image <north_view> was taken facing <north_dir>")
  north_subject, north_ref, north_dir (8-way compass), north_view
  -- observer frames --
  stand_at      object the person stands at / sits on / is next to
  facing_kind   "toward" (faces an object) | "away" (back to an object) | "object_facing" (faces the same
                way an object faces) | "compass" (faces a compass direction) | "camera" (faces the way image k looks)
  facing_object, facing_dir, facing_view
  turn          "none" | "left" | "right" | "around"     (a turn made after taking the facing)

"unknown"     = a frame is intended but under-specified (no image named, no premise, no standing object, missing
                or pronoun object).  "unsupported" = well specified but outside this schema (vertical relations,
                distances, counts, "between", two premises that must be combined, clock directions, ...).
Both route to the fallback VLM.  The deterministic guard (pronoun / missing-slot) is kept from router v2.

to_spec() maps the flat parse to the nested frames_v3 spec; from_v2() and from_p2() map the idea8 router v2
parse and the idea10_learned_router (P2) schema into the same spec, so all routers are scored the same way.
"""
from __future__ import annotations

import json
import re

import numpy as np

import frames_v3 as F

FRAMES = ("ego", "cardinal", "observer", "unsupported", "unknown")
ABSTAIN = ("unsupported", "unknown")
NORTH_KINDS = ("relation", "facing", "camera")
FACING_KINDS = ("toward", "away", "object_facing", "compass", "camera")
TURN_DEG = {"none": 0, "right": 90, "around": 180, "left": 270}
FLAT_KEYS = ("frame", "target", "anchor", "ego_view", "north_kind", "north_subject", "north_ref", "north_dir",
             "north_view", "stand_at", "facing_kind", "facing_object", "facing_dir", "facing_view", "turn")

PERSON_WORDS = {
    "you", "me", "i", "we", "us", "them", "they", "he", "she", "him", "her", "it", "someone", "somebody", "person",
    "this person", "that person", "the person", "a person", "viewer", "observer", "visitor", "people", "yourself",
    "photographer", "camera", "the camera", "one", "this", "that", "here", "there",
}

ROUTER_PROMPT_V3 = """You convert a spatial question about photos of one room into a JSON reference-frame specification.
Do not answer the question. Output ONE JSON object with these keys (use null for keys that do not apply):

"frame": "ego" | "cardinal" | "observer" | "unsupported" | "unknown"
  - "ego": left/right/near/far as seen from the camera of ONE explicitly identified image (image 1, the third photo ...).
  - "cardinal": compass directions, fixed by ONE stated premise: an object lies in a compass direction of another
    object, OR an object faces a compass direction, OR an identified image was taken facing a compass direction.
  - "observer": a person stands at / sits on / is beside an object and faces some way; the answer is relative to them.
  - "unsupported": fully specified but outside these frames: above/below/height, distance or nearest/farthest,
    counting, size, "between", clock positions, or a question that asks for TWO different answers
    (for example a compass direction AND left/right).
  - "unknown": the frame is intended but incomplete: a camera/viewer perspective with no specific image, compass
    words with no premise fixing north, standing or facing with the object missing, or a missing target/anchor.
"target": the object whose location is asked about.
"anchor": the object the target is located FROM. "From the X", "seen from the X", "relative to the X", "of the X"
  name the anchor. In observer questions answered relative to the person ("relative to you", "on their left?"),
  anchor is null.
"ego_view": ego only, the image number.
"north_kind": "relation" | "facing" | "camera". Fill the north_* keys for every compass premise, also in observer
  questions where the person faces a compass direction (those questions always state such a premise).
"north_subject": relation: the object that comes FIRST in the premise ("<north_subject> is <dir> of <north_ref>").
  It may be the anchor itself. facing: the object that faces the direction.
"north_ref": relation only: the object after "of".
"north_dir": the compass direction in the premise (north, northeast, east, southeast, south, southwest, west, northwest).
"north_view": camera only: the image number that was taken facing north_dir.
"stand_at": observer only: the object the person is at. Never a pronoun.
"facing_kind": observer only:
  "toward" - the person looks at / faces an object (also when they then turn: put the turn in "turn")
  "away" - the person's back is to an object
  "object_facing" - the person faces the same way an object itself faces ("the way the bed faces")
  "compass" - the person faces a compass direction (north_* keys required)
  "camera" - the person faces the way an image's camera was pointing (set facing_view)
"facing_object", "facing_dir", "facing_view": the object / compass direction / image number for facing_kind.
"turn": observer only: "none" | "left" | "right" | "around". A quarter turn clockwise is "right", counter-clockwise
  is "left"; an about-face, turning around or turning to face the opposite way is "around".

Objects are short noun phrases copied from the question, without "the". People and pronouns ("you", "someone",
"the viewer", "the camera") are never objects.

Examples:
Q: Seen from where the third photo was taken, is the vase left or right of the armchair, and nearer or farther?
{{"frame": "ego", "target": "vase", "anchor": "armchair", "ego_view": 3}}
Q: The rug lies to the southeast of the piano. In which compass direction is the easel from the piano?
{{"frame": "cardinal", "target": "easel", "anchor": "piano", "north_kind": "relation", "north_subject": "rug", "north_ref": "piano", "north_dir": "southeast"}}
Q: The piano sits due west of the coat rack. Looking from the piano, what compass direction is the ottoman?
{{"frame": "cardinal", "target": "ottoman", "anchor": "piano", "north_kind": "relation", "north_subject": "piano", "north_ref": "coat rack", "north_dir": "west"}}
Q: Assume the coat rack is north of the bookstand. Which direction is the ottoman from the aquarium?
{{"frame": "cardinal", "target": "ottoman", "anchor": "aquarium", "north_kind": "relation", "north_subject": "coat rack", "north_ref": "bookstand", "north_dir": "north"}}
Q: The harp faces south. Which compass direction is the easel from the stool?
{{"frame": "cardinal", "target": "easel", "anchor": "stool", "north_kind": "facing", "north_subject": "harp", "north_dir": "south"}}
Q: The second picture was shot looking east. In which direction is the kettle from the oven?
{{"frame": "cardinal", "target": "kettle", "anchor": "oven", "north_kind": "camera", "north_view": 2, "north_dir": "east"}}
Q: You are standing beside the fridge, looking straight at the oven. Where is the stool relative to you?
{{"frame": "observer", "target": "stool", "anchor": null, "stand_at": "fridge", "facing_kind": "toward", "facing_object": "oven", "turn": "none"}}
Q: Someone sits on the bench with their back to the aquarium. Is the lamp to their front-left or front-right?
{{"frame": "observer", "target": "lamp", "anchor": null, "stand_at": "bench", "facing_kind": "away", "facing_object": "aquarium", "turn": "none"}}
Q: Picture yourself at the piano facing the easel; you then spin around. Is the harp ahead of you or behind you?
{{"frame": "observer", "target": "harp", "anchor": null, "stand_at": "piano", "facing_kind": "toward", "facing_object": "easel", "turn": "around"}}
Q: The mirror is north of the hamper. A man at the hamper looks east. Where is the ironing board, front or back, left or right?
{{"frame": "observer", "target": "ironing board", "anchor": null, "stand_at": "hamper", "facing_kind": "compass", "facing_dir": "east", "turn": "none", "north_kind": "relation", "north_subject": "mirror", "north_ref": "hamper", "north_dir": "north"}}
Q: Stand next to the kettle, oriented the way the camera of image 1 was aimed. Is the toaster in front of you?
{{"frame": "observer", "target": "toaster", "anchor": null, "stand_at": "kettle", "facing_kind": "camera", "facing_view": 1, "turn": "none"}}
Q: Stand at the counter facing the sink, then rotate a quarter turn counter-clockwise. Is the kettle in front of you or behind you?
{{"frame": "observer", "target": "kettle", "anchor": null, "stand_at": "counter", "facing_kind": "toward", "facing_object": "sink", "turn": "left"}}
Q: The easel is west of the harp and a visitor at the harp looks at the easel. Which compass direction is the stool from the harp, and is it on the visitor's left?
{{"frame": "unsupported"}}
Q: Is the clock higher on the wall than the painting?
{{"frame": "unsupported"}}
Q: From the camera's point of view, where is the vase relative to the armchair?
{{"frame": "unknown"}}
Q: Facing the oven, where is the stool?
{{"frame": "unknown"}}

Q: {question}
"""


def build_prompt(question: str) -> str:
    return ROUTER_PROMPT_V3.format(question=question.strip())


# ----------------------------------------------------------------------------- normalisation
def _clean(x):
    if x is None:
        return None
    s = str(x).strip().lower()
    if s in ("", "null", "none", "n/a", "unknown"):
        return None
    s = re.sub(r"^(the|a|an)\s+", "", s)
    return re.sub(r"\s+", " ", s)


def _int(x):
    try:
        return int(x) if x is not None else None
    except (TypeError, ValueError):
        m = re.search(r"\d+", str(x))
        return int(m.group(0)) if m else None


def _dir(x):
    s = _clean(x)
    if s is None:
        return None
    s = s.replace("-", "").replace(" ", "")
    return s if s in F.COMPASS else None


def normalize(d) -> dict:
    out = {k: None for k in FLAT_KEYS}
    out["frame"] = "unknown"
    if not isinstance(d, dict):
        return out
    fr = str(d.get("frame", d.get("frame_type", "unknown")) or "unknown").strip().lower()
    out["frame"] = fr if fr in FRAMES else "unknown"
    for k in ("target", "anchor", "north_subject", "north_ref", "stand_at", "facing_object"):
        out[k] = _clean(d.get(k))
    for k in ("ego_view", "north_view", "facing_view"):
        out[k] = _int(d.get(k))
    for k in ("north_dir", "facing_dir"):
        out[k] = _dir(d.get(k))
    nk, fk = _clean(d.get("north_kind")), _clean(d.get("facing_kind"))
    out["north_kind"] = nk if nk in NORTH_KINDS else None
    out["facing_kind"] = fk.replace(" ", "_") if fk and fk.replace(" ", "_") in FACING_KINDS else None
    t = _clean(d.get("turn")) or "none"
    out["turn"] = t if t in TURN_DEG else "none"
    if out["frame"] in ABSTAIN:
        return {k: None for k in FLAT_KEYS} | {"frame": out["frame"]}
    return out


def parse_reply(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", flags=re.S)
    flat = None
    if m:
        try:
            flat = json.loads(m.group(0))
        except json.JSONDecodeError:
            flat = None
    p = normalize(flat)
    p["parse_ok"] = flat is not None
    spec, why = to_spec(p)
    p["guard"] = why
    if why:
        p = {k: None for k in FLAT_KEYS} | {"frame": "unknown", "parse_ok": p["parse_ok"], "guard": why,
                                            "llm_frame": p["frame"]}
    p["spec"] = spec
    return p


# ----------------------------------------------------------------------------- flat parse -> nested spec (+ guard)
def _north(p):
    k = p.get("north_kind")
    if k == "relation":
        return {"kind": "relation", "subject": p.get("north_subject"), "reference": p.get("north_ref") or p.get("anchor"),
                "direction": p.get("north_dir")}
    if k == "facing":
        return {"kind": "facing", "subject": p.get("north_subject"), "direction": p.get("north_dir")}
    if k == "camera":
        return {"kind": "camera", "view": p.get("north_view"), "direction": p.get("north_dir")}
    return None


def _north_ok(N):
    if N is None or N.get("direction") not in F.COMPASS:
        return False
    if N["kind"] == "relation":
        return bool(N["subject"]) and bool(N["reference"]) and N["subject"] != N["reference"]
    if N["kind"] == "facing":
        return bool(N["subject"])
    return isinstance(N.get("view"), int) and N["view"] >= 1


def to_spec(p: dict) -> tuple[dict | None, str | None]:
    """Returns (spec, None) for an executable parse, (None, reason) otherwise. Reason None also for abstentions."""
    fr = p.get("frame")
    if fr in ABSTAIN:
        return None, None
    objs = [p.get(k) for k in ("target", "anchor", "north_subject", "north_ref", "stand_at", "facing_object")]
    if any(o in PERSON_WORDS for o in objs if o):
        return None, "person_slot"
    if not p.get("target"):
        return None, "missing_target"
    if fr == "ego":
        if not isinstance(p.get("ego_view"), int) or p["ego_view"] < 1:
            return None, "ego_without_image"
        if not p.get("anchor"):
            return None, "missing_anchor"
        return {"frame": "ego", "target": p["target"], "anchor": p["anchor"], "ego_view": p["ego_view"]}, None
    if fr == "cardinal":
        N = _north(p)
        if not _north_ok(N):
            return None, "missing_premise"
        if not p.get("anchor"):
            return None, "missing_anchor"
        return {"frame": "cardinal", "target": p["target"], "anchor": p["anchor"], "north": N}, None
    if fr == "observer":
        if not p.get("stand_at"):
            return None, "missing_stand_at"
        fk, turn = p.get("facing_kind"), TURN_DEG.get(p.get("turn") or "none", 0)
        N = None
        if fk in ("toward", "away"):
            if not p.get("facing_object") or p["facing_object"] == p["stand_at"]:
                return None, "missing_facing"
            facing = {"kind": "toward", "object": p["facing_object"]}
            turn = (turn + (180 if fk == "away" else 0)) % 360
        elif fk == "object_facing":
            if not p.get("facing_object"):
                return None, "missing_facing"
            facing = {"kind": "object_facing", "object": p["facing_object"]}
        elif fk == "compass":
            N = _north(p)
            if p.get("facing_dir") not in F.COMPASS or not _north_ok(N):
                return None, "missing_premise"
            facing = {"kind": "compass", "direction": p["facing_dir"]}
        elif fk == "camera":
            if not isinstance(p.get("facing_view"), int):
                return None, "missing_facing"
            facing = {"kind": "camera", "view": p["facing_view"]}
        else:
            return None, "missing_facing"
        anchor = p.get("anchor") if p.get("anchor") != p["stand_at"] else None
        return {"frame": "observer", "target": p["target"], "anchor": anchor, "north": N,
                "observer": {"at": p["stand_at"], "facing": facing, "turn": turn}}, None
    return None, "bad_frame"


# ----------------------------------------------------------------------------- other routers -> spec
def from_v2(parsed: dict) -> dict | None:
    """idea8 router v2 parse (already guarded) -> spec under the LOCKED idea8 conventions."""
    ft = parsed.get("frame_type")
    if ft not in ("ego", "cardinal", "observer"):
        return None
    if not parsed.get("target") or not parsed.get("anchor"):
        return None
    if ft in ("cardinal", "observer") and not parsed.get("premise"):
        return None
    if ft == "ego" and parsed.get("ego_view") not in (1, 2):
        return None
    return F.from_legacy(ft, parsed["target"], parsed["anchor"], parsed.get("premise"), parsed.get("ego_view"))


_P2_TURN = {"front": 0, "back": 180, "left": 90, "right": 270}  # pivot on my left <=> faced pivot, turned right


def from_p2(p: dict) -> dict | None:
    """idea10_learned_router (P2) schema -> spec.  P2 observer: pivot_dir = where the pivot is for the person."""
    fr = p.get("frame")
    if fr == "ego":
        return {"frame": "ego", "target": p["target"], "anchor": p["anchor"], "ego_view": p["ego_view"]}
    if fr == "cardinal":
        return {"frame": "cardinal", "target": p["target"], "anchor": p["anchor"],
                "north": {"kind": "relation", "subject": p["pivot"], "reference": p.get("pivot_ref") or p["anchor"],
                          "direction": p["pivot_dir"]}}
    if fr == "observer":
        return {"frame": "observer", "target": p["target"], "anchor": None, "north": None,
                "observer": {"at": p["anchor"], "facing": {"kind": "toward", "object": p["pivot"]},
                             "turn": _P2_TURN.get(p.get("pivot_dir") or "front", 0)}}
    return None


# ----------------------------------------------------------------------------- canonical regeneration (frame-fit gate)
def _dirtxt(d):
    return d


def render_north(N: dict) -> str:
    if N["kind"] == "relation":
        return f"the {N['subject']} is {_dirtxt(N['direction'])} of the {N['reference']}"
    if N["kind"] == "facing":
        return f"the {N['subject']} faces {_dirtxt(N['direction'])}"
    return f"image {N['view']} was taken facing {_dirtxt(N['direction'])}"


def render(spec: dict | None, label: str = "unknown") -> str:
    """Deterministic canonical question for a spec (used by the frame-fit verifier)."""
    if spec is None:
        return f"[{label}: this question cannot be expressed in the supported frames]"
    t, a = spec["target"], spec.get("anchor")
    if spec["frame"] == "ego":
        return (f"As seen from the camera of image {spec['ego_view']}, is the {t} to the left or right of the {a}, "
                f"and nearer to or farther from that camera?")
    if spec["frame"] == "cardinal":
        return f"Assume {render_north(spec['north'])}. In which compass direction is the {t} from the {a}?"
    O = spec["observer"]
    fc = O["facing"]
    if fc["kind"] == "toward":
        face = f"facing the {fc['object']}"
    elif fc["kind"] == "object_facing":
        face = f"facing the same way the {fc['object']} faces"
    elif fc["kind"] == "compass":
        face = f"facing {fc['direction']}"
    else:
        face = f"facing the same way as the camera of image {fc['view']}"
    turn = {0: "", 90: ", then turning right", 180: ", then turning around", 270: ", then turning left"}[O["turn"]]
    pre = f"Assume {render_north(spec['north'])}. " if spec.get("north") else ""
    where = f"relative to you" if a is None else f"relative to the {a}, from your point of view"
    return f"{pre}You stand at the {O['at']}, {face}{turn}. Where is the {t} {where}?"


# ----------------------------------------------------------------------------- scoring
def same_phrase(p, g) -> bool:
    if g is None:
        return p is None
    if p is None:
        return False
    g, p = _clean(g), _clean(p)
    gs = [x.strip() for x in g.split(" or ")]
    return any(p == x or p.endswith(" " + x) or x.endswith(" " + p) for x in gs)


def _bind(spec: dict, gold_spec: dict):
    """Map the predicted spec's phrases to gold role names via same_phrase; None if a phrase is unmatched."""
    gold_names = F.required_objects(gold_spec) + F.required_facings(gold_spec)
    mapping = {}
    for ph in F.required_objects(spec) + F.required_facings(spec):
        hits = [g for g in gold_names if same_phrase(ph, g)]
        if not hits:
            return None
        mapping[ph] = hits[0]
    return mapping


def _rename(spec, m):
    s = json.loads(json.dumps(spec))
    for k in ("target", "anchor"):
        if s.get(k):
            s[k] = m[s[k]]
    N, O = s.get("north"), s.get("observer")
    if N and N.get("subject"):
        N["subject"] = m[N["subject"]]
    if N and N.get("reference"):
        N["reference"] = m[N["reference"]]
    if O:
        O["at"] = m[O["at"]]
        if O["facing"].get("object"):
            O["facing"]["object"] = m[O["facing"]["object"]]
    return s


def equivalent(pred_spec: dict | None, gold_spec: dict | None, n: int = 24, seed: int = 0) -> bool:
    """Semantic match: same bearing on n random worlds after binding phrases to gold roles.
    Accepts e.g. 'S is south of A' == 'A is north of S', 'away from X' == 'toward X, turn around'."""
    if gold_spec is None or pred_spec is None:
        return gold_spec is None and pred_spec is None
    m = _bind(pred_spec, gold_spec)
    if m is None:
        return False
    ps = _rename(pred_spec, m)
    rng = np.random.default_rng(seed)
    names = set(F.required_objects(gold_spec) + F.required_facings(gold_spec) + list(m.values()))
    ks = set(F.required_cams(gold_spec) + F.required_cams(ps))
    for _ in range(n):
        geo = {"up": np.array([0, 0, 1.0]),
               "X": {k: np.array([*rng.uniform(-5, 5, 2), rng.uniform(0, 2)]) for k in names},
               "facing": {k: np.array([*rng.normal(size=2), 0.0]) for k in names},
               "cams": {k: np.array([*rng.normal(size=2), -0.2]) for k in ks}}
        try:
            b1 = F.query_bearing(ps, geo)
        except F.FrameError:
            return False
        if F.angdiff(b1, F.query_bearing(gold_spec, geo)) > 1e-3:
            return False
    return True


def route_correct(pred: dict, gold_label: str, gold_spec: dict | None) -> bool:
    """gold_label in FRAMES. Abstention items: any abstention counts (unknown/unsupported merged, also reported apart)."""
    if gold_label in ABSTAIN:
        return pred.get("spec") is None
    return pred.get("spec") is not None and equivalent(pred["spec"], gold_spec)
