"""Parse schema (router v3 target), canonicalisation, scoring, router_v2 mapping and the oracle readout.

Schema = router_v2's slots (idea8_two_obj_routing/router_v2.py) + an explicit premise direction.
One flat JSON object:

  frame      : "ego" | "cardinal" | "observer" | "unknown" | "unsupported"
  target     : object whose location is asked about                       (phrase or null)
  anchor     : object the target is located from; for observer frames the object the person stands at
  ego_view   : 1 | 2 for "ego", else null
  pivot      : object that fixes the frame's orientation (router_v2 "premise"), else null
  pivot_ref  : cardinal only: the object the pivot's direction is measured from
               ("<pivot> is <pivot_dir> of <pivot_ref>"); null for ego/observer
  pivot_dir  : cardinal: north|northeast|east|southeast|south|southwest|west|northwest
               observer: front|back|left|right  (where the pivot is, seen by the person at the anchor;
                         "facing the pivot" = front, "back to the pivot" = back)

"unknown"     = a frame is intended but under-specified (no image named, no compass premise, no standing
                object, no facing, missing / unresolvable object).
"unsupported" = the question needs something the explicit pipeline cannot compute (object-intrinsic
                orientation such as "the sofa faces north", compound frames, distances, counts, ...).
For abstention scoring the two are merged: an item is "abstained" iff frame in {unknown, unsupported}.

Canonical training targets put the third object in `pivot` and a query object in `pivot_ref`
("the sofa is south of the pivot" is stored as pivot=<pivot>, pivot_ref=sofa, pivot_dir=north).
Scoring accepts the flipped form (pivot<->pivot_ref with the opposite direction).
"""
from __future__ import annotations

import json
import math
import re

import numpy as np

FRAMES = ("ego", "cardinal", "observer", "unknown", "unsupported")
ABSTAIN = ("unknown", "unsupported")
COMPASS = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"]
REL = ["front", "right", "back", "left"]  # clockwise from straight ahead (seen from above)
KEYS = ("frame", "target", "anchor", "ego_view", "pivot", "pivot_ref", "pivot_dir")
_REL_ALIAS = {"ahead": "front", "forward": "front", "in front": "front", "behind": "back", "rear": "back",
              "backward": "back", "backwards": "back"}


def _clean(x):
    if x is None:
        return None
    s = str(x).strip().lower()
    if s in ("", "null", "none", "n/a", "unknown"):
        return None
    s = re.sub(r"^(the|a|an)\s+", "", s)
    return re.sub(r"\s+", " ", s)


def empty() -> dict:
    return {k: None for k in KEYS} | {"frame": "unknown"}


def normalize(d: dict | None) -> dict:
    """Any dict with schema keys -> canonical parse dict (lower-case phrases, validated enums)."""
    out = empty()
    if not isinstance(d, dict):
        return out
    fr = str(d.get("frame", d.get("frame_type", "unknown")) or "unknown").strip().lower()
    out["frame"] = fr if fr in FRAMES else "unknown"
    for k in ("target", "anchor", "pivot", "pivot_ref"):
        out[k] = _clean(d.get(k))
    pd_ = _clean(d.get("pivot_dir"))
    pd_ = _REL_ALIAS.get(pd_, pd_)
    if out["frame"] == "ego":
        try:
            out["ego_view"] = int(d.get("ego_view"))
        except (TypeError, ValueError):
            out["ego_view"] = None
        out["pivot"] = out["pivot_ref"] = None
    elif out["frame"] == "cardinal":
        out["pivot_dir"] = pd_ if pd_ in COMPASS else None
        if out["pivot_ref"] is None:
            out["pivot_ref"] = out["anchor"]  # "<pivot> is north" with no "of X" means of the anchor
    elif out["frame"] == "observer":
        out["pivot_dir"] = pd_ if pd_ in REL else None
        out["pivot_ref"] = None
    if out["frame"] in ABSTAIN:
        return {k: None for k in KEYS} | {"frame": out["frame"]}
    return out


def executable(p: dict) -> bool:
    """Deterministic completeness guard (router_v2's guard, extended to the new slots)."""
    f = p["frame"]
    if f in ABSTAIN or not p["target"] or not p["anchor"]:
        return False
    if f == "ego":
        return p["ego_view"] in (1, 2)
    if f == "cardinal":
        return bool(p["pivot"]) and bool(p["pivot_ref"]) and p["pivot_dir"] in COMPASS and p["pivot"] != p["pivot_ref"]
    if f == "observer":
        return bool(p["pivot"]) and p["pivot_dir"] in REL
    return False


PERSON_WORDS = {
    "you", "me", "i", "we", "us", "them", "they", "he", "she", "him", "her", "it", "someone", "somebody",
    "person", "this person", "that person", "a person", "viewer", "observer", "visitor", "people", "yourself",
    "photographer", "camera", "the camera", "one", "this", "that",
}


def guard(p: dict) -> dict:
    """Apply the completeness + pronoun guard: anything not executable becomes 'unknown' (keeps 'unsupported')."""
    p = normalize(p)
    bad = any(p[k] in PERSON_WORDS for k in ("target", "anchor", "pivot", "pivot_ref") if p[k])
    if p["frame"] not in ABSTAIN and (bad or not executable(p)):
        return {k: None for k in KEYS} | {"frame": "unknown"}
    return p


def parse_json_reply(text: str, pre=None) -> tuple[dict, bool]:
    m = re.search(r"\{.*\}", text or "", flags=re.S)
    if not m:
        return empty(), False
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return empty(), False
    return guard(pre(d) if pre else d), True


def from_router_v2(parsed: dict) -> dict:
    """router_v2 output (frame_type/target/anchor/premise/ego_view) -> this schema, with its implicit conventions:
    cardinal premise = 'pivot is due north of the anchor'; observer premise = 'facing the pivot'."""
    ft = parsed.get("frame_type", "unknown")
    d = {"frame": ft, "target": parsed.get("target"), "anchor": parsed.get("anchor"), "ego_view": parsed.get("ego_view"),
         "pivot": parsed.get("premise")}
    if ft == "cardinal":
        d |= {"pivot_ref": parsed.get("anchor"), "pivot_dir": "north"}
    elif ft == "observer":
        d |= {"pivot_dir": "front"}
    return guard(d)


# ----------------------------------------------------------------------------- scoring


def same(p, golds) -> bool:
    """idea8 router.slots_match tolerance, against any of several acceptable gold phrases."""
    if not golds:
        return p is None
    if p is None:
        return False
    p = _clean(p)
    for g in golds:
        g = _clean(g)
        if g is None:
            continue
        if p == g or p.endswith(" " + g) or g.endswith(" " + p) or p in g.split(" or "):
            return True
    return False


def opposite(d: str) -> str:
    if d in COMPASS:
        return COMPASS[(COMPASS.index(d) + 4) % 8]
    return REL[(REL.index(d) + 2) % 4]


def score(pred: dict, gold: dict, phrases: dict) -> dict:
    """pred, gold: normalized parses. phrases: role -> list of acceptable phrases for that gold slot value
    (blind author's surface phrase + spec name). Returns per-slot booleans and 'exact'."""
    g_abs = gold["frame"] in ABSTAIN
    p_abs = pred["frame"] in ABSTAIN
    r = {"abstain_gold": g_abs, "abstain_pred": p_abs, "frame": (pred["frame"] == gold["frame"]) or (g_abs and p_abs)}
    if g_abs:
        r["exact"] = p_abs
        return r
    ph = lambda slot: phrases.get(slot) or ([gold[slot]] if gold[slot] else [])  # noqa: E731
    r["target"] = same(pred["target"], ph("target"))
    r["anchor"] = same(pred["anchor"], ph("anchor"))
    ok = r["frame"] and r["target"] and r["anchor"]
    if gold["frame"] == "ego":
        r["ego_view"] = pred["ego_view"] == gold["ego_view"]
        ok = ok and r["ego_view"]
    elif gold["frame"] == "cardinal":
        straight = same(pred["pivot"], ph("pivot")) and same(pred["pivot_ref"], ph("pivot_ref")) and pred["pivot_dir"] == gold["pivot_dir"]
        flipped = (pred["pivot_dir"] in COMPASS and same(pred["pivot"], ph("pivot_ref")) and same(pred["pivot_ref"], ph("pivot"))
                   and pred["pivot_dir"] == opposite(gold["pivot_dir"]))
        r["pivot"] = same(pred["pivot"], ph("pivot")) or same(pred["pivot"], ph("pivot_ref"))
        r["pivot_dir"] = pred["pivot_dir"] == gold["pivot_dir"] or (flipped and pred["pivot_dir"] == opposite(gold["pivot_dir"]))
        r["premise"] = straight or flipped
        ok = ok and r["premise"]
    elif gold["frame"] == "observer":
        r["pivot"] = same(pred["pivot"], ph("pivot"))
        r["pivot_dir"] = pred["pivot_dir"] == gold["pivot_dir"]
        r["premise"] = r["pivot"] and r["pivot_dir"]
        ok = ok and r["premise"]
    r["exact"] = bool(ok)
    return r


# ----------------------------------------------------------------------------- oracle geometry readout
# Same conventions as idea8_two_obj_routing/cohort/frames.py (ground plane, right = forward x up).


def _ground(v, up):
    v = np.asarray(v, float)
    return v - (v @ up) * up


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v * 0.0


def _rotate_to(v, bearing_deg, up):
    """Return unit ground vector f such that v has clockwise bearing `bearing_deg` relative to f."""
    f0 = _unit(_ground(v, up))
    r0 = _unit(np.cross(f0, up))
    t = math.radians(bearing_deg)
    return _unit(math.cos(t) * f0 - math.sin(t) * r0)


def _planar(d, f, up):
    r = _unit(np.cross(f, up))
    d = _ground(d, up)
    return float(d @ f), float(d @ r)


def _bearing(d, f, up):
    fw, rt = _planar(d, f, up)
    return math.degrees(math.atan2(rt, fw)) % 360.0


def _axis_margin(fw, rt):
    a = abs(math.degrees(math.atan2(rt, fw))) % 90.0
    return min(a, 90.0 - a)


def readout(p: dict, X: dict, up, cam_fwd: dict) -> tuple[str, float]:
    """p: parse whose phrases are already resolved to object keys (X keys). Returns (label, margin_deg).
    ego -> 'left|right and nearer|farther'; observer -> 'front|back-left|right'; cardinal -> 8-way compass."""
    up = _unit(np.asarray(up, float))
    A, B = np.asarray(X[p["anchor"]], float), np.asarray(X[p["target"]], float)
    d = B - A
    if p["frame"] == "ego":
        f = _unit(_ground(cam_fwd[p["ego_view"]], up))
        fw, rt = _planar(d, f, up)
        return ("right" if rt > 0 else "left") + " and " + ("farther" if fw > 0 else "nearer"), _axis_margin(fw, rt)
    if p["frame"] == "observer":
        C = np.asarray(X[p["pivot"]], float)
        f = _rotate_to(C - A, REL.index(p["pivot_dir"]) * 90.0, up)
        fw, rt = _planar(d, f, up)
        return ("front" if fw > 0 else "back") + "-" + ("right" if rt > 0 else "left"), _axis_margin(fw, rt)
    if p["frame"] == "cardinal":
        C, Rf = np.asarray(X[p["pivot"]], float), np.asarray(X[p["pivot_ref"]], float)
        north = _rotate_to(C - Rf, COMPASS.index(p["pivot_dir"]) * 45.0, up)
        b = _bearing(d, north, up)
        idx = int(((b + 22.5) % 360) // 45)
        return COMPASS[idx], 22.5 - abs(((b + 22.5) % 45) - 22.5)
    raise ValueError(p["frame"])


def resolve(p: dict, phrases: dict[str, list[str]]) -> dict | None:
    """Map each phrase slot of a parse to an object key using the item's per-object phrase lists
    (oracle masks: a phrase grounds iff it names one of the scene's annotated objects). None if any slot fails."""
    q = dict(p)
    for k in ("target", "anchor", "pivot", "pivot_ref"):
        if q.get(k) is None:
            continue
        hits = [o for o, names in phrases.items() if same(q[k], names)]
        if len(hits) != 1:
            return None
        q[k] = hits[0]
    return q
