"""Deliberately mismatched parses (frame-fit gate evaluation) and the A1 arm (old router + regex frame fields).

perturb(spec, rng, other_objects) -> (kind, spec') : one corruption of a correct spec, guaranteed NOT equivalent.
a1_spec(question, v2_parsed) -> spec : router v2 slots + direction/turn/image read from the question by regex.
"""
from __future__ import annotations

import json
import re

import frames_v3 as F
import router_v3 as R
import framefit as FF

KINDS = ("dir_rotate", "north_kind_swap", "ego_view", "turn", "swap_target_anchor", "premise_subject", "legacy_north")


def _c(spec):
    return json.loads(json.dumps(spec))


def perturb(spec: dict, rng, others: list[str]) -> tuple[str, dict] | None:
    fr = spec["frame"]
    opts = []
    if fr == "cardinal" or (spec.get("north")):
        opts += ["dir_rotate", "north_kind_swap", "premise_subject"]
        if spec["north"]["kind"] == "relation" and spec["north"]["direction"] != "north":
            opts.append("legacy_north")
    if fr == "ego":
        opts.append("ego_view")
    if fr == "observer":
        opts.append("turn")
    if spec.get("anchor"):
        opts.append("swap_target_anchor")
    for _ in range(20):
        k = opts[int(rng.integers(len(opts)))]
        s = _c(spec)
        if k == "dir_rotate":
            N = s["north"]
            N["direction"] = F.COMPASS[(F.COMPASS.index(N["direction"]) + int(rng.integers(1, 5))) % 8]
        elif k == "legacy_north":
            s["north"]["direction"] = "north"
        elif k == "north_kind_swap":
            N = s["north"]
            if N["kind"] == "relation":
                s["north"] = {"kind": "facing", "subject": N["subject"], "direction": N["direction"]}
            elif N["kind"] == "facing":
                s["north"] = {"kind": "relation", "subject": N["subject"], "reference": s.get("anchor") or s["observer"]["at"],
                              "direction": N["direction"]}
            else:
                s["north"] = {"kind": "camera", "view": 3 - N["view"] if N["view"] in (1, 2) else 1, "direction": N["direction"]}
        elif k == "premise_subject":
            N = s["north"]
            if N["kind"] == "camera" or not others:
                continue
            cand = [o for o in others if o not in (N.get("subject"), N.get("reference"))]
            if not cand:
                continue
            N["subject"] = cand[int(rng.integers(len(cand)))]
        elif k == "ego_view":
            s["ego_view"] = 3 - s["ego_view"] if s["ego_view"] in (1, 2) else 1
        elif k == "turn":
            s["observer"]["turn"] = (s["observer"]["turn"] + [90, 180, 270][int(rng.integers(3))]) % 360
        elif k == "swap_target_anchor":
            s["target"], s["anchor"] = s["anchor"], s["target"]
        if not R.equivalent(s, spec):
            return k, s
    return None


# ----------------------------------------------------------------------------- A1: old router + regex frame fields
_TURN = [(r"\b(turn(?:s|ed|ing)? (?:to (?:your|the|their) )?right|rotat\w* (?:90\S* )?clockwise|quarter[- ]turn to the right)\b", 90),
         (r"\b(turn(?:s|ed|ing)? (?:to (?:your|the|their) )?left|rotat\w* (?:90\S* )?counter[- ]?clockwise|anticlockwise|quarter[- ]turn to the left)\b", 270),
         (r"\b(turn(?:s|ed|ing)? around|about[- ]face|back (?:is |are )?(?:to|toward|towards)|away from|180)\b", 180)]


def a1_spec(question: str, v2: dict) -> dict | None:
    """Rule-based upgrade of a router v2 parse: premise direction = first compass word outside an inline option
    list (default north), observer turn from turn cues, ego view from the question's image number if v2 has none."""
    spec = R.from_v2(v2)
    if spec is None:
        return None
    q = FF._strip_asked_options(question)
    if spec["frame"] == "cardinal":
        ds = FF._compass_in(q)
        if ds:
            spec["north"]["direction"] = ds[0]
    elif spec["frame"] == "observer":
        for pat, t in _TURN:
            if re.search(pat, question.lower()):
                spec["observer"]["turn"] = t
                break
    return spec
