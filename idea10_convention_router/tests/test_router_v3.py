"""Router v3 parsing, guard, mappings and the semantic-equivalence scorer (no model calls).

  conda run -n 11777-project python -I -m pytest -q idea10_convention_router/tests
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import router_v3 as R  # noqa: E402


def P(d):
    return R.parse_reply(json.dumps(d))


def test_prompt_examples_parse_and_are_executable_or_abstain():
    for blk in R.ROUTER_PROMPT_V3.split("Q: ")[1:-1]:
        js = blk.split("\n", 1)[1].strip().replace("{{", "{").replace("}}", "}")
        p = R.parse_reply(js)
        assert p["parse_ok"] and p["guard"] is None, (blk, p)


def test_ego_k3():
    p = P({"frame": "ego", "target": "the vase", "anchor": "armchair", "ego_view": "3"})
    assert p["spec"] == {"frame": "ego", "target": "vase", "anchor": "armchair", "ego_view": 3}


@pytest.mark.parametrize("bad,why", [
    ({"frame": "ego", "target": "vase", "anchor": "chair", "ego_view": None}, "ego_without_image"),
    ({"frame": "cardinal", "target": "vase", "anchor": "chair", "north_kind": "relation", "north_subject": "rug"}, "missing_premise"),
    ({"frame": "cardinal", "target": "vase", "anchor": "chair", "north_kind": "relation", "north_subject": "chair",
      "north_ref": "chair", "north_dir": "east"}, "missing_premise"),
    ({"frame": "observer", "target": "lamp", "anchor": None, "stand_at": "you", "facing_kind": "toward", "facing_object": "tv"}, "person_slot"),
    ({"frame": "observer", "target": "lamp", "anchor": None, "stand_at": "bed", "facing_kind": "toward"}, "missing_facing"),
    ({"frame": "observer", "target": "lamp", "anchor": None, "stand_at": "bed", "facing_kind": "compass", "facing_dir": "east"}, "missing_premise"),
    ({"frame": "cardinal", "target": None, "anchor": "chair", "north_kind": "camera", "north_view": 1, "north_dir": "east"}, "missing_target"),
    ({"frame": "ego", "target": "lamp", "anchor": "the camera", "ego_view": 1}, "person_slot"),
])
def test_guard(bad, why):
    p = P(bad)
    assert p["frame"] == "unknown" and p["guard"] == why and p["spec"] is None


def test_unsupported_kept_and_garbage():
    assert P({"frame": "unsupported", "target": "x"})["frame"] == "unsupported"
    p = R.parse_reply("I think the answer is north")
    assert p["frame"] == "unknown" and not p["parse_ok"]


def test_away_maps_to_turn_180():
    p = P({"frame": "observer", "target": "lamp", "stand_at": "bench", "facing_kind": "away", "facing_object": "tank", "turn": "left"})
    assert p["spec"]["observer"] == {"at": "bench", "facing": {"kind": "toward", "object": "tank"}, "turn": 90}


def test_equivalence_flipped_premise():
    g = {"frame": "cardinal", "target": "lamp", "anchor": "bed",
         "north": {"kind": "relation", "subject": "door", "reference": "bed", "direction": "south"}}
    p = {"frame": "cardinal", "target": "lamp", "anchor": "bed",
         "north": {"kind": "relation", "subject": "bed", "reference": "door", "direction": "north"}}
    assert R.equivalent(p, g)
    p["north"]["direction"] = "south"
    assert not R.equivalent(p, g)


def test_equivalence_phrase_leniency_and_mismatch():
    g = {"frame": "ego", "target": "tv", "anchor": "sofa", "ego_view": 2}
    assert R.equivalent({"frame": "ego", "target": "the tv", "anchor": "grey sofa", "ego_view": 2}, g)
    assert not R.equivalent({"frame": "ego", "target": "tv", "anchor": "sofa", "ego_view": 1}, g)
    assert not R.equivalent({"frame": "ego", "target": "sofa", "anchor": "tv", "ego_view": 2}, g)   # swapped
    assert not R.equivalent({"frame": "ego", "target": "lamp", "anchor": "sofa", "ego_view": 2}, g)


def test_v2_and_p2_mappings():
    v2 = {"target": "tv", "anchor": "window", "premise": "sofa", "frame_type": "cardinal", "ego_view": None}
    s = R.from_v2(v2)
    assert s["north"] == {"kind": "relation", "subject": "sofa", "reference": "window", "direction": "north"}
    p2 = {"frame": "observer", "target": "lamp", "anchor": "bed", "pivot": "door", "pivot_ref": None, "pivot_dir": "left"}
    s2 = R.from_p2(p2)
    # "the door is on my left" == faced the door, then turned right
    g = {"frame": "observer", "target": "lamp", "anchor": None, "north": None,
         "observer": {"at": "bed", "facing": {"kind": "toward", "object": "door"}, "turn": 90}}
    assert R.equivalent(s2, g)


def test_render_roundtrip_mentions_every_slot():
    sp = P({"frame": "observer", "target": "hamper", "stand_at": "dresser", "facing_kind": "compass", "facing_dir": "east",
            "north_kind": "relation", "north_subject": "mirror", "north_ref": "dresser", "north_dir": "north", "turn": "left"})["spec"]
    q = R.render(sp)
    for w in ("hamper", "dresser", "east", "mirror", "north", "turning left"):
        assert w in q


def test_route_correct_abstention():
    assert R.route_correct(P({"frame": "unknown"}), "unknown", None)
    assert R.route_correct(P({"frame": "unsupported"}), "unknown", None)
    assert not R.route_correct(P({"frame": "ego", "target": "a", "anchor": "b", "ego_view": 1}), "unsupported", None)
