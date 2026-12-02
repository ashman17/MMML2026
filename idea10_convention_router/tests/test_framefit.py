"""Clause-audit unit tests (hand-made fixtures; these wordings are never used in dev or test sets)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import framefit as FF  # noqa: E402
import router_v3 as R  # noqa: E402


def P(d):
    return R.parse_reply(json.dumps(d))


CARD_S = {"frame": "cardinal", "target": "kettle", "anchor": "toaster", "north_kind": "relation", "north_subject": "jar",
          "north_ref": "toaster", "north_dir": "south"}


def test_correct_parses_pass():
    cases = [
        ("The jar sits south of the toaster. Which compass direction is the kettle from the toaster?", CARD_S),
        ("From where photo 2 was taken, is the kettle left or right of the toaster, and closer or farther?",
         {"frame": "ego", "target": "kettle", "anchor": "toaster", "ego_view": 2}),
        ("You're at the toaster with your back to the jar. Where is the kettle relative to you?",
         {"frame": "observer", "target": "kettle", "stand_at": "toaster", "facing_kind": "away", "facing_object": "jar"}),
        ("The microwave faces west. In which direction is the kettle from the toaster?",
         {"frame": "cardinal", "target": "kettle", "anchor": "toaster", "north_kind": "facing", "north_subject": "microwave", "north_dir": "west"}),
    ]
    for q, d in cases:
        a = FF.audit(q, P(d))
        assert a["pass"], (q, a)


def test_legacy_north_parse_of_south_question_rejected():
    q = "The jar sits south of the toaster. Which compass direction is the kettle from the toaster?"
    old = dict(CARD_S, north_dir="north")
    a = FF.audit(q, P(old))
    assert not a["pass"] and any(f.startswith("compass_mismatch") for f in a["fails"])


def test_dropped_clauses_rejected():
    # facing premise parsed as relation
    q = "The microwave faces west. In which direction is the kettle from the toaster?"
    bad = {"frame": "cardinal", "target": "kettle", "anchor": "toaster", "north_kind": "relation", "north_subject": "microwave",
           "north_ref": "toaster", "north_dir": "west"}
    assert not FF.audit(q, P(bad))["pass"]
    # turn dropped
    q2 = "Stand by the toaster facing the jar and turn right. Is the kettle in front of you or behind you?"
    nt = {"frame": "observer", "target": "kettle", "stand_at": "toaster", "facing_kind": "toward", "facing_object": "jar"}
    assert not FF.audit(q2, P(nt))["pass"]
    assert FF.audit(q2, P(dict(nt, turn="right")))["pass"]
    # wrong image
    q3 = "Seen from the third picture's camera, is the kettle left or right of the toaster?"
    assert not FF.audit(q3, P({"frame": "ego", "target": "kettle", "anchor": "toaster", "ego_view": 1}))["pass"]
    # invented object
    assert not FF.audit(q3, P({"frame": "ego", "target": "kettle", "anchor": "blender", "ego_view": 3}))["pass"]


def test_unsupported_cues_rejected_but_ego_nearer_ok():
    q = "Imagine the jar is east of the toaster. Is the kettle higher than the toaster, and in which direction?"
    d = dict(CARD_S, north_dir="east")
    assert not FF.audit(q, P(d))["pass"]
    q2 = "From where photo 2 was taken, is the kettle left or right of the toaster, and nearer or farther?"
    assert FF.audit(q2, P({"frame": "ego", "target": "kettle", "anchor": "toaster", "ego_view": 2}))["pass"]


def test_inline_option_list_not_counted_as_premise():
    q = "The jar sits south of the toaster. Is the kettle northeast, southeast, southwest, or northwest of the toaster?"
    assert FF.audit(q, P(CARD_S))["pass"]


def test_two_premises_rejected():
    q = "The jar is south of the toaster and the sink is west of the jar. Which way is the kettle from the toaster?"
    assert not FF.audit(q, P(CARD_S))["pass"]


def test_verify_prompt_contains_rendering():
    s = FF.verify_prompt("q?", P(CARD_S))
    assert "the jar is south of the toaster" in s
