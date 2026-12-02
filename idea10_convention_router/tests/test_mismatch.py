"""Mismatch generator never returns an equivalent parse; A1 (router v2 + regex) reads premise direction and turns."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import mismatch as MM  # noqa: E402
import router_v3 as R  # noqa: E402


def test_perturb_never_equivalent():
    gold = [json.loads(l) for l in (HERE / "dev/gold.jsonl").read_text().splitlines()]
    rng = np.random.default_rng(0)
    n = 0
    for g in gold:
        if g["spec_surface"] is None:
            continue
        out = MM.perturb(g["spec_surface"], rng, sorted(set(g["role_surface"].values())))
        if out:
            assert not R.equivalent(out[1], g["spec_surface"])
            n += 1
    assert n > 300


def test_a1_reads_direction_and_turn():
    v2 = {"target": "kettle", "anchor": "toaster", "premise": "jar", "frame_type": "cardinal", "ego_view": None}
    s = MM.a1_spec("The jar sits south of the toaster. Which way is the kettle from the toaster?", v2)
    assert s["north"]["direction"] == "south"
    v2o = {"target": "kettle", "anchor": "toaster", "premise": "jar", "frame_type": "observer", "ego_view": None}
    s = MM.a1_spec("Stand at the toaster facing the jar, then turn to your left. Where is the kettle?", v2o)
    assert s["observer"]["turn"] == 270
    s = MM.a1_spec("You're at the toaster with your back to the jar. Where is the kettle?", v2o)
    assert s["observer"]["turn"] == 180
