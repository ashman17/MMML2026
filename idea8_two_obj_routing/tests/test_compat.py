"""The F2 helpers copied into idea6_compat.py must behave exactly like the Idea 6 originals.
Imports only labels.py / mmsi_eval_utils.py source by path (no MMSI data is read)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
I6 = ROOT.parent / "idea6_geoground_vggt"
sys.path.insert(0, str(ROOT))
import idea6_compat as C  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_i6_{name}", I6 / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m  # needed for dataclasses under `from __future__ import annotations`
    spec.loader.exec_module(m)
    return m


def test_pose_hint_identical():
    L = _load("labels")
    rng = np.random.default_rng(0)
    for _ in range(200):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        w, x, y, z = q
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        t = rng.normal(size=3)
        assert C.format_vggt_heuristic_hint(R, t) == L.format_vggt_heuristic_hint(R, t)


def test_post_prompt_and_parser_identical():
    M = _load("mmsi_eval_utils")
    assert M.POST_PROMPT == C.POST_PROMPT and tuple(M.ANSWER_PATTERNS) == tuple(C.ANSWER_PATTERNS)
    for s in ["``B``", "The answer is `C`.", "{D}", "A", "I think A is right", "none"]:
        assert M.parse_answer_letter(s) == C.parse_answer_letter(s)
