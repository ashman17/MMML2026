"""Unit tests for frame math + MOVi plumbing invariance (CPU only).

Run: conda run -n ai_dev python -I -m pytest -q tests/test_frames.py
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cohort"))
import frames as F  # noqa: E402

UP = np.array([0.0, 0.0, 1.0])


def test_compass_cardinal_directions():
    A, C = np.zeros(3), np.array([0.0, 2.0, 0.0])  # C north of A -> north = +y, east = +x
    for B, want in [((0, 3, 0), "north"), ((3, 0, 0), "east"), ((0, -3, 0), "south"), ((-3, 0, 0), "west"),
                    ((2, 2, 0), "northeast"), ((-2, -2, 0), "southwest"), ((2, -2, 0.7), "southeast")]:
        assert F.cardinal_label(A, np.array(B, float), C, UP)[0] == want


def test_observer_and_ego():
    A, C = np.zeros(3), np.array([0.0, 2.0, 0.0])  # facing +y; right = +x
    assert F.observer_label(A, np.array([1.0, 1.0, 0]), C, UP)[0] == "front-right"
    assert F.observer_label(A, np.array([-1.0, -1.0, 0]), C, UP)[0] == "back-left"
    # camera looking along +y: B farther (+y) and to the right (+x) of A
    assert F.ego_label(A, np.array([1.0, 1.0, 0]), np.array([0.0, 1.0, -0.3]), UP)[0] == "right and farther"


def test_nearest_option():
    opts = F.cardinal_options("northeast")
    assert set(opts) == {"northeast", "southeast", "southwest", "northwest"}
    assert F.nearest_compass_option(60.0, opts) == "northeast"
    assert F.nearest_compass_option(100.0, opts) == "southeast"


def _rand_rigid(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R, rng.normal(size=3) * 3


def test_rigid_invariance_random():
    """Labels must not depend on the metric frame they are computed in (world vs any camera frame)."""
    rng = np.random.default_rng(0)
    for _ in range(500):
        A, B, C = rng.normal(size=(3, 3)) * 3
        fwd = rng.normal(size=3)
        R, t = _rand_rigid(rng)
        T = lambda p: R @ p + t  # noqa: E731
        for ft in ("ego", "cardinal", "observer"):
            gold = {"ego": F.ego_label, "observer": F.observer_label}.get(ft)
            if ft == "cardinal":
                g = F.cardinal_label(A, B, C, UP)[0]
                opts = F.cardinal_options(g)
            else:
                g = F.ego_label(A, B, fwd, UP)[0] if ft == "ego" else F.observer_label(A, B, C, UP)[0]
                opts = F.EGO if ft == "ego" else F.OBS
            got = F.readout(ft, T(A), T(B), T(C), R @ fwd, R @ UP, opts)
            assert got == g


MOVI = sorted(glob.glob("/private/tmp/idea7-movi*/*/meta.json"))


@pytest.mark.skipif(not MOVI, reason="MOVi cache not present")
def test_movi_world_vs_camera1_invariance():
    """Plumbing check on real simulator geometry: Kubric world (z-up) vs camera-1 OpenCV coordinates."""
    from scipy.spatial.transform import Rotation
    n_checked = 0
    for f in MOVI[:40]:
        m = json.loads(Path(f).read_text())
        n = len(m["instances/asset_id"])
        if n < 3:
            continue
        world = np.array(m["instances/positions"]).reshape(n, 24, 3)[:, 0]
        quat = np.array(m["camera/quaternions"]).reshape(24, 4)
        origin = np.array(m["camera/positions"]).reshape(24, 3)
        basis = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix() @ np.diag([1.0, -1.0, -1.0])  # cols: cv axes
        to_cv1 = lambda p: basis[0].T @ (p - origin[0])  # noqa: E731
        up_cv1 = basis[0].T @ UP
        fwd_w = basis[12][:, 2]
        for a, b, c in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
            A, B, C = world[a], world[b], world[c]
            for ft in ("ego", "cardinal", "observer"):
                if ft == "cardinal":
                    g = F.cardinal_label(A, B, C, UP)[0]
                    opts = F.cardinal_options(g)
                elif ft == "ego":
                    g, opts = F.ego_label(A, B, fwd_w, UP)[0], F.EGO
                else:
                    g, opts = F.observer_label(A, B, C, UP)[0], F.OBS
                got = F.readout(ft, to_cv1(A), to_cv1(B), to_cv1(C), basis[0].T @ fwd_w, up_cv1, opts)
                assert got == g
                n_checked += 1
    assert n_checked > 100
