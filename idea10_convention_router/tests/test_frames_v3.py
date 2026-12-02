"""Synthetic-geometry unit tests for every frame convention in frames_v3.py.

World used for analytic expectations: up = +z, "true" bearings measured clockwise from +y seen from above
(+y = 0 deg, +x = 90 deg). Each test then applies a random rigid transform (random rotation, so `up` is no
longer axis-aligned, translation and scale) to every point/vector and checks the readout is unchanged.

  conda run -n 11777-project python -I -m pytest -q idea10_convention_router/tests
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "idea8_two_obj_routing" / "cohort"))
import frames_v3 as F  # noqa: E402
import frames as LEGACY  # noqa: E402  (idea8, read-only import)

C8 = F.COMPASS
EGO = ["left and nearer", "left and farther", "right and nearer", "right and farther"]
OBS = ["front-left", "front-right", "back-left", "back-right"]
OBS4 = ["in front", "to the right", "behind", "to the left"]


def wvec(bearing_deg, r=1.0, z=0.0):
    """World point at clockwise bearing from +y, radius r, height z."""
    t = math.radians(bearing_deg)
    return np.array([r * math.sin(t), r * math.cos(t), z])


def rand_rigid(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R, rng.normal(size=3) * 3, float(rng.uniform(0.3, 4.0))


def transform(geo, R, t, s):
    g = {"up": R @ np.asarray(geo["up"], float),
         "X": {k: s * (R @ np.asarray(v, float)) + t for k, v in geo.get("X", {}).items()},
         "facing": {k: R @ np.asarray(v, float) for k, v in geo.get("facing", {}).items()},
         "cams": {k: R @ np.asarray(v, float) for k, v in geo.get("cams", {}).items()}}
    return g


def nearest_c8(b):
    return C8[int(((b + 22.5) % 360) // 45)]


def check_invariant(spec, geo, options, expected, rng, n=5):
    assert F.readout(spec, geo, options) == expected
    for _ in range(n):
        assert F.readout(spec, transform(geo, *rand_rigid(rng)), options) == expected


def sample_world(rng):
    """Random objects with heights (vertical offsets must be ignored)."""
    names = ["A", "B", "S", "Q", "P"]
    return {"up": np.array([0, 0, 1.0]),
            "X": {k: np.array([*rng.uniform(-5, 5, 2), rng.uniform(0, 2)]) for k in names}}


def true_bearing(geo, a, b):
    d = np.asarray(geo["X"][b]) - np.asarray(geo["X"][a])
    return math.degrees(math.atan2(d[0], d[1])) % 360.0


def ok_margin(b, step=45.0, offset=0.0, tol=3.0):
    """True if bearing b is > tol deg away from every decision boundary of a family spaced by `step`."""
    x = (b - offset - step / 2) % step
    return min(x, step - x) > tol


# ----------------------------------------------------------------------------- primitives
def test_rotation_is_clockwise_from_above():
    up = np.array([0, 0, 1.0])
    north = np.array([0, 1.0, 0])
    assert np.allclose(F.rot(north, 90, up), [1, 0, 0])   # east = +x
    assert np.allclose(F.rot(north, -90, up), [-1, 0, 0])
    f, r = F.basis(north, up)
    assert np.allclose(r, [1, 0, 0])
    assert F.bearing(np.array([1.0, 0, 0]), f, r) == pytest.approx(90.0)
    assert F.bearing(np.array([-1.0, -1.0, 0]), f, r) == pytest.approx(225.0)


@pytest.mark.parametrize("txt,ang", [
    ("north", 0), ("North-East", 45), ("south west", 225), ("northwest", 315),
    ("left and nearer", 225), ("left and farther", 315), ("right and nearer", 135), ("right and farther", 45),
    ("front-left", 315), ("front-right", 45), ("back-left", 225), ("back-right", 135),
    ("in front", 0), ("to the right", 90), ("behind", 180), ("to the left", 270), ("left", 270),
])
def test_option_angles(txt, ang):
    assert F.option_angle(txt) == pytest.approx(ang)


def test_non_directional_option_rejected():
    with pytest.raises(F.FrameError):
        F.option_angle("the sofa")


def test_margin():
    ans, m = F.choose(10.0, C8)
    assert ans == "north" and m == pytest.approx(12.5)
    ans, m = F.choose(40.0, ["north", "east", "south", "west"])
    assert ans == "north" and m == pytest.approx(5.0)
    ans, m = F.choose(44.0, EGO)
    assert ans == "right and farther" and m == pytest.approx(44.0)


# ----------------------------------------------------------------------------- legacy equivalence
def test_legacy_equivalence_random():
    """Old conventions through frames_v3 == idea8 frames.readout (camera-1 OpenCV frame, up = -y)."""
    rng = np.random.default_rng(0)
    n_checked = 0
    for _ in range(2000):
        up = F.unit(np.array([0, -1.0, 0]) + rng.normal(size=3) * 0.1)
        A, B, C = (rng.normal(size=3) * 3 for _ in range(3))
        fwd2 = rng.normal(size=3)
        geo = {"up": up, "X": {"a": A, "b": B, "c": C}, "cams": {1: np.array([0, 0, 1.0]), 2: fwd2}}
        for ft, opts in (("ego", EGO), ("cardinal", LEGACY.cardinal_options(C8[rng.integers(8)])), ("observer", OBS)):
            ev = int(rng.integers(1, 3)) if ft == "ego" else None
            spec = F.from_legacy(ft, "b", "a", "c" if ft != "ego" else None, ev)
            fwd = geo["cams"][ev] if ft == "ego" else geo["cams"][1]
            th = F.query_bearing(spec, geo)
            _, m = F.choose(th, opts)
            if m < 0.5:  # skip numerically ambiguous boundary cases
                continue
            assert F.readout(spec, geo, opts) == LEGACY.readout(ft, A, B, C, fwd, up, opts)
            n_checked += 1
    assert n_checked > 5000


# ----------------------------------------------------------------------------- cardinal: relation premise, 8 directions
@pytest.mark.parametrize("d", C8)
def test_cardinal_relation_all_directions(d):
    rng = np.random.default_rng(hash(d) % 2**32)
    done = 0
    while done < 40:
        geo = sample_world(rng)
        # truth: premise "S is d of A" defines north; true world north (+y) is rotated by beta.
        beta = true_bearing(geo, "A", "S") - F.COMPASS_DEG[d]   # world bearing of the stipulated north
        ans_b = (true_bearing(geo, "A", "B") - beta) % 360
        if not ok_margin(ans_b):
            continue
        spec = {"frame": "cardinal", "target": "B", "anchor": "A",
                "north": {"kind": "relation", "subject": "S", "reference": "A", "direction": d}}
        check_invariant(spec, geo, C8, nearest_c8(ans_b), rng)
        done += 1


@pytest.mark.parametrize("d", C8)
def test_cardinal_relation_other_pair(d):
    """Premise relates a different pair (S of Q), query is B from A."""
    rng = np.random.default_rng(1000 + C8.index(d))
    done = 0
    while done < 40:
        geo = sample_world(rng)
        beta = true_bearing(geo, "Q", "S") - F.COMPASS_DEG[d]
        ans_b = (true_bearing(geo, "A", "B") - beta) % 360
        if not ok_margin(ans_b):
            continue
        spec = {"frame": "cardinal", "target": "B", "anchor": "A",
                "north": {"kind": "relation", "subject": "S", "reference": "Q", "direction": d}}
        check_invariant(spec, geo, C8, nearest_c8(ans_b), rng)
        done += 1


def test_cardinal_reverse_premise_equivalence():
    """'S is south of A'  ==  'A is north of S'."""
    rng = np.random.default_rng(7)
    for _ in range(300):
        geo = sample_world(rng)
        s1 = {"frame": "cardinal", "target": "B", "anchor": "A",
              "north": {"kind": "relation", "subject": "S", "reference": "A", "direction": "south"}}
        s2 = {"frame": "cardinal", "target": "B", "anchor": "A",
              "north": {"kind": "relation", "subject": "A", "reference": "S", "direction": "north"}}
        assert F.query_bearing(s1, geo) == pytest.approx(F.query_bearing(s2, geo), abs=1e-6)


def test_cardinal_worked_example():
    """A at origin, S 3 m along +x ('S is east of A' => world +x is east => +y is north).
    B at +y => north; B at -x => west."""
    geo = {"up": [0, 0, 1], "X": {"A": [0, 0, 0], "S": [3, 0, 0], "B": [0, 2, 0], "W": [-2, 0.1, 1]}}
    sp = {"frame": "cardinal", "target": "B", "anchor": "A",
          "north": {"kind": "relation", "subject": "S", "reference": "A", "direction": "east"}}
    assert F.readout(sp, geo, C8) == "north"
    sp["target"] = "W"
    assert F.readout(sp, geo, C8) == "west"
    sp["north"]["direction"] = "north"   # the locked idea8 convention would call this 'north'
    assert F.readout(sp, geo, C8) == "south" or F.readout(sp, geo, C8) == "southwest"


# ----------------------------------------------------------------------------- cardinal: facing and camera premises
@pytest.mark.parametrize("d", C8)
def test_cardinal_facing_premise(d):
    rng = np.random.default_rng(2000 + C8.index(d))
    done = 0
    while done < 40:
        geo = sample_world(rng)
        fb = rng.uniform(0, 360)   # true world bearing of the sofa's front
        geo["facing"] = {"S": wvec(fb) + np.array([0, 0, rng.normal() * 0.2])}
        beta = fb - F.COMPASS_DEG[d]
        ans_b = (true_bearing(geo, "A", "B") - beta) % 360
        if not ok_margin(ans_b):
            continue
        spec = {"frame": "cardinal", "target": "B", "anchor": "A", "north": {"kind": "facing", "subject": "S", "direction": d}}
        check_invariant(spec, geo, C8, nearest_c8(ans_b), rng)
        done += 1


@pytest.mark.parametrize("k", [1, 2, 3, 5])
@pytest.mark.parametrize("d", ["north", "east", "southwest"])
def test_cardinal_camera_premise(k, d):
    rng = np.random.default_rng(3000 + k)
    done = 0
    while done < 30:
        geo = sample_world(rng)
        cb = {j: rng.uniform(0, 360) for j in range(1, 7)}
        geo["cams"] = {j: wvec(b, z=-0.3) for j, b in cb.items()}  # pitched down a bit
        beta = cb[k] - F.COMPASS_DEG[d]
        ans_b = (true_bearing(geo, "A", "B") - beta) % 360
        if not ok_margin(ans_b):
            continue
        spec = {"frame": "cardinal", "target": "B", "anchor": "A", "north": {"kind": "camera", "view": k, "direction": d}}
        check_invariant(spec, geo, C8, nearest_c8(ans_b), rng)
        done += 1


# ----------------------------------------------------------------------------- observer frames
def _obs_expect(rel_b, opts):
    return F.choose(rel_b % 360, opts)[0]


@pytest.mark.parametrize("turn", F.TURNS)
@pytest.mark.parametrize("anchor_is_observer", [True, False])
def test_observer_toward_with_turns(turn, anchor_is_observer):
    rng = np.random.default_rng(4000 + turn + 7 * anchor_is_observer)
    done = 0
    while done < 40:
        geo = sample_world(rng)
        face = true_bearing(geo, "P", "Q") + turn
        a = "P" if anchor_is_observer else "A"
        rel = (true_bearing(geo, a, "B") - face) % 360
        if not ok_margin(rel, 90, 45) or not ok_margin(rel, 90, 0):
            continue
        spec = {"frame": "observer", "target": "B", "anchor": None if anchor_is_observer else "A", "north": None,
                "observer": {"at": "P", "facing": {"kind": "toward", "object": "Q"}, "turn": turn}}
        check_invariant(spec, geo, OBS, _obs_expect(rel, OBS), rng)
        check_invariant(spec, geo, OBS4, _obs_expect(rel, OBS4), rng, n=2)
        done += 1


def test_observer_away_equals_turn_180():
    geo = {"up": [0, 0, 1], "X": {"P": [0, 0, 0], "Q": [0, 2, 0], "B": [1, 1, 0]}}
    sp = {"frame": "observer", "target": "B", "anchor": None, "north": None,
          "observer": {"at": "P", "facing": {"kind": "toward", "object": "Q"}, "turn": 0}}
    assert F.readout(sp, geo, OBS) == "front-right"
    sp["observer"]["turn"] = 180    # facing away from Q
    assert F.readout(sp, geo, OBS) == "back-left"
    sp["observer"]["turn"] = 90     # turned right: B (front-right before) is now front-left
    assert F.readout(sp, geo, OBS) == "front-left"
    sp["observer"]["turn"] = 270    # turned left: B is now back-right
    assert F.readout(sp, geo, OBS) == "back-right"


@pytest.mark.parametrize("d", C8)
def test_observer_compass_facing(d):
    """'The window is west of the bed. Standing at the bed facing <d>, ...'"""
    rng = np.random.default_rng(5000 + C8.index(d))
    done = 0
    while done < 30:
        geo = sample_world(rng)
        north_b = true_bearing(geo, "A", "S") - F.COMPASS_DEG["west"]
        face = north_b + F.COMPASS_DEG[d]
        rel = (true_bearing(geo, "P", "B") - face) % 360
        if not ok_margin(rel, 90, 45):
            continue
        spec = {"frame": "observer", "target": "B", "anchor": None,
                "north": {"kind": "relation", "subject": "S", "reference": "A", "direction": "west"},
                "observer": {"at": "P", "facing": {"kind": "compass", "direction": d}, "turn": 0}}
        check_invariant(spec, geo, OBS, _obs_expect(rel, OBS), rng)
        done += 1


def test_observer_object_facing_and_camera_facing():
    rng = np.random.default_rng(6)
    done = 0
    while done < 60:
        geo = sample_world(rng)
        fb, cb = rng.uniform(0, 360), rng.uniform(0, 360)
        geo["facing"] = {"Q": wvec(fb)}
        geo["cams"] = {1: wvec(cb, z=-0.2), 2: wvec(rng.uniform(0, 360))}
        rel1 = (true_bearing(geo, "P", "B") - fb) % 360
        rel2 = (true_bearing(geo, "P", "B") - cb) % 360
        if not (ok_margin(rel1, 90, 45) and ok_margin(rel2, 90, 45)):
            continue
        s1 = {"frame": "observer", "target": "B", "anchor": None, "north": None,
              "observer": {"at": "P", "facing": {"kind": "object_facing", "object": "Q"}, "turn": 0}}
        s2 = {"frame": "observer", "target": "B", "anchor": None, "north": None,
              "observer": {"at": "P", "facing": {"kind": "camera", "view": 1}, "turn": 0}}
        check_invariant(s1, geo, OBS, _obs_expect(rel1, OBS), rng, n=2)
        check_invariant(s2, geo, OBS, _obs_expect(rel2, OBS), rng, n=2)
        done += 1


# ----------------------------------------------------------------------------- ego, any camera k
@pytest.mark.parametrize("k", [1, 2, 3, 4, 6])
def test_ego_camera_k_matches_camera_coordinates(k):
    """Build N OpenCV cameras (x right, y down, z forward) with random yaw/pitch/roll; ego label of B vs A
    must match the sign of the gravity-levelled camera-k coordinates."""
    rng = np.random.default_rng(7000 + k)
    done = 0
    while done < 60:
        geo = sample_world(rng)
        cams, levelled = {}, {}
        for j in range(1, 7):
            yaw = rng.uniform(0, 360)
            pitch, roll = rng.uniform(-25, 25), rng.uniform(-10, 10)
            fwd = wvec(yaw)
            right = np.cross(fwd, geo["up"])
            # pitch about right axis, roll about forward axis
            p = math.radians(pitch)
            fwd_p = math.cos(p) * fwd + math.sin(p) * geo["up"]
            cams[j] = fwd_p
            levelled[j] = (fwd, right)
            _ = roll  # roll does not change the optical axis
        geo["cams"] = cams
        fwd, right = levelled[k]
        d = np.asarray(geo["X"]["B"]) - np.asarray(geo["X"]["A"])
        z, x = float(d @ fwd), float(d @ right)
        if min(abs(math.degrees(math.atan2(x, z))) % 90, 90 - abs(math.degrees(math.atan2(x, z))) % 90) < 3:
            continue
        exp = ("right" if x > 0 else "left") + " and " + ("farther" if z > 0 else "nearer")
        spec = {"frame": "ego", "target": "B", "anchor": "A", "ego_view": k}
        check_invariant(spec, geo, EGO, exp, rng)
        done += 1


def test_ego_k_from_relative_pose_chain():
    """Camera k forward derived from a chain of relative poses (as VGGT would give for N views)."""
    rng = np.random.default_rng(8)
    up = np.array([0, -1.0, 0])                       # camera-1 OpenCV, level camera
    Rs = {1: np.eye(3)}
    for j in range(2, 5):
        yaw = math.radians(rng.uniform(-90, 90))
        Ry = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
        Rs[j] = Ry                                    # R_j1: camera-1 -> camera-j rotation
    cams = {j: R.T @ np.array([0, 0, 1.0]) for j, R in Rs.items()}
    for _ in range(200):
        A, B = rng.normal(size=3) * 3, rng.normal(size=3) * 3
        k = int(rng.integers(1, 5))
        dk = Rs[k] @ (B - A)                          # vector in camera-k coordinates
        if min(abs(dk[0]), abs(dk[2])) < 0.05:
            continue
        exp = ("right" if dk[0] > 0 else "left") + " and " + ("farther" if dk[2] > 0 else "nearer")
        geo = {"up": up, "X": {"a": A, "b": B}, "cams": cams}
        assert F.readout({"frame": "ego", "target": "b", "anchor": "a", "ego_view": k}, geo, EGO) == exp


# ----------------------------------------------------------------------------- failure modes
@pytest.mark.parametrize("spec", [
    {"frame": "ego", "target": "B", "anchor": "A", "ego_view": 9},                                  # no camera 9
    {"frame": "cardinal", "target": "B", "anchor": "A", "north": None},
    {"frame": "cardinal", "target": "B", "anchor": "A", "north": {"kind": "facing", "subject": "S", "direction": "east"}},
    {"frame": "cardinal", "target": "B", "anchor": "A", "north": {"kind": "relation", "subject": "S", "reference": "A", "direction": "up"}},
    {"frame": "observer", "target": "B", "anchor": None, "north": None,
     "observer": {"at": "P", "facing": {"kind": "compass", "direction": "east"}, "turn": 0}},          # compass facing w/o north
    {"frame": "observer", "target": "B", "anchor": None, "observer": {"at": "P", "facing": {"kind": "toward", "object": "Q"}, "turn": 45}},
    {"frame": "unsupported", "target": "B", "anchor": "A"},
    {"frame": "ego", "target": "B", "anchor": None, "ego_view": 1},
    {"frame": "cardinal", "target": "Z", "anchor": "A", "north": {"kind": "relation", "subject": "S", "reference": "A", "direction": "east"}},
])
def test_frame_errors(spec):
    geo = {"up": [0, 0, 1], "X": {k: [i, 2 * i + 1, 0] for i, k in enumerate("ABSPQ")}, "cams": {1: [0, 1, 0]}}
    with pytest.raises(F.FrameError):
        F.query_bearing(spec, geo)


def test_degenerate_premise_vertical():
    """Premise subject directly above the reference: no ground direction -> FrameError, not a silent answer."""
    geo = {"up": [0, 0, 1], "X": {"A": [0, 0, 0], "S": [0, 0, 2], "B": [1, 1, 0]}}
    sp = {"frame": "cardinal", "target": "B", "anchor": "A", "north": {"kind": "relation", "subject": "S", "reference": "A", "direction": "east"}}
    with pytest.raises(F.FrameError):
        F.query_bearing(sp, geo)


def test_required_slots():
    sp = {"frame": "observer", "target": "lamp", "anchor": "chair",
          "north": {"kind": "relation", "subject": "door", "reference": "bed", "direction": "west"},
          "observer": {"at": "bed", "facing": {"kind": "compass", "direction": "south"}, "turn": 90}}
    assert F.required_objects(sp) == ["lamp", "chair", "door", "bed"]
    assert F.required_facings(sp) == [] and F.required_cams(sp) == []
    sp2 = {"frame": "cardinal", "target": "lamp", "anchor": "chair", "north": {"kind": "facing", "subject": "sofa", "direction": "west"}}
    assert F.required_facings(sp2) == ["sofa"] and F.required_objects(sp2) == ["lamp", "chair"]
