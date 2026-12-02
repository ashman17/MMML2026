"""Synthetic tests for orientation.py (flat-object PCA route and VLM-letter mapping + snapping)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import orientation as O  # noqa: E402

UP = np.array([0, -1.0, 0])   # camera-1 OpenCV: up = -y, forward = +z, right = +x


def box_points(center, wide_axis, w, t, h, rng, n=600):
    thin = np.cross(UP, wide_axis)
    u = rng.uniform(-0.5, 0.5, (n, 3))
    return center + u[:, :1] * w * wide_axis + u[:, 1:2] * t * thin + u[:, 2:3] * h * UP


@pytest.mark.parametrize("yaw", [0, 30, 75, 120, 200, 300])
def test_flat_object_faces_viewing_camera(yaw):
    rng = np.random.default_rng(yaw)
    wide = np.array([math.cos(math.radians(yaw)), 0, math.sin(math.radians(yaw))])
    c = np.array([0.5, 0, 4.0])
    pts = box_points(c, wide, 1.2, 0.05, 0.8, rng)
    assert O.is_flat(pts, UP)
    cam = np.zeros(3)
    v = O.flat_facing(pts, UP, cam)
    thin = np.cross(UP, wide)
    exp = thin if thin @ (cam - c) > 0 else -thin
    assert float(v @ exp) > 0.99


def test_bulky_object_not_flat():
    rng = np.random.default_rng(0)
    pts = box_points(np.array([0, 0, 3.0]), np.array([1.0, 0, 0]), 2.0, 0.9, 0.8, rng)
    assert not O.is_flat(pts, UP)


@pytest.mark.parametrize("letter,exp", [("A", [0, 0, -1]), ("E", [0, 0, 1]), ("C", [1, 0, 0]), ("G", [-1, 0, 0]),
                                        ("B", [1, 0, -1]), ("F", [-1, 0, 1])])
def test_letter_mapping_camera1(letter, exp):
    v = O.vlm_facing(letter, np.array([0, 0, 1.0]), UP)
    e = np.asarray(exp, float) / np.linalg.norm(exp)
    assert float(v @ e) > 0.999


def test_snap_to_box_axis():
    rng = np.random.default_rng(1)
    wide = np.array([math.cos(math.radians(20)), 0, math.sin(math.radians(20))])
    pts = box_points(np.array([0, 0, 3.0]), wide, 2.0, 0.9, 0.8, rng)
    thin = np.cross(UP, wide)
    raw = O.vlm_facing("A", np.array([0, 0, 1.0]), UP)          # toward camera = -z; nearest box axis is -thin or so
    v, snapped = O.snap(raw, pts, UP)
    assert snapped and float(v @ -thin) > math.cos(math.radians(5))   # -thin is the box axis nearest to -z


def test_parse_letter():
    assert O.parse_letter("E") == "E" and O.parse_letter("Answer: B.") == "B" and O.parse_letter("none") is None
