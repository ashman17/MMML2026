"""Ground-plane label geometry used by the GENERATOR (tools/recompute.py has its own, independent version).

Conventions: world z is up (gravity) for both sources. phi(v) = CCW angle of the ground projection from world +x.
Camera basis: forward f = ground(optical axis), right r = f x up.  angle_in(v, f) = clockwise angle from f
(0 = straight ahead, +90 = right, +/-180 = behind).  Compass bearing = clockwise angle from north.
"""
from __future__ import annotations

import math

import numpy as np

UP = np.array([0.0, 0.0, 1.0])
QUAD = ["front-left", "front-right", "back-left", "back-right"]
CARD4 = ["forward", "right", "backward", "left"]          # centres 0, 90, 180, 270 (clockwise from forward)
TURN = ["about the same direction", "turned right", "turned around", "turned left"]  # centres 0, 90, 180, 270
EGO = ["left and nearer", "left and farther", "right and nearer", "right and farther"]
COMPASS8 = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"]
CARD_FAM = ["north", "east", "south", "west"]
INTER_FAM = ["northeast", "southeast", "southwest", "northwest"]


def ground(v):
    v = np.asarray(v, float)
    return v - (v @ UP) * UP


def phi(v) -> float:
    g = ground(v)
    return math.degrees(math.atan2(g[1], g[0]))


def wrap(a: float) -> float:
    """to (-180, 180]"""
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def cw_from(v, ref) -> float:
    """clockwise angle (seen from above) from ref to v, in (-180, 180]"""
    return wrap(phi(ref) - phi(v))


def gdist(a, b) -> float:
    return float(np.linalg.norm(ground(np.asarray(b) - np.asarray(a))))


def quad_label(a: float):
    """a = clockwise angle from forward. Returns (label, margin to the nearest axis)."""
    fb = "front" if abs(a) < 90 else "back"
    lr = "right" if a > 0 else "left"
    m = min(abs(a), abs(abs(a) - 90), 180 - abs(a))
    return f"{fb}-{lr}", m


def ego_label(a: float):
    lr = "right" if a > 0 else "left"
    nf = "farther" if abs(a) < 90 else "nearer"
    m = min(abs(a), abs(abs(a) - 90), 180 - abs(a))
    return f"{lr} and {nf}", m


def bin4(a: float, names):
    """4 bins centred on 0, 90, 180, 270 (clockwise). margin = distance to the nearest 45-degree edge."""
    a360 = a % 360.0
    idx = int(((a360 + 45.0) % 360.0) // 90.0)
    dev = abs(wrap(a360 - idx * 90.0))
    return names[idx], 45.0 - dev


def compass(bearing: float):
    """Pick the 4-option family with the larger margin. Returns (label, margin, family)."""
    lc, mc = bin4(bearing, CARD_FAM)
    li, mi = bin4(bearing - 45.0, INTER_FAM)
    return (lc, mc, CARD_FAM) if mc >= mi else (li, mi, INTER_FAM)


def bearing_with_north(v, north_phi: float) -> float:
    """compass bearing (clockwise from north) of ground vector v, given north's phi."""
    return (north_phi - phi(v)) % 360.0


def north_from_premise(v_known, known_bearing: float) -> float:
    """phi of north such that vector v_known has compass bearing known_bearing."""
    return phi(v_known) + known_bearing


DIR_DEG = {d: 45.0 * i for i, d in enumerate(COMPASS8)}
