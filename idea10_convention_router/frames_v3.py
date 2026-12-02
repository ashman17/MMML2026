"""Generalized reference-frame layer (idea10 P1). Pure NumPy; used for gold labels AND for the readout.

Every frame reduces to a 2D basis on the ground plane: forward f and right r = f x up (clockwise seen
from above). The answer is the option whose canonical angle is nearest to the bearing of the query vector
v = X[target] - X[anchor] in that basis (0 deg = forward / north, clockwise positive).

Frame spec (the router v3 schema, see router_v3.py):

  {"frame": "ego", "target": t, "anchor": a, "ego_view": k}                      camera k, any k >= 1
  {"frame": "cardinal", "target": t, "anchor": a, "north": N}
  {"frame": "observer", "target": t, "anchor": a | None, "observer": O, "north": N | None}

  N (how north is fixed; exactly one premise):
    {"kind": "relation", "subject": s, "reference": q, "direction": d}  "s is <d> of q"   (q may differ from a)
    {"kind": "facing",   "subject": s, "direction": d}                  "s faces <d>"     (needs s's facing vector)
    {"kind": "camera",   "view": k,    "direction": d}                  "image k was taken facing <d>"
  O (observer):
    {"at": p, "facing": F, "turn": 0 | 90 | 180 | 270}                  turn is clockwise (90 = turn right)
    F: {"kind": "toward", "object": o} | {"kind": "object_facing", "object": o}
       | {"kind": "compass", "direction": d} (needs N) | {"kind": "camera", "view": k}
    anchor None  -> the query is relative to the observer's own position (p).

Geometry input:
  geo = {"X": {name: xyz}, "facing": {name: xyz (front direction)}, "cams": {k: optical-axis xyz}, "up": xyz}
All vectors in one common frame (any rotation/translation/scale); `up` need not be axis-aligned.

Legacy (idea8 frames.py) conventions are the special cases: cardinal relation(premise, anchor, "north"),
observer at=anchor facing toward premise with turn 0 and anchor None, ego k in {1, 2}.
"""
from __future__ import annotations

import math
import re

import numpy as np

COMPASS = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"]
COMPASS_DEG = {d: 45.0 * i for i, d in enumerate(COMPASS)}
TURNS = (0, 90, 180, 270)


class FrameError(ValueError):
    """The spec cannot be evaluated on this geometry (missing object/facing/camera, or degenerate)."""


# ----------------------------------------------------------------------------- vector helpers
def ground(v, up) -> np.ndarray:
    v = np.asarray(v, float)
    return v - (v @ up) * up


def unit(v) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        raise FrameError("degenerate (zero-length) ground vector")
    return np.asarray(v, float) / n


def rot(u, theta_deg: float, up) -> np.ndarray:
    """Rotate ground vector u clockwise (seen from above, i.e. looking down -up) by theta degrees."""
    t = math.radians(theta_deg)
    u = np.asarray(u, float)
    return math.cos(t) * u + math.sin(t) * np.cross(u, up)


def basis(forward, up) -> tuple[np.ndarray, np.ndarray]:
    f = unit(ground(forward, up))
    return f, np.cross(f, up)


def bearing(v, f, r) -> float:
    """Clockwise angle of v from f, in [0, 360)."""
    return math.degrees(math.atan2(float(v @ r), float(v @ f))) % 360.0


def angdiff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


# ----------------------------------------------------------------------------- geometry access
def _up(geo) -> np.ndarray:
    return unit(np.asarray(geo["up"], float))


def _X(geo, name) -> np.ndarray:
    if name is None or name not in geo.get("X", {}) or geo["X"][name] is None:
        raise FrameError(f"no position for {name!r}")
    return np.asarray(geo["X"][name], float)


def _facing(geo, name) -> np.ndarray:
    fc = geo.get("facing", {}) or {}
    if name is None or fc.get(name) is None:
        raise FrameError(f"no facing estimate for {name!r}")
    return np.asarray(fc[name], float)


def _cam(geo, k) -> np.ndarray:
    cams = geo.get("cams", {}) or {}
    if k is None or k not in cams:
        raise FrameError(f"no camera {k!r}")
    return np.asarray(cams[k], float)


def _dir(d) -> float:
    if d not in COMPASS_DEG:
        raise FrameError(f"bad compass direction {d!r}")
    return COMPASS_DEG[d]


# ----------------------------------------------------------------------------- frame construction
def north_vector(N: dict, geo) -> np.ndarray:
    """Unit ground vector pointing north, fixed by one premise."""
    up = _up(geo)
    if N is None:
        raise FrameError("no north premise")
    kind = N.get("kind")
    if kind == "relation":
        p = ground(_X(geo, N["subject"]) - _X(geo, N["reference"]), up)
    elif kind == "facing":
        p = ground(_facing(geo, N["subject"]), up)
    elif kind == "camera":
        p = ground(_cam(geo, N["view"]), up)
    else:
        raise FrameError(f"bad north kind {kind!r}")
    # p has bearing delta from north  =>  north = p rotated counter-clockwise by delta
    return unit(rot(unit(p), -_dir(N["direction"]), up))


def observer_forward(O: dict, geo, N: dict | None) -> np.ndarray:
    up = _up(geo)
    F = O.get("facing") or {}
    kind = F.get("kind")
    if kind == "toward":
        base = ground(_X(geo, F["object"]) - _X(geo, O["at"]), up)
    elif kind == "object_facing":
        base = ground(_facing(geo, F["object"]), up)
    elif kind == "compass":
        base = rot(north_vector(N, geo), _dir(F["direction"]), up)
    elif kind == "camera":
        base = ground(_cam(geo, F["view"]), up)
    else:
        raise FrameError(f"bad observer facing kind {kind!r}")
    turn = int(O.get("turn", 0) or 0) % 360
    if turn not in TURNS:
        raise FrameError(f"bad turn {turn}")
    return unit(rot(unit(base), turn, up))


def frame_basis(spec: dict, geo) -> tuple[np.ndarray, np.ndarray]:
    up = _up(geo)
    fr = spec.get("frame")
    if fr == "ego":
        return basis(_cam(geo, spec.get("ego_view")), up)
    if fr == "cardinal":
        return basis(north_vector(spec.get("north"), geo), up)
    if fr == "observer":
        O = spec.get("observer")
        if not O or not O.get("at"):
            raise FrameError("observer frame without a standing position")
        return basis(observer_forward(O, geo, spec.get("north")), up)
    raise FrameError(f"unsupported frame {fr!r}")


def query_vector(spec: dict, geo) -> np.ndarray:
    up = _up(geo)
    anchor = spec.get("anchor")
    if anchor is None:
        if spec.get("frame") != "observer":
            raise FrameError("anchor required outside observer frames")
        anchor = spec["observer"]["at"]
    v = ground(_X(geo, spec.get("target")) - _X(geo, anchor), up)
    if np.linalg.norm(v) < 1e-9:
        raise FrameError("target coincides with anchor")
    return v


def query_bearing(spec: dict, geo) -> float:
    f, r = frame_basis(spec, geo)
    return bearing(query_vector(spec, geo), f, r)


# ----------------------------------------------------------------------------- answer options
_SYN = [
    (r"\b(in front|ahead|forward|front)\b", "F"), (r"\b(behind|back|rear)\b", "B"),
    (r"\bleft\b", "L"), (r"\bright\b", "R"), (r"\b(farther|further|far)\b", "FAR"), (r"\b(nearer|closer|near)\b", "NEAR"),
]


def option_angle(text: str) -> float:
    """Canonical clockwise angle (deg) of an answer option. Raises FrameError if the option is not directional."""
    s = text.strip().lower().replace("-", " ").replace("_", " ")
    s = re.sub(r"[^a-z ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    for d in sorted(COMPASS, key=len, reverse=True):  # "north east" -> northeast
        if s in (d, d.replace("north", "north ").replace("south", "south ").strip()):
            return COMPASS_DEG[d]
    toks = {tag for pat, tag in _SYN if re.search(pat, s)}
    fb = ("F" in toks or "FAR" in toks) - ("B" in toks or "NEAR" in toks)
    lr = ("R" in toks) - ("L" in toks)
    if fb == 0 and lr == 0:
        raise FrameError(f"option not directional: {text!r}")
    return math.degrees(math.atan2(lr, fb)) % 360.0


def choose(theta: float, options: list[str]) -> tuple[str, float]:
    """Nearest option to bearing theta, and the margin (deg) to the nearest decision boundary."""
    angs = [option_angle(o) for o in options]
    order = sorted(range(len(options)), key=lambda i: angdiff(theta, angs[i]))
    d1 = angdiff(theta, angs[order[0]])
    d2 = angdiff(theta, angs[order[1]]) if len(order) > 1 else 180.0
    return options[order[0]], (d2 - d1) / 2.0


def readout(spec: dict, geo, options: list[str]) -> str:
    return choose(query_bearing(spec, geo), options)[0]


def gold(spec: dict, geo, options: list[str]) -> dict:
    th = query_bearing(spec, geo)
    ans, margin = choose(th, options)
    return {"answer": ans, "bearing": round(th, 2), "margin_deg": round(margin, 2),
            "dist": round(float(np.linalg.norm(query_vector(spec, geo))), 4)}


# ----------------------------------------------------------------------------- legacy bridge
def from_legacy(frame_type: str, target, anchor, premise, ego_view) -> dict | None:
    """idea8 router v2 parse -> v3 spec (the old conventions)."""
    if frame_type == "ego":
        return {"frame": "ego", "target": target, "anchor": anchor, "ego_view": ego_view}
    if frame_type == "cardinal":
        return {"frame": "cardinal", "target": target, "anchor": anchor,
                "north": {"kind": "relation", "subject": premise, "reference": anchor, "direction": "north"}}
    if frame_type == "observer":
        return {"frame": "observer", "target": target, "anchor": None, "north": None,
                "observer": {"at": anchor, "facing": {"kind": "toward", "object": premise}, "turn": 0}}
    return None


def required_objects(spec: dict) -> list[str]:
    """Object phrases whose 3D position the spec needs (the extractor must ground each one)."""
    out = [spec.get("target"), spec.get("anchor")]
    N, O = spec.get("north"), spec.get("observer")
    if N and N.get("kind") == "relation":
        out += [N.get("subject"), N.get("reference")]
    if O:
        out.append(O.get("at"))
        if (O.get("facing") or {}).get("kind") == "toward":
            out.append(O["facing"].get("object"))
    seen = []
    for o in out:
        if o and o not in seen:
            seen.append(o)
    return seen


def required_facings(spec: dict) -> list[str]:
    out = []
    N, O = spec.get("north"), spec.get("observer")
    if N and N.get("kind") == "facing":
        out.append(N.get("subject"))
    if O and (O.get("facing") or {}).get("kind") == "object_facing":
        out.append(O["facing"].get("object"))
    return [o for i, o in enumerate(out) if o and o not in out[:i]]


def required_cams(spec: dict) -> list[int]:
    out = []
    if spec.get("frame") == "ego":
        out.append(spec.get("ego_view"))
    N, O = spec.get("north"), spec.get("observer")
    if N and N.get("kind") == "camera":
        out.append(N.get("view"))
    if O and (O.get("facing") or {}).get("kind") == "camera":
        out.append(O["facing"].get("view"))
    return [k for i, k in enumerate(out) if k is not None and k not in out[:i]]
