"""Strict, answer-free drawing state and semantic validation.

Image coordinates: normalized, x right / y down. Schematic coordinates:
x right / y forward relative to Image 1, in [-1, 1]. Heading 0 points up;
positive headings turn clockwise. Positions express qualitative hypotheses.
"""
from __future__ import annotations

import hashlib
import json
import re

from jsonschema import Draft202012Validator


def obj(properties, required=None):
    return {"type": "object", "properties": properties,
            "required": list(properties) if required is None else required,
            "additionalProperties": False}


def array(items, maximum, minimum=0):
    return {"type": "array", "items": items, "minItems": minimum, "maxItems": maximum}


def vector(n, low, high):
    return {"type": "array", "items": {"type": "number", "minimum": low, "maximum": high},
            "minItems": n, "maxItems": n}


def nullable(schema):
    return {"anyOf": [schema, {"type": "null"}]}


TEXT = {"type": "string", "minLength": 1, "maxLength": 240}
STATUS = {"enum": ["supported", "tentative", "unknown"]}
IMAGE = {"enum": ["image_1", "image_2"]}
SUPPORT = array(IMAGE, 2)
SUPPORT["uniqueItems"] = True
OBSERVATION = obj({
    "id": {"type": "string", "pattern": "^o[0-9]+$"}, "image_id": IMAGE,
    "point": nullable(vector(2, 0, 1)), "bbox": nullable(vector(4, 0, 1)),
    "status": {"enum": ["supported", "tentative"]},
})
ENTITY = obj({
    "id": {"type": "string", "pattern": "^e[0-9]+$"}, "label": TEXT,
    "observations": array(OBSERVATION, 2, 1),
    "position": nullable(vector(2, -1, 1)), "status": STATUS,
    "supporting_images": SUPPORT, "evidence": TEXT,
})
CAMERA = obj({
    "image_id": IMAGE, "position": nullable(vector(2, -1, 1)),
    "heading_deg": nullable({"type": "number", "minimum": -180, "maximum": 180}),
    "status": STATUS, "supporting_images": SUPPORT, "evidence": TEXT,
})
CORRESPONDENCE = obj({
    "from_observation": {"type": "string", "pattern": "^o[0-9]+$"},
    "to_observation": {"type": "string", "pattern": "^o[0-9]+$"},
    "status": {"enum": ["supported", "tentative"]}, "evidence": TEXT,
})
STATE_SCHEMA = obj({
    "version": {"const": 1}, "reference_frame": {"const": "image_1"},
    "query_frame": nullable(TEXT), "entities": array(ENTITY, 8),
    "cameras": array(CAMERA, 2, 2), "correspondences": array(CORRESPONDENCE, 16),
    "notes": array(TEXT, 8),
})
STATE_SCHEMA["$schema"] = "https://json-schema.org/draft/2020-12/schema"
VALIDATOR = Draft202012Validator(STATE_SCHEMA)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def empty_state():
    return {"version": 1, "reference_frame": "image_1", "query_frame": None,
            "entities": [], "correspondences": [], "notes": [], "cameras": [
                {"image_id": "image_1", "position": [0, 0], "heading_deg": 0,
                 "status": "supported", "supporting_images": [],
                 "evidence": "Coordinate convention only; not a measured pose."},
                {"image_id": "image_2", "position": None, "heading_deg": None,
                 "status": "unknown", "supporting_images": [], "evidence": "Unknown."}]}


def validate_state(state):
    errors = sorted(VALIDATOR.iter_errors(state), key=lambda e: str(list(e.path)))
    if errors:
        e = errors[0]
        raise ValueError(f"state {list(e.path)}: {e.message}")
    # jsonschema accepts NaN as a number; reject it explicitly at serialization.
    canonical(state)
    cameras = {c["image_id"]: c for c in state["cameras"]}
    if set(cameras) != {"image_1", "image_2"}:
        raise ValueError("Exactly one camera per original image is required")
    c1 = cameras["image_1"]
    if c1["position"] != [0, 0] or c1["heading_deg"] != 0 or c1["status"] != "supported":
        raise ValueError("Image 1 fixes the origin and forward-up convention")
    ids, observations = set(), {}
    for entity in state["entities"]:
        if entity["id"] in ids:
            raise ValueError("Duplicate entity ID")
        ids.add(entity["id"])
        seen_images = set()
        for ob in entity["observations"]:
            if ob["id"] in observations or ob["image_id"] in seen_images:
                raise ValueError("Observation IDs must be unique; one observation per entity/view")
            if (ob["point"] is None) == (ob["bbox"] is None):
                raise ValueError("An observation requires exactly one point or bbox")
            if ob["bbox"] is not None:
                x0, y0, x1, y1 = ob["bbox"]
                if x1 <= x0 or y1 <= y0:
                    raise ValueError("Bounding boxes must have positive area")
            seen_images.add(ob["image_id"])
            observations[ob["id"]] = ob
        if not seen_images.issubset(set(entity["supporting_images"])):
            raise ValueError("Observation images must appear in supporting_images")
    for node in state["entities"] + state["cameras"]:
        if node["status"] == "unknown" and (node["position"] is not None or node.get("heading_deg") is not None):
            raise ValueError("Unknown geometry must stay null")
        if node is not c1 and (node["position"] is not None or node.get("heading_deg") is not None):
            if not node["supporting_images"]:
                raise ValueError("Inferred geometry requires supporting image references")
    pairs = set()
    for edge in state["correspondences"]:
        a, b = edge["from_observation"], edge["to_observation"]
        if a not in observations or b not in observations:
            raise ValueError("Correspondence references a missing observation")
        if observations[a]["image_id"] == observations[b]["image_id"]:
            raise ValueError("Correspondences must cross image views")
        pair = frozenset((a, b))
        if pair in pairs:
            raise ValueError("Duplicate correspondence")
        pairs.add(pair)
    for entity in state["entities"]:
        if len(entity["observations"]) == 2:
            if frozenset(o["id"] for o in entity["observations"]) not in pairs:
                raise ValueError("Multi-view identity requires an explicit correspondence")
    return state


def parse_state(text):
    text = text.strip()
    if text.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if not match:
            raise ValueError("Malformed JSON fence")
        text = match[1]
    def unique_keys(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError(f"Duplicate JSON key: {k}")
            result[k] = v
        return result
    return validate_state(json.loads(text, object_pairs_hook=unique_keys))


def coverage(state):
    camera2 = next(c for c in state["cameras"] if c["image_id"] == "image_2")
    return {"entities": len(state["entities"]),
            "observations": sum(len(e["observations"]) for e in state["entities"]),
            "correspondences": len(state["correspondences"]),
            "known_camera_2_pose": all(camera2[k] is not None
                                       for k in ("position", "heading_deg")),
            "query_frame_known": state["query_frame"] is not None}
