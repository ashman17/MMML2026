"""One evidence record, rendered as flat text, graph text, and matched boards."""

import base64
import copy
import json
import math

import numpy as np

from idea4_visual_reasoning import render, state
from idea4_world_state import prompts, serialize
from idea4_world_state.backend import canonical_json
from idea4_world_state.inventory import parse_inventory
from . import geometry

LOCALIZE = """Identify the single object whose position the question asks about and the
camera frame from which to describe it. Return only a JSON object with keys
label, source_image, bbox_2d, and query_camera. Use image_1 or image_2 for
source_image, cam1 or cam2 for query_camera, and [x_min,y_min,x_max,y_max]
normalized to 0..1000 for bbox_2d, with x right and y down. Choose one view
that shows the object clearly, respecting any source image specified in the
question. If the object or source view is ambiguous or invisible, use null for
label, source_image, and bbox_2d. If the reference camera is unclear, use null
for query_camera. Do not infer the spatial relation or answer the question."""

CAMERAS = {"cam1": 0, "cam2": 1}
VIEWS = {"image_1": 0, "image_2": 1}


def localization_messages(sample, max_side):
    content = prompts.image_parts(sample["images"], max_side)
    content.append({"type": "text", "text": f"Question stem:\n{sample['stem']}\n\n{LOCALIZE}"})
    return [{"role": "user", "content": content}]


def parse_localization(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.partition("\n")[2][:-3].strip()
    value = json.loads(text)
    fields = {"label", "source_image", "bbox_2d", "query_camera"}
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError("Expected one localization object")
    label, view, box, frame = (value[k] for k in ("label", "source_image", "bbox_2d", "query_camera"))
    if frame is not None and (not isinstance(frame, str) or frame not in CAMERAS):
        raise ValueError("Invalid query camera")
    if label is None and view is None and box is None:
        return {"label": None, "source_image": None, "box": None, "query_camera": frame}
    if not isinstance(label, str) or not label.strip() or len(label) > 60 or not isinstance(view, str) or view not in VIEWS:
        raise ValueError("Invalid object label or source view")
    if (not isinstance(box, list) or len(box) != 4
            or any(type(v) not in (int, float) or not 0 <= v <= 1000 for v in box)
            or box[2] <= box[0] or box[3] <= box[1]):
        raise ValueError("Invalid normalized box")
    return {"label": " ".join(label.split()), "source_image": view, "box": [v / 1000 for v in box],
            "query_camera": frame}


def _inventory(local):
    inventory = {
        "schema_version": "ws-1",
        "query_frame": {"frame": f"camera:{local['query_camera']}" if local and local["query_camera"] else "unknown",
                        "basis": "Question stem" if local and local["query_camera"] else None},
        "temporal_order": {"status": "unknown", "order": None, "basis": None},
        "cameras": [{"id": name, "image_id": f"image_{i + 1}"} for name, i in CAMERAS.items()],
        "entities": [], "observations": [], "identity_links": [], "claims": [], "unknowns": [],
    }
    if local and local["box"]:
        inventory["entities"].append({"id": "e1", "type": "object", "label": local["label"], "cross_view": None})
        box = ", ".join(f"{v:.3f}" for v in local["box"])
        inventory["observations"].append({
            "id": "o1", "entity": "e1", "image_id": local["source_image"],
            "where": "unknown", "description": f"Qwen localization box [x0,y0,x1,y1] in normalized image coordinates: [{box}]",
        })
    return inventory


def _claim(inventory, subject, obj, frame, relation, support):
    claim_id = f"c{len(inventory['claims']) + 1}"
    inventory["claims"].append({
        "id": claim_id, "kind": "relation", "subject": subject, "object": obj, "predicate": relation,
        "value": None, "frame": f"camera:{frame}", "image_id": None, "support": support,
        "uncertainty": "medium", "note": "Estimated from VGGT geometry",
    })
    return claim_id


def _camera_observations(inventory):
    ids = {}
    for camera in inventory["cameras"]:
        obs_id = f"o{len(inventory['observations']) + 1}"
        ids[camera["id"]] = obs_id
        inventory["observations"].append({
            "id": obs_id, "entity": camera["id"], "image_id": camera["image_id"],
            "where": "unknown", "description": "Camera pose estimated by VGGT from the two original views",
        })
    return ids


def _poses(g):
    poses = g["poses"]
    camera_centers = geometry.centers(poses)
    first_frame = geometry.to_camera(camera_centers, poses[0])
    forward = poses[:, 2, :3] @ poses[0, :, :3].T
    yaw = np.degrees(np.arctan2(forward[:, 0], forward[:, 2]))
    pitch = np.degrees(np.arctan2(-forward[:, 1], np.hypot(forward[:, 0], forward[:, 2])))
    return camera_centers, first_frame, yaw, pitch


def pose_hint(g):
    if g is None or not geometry.valid_pose(g):
        return "Estimated camera geometry unavailable."
    _, displacement, yaw, pitch = _poses(g)
    x, y, z = displacement[1] - displacement[0]
    turn, tilt = yaw[1], pitch[1]

    def describe(value, positive, negative, decimals, unit=""):
        return f"{abs(value):.{decimals}f}{unit} {positive if value >= 0 else negative}"

    return (
        "Estimated camera geometry from a 3D reconstruction model (may be inaccurate). "
        "Directions are in Image 1's camera frame (right/up/forward as seen in Image 1); "
        "distances are in arbitrary units, comparable only within this question:\n"
        "- Image 2 camera relative to Image 1 camera: moved "
        f"{describe(x, 'right', 'left', 2)}, {describe(z, 'forward', 'backward', 2)}, "
        f"{describe(y, 'down', 'up', 2)}; turned {describe(turn, 'right', 'left', 0, '°')}, "
        f"tilted {describe(tilt, 'up', 'down', 0, '°')}."
    )


def make_evidence(category, local, g, reason=None):
    base = _inventory(local)
    if category == "Cam-Obj" and not (local and local["box"] and local["query_camera"]):
        base["unknowns"].append("The object box or requested camera frame is unresolved.")
    camera_obs = _camera_observations(base) if g is not None and geometry.valid_pose(g) else {}
    enriched = copy.deepcopy(base)
    relations, checks, object_world = {}, [], None
    scales = None
    if g is not None:
        scales, checks, reason = geometry.quality(g)
    else:
        reason = reason or "missing_geometry"

    if scales is not None:
        camera_centers = geometry.centers(g["poses"])
        if category == "Cam-Cam":
            for target_name, target in CAMERAS.items():
                source_name = f"cam{2 - target}"
                points = geometry.to_camera(camera_centers[[1 - target]], g["poses"][target])
                for axis in geometry.supported_axes(points, scales[target]):
                    claim_id = _claim(enriched, source_name, target_name, target_name, axis,
                                      [camera_obs[source_name], camera_obs[target_name]])
                    relations[claim_id] = {"position": points[0].tolist(), "support": [camera_obs[source_name], camera_obs[target_name]]}
        elif local and local["box"] and local["query_camera"]:
            source, target = VIEWS[local["source_image"]], CAMERAS[local["query_camera"]]
            points = geometry.box_points(g, local["box"], source)
            if points is None:
                reason = "insufficient_object_depth"
            else:
                in_target = geometry.to_camera(points, g["poses"][target])
                for axis in geometry.supported_axes(in_target, scales[target]):
                    support = ["o1", camera_obs[local["query_camera"]]]
                    claim_id = _claim(enriched, "e1", local["query_camera"], local["query_camera"], axis, support)
                    relations[claim_id] = {"position": np.median(in_target, axis=0).tolist(),
                                           "support": support, "points": len(points)}
                if relations:
                    object_world = np.median(points, axis=0)
        else:
            reason = "unresolved_localization_or_frame"

    if not relations:
        reason = reason or "direction_inside_dead_zone_or_uncertain"
        enriched["unknowns"].append(f"No supported VGGT direction: {reason}.")
    provenance = g["metadata"]["key"] if g is not None else None
    for relation in relations.values():
        relation["geometry_key"] = provenance
    for inventory in (base, enriched):
        parse_inventory(canonical_json(inventory), 2)
    board = _board_state(local, g if scales is not None else None, object_world)
    return {
        "localization": local, "geometry_key": provenance, "reprojection": checks,
        "geometry_seconds": g["metadata"].get("latency_seconds") if g is not None else None,
        "abstention": reason, "relations": relations, "localized": base, "fused": enriched,
        "pose_hint": pose_hint(g), "board": board,
    }


def _board_state(local, g, object_world):
    board = state.empty_state()
    if local and local["query_camera"]:
        board["query_frame"] = f"camera:{local['query_camera']}"
    if local and local["box"]:
        source = local["source_image"]
        board["entities"].append({
            "id": "e1", "label": local["label"],
            "observations": [{"id": "o1", "image_id": source, "point": None, "bbox": local["box"], "status": "tentative"}],
            "position": None, "status": "unknown", "supporting_images": [source],
            "evidence": "Qwen localization in the original view",
        })
    if g is None:
        return board
    _, camera_positions, yaw, _ = _poses(g)
    camera_positions -= camera_positions[0].copy()
    positions = [camera_positions[1, [0, 2]]]
    if object_world is not None:
        positions.append(geometry.to_camera(object_world, g["poses"][0])[[0, 2]])
    scale = max(float(np.max(np.abs(positions))) / 0.8, 1e-9)
    board["cameras"][1].update(
        position=(positions[0] / scale).tolist(), heading_deg=float(yaw[1]), status="tentative",
        supporting_images=list(VIEWS), evidence="VGGT pose, relative schematic scale",
    )
    if object_world is not None:
        board["entities"][0].update(position=(positions[1] / scale).tolist(), status="tentative")
    return board


def boards(images, evidence):
    return {
        name: render.render(images, evidence["board"], annotated=name == "annotated")
        for name in ("neutral", "annotated")
    }


def answer_messages(sample, text=None, board=None, max_side=768):
    messages = prompts.raw_messages(sample["images"], sample["question"], max_side)
    content = messages[0]["content"]
    if text is not None:
        content.insert(-1, {"type": "text", "text": text})
    if board is not None:
        url = "data:image/png;base64," + base64.b64encode(board).decode("ascii")
        content[-1:-1] = [{"type": "text", "text": "Workspace:"},
                          {"type": "image_url", "image_url": {"url": url}}]
    return messages


def evidence_text(evidence, condition):
    if condition == "raw":
        return None
    if condition == "pose":
        return evidence["pose_hint"]
    if condition == "localized":
        return evidence["pose_hint"] + "\n\n" + serialize.render_graph(evidence["localized"])
    format_evidence = serialize.render_flat if condition == "fused_flat" else serialize.render_graph
    text = evidence["pose_hint"] + "\n\n" + format_evidence(evidence["fused"])
    if condition in ("neutral", "annotated"):
        text += "\nWorkspace state (same for both boards):\n" + state.canonical(evidence["board"])
    return text
