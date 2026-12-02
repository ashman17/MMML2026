"""Router v2 (text only). Fixes the v1 failure modes found in the Idea 8 pilot:
  1. observer questions: v1 put the pronoun ("you", "this person") into `anchor`; v2 defines anchor as the
     object the person stands at, and a deterministic guard rejects pronoun/person slots.
  2. underspecified questions: v1 rarely answered "unknown"; v2 states explicit completeness rules.
Developed on the v1 question set (now dev data). Frozen by hash in lock.json BEFORE the fresh test set
(router_eval_v2/) is written. Few-shot examples use objects/phrasings not taken from either set.
Scoring reuses router.slots_match unchanged.
"""
from __future__ import annotations

import json
import re

from router import FRAME_TYPES, _clean, slots_match  # noqa: F401  (slots_match re-exported for scoring)

ROUTER_PROMPT_V2 = """You convert a spatial question about two photos (image 1 and image 2) of one room into a JSON
reference-frame specification. Do not answer the question. Output one JSON object with exactly these keys:

"target":  the object whose location is asked about.
"anchor":  the OBJECT that the target's position is measured from.
           - In a standing/facing question, the anchor is the object the person stands at or next to.
           - The anchor is always a physical object in the room, never a person or pronoun
             ("you", "me", "someone", "the person", "the viewer", "them").
"premise": the object that fixes the orientation of the frame, or null:
           - compass questions: the object stated to be north of the anchor;
           - standing/facing questions: the object the person faces;
           - camera-viewpoint questions: null.
"frame_type": "ego" | "cardinal" | "observer" | "unknown"
           - "ego": directions as seen from the camera of ONE explicitly identified image
             (image 1 / the first photo / the second view ...).
           - "cardinal": compass directions, where the question states that some object is north of the anchor.
           - "observer": a person stands at the anchor object while facing the premise object.
           - "unknown": anything not fully specified. Use "unknown" when ANY of these holds:
               * a camera/photo/viewer perspective is mentioned but no specific image is identified;
               * north/a compass direction is used but no "<object> is north of <anchor>" relation is given;
               * a person stands somewhere or faces something but the standing object or the facing object is missing;
               * no viewpoint, compass premise, or standing/facing relation is given at all;
               * the target or the anchor object is missing.
"ego_view": the image number (1 or 2) for "ego", otherwise null.

Copy object phrases from the question (short noun phrases, without "the").

Examples:
Q: Seen from where the first photo was taken, is the vase left or right of the armchair, and nearer or farther?
{{"target": "vase", "anchor": "armchair", "premise": null, "frame_type": "ego", "ego_view": 1}}
Q: Take the rug to be due north of the piano. Which compass direction is the fireplace from the piano?
{{"target": "fireplace", "anchor": "piano", "premise": "rug", "frame_type": "cardinal", "ego_view": null}}
Q: You are standing beside the fridge, looking straight at the oven. Where is the stool relative to you?
{{"target": "stool", "anchor": "fridge", "premise": "oven", "frame_type": "observer", "ego_view": null}}
Q: From the camera's point of view, where is the vase relative to the armchair?
{{"target": "vase", "anchor": "armchair", "premise": null, "frame_type": "unknown", "ego_view": null}}
Q: Facing the oven, where is the stool?
{{"target": "stool", "anchor": null, "premise": "oven", "frame_type": "unknown", "ego_view": null}}

Q: {question}
"""

PERSON_WORDS = {
    "you", "me", "i", "we", "us", "them", "they", "he", "she", "him", "her", "someone", "somebody", "person",
    "this person", "that person", "the person", "a person", "viewer", "observer", "visitor", "people", "yourself",
    "photographer", "camera", "the camera",
}


def build_prompt(question: str) -> str:
    return ROUTER_PROMPT_V2.format(question=question.strip())


def parse_reply(text: str) -> dict:
    m = re.search(r"\{.*\}", text, flags=re.S)
    out = {"target": None, "anchor": None, "premise": None, "frame_type": "unknown", "ego_view": None,
           "parse_ok": False, "guard": None}
    if not m:
        return out
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return out
    ft = str(d.get("frame_type", "unknown")).strip().lower()
    out.update(target=_clean(d.get("target")), anchor=_clean(d.get("anchor")), premise=_clean(d.get("premise")),
               frame_type=ft if ft in FRAME_TYPES else "unknown", parse_ok=True)
    ev = d.get("ego_view")
    try:
        out["ego_view"] = int(ev) if ev is not None and out["frame_type"] == "ego" else None
    except (TypeError, ValueError):
        out["ego_view"] = None
    # deterministic completeness guard
    if out["frame_type"] == "ego" and out["ego_view"] not in (1, 2):
        out["guard"] = "ego_without_image"
    elif out["frame_type"] in ("cardinal", "observer") and not out["premise"]:
        out["guard"] = "missing_premise"
    elif out["frame_type"] != "unknown" and (not out["target"] or not out["anchor"]):
        out["guard"] = "missing_object"
    elif any(out[k] in PERSON_WORDS for k in ("target", "anchor", "premise") if out[k]):
        out["guard"] = "person_slot"
    if out["guard"]:
        out["frame_type"] = "unknown"
        out["ego_view"] = None
    return out
