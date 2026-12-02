"""Router prompts for the three arms.

F0  router_v2 (idea8_two_obj_routing/router_v2.py), imported verbatim and mapped with schema.from_router_v2.
F1  frozen Qwen3-VL-8B with a long schema prompt + few-shot examples (this file, FEWSHOT_PROMPT).
L   LoRA routers: the short SCHEMA_PROMPT (no examples); the adapter learns the conventions from data.

Few-shot examples use objects and phrasings not drawn from any eval brief or training card (hand-written here).
FEWSHOT_PROMPT may be revised on DEV data only; its hash is frozen in lock.json before any test inference.
Revision 2 (2026-12-01, after dev run 1): literal premise_subject/premise_dir/premise_object keys
(mapped by f1_to_schema), explicit no-photo-number and compass-facing rules; 16 examples. Revision 1 is in
prompt_history/fewshot_rev1.txt.
Revision 1 (2026-12-01, after dev run 0): literal premise copying, no invented photo numbers, compass-facing
person -> unsupported; +3 examples. Revision 0 is in prompt_history/fewshot_rev0.txt.
"""
from __future__ import annotations

import json

SCHEMA_PROMPT = """Parse the spatial question about two photos (image 1 and image 2) of one room into a JSON reference-frame specification. Do not answer it.
Keys: frame (ego|cardinal|observer|unknown|unsupported), target, anchor, ego_view, pivot, pivot_ref, pivot_dir.
Output only the JSON object.

Question: {question}"""

FEWSHOT_PROMPT = """You convert a spatial question about two photos (image 1 and image 2) of one room into a JSON
reference-frame specification. Do not answer the question. Output exactly one JSON object with these keys:

"frame": one of
   "ego"         - directions as seen from the camera of ONE explicitly numbered photo (photo/image 1 or 2,
                   first or second).
   "cardinal"    - compass directions, made meaningful by a stated relation between two objects
                   ("X is south of Y", "going from Y to X is heading east", "take Y-to-X as north", ...).
   "observer"    - a person stands at/next to an object, with their orientation given by another object
                   (facing it, back turned to it, it is on their left/right, at their 3 o'clock, ...).
   "unknown"     - one of the frames above is intended but something needed is missing:
                   * "the camera" / "the photographer" / "the viewer" with NO photo number (never guess photo 1),
                     or a photo that does not exist (third, fourth photo);
                   * compass words with no stated relation fixing the directions;
                   * a person whose standing spot is not given, or whose orientation is not given;
                   * an object referred to only by a pronoun with no antecedent; a missing target or reference.
   "unsupported" - anything else: an object's own facing/front ("the bed faces west", "on the chair's own left");
                   a person facing a COMPASS DIRECTION ("facing east"), even if a compass relation is also given;
                   distances, sizes, counts, "between", colours, visibility, camera motion.
"target":    the object whose location is asked about (short noun phrase copied from the question, no "the").
"anchor":    the object the target is located FROM. For observer questions: the object the person stands at.
             Never a person or pronoun ("you", "me", "the visitor", "it"): resolve pronouns to the object they name.
"ego_view":  1 or 2 for "ego", else null.
"premise_subject", "premise_dir", "premise_object": the orientation premise, COPIED LITERALLY.
   cardinal: "X is <dir> of Y"  ->  subject X, dir <dir>, object Y   (even if X is the anchor or the target;
             never swap X and Y, never reverse the direction).
             "going/walking from Y toward X is heading <dir>", "take/treat the Y-to-X direction as <dir>",
             "with X to its <dir>" said of Y  ->  subject X, dir <dir>, object Y.
             dir is one of north|northeast|east|southeast|south|southwest|west|northwest.
   observer: subject = the object that fixes the person's orientation, object = null, dir = where that object is
             relative to the person: facing it = front, back turned to it / behind = back, on the left / 9 o'clock
             = left, on the right / 3 o'clock = right, 12 o'clock = front, 6 o'clock = back.
   otherwise null.
For "unknown" and "unsupported" set every other key to null.

Examples:
Q: Picture the room in the second shot. From that camera, is the umbrella stand to the left or right of the treadmill, and closer or further away?
{{"frame": "ego", "target": "umbrella stand", "anchor": "treadmill", "ego_view": 2, "premise_subject": null, "premise_dir": null, "premise_object": null}}
Q: The harp sits due north of the easel. What compass direction is the globe from the easel?
{{"frame": "cardinal", "target": "globe", "anchor": "easel", "ego_view": null, "premise_subject": "harp", "premise_dir": "north", "premise_object": "easel"}}
Q: Say the easel lies to the west of the harp. Heading from the easel, which way would you go to reach the globe?
{{"frame": "cardinal", "target": "globe", "anchor": "easel", "ego_view": null, "premise_subject": "easel", "premise_dir": "west", "premise_object": "harp"}}
Q: The kiln sits due southeast of the loom. Which compass direction is the vitrine from the kiln?
{{"frame": "cardinal", "target": "vitrine", "anchor": "kiln", "ego_view": null, "premise_subject": "kiln", "premise_dir": "southeast", "premise_object": "loom"}}
Q: If walking from the globe straight to the harp means walking southeast, in what direction is the globe from the easel?
{{"frame": "cardinal", "target": "globe", "anchor": "easel", "ego_view": null, "premise_subject": "harp", "premise_dir": "southeast", "premise_object": "globe"}}
Q: Taking the bust to be due north of the globe, what direction is the globe from the treadmill?
{{"frame": "cardinal", "target": "globe", "anchor": "treadmill", "ego_view": null, "premise_subject": "bust", "premise_dir": "north", "premise_object": "globe"}}
Q: You're leaning on the workbench with the kiln right behind you. Where's the potter's wheel from where you are?
{{"frame": "observer", "target": "potter's wheel", "anchor": "workbench", "ego_view": null, "premise_subject": "kiln", "premise_dir": "back", "premise_object": null}}
Q: A visitor waits beside the aquarium; the bust is at her nine o'clock. Is the vitrine ahead of or behind her, and on which side?
{{"frame": "observer", "target": "vitrine", "anchor": "aquarium", "ego_view": null, "premise_subject": "bust", "premise_dir": "left", "premise_object": null}}
Q: There's a hamper by the door. Standing at the loom and facing the spinning wheel, where would it be?
{{"frame": "observer", "target": "hamper", "anchor": "loom", "ego_view": null, "premise_subject": "spinning wheel", "premise_dir": "front", "premise_object": null}}
Q: From the camera's point of view, is the trunk to the left or right of the cot?
{{"frame": "unknown", "target": null, "anchor": null, "ego_view": null, "premise_subject": null, "premise_dir": null, "premise_object": null}}
Q: As the photographer saw it, which side of the trunk is the sewing machine on?
{{"frame": "unknown", "target": null, "anchor": null, "ego_view": null, "premise_subject": null, "premise_dir": null, "premise_object": null}}
Q: Which compass direction is the cot from the chest?
{{"frame": "unknown", "target": null, "anchor": null, "ego_view": null, "premise_subject": null, "premise_dir": null, "premise_object": null}}
Q: Someone turns to face the harp. Is the loom in front of them or behind, and on which side?
{{"frame": "unknown", "target": null, "anchor": null, "ego_view": null, "premise_subject": null, "premise_dir": null, "premise_object": null}}
Q: The wardrobe's doors open toward the east. Which direction is the cot from the wardrobe?
{{"frame": "unsupported", "target": null, "anchor": null, "ego_view": null, "premise_subject": null, "premise_dir": null, "premise_object": null}}
Q: The harp is due north of the loom and you stand at the loom facing west. Is the kiln on your left or right?
{{"frame": "unsupported", "target": null, "anchor": null, "ego_view": null, "premise_subject": null, "premise_dir": null, "premise_object": null}}
Q: Roughly how many steps separate the loom from the harp?
{{"frame": "unsupported", "target": null, "anchor": null, "ego_view": null, "premise_subject": null, "premise_dir": null, "premise_object": null}}

Q: {question}
"""


def build(arm: str, question: str) -> str:
    q = question.strip()
    if arm == "F1":
        return FEWSHOT_PROMPT.format(question=q)
    if arm in ("L", "L2", "S"):
        return SCHEMA_PROMPT.format(question=q)
    raise ValueError(arm)


def f1_to_schema(d: dict) -> dict:
    """F1 revision 2 emits literal premise keys; map them onto the schema (pivot = subject, pivot_ref = object)."""
    if not isinstance(d, dict):
        return d
    d = dict(d)
    if "premise_subject" in d or "premise_dir" in d or "premise_object" in d:
        d["pivot"] = d.pop("premise_subject", None)
        d["pivot_dir"] = d.pop("premise_dir", None)
        d["pivot_ref"] = d.pop("premise_object", None)
    return d


def target_json(parse: dict) -> str:
    keys = ("frame", "target", "anchor", "ego_view", "pivot", "pivot_ref", "pivot_dir")
    return json.dumps({k: parse.get(k) for k in keys})
