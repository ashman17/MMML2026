"""Free-form reference-frame router (text only). FROZEN: hash recorded in lock.json before paraphrases exist.

LLM router: frozen Qwen3-VL-8B-Instruct, greedy, text-only, JSON out.
Rule baseline: regex parser, reported for comparison only.

Output slots:
  target      phrase for the object being located (B)
  anchor      phrase for the reference object (A)
  premise     phrase for the object that defines the frame (C) or null
  frame_type  ego | cardinal | observer | unknown
  ego_view    1-based image index for ego frames, else null
"""
from __future__ import annotations

import json
import re

ROUTER_PROMPT = """You convert a spatial question about a set of images into a JSON reference-frame specification.
Do not answer the question. Output only one JSON object with exactly these keys:
  "target": the object whose location is asked about (a short noun phrase copied from the question),
  "anchor": the reference object the target is located relative to (short noun phrase),
  "premise": the third object used to fix the orientation of the frame, or null if there is none,
  "frame_type": one of
      "ego"      - directions as seen from the camera/viewpoint of one specific image,
      "cardinal" - compass directions (north/east/...) fixed by a stated relation such as "X is north of Y",
      "observer" - directions for a person standing at the anchor while facing the premise object,
      "unknown"  - the question does not determine the reference frame or the objects,
  "ego_view": the 1-based number of the image whose viewpoint is used (only for "ego", else null).
If the frame is not fully specified (for example a viewpoint is implied but no image is identified, or a
required object is missing), use "unknown".

Question: {question}
JSON:"""

FRAME_TYPES = ("ego", "cardinal", "observer", "unknown")
_ORD = {"first": 1, "second": 2, "third": 3, "1st": 1, "2nd": 2, "3rd": 3, "one": 1, "two": 2, "three": 3}


def build_prompt(question: str) -> str:
    return ROUTER_PROMPT.format(question=question.strip())


def parse_reply(text: str) -> dict:
    m = re.search(r"\{.*\}", text, flags=re.S)
    out = {"target": None, "anchor": None, "premise": None, "frame_type": "unknown", "ego_view": None, "parse_ok": False}
    if not m:
        return out
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return out
    ft = str(d.get("frame_type", "unknown")).strip().lower()
    out.update(
        target=_clean(d.get("target")), anchor=_clean(d.get("anchor")), premise=_clean(d.get("premise")),
        frame_type=ft if ft in FRAME_TYPES else "unknown", parse_ok=True,
    )
    ev = d.get("ego_view")
    try:
        out["ego_view"] = int(ev) if ev is not None and out["frame_type"] == "ego" else None
    except (TypeError, ValueError):
        out["ego_view"] = None
    if out["frame_type"] == "ego" and out["ego_view"] is None:
        out["frame_type"] = "unknown"
    return out


def _clean(x):
    if x is None:
        return None
    s = str(x).strip().lower()
    if s in ("", "null", "none", "n/a"):
        return None
    return re.sub(r"^(the|a|an)\s+", "", s)


def rule_route(q: str) -> dict:
    """Regex baseline. Deliberately simple; it is a floor, not a competitor."""
    s = q.lower()
    out = {"target": None, "anchor": None, "premise": None, "frame_type": "unknown", "ego_view": None}
    np_ = r"(?:the\s+)?([a-z][a-z \-]*?)"
    m = re.search(rf"{np_}\s+is\s+(?:directly\s+|due\s+)?north\s+of\s+{np_}[.,;]", s)
    if m:
        out.update(frame_type="cardinal", premise=m.group(1).strip(), anchor=m.group(2).strip())
        m2 = re.search(rf"(?:where|which direction|what direction)[^?]*?(?:is|lies)\s+{np_}\s+(?:from|relative to|with respect to)", s)
        out["target"] = m2.group(1).strip() if m2 else None
        return out
    m = re.search(rf"stand(?:ing)?\s+(?:at|next to|by)\s+{np_}[, ]+(?:and\s+)?fac(?:e|ing)\s+{np_}[.,?]", s)
    if m:
        out.update(frame_type="observer", anchor=m.group(1).strip(), premise=m.group(2).strip())
        m2 = re.search(rf"(?:where|which)[^?]*?(?:is|lies)\s+{np_}\s*(?:relative|from|with|\?)", s)
        out["target"] = m2.group(1).strip() if m2 else None
        return out
    m = re.search(r"(?:image|photo|picture|view|frame)\s*(\d)|(first|second|third|1st|2nd|3rd)\s+(?:image|photo|picture|view)", s)
    if m and re.search(r"viewpoint|perspective|camera|point of view|as seen|vantage", s):
        out["frame_type"] = "ego"
        out["ego_view"] = int(m.group(1)) if m.group(1) else _ORD[m.group(2)]
        m2 = re.search(rf"(?:where|which)[^?]*?(?:is|lies)\s+{np_}\s+(?:relative to|compared to|with respect to|from)\s+{np_}\s*\?", s)
        if m2:
            out.update(target=m2.group(1).strip(), anchor=m2.group(2).strip())
    return {k: _clean(v) if isinstance(v, str) else v for k, v in out.items()}


def slots_match(pred: dict, gold: dict) -> dict:
    """gold: {'frame_type','ego_view','target','anchor','premise'} with surface phrases used in the question."""
    def same(p, g):
        if g is None:
            return p is None
        if p is None:
            return False
        g, p = _clean(g), _clean(p)
        return p == g or p.endswith(" " + g) or g.endswith(" " + p) or p in g.split(" or ")
    r = {
        "frame_type": pred["frame_type"] == gold["frame_type"],
        "ego_view": pred.get("ego_view") == gold.get("ego_view"),
        "target": same(pred.get("target"), gold.get("target")),
        "anchor": same(pred.get("anchor"), gold.get("anchor")),
        "premise": same(pred.get("premise"), gold.get("premise")),
    }
    if gold["frame_type"] == "unknown":
        r["tuple"] = r["frame_type"]
    else:
        r["tuple"] = all(r.values())
    return r
