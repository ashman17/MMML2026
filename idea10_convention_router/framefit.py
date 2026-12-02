"""Frame-fit gate (idea10 P1): does the parse account for every spatial clause in the question?

Independent of the evidence-stability gate (it never sees images, masks or geometry). Two parts:

  (a) clause audit (deterministic): extract the spatial cues the question contains and require the parse to
      consume each one:
        - compass words used as premises        -> the parse's premise / facing directions (as a set)
        - image references (image 2, the third photo ...) -> the set of views the parse uses
        - facing / looking / pointing verbs     -> a facing premise, a camera premise, or an observer frame
        - standing / sitting / "you are at"     -> an observer frame
        - turn cues (turn left, back to ...)    -> a non-zero turn or an 'away' facing
        - unsupported cues (above, below, how far, how many, between, closest ...) -> reject
        - every object phrase in the parse must occur in the question (no invented objects)
  (b) back-translation verifier (model): render the parse as a canonical question (router_v3.render) and ask the
      frozen Qwen3-VL-8B (text only) whether the two questions ask for the same answer under the same
      assumptions; score = P(yes) from the next-token logits of "Yes" vs "No". Threshold set on dev only.

Gate = (a) passes AND verifier P(yes) >= tau. Unrouted parses (unknown / unsupported) are not gated: they already
go to the fallback.
"""
from __future__ import annotations

import re

import router_v3 as R
import frames_v3 as F

_C8 = r"(north[\s-]?east|north[\s-]?west|south[\s-]?east|south[\s-]?west|north|south|east|west)"
_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "1st": 1, "2nd": 2, "3rd": 3,
        "4th": 4, "5th": 5, "6th": 6, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
        "last": None, "final": None, "previous": None, "other": None}
_IMG = r"(?:image|photo|photograph|picture|pic|view|frame|shot|snapshot)s?"
FACING_PAT = r"\b(fac(?:e|es|ed|ing)|look(?:s|ed|ing)? (?:at|toward|towards|straight|out)|point(?:s|ed|ing)? (?:at|toward|towards|north|south|east|west)|orient(?:ed|ation)?|aimed|turned toward|gaz(?:e|es|ing))\b"
STAND_VERB = r"(stand(?:s|ing)?|stood|sit(?:s|ting)?|sat|seated|lean(?:s|ing)?|positioned|perched|lying|lie|lies|kneel(?:s|ing)?|wait(?:s|ing)?|position(?:ed)? yourself|place(?:d)? yourself|are at|are by|are beside|are next to|'re at|'re by|'re beside|'re next to)"
PERSON = r"(you|your|yourself|someone|somebody|a person|the person|a visitor|a guest|they|he|she|i|we)"
# a person-subject stance (objects also 'sit'/'stand', so a bare verb is not a cue)
STAND_PAT = rf"(\b{PERSON}\b[^.?!]{{0,30}}\b{STAND_VERB}\b|^(?:now\s+)?(?:stand|sit|imagine (?:you|yourself)|picture yourself|pretend)\b|[.?!]\s+(?:now\s+)?(?:stand|sit|imagine (?:you|yourself)|picture yourself)\b)"
TURN_PAT = r"\b((?:turn|rotat|spin|pivot|swivel)\w*\b[^.?!]{0,25}\b(?:left|right|around|clockwise|counter[- ]?clockwise|anticlockwise|degrees|°|opposite)|about[- ]face|(?:back|backs) (?:is |are )?(?:to|toward|towards|against)|away from|with (?:your|their|his|her) back|quarter[- ]turn)"
UNSUP_PAT = (r"\b(above|below|beneath|underneath|higher|lower|taller|shorter|height|elevation|how far|how many|"
             r"distance|meters?|metres?|feet|inches|between|closest|nearest|furthest|farthest|bigger|smaller|"
             r"larger|o'?clock|count|number of|on top of)\b")
# words that look like unsupported cues but are part of the supported ego answer family
EGO_OK = r"\b(nearer|closer|farther|further)\b"


def _compass_in(text: str) -> list[str]:
    out = []
    for m in re.finditer(_C8, text.lower()):
        out.append(m.group(1).replace(" ", "").replace("-", ""))
    return out


def _strip_asked_options(q: str) -> str:
    """Remove an inline choice list ('... northeast, southwest, or northwest?') that only enumerates answers.
    Heuristic: inside the final question sentence, drop compass words that are joined by ',' / 'or'."""
    sents = re.split(r"(?<=[.?!])\s+", q.strip())
    last = sents[-1] if sents else q
    if len(_compass_in(last)) >= 2 and re.search(r"\bor\b", last.lower()):
        sents[-1] = re.sub(_C8, "<DIR>", last, flags=re.I)
    return " ".join(sents)


def image_refs(q: str) -> set:
    s = q.lower()
    refs = set()
    for m in re.finditer(rf"{_IMG}\s*(?:#|no\.?|number)?\s*(\d+)", s):
        refs.add(int(m.group(1)))
    for m in re.finditer(rf"\b(first|second|third|fourth|fifth|sixth|1st|2nd|3rd|4th|5th|6th|last|final|previous|other)\s+{_IMG}", s):
        refs.add(_ORD[m.group(1)] if _ORD[m.group(1)] is not None else "relative")
    return refs


def spec_views(spec: dict) -> set:
    return set(F.required_cams(spec))


def spec_dirs(spec: dict) -> list[str]:
    d = []
    if spec.get("north"):
        d.append(spec["north"]["direction"])
    O = spec.get("observer") or {}
    if (O.get("facing") or {}).get("kind") == "compass":
        d.append(O["facing"]["direction"])
    return d


def _mentions(q: str, phrase: str) -> bool:
    ql = " " + re.sub(r"[^a-z0-9 ]", " ", q.lower()) + " "
    ph = re.sub(r"[^a-z0-9 ]", " ", phrase.lower()).split()
    if not ph:
        return False
    head = ph[-1]
    stems = {head, head.rstrip("s"), head + "s", head + "es"}
    return any(f" {h} " in ql for h in stems)


_TURN_DIR = [(r"counter[- ]?clockwise|anticlockwise|\bleft\b", 270), (r"\bclockwise|\bright\b", 90),
             (r"\baround\b|about[- ]face|\bback\b|away from|180|opposite", 180)]


def turn_from_question(ql: str):
    """Turn implied by the question's turn clause (clockwise from above), or None if unclear."""
    m = re.search(TURN_PAT, ql)
    if not m:
        return None
    clause = ql[m.start():m.end() + 15]
    for pat, t in _TURN_DIR:
        if re.search(pat, clause):
            return t
    return None


def audit(question: str, parsed: dict) -> dict:
    """Deterministic clause audit. Returns {'pass': bool, 'fails': [...], 'cues': {...}}."""
    spec = parsed.get("spec")
    q = question.strip()
    ql = q.lower()
    fails = []
    cues = {"compass": _compass_in(_strip_asked_options(q)), "images": sorted(map(str, image_refs(q))),
            "facing": bool(re.search(FACING_PAT, ql)), "stand": bool(re.search(STAND_PAT, ql)),
            "turn": bool(re.search(TURN_PAT, ql)),
            "unsupported": sorted(set(re.findall(UNSUP_PAT, ql)))}
    if spec is None:
        return {"pass": False, "fails": ["unrouted"], "cues": cues}
    fr = spec["frame"]
    # unsupported cue words (ego questions may legitimately ask nearer/farther)
    uns = [w for w in cues["unsupported"] if not (fr == "ego" and re.fullmatch(EGO_OK, w))]
    if uns:
        fails.append(f"unsupported_cue:{','.join(uns)}")
    # compass premises: every premise compass word must be in the parse, and vice versa
    qd, pd = set(cues["compass"]), set(spec_dirs(spec))
    if fr == "ego" and qd:
        fails.append("compass_in_ego")
    elif fr != "ego" and qd != pd:
        fails.append(f"compass_mismatch:q={sorted(qd)},p={sorted(pd)}")
    # image references
    qi = image_refs(q)
    if "relative" in qi:
        fails.append("relative_image_ref")
    elif qi != spec_views(spec):
        fails.append(f"image_mismatch:q={sorted(qi)},p={sorted(spec_views(spec))}")
    # facing verbs
    N, O = spec.get("north") or {}, spec.get("observer") or {}
    uses_facing = fr == "observer" or N.get("kind") in ("facing", "camera")
    if cues["facing"] and not uses_facing and fr != "ego":
        fails.append("facing_cue_unused")
    if N.get("kind") == "facing" and not cues["facing"]:
        fails.append("facing_premise_without_cue")
    # standing / observer
    if cues["stand"] and fr != "observer":
        fails.append("stand_cue_not_observer")
    if fr == "observer" and not (cues["stand"] or re.search(r"\b(you|your|someone|person|they|their)\b", ql)):
        fails.append("observer_without_person")
    # turns
    has_turn = fr == "observer" and O.get("turn", 0) != 0
    if cues["turn"] and not has_turn:
        fails.append("turn_cue_unused")
    if has_turn and not cues["turn"]:
        fails.append("turn_without_cue")
    if has_turn and cues["turn"]:
        want = turn_from_question(ql)
        if want is not None and want != O["turn"]:
            fails.append(f"turn_mismatch:q={want},p={O['turn']}")
    # objects must be mentioned
    for ph in F.required_objects(spec) + F.required_facings(spec):
        if not _mentions(q, ph):
            fails.append(f"object_not_in_question:{ph}")
    return {"pass": not fails, "fails": fails, "cues": cues}


VERIFY_PROMPT = """Two questions about photos of the same room are shown. Decide whether Question B asks for exactly
the same thing as Question A: the same object is located, from the same reference object, in the same frame of
reference (the same camera, the same compass assumption, or the same standing position and facing direction).
Question B must not drop, add or change any assumption that Question A states. Wording may differ.

Question A: {question}
Question B: {canonical}

Answer with one word, Yes or No."""


def verify_prompt(question: str, parsed: dict) -> str:
    return VERIFY_PROMPT.format(question=question.strip(), canonical=R.render(parsed.get("spec")))


def gate(question: str, parsed: dict, p_yes: float | None, tau: float, use_audit: bool = True,
         use_verifier: bool = True) -> dict:
    a = audit(question, parsed)
    ok_a = a["pass"] or not use_audit
    ok_v = (p_yes is not None and p_yes >= tau) or not use_verifier
    return {"accept": bool(parsed.get("spec") is not None and ok_a and ok_v), "audit": a, "p_yes": p_yes}
