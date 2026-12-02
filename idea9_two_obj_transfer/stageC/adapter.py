"""Stage C adapters (STAGE_C_PROPOSAL.md §3). Written and tested WITHOUT MMSI access; frozen by hash before MMSI is opened.

1. split_question: MMSI inline options "Stem\\nOptions: A: x, B: y, C: z, D: w" -> (stem, {A..D: text}).
   Regexes copied from analyses/language/common.py::parse_question (tested there on that format).
2. parse_option: option text -> the set of canonical answers it is consistent with, in the routed frame:
     ego      -> subset of F.EGO quadrants ("left and nearer", ...)
     observer -> subset of F.OBS quadrants ("front-left", ...)
     cardinal -> one compass word
   None if the text is outside the table (vertical, metric, object names, conflicting words, ...).
3. map_options: all options of an item must parse in the routed frame, else the item falls back.
4. grounded_letter: runs the LOCKED readout (idea8 analyze.item_readout, pred arm) with canonical options and
   maps its answer to exactly one MMSI letter (else fallback). The locked gate is then applied by the caller.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

I8 = Path(__file__).resolve().parents[2] / "idea8_two_obj_routing"
sys.path[:0] = [str(I8), str(I8 / "cohort")]
import frames as F  # noqa: E402

LETTERS = ("A", "B", "C", "D")
_OPTIONS_SPLIT = re.compile(r"\s*Options:\s*")
_OPTION_LABEL = re.compile(r"(?:^|(?<=[\s,.;]))([A-D])[:：]\s*")


def split_question(question: str) -> tuple[str, dict[str, str]]:
    parts = _OPTIONS_SPLIT.split(question, maxsplit=1)
    if len(parts) != 2:
        raise ValueError("no 'Options:' marker")
    stem, tail = parts[0].strip(), parts[1]
    pieces = _OPTION_LABEL.split(tail)
    labels = pieces[1::2]
    if tuple(labels) != LETTERS:
        raise ValueError(f"option labels {labels} != A-D")
    texts = [t.strip().rstrip(",;.").strip() for t in pieces[2::2]]
    if any(not t for t in texts):
        raise ValueError("empty option text")
    return stem, dict(zip(LETTERS, texts))


# ------------------------------------------------------------------ option table (v1, written before seeing any paraphrase)
REJECT = re.compile(
    r"\b(above|below|under|underneath|beneath|top|bottom|upper|lower|over|higher|up|down|atop|vertical|"
    r"between|next|beside|adjacent|same|middle|center|centre|inside|within|cannot|can't|unknown|unsure|none|not|neither|"
    r"yes|no|o'clock|meters?|metres?|cm|centimeters?|feet|foot|inches?|degrees?)\b|\d")
LEFT = re.compile(r"\bleft(?:ward|wards)?\b")
RIGHT = re.compile(r"\bright(?:ward|wards)?\b")
FRONT = re.compile(r"\b(front|forward|forwards|ahead|fore)\b")
BACK = re.compile(r"\b(back|behind|rear|backward|backwards|backside)\b")
NEAR = re.compile(r"\b(near|nearer|nearest|closer|closest|close|foreground)\b")  # v2 (dev): foreground
FAR = re.compile(r"\b(far|farther|further|farthest|furthest|distant|away|background|deeper)\b")  # v2 (dev): background, deeper
COMPASS_RE = re.compile(r"\b(north|south|east|west|northeast|northwest|southeast|southwest)(?:ern|erly|ward|wards)?\b")


def _norm(t: str) -> str:
    t = t.lower().replace("‐", "-").replace("–", "-").replace("—", "-")
    t = re.sub(r"(north|south)[\s-]+(east|west)", r"\1\2", t)
    t = re.sub(r"[-_/]", " ", t)
    return re.sub(r"[^a-z0-9' ]+", " ", t).strip()


ABBR = {"n": "north", "ne": "northeast", "e": "east", "se": "southeast", "s": "south", "sw": "southwest", "w": "west", "nw": "northwest"}


def _compass(t: str):
    if t in ABBR:  # v2 (dev): bare abbreviations, whole option only
        return ABBR[t]
    words = {m.group(1) for m in COMPASS_RE.finditer(t)}
    if len(words) != 1:
        return None
    return words.pop()


def parse_option(text: str, frame: str):
    t = _norm(text)
    if not t or REJECT.search(t):
        return None
    has_comp = bool(COMPASS_RE.search(t))
    l, r = bool(LEFT.search(t)), bool(RIGHT.search(t))
    fr, bk, nr, fa = (bool(x.search(t)) for x in (FRONT, BACK, NEAR, FAR))
    if frame == "cardinal":
        if l or r or fr or bk or nr or fa:
            return None
        c = _compass(t.replace(" ", "") if len(t) <= 3 else t)
        return None if c is None else c
    if has_comp or (l and r):
        return None
    lr = "left" if l else "right" if r else None
    if frame == "ego":
        dn, df = fr or nr, bk or fa
        if dn and df:
            return None
        depth = "nearer" if dn else "farther" if df else None
        quads = [q for q in F.EGO if (lr is None or q.startswith(lr)) and (depth is None or q.endswith(depth))]
    elif frame == "observer":
        if nr or fa or (fr and bk):
            return None
        depth = "front" if fr else "back" if bk else None
        quads = [q for q in F.OBS if (lr is None or q.endswith(lr)) and (depth is None or q.startswith(depth))]
    else:
        return None
    if lr is None and depth is None:
        return None
    return frozenset(quads)


def map_options(opts: dict[str, str], frame: str):
    """{letter: parsed} if every option parses in this frame and options are pairwise distinct, else None."""
    out = {k: parse_option(v, frame) for k, v in opts.items()}
    if any(v is None for v in out.values()) or len(set(out.values())) != len(out):
        return None
    return out


def canonical_options(frame: str, mapped: dict) -> dict[str, str]:
    """Options handed to the locked readout: all four quadrants for ego/observer, the item's own compass words for cardinal."""
    if frame == "cardinal":
        return dict(mapped)
    base = F.EGO if frame == "ego" else F.OBS
    return {k: q for k, q in zip(LETTERS, base)}


def grounded_letter(A, opts: dict[str, str], g: dict, parsed: dict, variant: str, rng) -> dict:
    """Locked readout on MMSI-style options. Returns the locked item_readout dict with 'letter' remapped,
    or {'abstain': reason, 'letter': None}."""
    if not A.route_ok(parsed):
        return {"abstain": "route", "letter": None}
    ft = parsed["frame_type"]
    mapped = map_options(opts, ft)
    if mapped is None:
        return {"abstain": "options", "letter": None}
    stub = {"options": canonical_options(ft, mapped), "frame_type": ft, "spec": {"ego_view": parsed.get("ego_view")}}
    p = A.item_readout(stub, g, parsed, variant, "pred", rng)
    if p["abstain"]:
        return p
    ans = p["answer"]
    if ft == "cardinal":
        hits = [k for k, v in mapped.items() if v == ans]
    else:
        hits = [k for k, v in mapped.items() if ans in v]
    if len(hits) != 1:
        return dict(p, abstain="option_ambiguous", letter=None)
    return dict(p, letter=hits[0])
