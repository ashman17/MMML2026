"""idea10 P6 shared helpers: P0 item access (test is sealed behind an approval file), option normalizer,
answer-free payload builders, and paths to the read-only upstream components.

Read-only upstream code is imported in place (never edited):
  idea10_convention_router (P1): frames_v3, router_v3, framefit, pipeline_v3, orientation, stats, dev/orientation_payload
  idea10_learned_router   (P2): schema, prompts
  idea10_multiview_adapter(P3): mv_common
  idea8_two_obj_routing        : analyze (fit_up), identity, recall/analyze_recall (via pipeline_v3)
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MMML = HERE.parent
P0 = MMML / "idea10_proxy_bench"
P1 = MMML / "idea10_convention_router"
P2 = MMML / "idea10_learned_router"
P3 = MMML / "idea10_multiview_adapter"
I8 = MMML / "idea8_two_obj_routing"
for p in (P1, P1 / "dev", I8, I8 / "cohort", I8 / "recall"):
    if str(p) not in sys.path:
        sys.path.append(str(p))

UNSEAL = HERE / "TEST_UNSEALED.json"  # written only after Zhengfei approves the single test run


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def split_dir(split: str) -> Path:
    if split == "dev":
        return P0 / "dev"
    if split == "test":
        if not UNSEAL.exists():
            raise PermissionError("P0 test is sealed: no TEST_UNSEALED.json (needs Zhengfei's approval + lock.json)")
        lock = json.loads((P0 / "lock.json").read_text())["sealed_test"]
        assert sha(P0 / "test/items.jsonl") == lock["items.jsonl"], "P0 test items hash mismatch"
        own = json.loads((HERE / "lock.json").read_text())
        assert "system" in own, "own lock.json missing the system lock"
        return P0 / "test"
    raise ValueError(split)


def load_items(split: str) -> list[dict]:
    d = split_dir(split)
    return [json.loads(l) for l in (d / "items.jsonl").read_text().splitlines() if l.strip()]


# ----------------------------------------------------------------------------- option normalizer (locked on dev)
COMPASS = ["northeast", "northwest", "southeast", "southwest", "north", "south", "east", "west"]


def option_direction(text: str) -> str | None:
    """Answer-free map from an option's wording to a direction string frames_v3.option_angle accepts, or None if
    the option is not a direction (objects, image numbers, turn sizes). Uses only the option text."""
    import frames_v3 as F
    s = text.strip().lower()
    s = re.sub(r"\b(north|south)[- ](east|west)\b", r"\1\2", s)
    comp = [d for d in COMPASS if re.search(rf"\b{d}\b", s)]  # "northeast" does not match \bnorth\b
    if len(comp) == 1:
        return comp[0]
    if comp:
        return None
    if re.search(r"\b(turn|turned|turning|heading|degrees?)\b", s):
        return None
    # "...; the toilet is farther from the camera" names the ANCHOR as the farther one -> the target is nearer
    if re.search(r"\b(is|are) (farther|further|closer|nearer)\b", s) and not re.search(r"\bthan\b", s):
        s = re.sub(r"\b(farther|further)\b", "@NEAR@", s)
        s = re.sub(r"\b(closer|nearer)\b", "farther", s).replace("@NEAR@", "nearer")
    try:
        F.option_angle(s)
    except F.FrameError:
        return None
    return s


def directional_options(options: dict) -> list[str] | None:
    """A..D option texts mapped to directions; None if any option is not directional (explicit route abstains)."""
    out = [option_direction(options[L]) for L in "ABCD"]
    return None if any(o is None for o in out) else out


# ----------------------------------------------------------------------------- answer-free payloads
def resize_p0(path: Path, n_images: int):
    """P0 image rule (P3 eval_bundle.py): max side 768 for 2 images, 512 for >= 3, LANCZOS."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    ms = 768 if n_images == 2 else 512
    w, h = im.size
    if max(w, h) > ms:
        s = ms / max(w, h)
        im = im.resize((round(w * s), round(h * s)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def vlm_bundle(split: str, ids: list[str] | None = None) -> dict:
    """{id: {images: [png bytes], q: prompt_question}} — no gold, no options_canonical, no gold_computation."""
    d = split_dir(split)
    out = {}
    for it in load_items(split):
        if ids is not None and it["id"] not in ids:
            continue
        out[it["id"]] = {"images": [resize_p0(d / p, it["n_images"]) for p in it["images"]], "q": it["prompt_question"]}
    return out


def route_rows(split: str, ids: list[str] | None = None) -> list[dict]:
    """Question text only (no options), as P1/P2 routed."""
    return [{"key": it["id"], "question": it["question"]} for it in load_items(split) if ids is None or it["id"] in ids]
