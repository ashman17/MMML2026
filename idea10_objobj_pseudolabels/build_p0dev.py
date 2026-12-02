"""Addendum A4: P0-dev evaluation inputs (no inference here).

  python build_p0dev.py   -> data/p0dev/eval_items.jsonl (inputs for modal_train.py --mode eval)
                             data/p0dev/score_items.jsonl (gold + strata for score_eval.py; stays local)
                             data/p0dev/images/<id>/img{k}.png (P0's exact resized bytes)

Protocol = P0's modal_baselines.py: prompt_question text, max side 768 px (2 images) / 512 px (>= 3), LANCZOS, PNG;
VGGT pose text from P0's own results/dev_full/vggt_poses.json (same VGGT rev, pad-to-square 518, 2-image items only).
Reads idea10_proxy_bench/dev/ only (never test/).
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
P0 = HERE.parent / "idea10_proxy_bench"
DEV_SHA = "ad32f0bfe4f26c49792ebb84dd09d96570fdea7fa884245552abfb02bfabe3cc"
OUT = HERE / "data" / "p0dev"


def resized_png(path: Path, n: int) -> bytes:  # = P0 build_bundle
    ms = 768 if n == 2 else 512
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if max(w, h) > ms:
        s = ms / max(w, h)
        im = im.resize((round(w * s), round(h * s)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def main():
    raw = (P0 / "dev" / "items.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DEV_SHA, "P0 dev items changed"
    items = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
    poses = json.loads((P0 / "results" / "dev_full" / "vggt_poses.json").read_text())["poses"]
    ev, sc = [], []
    for it in items:
        n = len(it["images"])
        paths = []
        for k, p in enumerate(it["images"], start=1):
            dst = OUT / "images" / it["id"] / f"img{k}.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(resized_png(P0 / "dev" / p, n))
            paths.append(str(dst.relative_to(HERE)))
        pose = poses.get(it["id"]) if n == 2 else None
        assert n != 2 or pose is not None, it["id"]
        ev.append({"id": it["id"], "question": it["prompt_question"], "image_paths": paths, "pose": pose})
        sc.append({"id": it["id"], "gold": it["gold_letter"], "type": it["type"], "conv": it["subtype"],
                   "stratum": it["stratum"] or "none", "scene": it["scene"], "source": it["source"], "n_images": n})
    (OUT / "eval_items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ev))
    (OUT / "score_items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sc))
    from collections import Counter
    print(len(ev), Counter((r["type"], r["stratum"]) for r in sc), sum(r["pose"] is not None for r in ev), "with pose")


if __name__ == "__main__":
    main()
