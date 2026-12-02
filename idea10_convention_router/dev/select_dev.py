"""Stratified sample of dev specs for wording (seeded hash order; never uses any model output).

Caps per convention: gold-bearing frame conventions 25 (card_camera 30, ego 30), facing (router-only) 30 each,
abstention kinds 12 each. Writes dev/selected.jsonl and dev/writer_batch_{1,2}.jsonl (answer-free).
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAP = defaultdict(lambda: 25, {"card_camera": 30, "ego": 30, "card_facing": 30, "obs_object_facing": 30})


def key(s):
    return hashlib.sha256(f"idea10-p1-devsel|{s}".encode()).hexdigest()


def main():
    rows = [json.loads(l) for l in (HERE / "specs.jsonl").read_text().splitlines()]
    writer = {json.loads(l)["id"]: json.loads(l) for l in (HERE / "writer_specs.jsonl").read_text().splitlines()}
    by = defaultdict(list)
    for r in rows:
        by[r["convention"]].append(r)
    sel = []
    for conv, rs in sorted(by.items()):
        cap = 12 if conv.startswith(("unk_", "uns_")) else CAP[conv]
        rs = sorted(rs, key=lambda r: key(r["id"]))
        seen_items, pick = set(), []
        for r in rs:                       # at most one variant of a convention per item
            if r["item"] in seen_items:
                continue
            seen_items.add(r["item"])
            pick.append(r)
            if len(pick) >= cap:
                break
        sel += pick
    sel.sort(key=lambda r: key("order" + r["id"]))
    (HERE / "selected.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sel))
    half = (len(sel) + 1) // 2
    for b, part in ((1, sel[:half]), (2, sel[half:])):
        (HERE / f"writer_batch_{b}.jsonl").write_text("".join(json.dumps(writer[r["id"]]) + "\n" for r in part))
    from collections import Counter
    print(len(sel), dict(Counter(r["convention"] for r in sel)), "with gold:", sum(r["has_gold"] for r in sel))


if __name__ == "__main__":
    main()
