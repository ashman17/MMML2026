"""Answer-free writer specs for the test cohort (one question per item) + abstention questions (unknown/unsupported) on
test objects: 3 per abstention kind = 30. Descriptions use the same describe()/templates as dev. Writes
test/writer_specs.jsonl (to the blind writer) and test/abstain_specs.jsonl (labels; never sent)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T = HERE.parent
P1 = T.parent
sys.path[:0] = [str(P1), str(P1 / "dev")]
import frames_v3 as F  # noqa: E402
from build_dev_specs import ABSTAIN, describe  # noqa: E402

NAME = {"night stand": "nightstand"}


def h(s):
    return int(hashlib.sha256(f"idea10-p1-test-abst|{s}".encode()).hexdigest()[:12], 16)


def main():
    items = [json.loads(l) for l in (T / "items.jsonl").read_text().splitlines()]
    rows, abst = [], []
    for it in items:
        names = {r: NAME.get(v, v) for r, v in it["names"].items()}
        sp = it["spec_roles"]
        objs = sorted({names[r] for r in F.required_objects(sp) + F.required_facings(sp)})
        rows.append({"id": it["id"], "objects": objs, "n_images": 2, "description": describe(sp, names)})
    order = sorted(items, key=lambda it: h(it["id"]))
    k = 0
    for label, conv, tmpl in ABSTAIN:
        for j in range(3):
            it = order[k % len(order)]
            k += 1
            names = {r: NAME.get(v, v) for r, v in it["names"].items()}
            aid = f"p1t-abst-{conv}-{j}"
            rows.append({"id": aid, "objects": sorted(set(names.values())), "n_images": 2, "description": tmpl.format(**names)})
            abst.append({"id": aid, "label": label, "convention": conv, "item": it["id"]})
    rows.sort(key=lambda r: h("order" + r["id"]))
    (T / "writer_specs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (T / "abstain_specs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in abst))
    print(len(rows), "writer rows;", len(abst), "abstention")


if __name__ == "__main__":
    main()
