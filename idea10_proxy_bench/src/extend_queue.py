"""Addendum A4: append-only extension of the seeded queue for object subtypes left short by the audits.

  python -I src/extend_queue.py      # -> data/queue_{dev,test}_ext.jsonl

The original queue is not changed. Caps (scene 6, scene-subtype 2, frame set 2, role dedupe) are counted over the
queued items that are still alive after the non-model audits (recompute, ego distance reading, recognizability).
New candidates are taken in the same seeded hash order, cross-view first (so the cross share cannot fall), skipping
queued candidates and candidates that name an object already dropped by the recognizability review. qids continue
the split's numbering. New items then go through blind wording and every audit like the rest.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from select_items import CAP_FRAMESET, CAP_SCENE, CAP_SCENE_SUBTYPE

P0 = Path(__file__).resolve().parents[1]
EXTRA = {"dev": {"ego": 4, "premise_dir": 4, "facing": 3, "observer": 3, "obj_in_cam_quad": 4, "closest_obj": 2},
         "test": {"ego": 12, "premise_dir": 12, "facing": 10, "observer": 10, "obj_in_cam_quad": 10, "closest_obj": 5}}


def alive(split, q):
    rec = {r["qid"]: r for r in json.loads((P0 / "audit" / f"recompute_{split}.json").read_text())["rows"]}
    ego = set(json.loads((P0 / "audit" / f"ego_dist_{split}.json").read_text())["drop"])
    rg = {tuple(x) for x in json.loads((P0 / "audit" / f"recog_{split}" / "review.json").read_text())["drop_objects"]}
    ok = [it for it in q if rec[it["qid"]]["pass"] and it["qid"] not in ego
          and not any((it["scene"], o) in rg for o in it["roles"].values())]
    return ok, rg


def main():
    cands = []
    for p in sorted((P0 / "data" / "candidates").glob("*.jsonl")):
        cands += [json.loads(l) for l in p.read_text().splitlines()]
    rep = {}
    for split in ("dev", "test"):
        q = [json.loads(l) for l in (P0 / "data" / f"queue_{split}.jsonl").read_text().splitlines()]
        live, rg = alive(split, q)
        per_scene, per_scene_st, per_frames, used = Counter(), Counter(), Counter(), set()
        for c in live:
            st = c["subtype"]
            per_scene[c["scene"]] += 1
            per_scene_st[(c["scene"], st)] += 1
            per_frames[(c["scene"], tuple(sorted(c["frames"])))] += 1
            used.add((c["scene"], st, tuple(sorted(c["roles"].values()))))
        queued = {c["h"] for c in q}
        pool = defaultdict(list)
        for c in cands:
            if c["split"] == split and c["subtype"] in EXTRA[split] and c["h"] not in queued:
                pool[c["subtype"]].append(c)
        ext, r = [], len(q)
        for st, want in EXTRA[split].items():
            order = sorted(pool[st], key=lambda c: (c["stratum"] != "cross", c["h"]))
            got = 0
            for c in order:
                if got >= want:
                    break
                if any((c["scene"], o) in rg for o in c["roles"].values()):
                    continue
                rk = (c["scene"], st, tuple(sorted(c["roles"].values())))
                fk = (c["scene"], tuple(sorted(c["frames"])))
                if (per_scene[c["scene"]] >= CAP_SCENE or per_scene_st[(c["scene"], st)] >= CAP_SCENE_SUBTYPE
                        or per_frames[fk] >= CAP_FRAMESET or rk in used):
                    continue
                per_scene[c["scene"]] += 1
                per_scene_st[(c["scene"], st)] += 1
                per_frames[fk] += 1
                used.add(rk)
                c = dict(c, rank=r, qid=f"p0-{split}-{r:04d}", ext="A4")
                r += 1
                ext.append(c)
                got += 1
        (P0 / "data" / f"queue_{split}_ext.jsonl").write_text("".join(json.dumps(c) + "\n" for c in ext))
        rep[split] = {"n": len(ext), "by_subtype": dict(Counter(c["subtype"] for c in ext)),
                      "by_stratum": dict(Counter(str(c["stratum"]) for c in ext)), "by_source": dict(Counter(c["source"] for c in ext))}
    (P0 / "data" / "queue_ext_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
