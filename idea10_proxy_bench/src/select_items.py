"""Select a seeded, oversampled queue of items per split (PLAN.md "Splits and sizes", caps, cross-view shares).

  python -I src/select_items.py           # -> data/queue_{dev,test}.jsonl  (rank = queue order; final pick after audits)

Bucketing: within each subtype, candidates are drawn round-robin over (source, gold label) buckets in hash order,
with the cross-view share fixed per subtype; per-scene caps and de-duplication apply across subtypes.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

P0 = Path(__file__).resolve().parents[1]
OVERSAMPLE = 1.35
TARGET = {
    "test": {"cam_pos_quad": 20, "cam_pos_card": 20, "cam_turn": 20, "obj_in_cam_quad": 56, "closest_obj": 24,
             "ego": 25, "premise_dir": 30, "facing": 20, "observer": 25,
             "mv_ego": 10, "mv_premise_dir": 8, "mv_facing": 4, "mv_observer": 8, "mv_objcam": 20, "mv_traj": 15, "mv_closest_cam": 15},
    "dev": {"cam_pos_quad": 7, "cam_pos_card": 7, "cam_turn": 6, "obj_in_cam_quad": 17, "closest_obj": 8,
            "ego": 8, "premise_dir": 9, "facing": 6, "observer": 7,
            "mv_ego": 3, "mv_premise_dir": 3, "mv_facing": 1, "mv_observer": 2, "mv_objcam": 6, "mv_traj": 5, "mv_closest_cam": 5},
}
# Addendum A2: reserve items queued for same-type subtypes with ample candidates; assemble.py uses them only to
# fill a TYPE's total when a scarce subtype (closest_obj, observer) runs out after audits.
RESERVE = {"test": {"obj_in_cam_quad": 20, "ego": 6, "facing": 6}, "dev": {"obj_in_cam_quad": 4, "ego": 2, "facing": 1}}
TYPE_TARGET = {"test": {"cam_cam": 60, "cam_obj": 80, "obj_obj": 100, "multi": 80}, "dev": {"cam_cam": 20, "cam_obj": 25, "obj_obj": 30, "multi": 25}}
CROSS_SHARE = {"obj_in_cam_quad": 0.65, "closest_obj": 0.5, "ego": 0.6, "premise_dir": 0.6, "facing": 0.6, "observer": 0.6}
ORDER = ["mv_facing", "facing", "mv_premise_dir", "mv_observer", "mv_ego", "premise_dir", "observer", "ego", "closest_obj",
         "mv_closest_cam", "mv_traj", "obj_in_cam_quad", "mv_objcam", "cam_turn", "cam_pos_quad", "cam_pos_card"]
CAP_SCENE, CAP_SCENE_SUBTYPE, CAP_FRAMESET = 6, 2, 2
TYPE_OF = lambda st: ("multi" if st.startswith("mv_") else "cam_cam" if st.startswith("cam_") else  # noqa: E731
                      "cam_obj" if st in ("obj_in_cam_quad", "closest_obj") else "obj_obj")


def main():
    cands = []
    for p in sorted((P0 / "data" / "candidates").glob("*.jsonl")):
        cands += [json.loads(l) for l in p.read_text().splitlines()]
    report = {}
    for split in ("dev", "test"):
        pool = defaultdict(list)
        for c in cands:
            if c["split"] == split:
                pool[c["subtype"]].append(c)
        per_scene, per_scene_st, per_frames, used_roles = Counter(), Counter(), Counter(), set()
        queue, short = [], {}
        for st in ORDER:
            want = math.ceil(TARGET[split][st] * OVERSAMPLE) + RESERVE[split].get(st, 0)
            share = CROSS_SHARE.get(st)
            if share is None:
                quotas = {None: want} if not st.startswith("mv_") or st in ("mv_traj",) else {"cross": want}
            else:
                quotas = {"cross": math.ceil(want * share), "covis": want - math.ceil(want * share)}
            got = Counter()
            # buckets per stratum: (source, gold) round-robin in hash order
            for stratum in list(quotas):
                buckets = defaultdict(list)
                for c in sorted(pool[st], key=lambda c: c["h"]):
                    if quotas.get(c["stratum"], None) is None and c["stratum"] != stratum:
                        continue
                    if c["stratum"] != stratum and stratum is not None:
                        continue
                    buckets[(c["source"], c["gold"])].append(c)
                keys = sorted(buckets, key=lambda k: (k[0], k[1]))
                ptr = {k: 0 for k in keys}
                srcs = sorted({k[0] for k in keys})
                si = 0
                while got[stratum] < quotas[stratum] and any(ptr[k] < len(buckets[k]) for k in keys):
                    src = srcs[si % len(srcs)]
                    si += 1
                    ks = [k for k in keys if k[0] == src and ptr[k] < len(buckets[k])]
                    if not ks:
                        continue
                    # least-filled gold label first within this source
                    gl = Counter(c["gold"] for c in queue if c["subtype"] == st and c["source"] == src)
                    k = min(ks, key=lambda k: (gl[k[1]], k[1]))
                    c = buckets[k][ptr[k]]
                    ptr[k] += 1
                    rk = (c["scene"], st, tuple(sorted(c["roles"].values())))
                    fk = (c["scene"], tuple(sorted(c["frames"])))
                    if (per_scene[c["scene"]] >= CAP_SCENE or per_scene_st[(c["scene"], st)] >= CAP_SCENE_SUBTYPE
                            or per_frames[fk] >= CAP_FRAMESET or (c["roles"] and rk in used_roles)):
                        continue
                    per_scene[c["scene"]] += 1
                    per_scene_st[(c["scene"], st)] += 1
                    per_frames[fk] += 1
                    used_roles.add(rk)
                    got[stratum] += 1
                    queue.append(c)
            # a covis shortfall is filled from cross (never the reverse)
            if "covis" in quotas and got["covis"] < quotas["covis"]:
                need = quotas["covis"] - got["covis"]
                for c in sorted(pool[st], key=lambda c: c["h"]):
                    if need == 0:
                        break
                    if c["stratum"] != "cross" or c in queue:
                        continue
                    rk = (c["scene"], st, tuple(sorted(c["roles"].values())))
                    fk = (c["scene"], tuple(sorted(c["frames"])))
                    if (per_scene[c["scene"]] >= CAP_SCENE or per_scene_st[(c["scene"], st)] >= CAP_SCENE_SUBTYPE
                            or per_frames[fk] >= CAP_FRAMESET or rk in used_roles):
                        continue
                    per_scene[c["scene"]] += 1
                    per_scene_st[(c["scene"], st)] += 1
                    per_frames[fk] += 1
                    used_roles.add(rk)
                    queue.append(c)
                    need -= 1
            n = sum(1 for c in queue if c["subtype"] == st)
            if n < want:
                short[st] = f"{n}/{want}"
        for r, c in enumerate(queue):
            c["rank"] = r
            c["qid"] = f"p0-{split}-{r:04d}"
            c["type"] = TYPE_OF(c["subtype"])
        (P0 / "data" / f"queue_{split}.jsonl").write_text("".join(json.dumps(c) + "\n" for c in queue))
        report[split] = {"n": len(queue), "shortfalls_vs_oversampled": short,
                         "by_subtype": dict(Counter(c["subtype"] for c in queue)),
                         "by_source": dict(Counter(c["source"] for c in queue)),
                         "by_stratum": dict(Counter(str(c["stratum"]) for c in queue)),
                         "scenes": len({c["scene"] for c in queue}),
                         "pool_by_subtype": {st: len(pool[st]) for st in ORDER}}
    (P0 / "data" / "queue_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
