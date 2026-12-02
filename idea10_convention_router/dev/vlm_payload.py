"""Answer-free F1/F2 payload for the gold-bearing dev questions. Options are shuffled per question with a seeded hash
(letters A-D); the gold letter is written to dev/mc.jsonl (never sent). Pose text from the cached VGGT pose."""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P1 = HERE.parent
sys.path[:0] = [str(P1), str(HERE), str(P1.parent / "idea8_two_obj_routing")]
import idea6_compat as C  # noqa: E402
from build_dev_specs import COHORTS  # noqa: E402
from frames_ceiling import load_evidence  # noqa: E402


def mc_for(key, options, gold):
    rng = np.random.default_rng(int(hashlib.sha256(f"idea10-p1-mc|{key}".encode()).hexdigest()[:8], 16))
    order = list(rng.permutation(len(options)))
    opts = {L: options[i] for L, i in zip("ABCD", order)}
    return opts, next(L for L, o in opts.items() if o == gold)


def main():
    gold = [json.loads(l) for l in (HERE / "gold.jsonl").read_text().splitlines()]
    qs = {json.loads(l)["key"]: json.loads(l)["question"] for l in (HERE / "questions.jsonl").read_text().splitlines()}
    ev = load_evidence()
    items = {}
    for coh, d in COHORTS.items():
        for l in (d / "items.jsonl").read_text().splitlines():
            it = json.loads(l)
            items[f"{coh}:{it['id']}"] = (d, it)
    rows, mc, images = [], [], {}
    for g in gold:
        if not g["has_gold"]:
            continue
        ik = f"{g['cohort']}:{g['item']}"
        d, it = items[ik]
        if ik not in images:
            images[ik] = [(d / v["image"]).read_bytes() for v in it["views"]]
        opts, gl = mc_for(g["key"], g["options"], g["gold"])
        pose = ev[g["cohort"]][g["item"]]["vggt"]
        rows.append({"key": g["key"], "item": ik, "question": qs[g["key"]], "options": opts,
                     "pose_text": C.format_vggt_heuristic_hint(pose["R21"], pose["t21"])})
        mc.append({"key": g["key"], "options": opts, "gold_letter": gl})
    (HERE / "vlm_payload.pkl").write_bytes(pickle.dumps({"images": images, "rows": rows}))
    (HERE / "mc.jsonl").write_text("".join(json.dumps(m) + "\n" for m in mc))
    print(len(rows), "rows,", len(images), "items")


if __name__ == "__main__":
    main()
