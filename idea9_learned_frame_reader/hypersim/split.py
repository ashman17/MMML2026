"""Freeze the Hypersim scene split for this track (scene-level; written before any item is built).

held_out_v3   : the 18 scenes of idea9 cohort_v3 (frozen held-out cohort, never trained on)
fresh_test    : 40 scenes drawn (seeded) from the 131 scenes no earlier cohort has used
train / dev   : every remaining scene; dev = a seeded 10% of them (model selection only)
Reusable training items = idea8 dev items (pilot calib/test, cohort_v2) whose scene is in train/dev.
Run from MMML2026/:  python3 -I idea9_learned_frame_reader/hypersim/split.py
"""
import hashlib
import json
import random
from pathlib import Path

ROOT = Path.cwd()
assert ROOT.name == "MMML2026"
OUT = ROOT / "idea9_learned_frame_reader/hypersim/scene_split.json"
SEED = 20261130
N_FRESH = 40


def jl(p):
    return [json.loads(l) for l in open(ROOT / p) if l.strip()]


pool = sorted(json.load(open(ROOT / "idea8_two_obj_routing/cohort/scene_selection.json"))["frames"])
assert len(pool) == 176
dev_items = jl("idea8_two_obj_routing/cohort/items.jsonl") + jl("idea8_two_obj_routing/cohort_v2/items.jsonl")
v3 = sorted({r["source"]["scene"] for r in jl("idea9_two_obj_transfer/cohort_v3/items.jsonl")})
used = {r["source"]["scene"] for r in dev_items} | set(v3)
never = sorted(set(pool) - used)
rng = random.Random(SEED)
fresh = sorted(rng.sample(never, N_FRESH))
rest = sorted(set(pool) - set(v3) - set(fresh))
dev = sorted(rng.sample(rest, round(0.1 * len(rest))))
train = sorted(set(rest) - set(dev))
reuse = sorted(r["id"] for r in dev_items if r["source"]["scene"] in set(rest))

assert not (set(train) & set(dev)) and not ((set(train) | set(dev)) & (set(v3) | set(fresh)))
assert set(train) | set(dev) | set(v3) | set(fresh) == set(pool)
split = dict(seed=SEED, pool=len(pool), held_out_v3=v3, fresh_test=fresh, train=train, dev=dev,
             reusable_idea8_items=reuse,
             counts=dict(v3=len(v3), fresh_test=len(fresh), train=len(train), dev=len(dev), never_used=len(never),
                         reusable_items=len(reuse)))
text = json.dumps(split, indent=1) + "\n"
if OUT.exists() and OUT.read_text() != text:
    raise SystemExit("scene_split.json exists and differs; refusing to overwrite a frozen split")
OUT.write_text(text)
print(split["counts"], hashlib.sha256(text.encode()).hexdigest())
