"""Attach gold to the worded facing variants (card_facing, obs_object_facing) whose object has a hand-verified GT front
(dev/facing_gt.json). Same margin/distance rules as build_dev_specs.py; others stay routing-only. Rewrites dev/gold.jsonl
in place (the worded set is unchanged). Idempotent."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import frames_v3 as F  # noqa: E402
from build_dev_specs import COHORTS, OBS, MIN_MARGIN, MIN_DIST, compass_options, geo_of  # noqa: E402

fgt = json.loads((HERE / "facing_gt.json").read_text())
items = {}
for coh, d in COHORTS.items():
    for l in (d / "items.jsonl").read_text().splitlines():
        it = json.loads(l)
        items[(coh, it["id"])] = it
rows = [json.loads(l) for l in (HERE / "gold.jsonl").read_text().splitlines()]
n_new = 0
for r in rows:
    if r["convention"] not in ("card_facing", "obs_object_facing"):
        continue
    f = fgt.get(f"{r['cohort']}:{r['item']}", {}).get("facing_cv1")
    r.update(has_gold=False, gold=None, options=None, margin=None, facing_gt=f is not None)
    if f is None:
        continue
    geo = geo_of(items[(r["cohort"], r["item"])])
    geo["facing"] = {"C": np.asarray(f)}
    th = F.query_bearing(r["spec_roles"], geo)
    if r["spec_roles"]["frame"] == "cardinal":
        opts, ans, m = compass_options(th)
    else:
        opts = OBS
        ans, m = F.choose(th, opts)
    if m < MIN_MARGIN or float(np.linalg.norm(F.query_vector(r["spec_roles"], geo))) < MIN_DIST:
        r["drop_reason"] = "margin_or_dist"
        continue
    r.update(has_gold=True, gold=ans, options=list(opts), margin=round(m, 2))
    n_new += 1
(HERE / "gold.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
print("facing variants with gold:", n_new, "of", sum(r["convention"] in ("card_facing", "obs_object_facing") for r in rows))
