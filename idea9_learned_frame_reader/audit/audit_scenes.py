"""Read-only audit of every cached external scene used by idea7_* .. idea9_*.

Builds a scene key per record and reports pairwise overlap between cohorts.
MOVi key  = (variant, split, video_name)  -- video_name is shared across the
            128x128 and 256x256 renders, so it identifies the scene, not the file.
Hypersim  = scene name (ai_XXX_YYY)
ARKit     = (fold, scene id)
Never opens data/MMSI_Bench.parquet.

Run from MMML2026/:  python3 -I idea9_learned_frame_reader/audit/audit_scenes.py
"""
import glob
import itertools
import json
import os
import re
import sys

ROOT = os.getcwd()
assert os.path.basename(ROOT) == "MMML2026", "run from MMML2026/"

SHARD_RE = re.compile(r"/(movi_[a-z])/(\d+)x\d+/.*?-(train|validation|test)\.tfrecord")


def movi_key_from_url(url, video):
    m = SHARD_RE.search(url)
    assert m, url
    return ("movi", m.group(1), m.group(3), str(video)), int(m.group(2))


def jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


cohorts = {}   # name -> {key: count}
res = {}       # name -> set of resolutions (MOVi)


def add(name, key, r=None):
    cohorts.setdefault(name, {}).setdefault(key, 0)
    cohorts[name][key] += 1
    if r is not None:
        res.setdefault(name, set()).add(r)


# ---- MOVi frozen cohorts -------------------------------------------------
MOVI_COHORTS = {
    "idea7_pilot_discovery": "idea7_ref_frame_pilot/pairs.jsonl",
    "idea7_eval_24": "idea7_ref_frame_pilot/eval_24/pairs.jsonl",
    "idea7_audit_fresh48": "idea7_displacement_audit/fresh/pairs.jsonl",
    "idea8_vmb_holdout48": "idea8_vggt_motion_bias/holdout/pairs.jsonl",
    "idea9_phaseB96": "idea9_vggt_geometry_generalization/phaseB/cohort/pairs_128.jsonl",
}
for name, p in MOVI_COHORTS.items():
    for r in jsonl(p):
        k, rr = movi_key_from_url(r["source"]["shard"], r["source"]["scene"])
        add(name, k, rr)

# ---- MOVi raw caches (candidate pools, not cohorts) ----------------------
for name, pat in {
    "cache_idea8_vmb_source": "idea8_vggt_motion_bias/source_cache/*/meta.json",
    "cache_idea9_phaseA_movi256": "idea9_vggt_geometry_generalization/phaseA/movi256/*/meta.json",
    "cache_idea9_phaseB_source256": "idea9_vggt_geometry_generalization/phaseB/source256/*/meta.json",
}.items():
    for p in glob.glob(pat):
        m = json.load(open(p))
        k, rr = movi_key_from_url(m["url"], m["metadata/video_name"][0])
        add(name, k, rr)

# ---- Hypersim / ARKit two-object cohorts ---------------------------------
for name, p in {
    "idea8_hs_cohort_calib": "idea8_two_obj_routing/cohort/items.jsonl",
    "idea8_hs_cohort_test": "idea8_two_obj_routing/cohort/items.jsonl",
    "idea8_hs_cohort_v2": "idea8_two_obj_routing/cohort_v2/items.jsonl",
    "idea9_hs_cohort_v3": "idea9_two_obj_transfer/cohort_v3/items.jsonl",
    "idea9_arkit_cohort_b": "idea9_two_obj_transfer/cohort_b/items.jsonl",
}.items():
    for r in jsonl(p):
        if name.endswith("_calib") and r["split"] != "calib":
            continue
        if name.endswith("_test") and r["split"] != "test":
            continue
        s = r["source"]
        if s["dataset"] == "Hypersim":
            add(name, ("hypersim", s["scene"]))
        else:
            add(name, ("arkit", s["fold"], s["scene"]))

# ---- report --------------------------------------------------------------
out = {"cohorts": {}, "overlaps": []}
for n, d in cohorts.items():
    splits = sorted({k[2] for k in d if k[0] == "movi"})
    out["cohorts"][n] = {"records": sum(d.values()), "unique_scenes": len(d),
                         "movi_splits": splits, "resolutions": sorted(res.get(n, []))}
for a, b in itertools.combinations(cohorts, 2):
    inter = set(cohorts[a]) & set(cohorts[b])
    if inter:
        out["overlaps"].append({"a": a, "b": b, "n": len(inter),
                                "keys": sorted("-".join(k[1:]) for k in inter)})

json.dump(out, open(os.path.join(os.path.dirname(__file__), "scene_audit.json"), "w"), indent=1)
w = max(map(len, cohorts))
for n, v in out["cohorts"].items():
    print(f"{n:<{w}}  rec={v['records']:>4}  scenes={v['unique_scenes']:>4}  split={v['movi_splits']}  res={v['resolutions']}")
print("\nOverlaps:")
for o in out["overlaps"]:
    print(f"  {o['a']} ∩ {o['b']}: {o['n']}  {o['keys'][:8]}{' ...' if o['n'] > 8 else ''}")
