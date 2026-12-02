"""G0: no MOVi train/validation scene used here duplicates any held-out (test-split) scene.

Checks, for every cached train/validation scene under movi/cache/:
  1. split is train/validation (never test) per its shard URL;
  2. none of its 24 RGB frame hashes equals any view hash in the five held-out MOVi cohorts;
  3. its content hash (sorted asset ids + initial positions rounded to 1 cm) differs from every cached
     test-split scene meta (idea8 VMB source cache, idea9 phase A/B caches). Content hashes are
     resolution-independent, so they also cover the 256-px Phase B scenes.
Run from MMML2026/:  python3 -I idea9_learned_frame_reader/audit/g0_cross_split.py
"""
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path.cwd()
assert ROOT.name == "MMML2026"
HERE = ROOT / "idea9_learned_frame_reader"
sys.path.insert(0, str(HERE / "movi"))
from select_items import content_hash  # noqa: E402

COHORTS = {
    "idea7_pilot_discovery": "idea7_ref_frame_pilot/pairs.jsonl",
    "idea7_eval_24": "idea7_ref_frame_pilot/eval_24/pairs.jsonl",
    "idea7_audit_fresh48": "idea7_displacement_audit/fresh/pairs.jsonl",
    "idea8_vmb_holdout48": "idea8_vggt_motion_bias/holdout/pairs.jsonl",
    "idea9_phaseB96_128": "idea9_vggt_geometry_generalization/phaseB/cohort/pairs_128.jsonl",
    "idea9_phaseB96_256": "idea9_vggt_geometry_generalization/phaseB/cohort/pairs_256.jsonl",
}
TEST_METAS = ["idea8_vggt_motion_bias/source_cache/*/meta.json",
              "idea9_vggt_geometry_generalization/phaseA/movi256/*/meta.json",
              "idea9_vggt_geometry_generalization/phaseB/source256/*/meta.json"]

held_img = set()
for p in COHORTS.values():
    for line in open(ROOT / p):
        if line.strip():
            held_img.update(v["sha256"] for v in json.loads(line)["views"])
held_content = {}
skipped = []
for pat in TEST_METAS:
    for p in glob.glob(str(ROOT / pat)):
        m = json.load(open(p))
        assert "-test.tfrecord" in m["url"]
        if "instances/asset_id" not in m:  # phase A cache stored camera fields only
            skipped.append(p)
            continue
        held_content[content_hash(m)] = p

report = {"held_out_view_hashes": len(held_img), "held_out_test_metas": len(held_content), "test_metas_without_instances": len(skipped), "splits": {}}
ok = True
for split in ("train", "validation"):
    scenes = sorted(d for d in (HERE / "movi/cache" / split).glob("[de]-????-??") if d.is_dir())
    bad_split = bad_img = bad_content = 0
    for d in scenes:
        m = json.load(open(d / "meta.json"))
        bad_split += f"-{split}.tfrecord" not in m["url"]
        frames = {hashlib.sha256((d / f"video-{k}.png").read_bytes()).hexdigest() for k in range(24)}
        bad_img += bool(frames & held_img)
        bad_content += content_hash(m) in held_content
    report["splits"][split] = dict(scenes=len(scenes), wrong_split=bad_split,
                                   frame_hash_collisions=bad_img, content_hash_collisions=bad_content)
    ok &= bad_split == bad_img == bad_content == 0
report["pass"] = bool(ok)
(HERE / "audit/g0_cross_split.json").write_text(json.dumps(report, indent=1) + "\n")
print(json.dumps(report, indent=1))
sys.exit(0 if ok else 1)
