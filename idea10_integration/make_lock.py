"""Writes idea10_integration/lock.json["system"]: SHA-256 of the plan, own code, dev rules, every read-only upstream
file the system imports or mounts, and P0's sealed-test hashes. Refuses to overwrite an existing system lock.

  python make_lock.py          # before test
  python make_lock.py check    # verify every hash (run before each test step)
"""
from __future__ import annotations

import json
import sys
import time

import common as C

OWN = ["PLAN.md", "common.py", "build_inputs.py", "modal_text.py", "modal_extract.py", "modal_vlm.py", "score.py",
       "make_lock.py", "run_explicit.sh", "run_test.sh", "results/dev_rules.json", "results/dev_runs.json",
       "results/dev_report.json", "results/dev_noise.json", "results/dev_explicit_p2.json"]
UP = [
    "idea10_convention_router/frames_v3.py", "idea10_convention_router/router_v3.py", "idea10_convention_router/framefit.py",
    "idea10_convention_router/pipeline_v3.py", "idea10_convention_router/orientation.py", "idea10_convention_router/stats.py",
    "idea10_convention_router/modal_extract.py", "idea10_convention_router/dev/orientation_payload.py",
    "idea10_convention_router/lock.json",
    "idea8_two_obj_routing/analyze.py", "idea8_two_obj_routing/identity.py", "idea8_two_obj_routing/recall/analyze_recall.py",
    "idea8_two_obj_routing/modal_pilot.py", "idea8_two_obj_routing/router_v2.py", "idea8_two_obj_routing/router.py",
    "idea8_two_obj_routing/idea6_compat.py", "idea7_ref_frame_grounder/geometry_utils.py",
    "idea10_learned_router/prompts.py", "idea10_learned_router/schema.py",
    "idea10_multiview_adapter/mv_common.py",
    "idea6_geoground_vggt/__init__.py", "idea6_geoground_vggt/labels.py", "idea6_geoground_vggt/model.py",
    "idea6_geoground_vggt/vggt_projector.py",
    "idea10_proxy_bench/lock.json",
]
MODELS = {
    "qwen": "Qwen/Qwen3-VL-8B-Instruct@0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
    "vggt": "facebook/VGGT-1B@860abec7937da0a4c03c41d3c269c366e82abdf9",
    "orig_adapter": "volume mmml-idea6-geoground-vggt:/act6_models/boot_lora_pose_text_seed42",
    "c_adapter": "volume mmml-idea10-multiview-adapter:/models/c_seed42",
    "l8_router": "volume mmml-idea10-learned-router:/runs/lora8_s42/adapter",
    "extractor_models": "P1 volume mmml-idea10-p1 HF cache (SAM2.1-hiera-large, grounding-dino-base, owlv2-large) + idea6 volume",
}


def hashes():
    return ({f: C.sha(C.HERE / f) for f in OWN}, {f: C.sha(C.MMML / f) for f in UP})


def main():
    p = C.HERE / "lock.json"
    lock = json.loads(p.read_text()) if p.exists() else {}
    assert "system" not in lock, "system lock already written"
    own, up = hashes()
    p0 = json.loads((C.P0 / "lock.json").read_text())["sealed_test"]
    lock["system"] = {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "own": own, "upstream_read_only": up,
                      "models": MODELS, "dev_rules": json.loads((C.HERE / "results/dev_rules.json").read_text()),
                      "p0_sealed_test": {k: p0[k] for k in ("items.jsonl", "n_items", "images_manifest_sha256")}}
    p.write_text(json.dumps(lock, indent=1))
    print("locked", len(own), "own +", len(up), "upstream files")


def check():
    lock = json.loads((C.HERE / "lock.json").read_text())["system"]
    own, up = hashes()
    bad = [f for f in own if own[f] != lock["own"][f]] + [f for f in up if up[f] != lock["upstream_read_only"][f]]
    assert not bad, f"changed after lock: {bad}"
    print("lock ok")


if __name__ == "__main__":
    check() if sys.argv[1:] == ["check"] else main()
