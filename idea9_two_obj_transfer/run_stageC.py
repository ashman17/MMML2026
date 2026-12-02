"""Idea 9 Stage C driver (STAGE_C_PROPOSAL.md). Refuses to run without the C2 approval flag and frozen adapters.

  python -I run_stageC.py bundle --c2-approved                     # answer-free bundle of the 94 Obj.–Obj. items
  python -I run_stageC.py run --call recall|pilot --mode smoke|full --c2-approved

The bundle is built with idea6's build_answer_free_bundle (reads id, question_type, question, images only).
Containers get: the two images, the question STEM (router/grounding) and, for the pilot call, the A-D options
(F1/F2 multiple-choice prompts). No gold answer is read here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "idea6_geoground_vggt"), str(HERE / "stageC"), str(HERE)]
from run_stageA import check_hashes  # noqa: E402  (also puts idea8 on sys.path)

MMSI = ROOT / "data" / "MMSI_Bench.parquet"
BUNDLE = HERE / "stageC" / "mmsi_bundle" / "objobj.parquet"
CATS = ("Positional Relationship (Obj.–Obj.)", "Positional Relationship (Obj.-Obj.)")
N_EXPECTED = 94
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731


def guard():
    L = json.loads((HERE / "lock.json").read_text())
    c = L.get("stageC")
    assert c, "Stage C adapters are not frozen in lock.json"
    for f, h in c["files"].items():
        assert sha(HERE / f) == h, f"frozen Stage C file changed: {f}"
    check_hashes()
    return L


def bundle():
    import mmsi_eval_utils as U
    L = guard()
    assert not BUNDLE.exists(), "bundle already exists (one export only)"
    info = U.build_answer_free_bundle(MMSI, BUNDLE, categories=CATS)
    print(json.dumps(info, indent=1))
    assert info["n_items"] == N_EXPECTED, f"expected {N_EXPECTED} two-image Obj.–Obj. items, got {info['n_items']} -> STOP"
    L["stageC"]["bundle_sha256"] = sha(BUNDLE)
    L["stageC"]["bundle_created"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (HERE / "lock.json").write_text(json.dumps(L, indent=1))


def load_bundle():
    import adapter as AD
    import pyarrow.parquet as pq
    L = guard()
    assert sha(BUNDLE) == L["stageC"]["bundle_sha256"], "bundle changed"
    rows = pq.read_table(BUNDLE).to_pylist()
    out = []
    for r in rows:
        stem, opts = AD.split_question(r["question"])
        assert stem == r["stem"], r["id"]
        out.append({"id": f"mmsi-{r['id']}", "img1": r["image_1_png"], "img2": r["image_2_png"], "stem": stem, "options": opts})
    return out


def run(call, mode):
    items = load_bundle()
    if mode == "smoke":
        items = items[:2]
    blinded = []
    for it in items:
        b = {"id": it["id"], "img1": it["img1"], "img2": it["img2"], "question": it["stem"], "route_key": f"{it['id']}#1", "oracle_masks": {}}
        if call == "pilot":
            b["options"] = it["options"]
        blinded.append(b)
    rq = [{"key": f"{it['id']}#1", "question": it["stem"]} for it in items]
    stamp = time.strftime("%Y%m%d_%H%M%S")
    import modal
    if call == "recall":
        import modal_recall as M
        tag = f"idea9_stageC_recall_{mode}_{stamp}"
        with modal.enable_output(), M.app.run():
            res = M.extract_recall.remote({"items": blinded, "tag": tag})
    else:
        import modal_pilot as M
        tag = f"idea9_stageC_pilot_{mode}_{stamp}"
        with modal.enable_output(), M.app.run():
            res = M.extract.remote({"items": blinded, "router_questions": rq, "tag": tag, "router_version": "v2"})
    dst = HERE / "results" / tag
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "evidence.pkl").write_bytes(pickle.dumps(res))
    print(json.dumps(res["meta"], indent=1, default=str))
    print("saved", dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["bundle", "run"])
    ap.add_argument("--call", choices=["recall", "pilot"])
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--c2-approved", action="store_true", help="set only after the user explicitly approved Stage C2")
    a = ap.parse_args()
    if not a.c2_approved:
        sys.exit("Stage C2 (opening MMSI-Bench) needs the user's explicit approval: pass --c2-approved only after it.")
    bundle() if a.phase == "bundle" else run(a.call, a.mode)


if __name__ == "__main__":
    main()
