"""Run idea8's LOCKED Hypersim extractors (imported unchanged, hash-checked) on an idea9-lfr item set.

  python -B idea9_learned_frame_reader/hypersim/run_extract.py --role train --call pilot [--limit N]
  python -B idea9_learned_frame_reader/hypersim/run_extract.py --role fresh_test --call recall --qfile PATH
  python -B idea9_learned_frame_reader/hypersim/run_extract.py --role fresh_test --call pilot  --qfile PATH

pilot  = idea8 modal_pilot.extract: router v2 + F1/F1p/F2 + baseline (fusion) grounding candidates.
recall = idea8 modal_recall.extract_recall: the locked round-4 candidate sources (identity selector at readout).
Questions: train/dev use each item's canonical question; fresh_test uses blind paraphrases (--qfile, k=1).
Containers receive images, question text, options (pilot) and GT masks for idea8's oracle arm only.
Output: hypersim/runs/<role>_<call>_<stamp>/evidence.pkl (resumable chunks of --chunk items).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path.cwd()
assert ROOT.name == "MMML2026"
HERE = ROOT / "idea9_learned_frame_reader/hypersim"
I8, I9 = ROOT / "idea8_two_obj_routing", ROOT / "idea9_two_obj_transfer"
sys.path.insert(0, str(I8))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731


def check_hashes():
    l8, l9 = json.loads((I8 / "lock.json").read_text()), json.loads((I9 / "lock.json").read_text())
    r = l8["recall"]
    for p, h in [(I8 / "modal_recall.py", r["modal_recall_py_sha256"]), (I8 / "identity.py", r["identity_py_sha256"]),
                 (I8 / "analyze.py", r["analyze_py_sha256"]), (I8 / "recall/analyze_recall.py", r["analyze_recall_py_sha256"]),
                 (I8 / "router_v2.py", l8["router_v2_py_sha256"]), (I8 / "modal_pilot.py", l9["modal_pilot_py_sha256"])]:
        assert sha(p) == h, f"locked file changed: {p}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True)
    ap.add_argument("--call", choices=["pilot", "recall"], required=True)
    ap.add_argument("--qfile", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=40)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    check_hashes()
    d = HERE / "items" / a.role
    items = [json.loads(l) for l in (d / "items.jsonl").read_text().splitlines() if l]
    if a.limit:
        items = items[:a.limit]
    if a.qfile:
        paras = [json.loads(l) for l in Path(a.qfile).read_text().splitlines() if l.strip()]
        q1 = {p["item"]: p["question"] for p in paras if p["k"] == 1}
    else:
        q1 = {it["id"]: it["question_canonical"] for it in items}
    out = HERE / "runs" / (a.out or f"{a.role}_{a.call}_{time.strftime('%Y%m%d_%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps({"role": a.role, "call": a.call, "items_sha256": sha(d / "items.jsonl"),
                                                   "qfile": a.qfile, "qfile_sha256": sha(a.qfile) if a.qfile else None,
                                                   "n": len(items)}, indent=1))
    import modal
    M = __import__("modal_pilot" if a.call == "pilot" else "modal_recall")
    fn = M.extract if a.call == "pilot" else M.extract_recall
    with modal.enable_output(), M.app.run():
        for s in range(0, len(items), a.chunk):
            path = out / f"chunk-{s:04d}.pkl"
            if path.exists():
                continue
            blinded, rq = [], []
            for it in items[s:s + a.chunk]:
                b = {"id": it["id"], "img1": (d / it["views"][0]["image"]).read_bytes(), "img2": (d / it["views"][1]["image"]).read_bytes(),
                     "question": q1[it["id"]], "route_key": f"{it['id']}#1",
                     "oracle_masks": {r: (v, (d / f"images/{it['id']}/mask_{r}.png").read_bytes())
                                      for r, v in it["gt_evidence"]["object_view"].items()}}
                if a.call == "pilot":
                    b["options"] = it["options"]
                blinded.append(b)
                rq.append({"key": f"{it['id']}#1", "question": q1[it["id"]]})
            t = time.monotonic()
            payload = {"items": blinded, "tag": f"{out.name}-{s:04d}"}
            if a.call == "pilot":
                payload.update(router_questions=rq, router_version="v2")
            res = fn.remote(payload)
            res["request_seconds"] = time.monotonic() - t
            path.write_bytes(pickle.dumps(res))
            print(f"saved {path.name} ({len(blinded)} items, {res['request_seconds']:.0f}s)", flush=True)
    print("done", out)


if __name__ == "__main__":
    main()
