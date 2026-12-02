"""Idea 9 Stage A/B driver: calls the LOCKED idea8 Modal functions unchanged (imported, hash-checked) on a frozen cohort.

  conda run -n 11777-project python -I run_stageA.py --call recall --mode smoke|full [--cohort cohort_v3 --qdir questions_v3]
  conda run -n 11777-project python -I run_stageA.py --call pilot  --mode smoke|full

recall -> idea8 modal_recall.extract_recall (locked extractor; all sources kept, locked subset applied at scoring)
pilot  -> idea8 modal_pilot.extract (router v2 on ALL questions [G1''], F1, F1p, F2, pilot fusion grounding)
Blinding as in idea8: containers receive images, question text, options (pilot only) and GT masks for the oracle arm only.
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
I8 = HERE.parent / "idea8_two_obj_routing"
sys.path.insert(0, str(I8))
LOCK8 = json.loads((I8 / "lock.json").read_text())
LOCK9 = json.loads((HERE / "lock.json").read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731


def check_hashes():
    r = LOCK8["recall"]
    pairs = [(I8 / "modal_recall.py", r["modal_recall_py_sha256"]), (I8 / "identity.py", r["identity_py_sha256"]),
             (I8 / "analyze.py", r["analyze_py_sha256"]), (I8 / "recall/analyze_recall.py", r["analyze_recall_py_sha256"]),
             (I8 / "router_v2.py", LOCK8["router_v2_py_sha256"]), (I8 / "modal_pilot.py", LOCK9["modal_pilot_py_sha256"])]
    for p, h in pairs:
        assert sha(p) == h, f"locked file changed: {p}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--call", choices=["recall", "pilot"], required=True)
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--cohort", default="cohort_v3")
    ap.add_argument("--qdir", default="questions_v3")
    a = ap.parse_args()
    check_hashes()
    cdir, qdir = HERE / a.cohort, HERE / a.qdir
    fz = json.loads((cdir / "freeze.json").read_text())
    assert sha(cdir / "items.jsonl") == fz["items_jsonl_sha256"], "cohort changed after freeze"
    qlock = LOCK9["questions"][a.qdir]
    assert sha(qdir / "paraphrases.jsonl") == qlock, "questions changed after lock"
    items = [json.loads(l) for l in (cdir / "items.jsonl").read_text().splitlines()]
    paras = [json.loads(l) for l in (qdir / "paraphrases.jsonl").read_text().splitlines() if l.strip()]
    excl = set(json.loads((qdir / "review.json").read_text()).get("excluded_keys", [])) if (qdir / "review.json").exists() else set()
    paras = [p for p in paras if f"{p['item']}#{p['k']}" not in excl]
    q1 = {p["item"]: p["question"] for p in paras if p["k"] == 1}
    rq = [{"key": f"{p['item']}#{p['k']}", "question": p["question"]} for p in paras]
    if a.mode == "smoke":
        items = items[:1]
        keep = {it["id"] for it in items}
        rq = [q for q in rq if q["key"].split("#")[0] in keep] + [q for q in rq if q["key"].startswith("under-")][:1]
    blinded = []
    for it in items:
        b = {"id": it["id"], "img1": (cdir / it["views"][0]["image"]).read_bytes(), "img2": (cdir / it["views"][1]["image"]).read_bytes(),
             "question": q1[it["id"]], "route_key": f"{it['id']}#1",
             "oracle_masks": {role: (v, (cdir / f"images/{it['id']}/mask_{role}.png").read_bytes())
                              for role, v in it["gt_evidence"]["object_view"].items()
                              if (cdir / f"images/{it['id']}/mask_{role}.png").exists()}}
        if a.call == "pilot":
            b["options"] = it["options"]
        blinded.append(b)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    import modal
    if a.call == "recall":
        import modal_recall as M
        tag = f"idea9_recall_{a.mode}_{a.cohort}_{stamp}"
        with modal.enable_output(), M.app.run():
            res = M.extract_recall.remote({"items": blinded, "tag": tag})
    else:
        import modal_pilot as M
        tag = f"idea9_pilot_{a.mode}_{a.cohort}_{stamp}"
        with modal.enable_output(), M.app.run():
            res = M.extract.remote({"items": blinded, "router_questions": rq, "tag": tag, "router_version": "v2"})
    dst = HERE / "results" / tag
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "evidence.pkl").write_bytes(pickle.dumps(res))
    print(json.dumps(res["meta"], indent=1, default=str))
    print("saved", dst)


if __name__ == "__main__":
    main()
