"""Freeze cohort_b and write canonical-template questions (k = 1) to questions_b/; record the question hash in lock.json."""
import datetime
import hashlib
import json
from pathlib import Path

I9 = Path(__file__).resolve().parent.parent
C = I9 / "cohort_b"
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
rep = json.loads((C / "build_report.json").read_text())
assert rep["unaudited_objects"] == 0, "audit first"
items = [json.loads(l) for l in (C / "items.jsonl").read_text().splitlines()]
qa = I9 / "stageB" / "qa_exclusions_b.json"
fz = {"created": datetime.datetime.now().isoformat(timespec="seconds"), "items_jsonl_sha256": sha(C / "items.jsonl"),
      "qa_exclusions_b_sha256": sha(qa), "n_items": len(items),
      "note": "cohort_b frozen before any model inference; questions are the canonical templates."}
(C / "freeze.json").write_text(json.dumps(fz, indent=1))
qd = I9 / "questions_b"
qd.mkdir(exist_ok=True)
lines = [json.dumps({"item": it["id"], "k": 1, "question": it["question_canonical"],
                     "surface": {k: it["spec"][k] for k in ("target", "anchor", "premise")}}) for it in items]
(qd / "paraphrases.jsonl").write_text("\n".join(lines) + "\n")
(qd / "review.json").write_text(json.dumps({"excluded_keys": [], "note": "canonical templates; no review needed", "pipeline_question": "k=1"}))
lp = I9 / "lock.json"
L = json.loads(lp.read_text())
L["questions"]["questions_b"] = sha(qd / "paraphrases.jsonl")
L["cohort_b_items_sha256"] = fz["items_jsonl_sha256"]
lp.write_text(json.dumps(L, indent=1))
print(json.dumps(fz, indent=1), L["questions"]["questions_b"])
