"""Freeze cohort_v3 (hash of items.jsonl + audit file) and export answer-free specs for the blind question writer."""
import datetime
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
assert json.loads((HERE / "build_report.json").read_text())["unaudited_objects"] == 0
items = [json.loads(l) for l in (HERE / "items.jsonl").read_text().splitlines()]
fz = {"created": datetime.datetime.now().isoformat(timespec="seconds"), "items_jsonl_sha256": sha(HERE / "items.jsonl"),
      "qa_exclusions_v3_sha256": sha(HERE / "qa_exclusions_v3.json"), "n_items": len(items),
      "note": "cohort_v3 frozen before questions were written and before any model inference."}
(HERE / "freeze.json").write_text(json.dumps(fz, indent=1))
qd = HERE.parent / "questions_v3"
qd.mkdir(exist_ok=True)
(qd / "specs.jsonl").write_text("\n".join(json.dumps({"item": it["id"], **{k: it["spec"][k] for k in ("target", "anchor", "premise", "frame_type", "ego_view")}})
                                          for it in items) + "\n")
print(json.dumps(fz, indent=1))
