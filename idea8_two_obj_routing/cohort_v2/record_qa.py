"""Append a recognizability-audit round to cohort_v2/qa_exclusions_v2.json.
Usage: python record_qa.py ROUND '{"2": "reason", ...}'   (keys are indices in audit/round<ROUND>_index.json)"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
rnd, ex = int(sys.argv[1]), {int(k): v for k, v in json.loads(sys.argv[2]).items()}
idx = json.loads((HERE / f"audit/round{rnd}_index.json").read_text())
p = HERE / "qa_exclusions_v2.json"
q = json.loads(p.read_text()) if p.exists() else {
    "criteria": ["named object not recognizable as its category in the shown view", "mask covers a different or multiple distinct objects",
                 "object seen only through glass or as a reflection", "category name wrong for the object"],
    "note": "Pre-inference audit of GT-mask crops for the re-test cohort; blind to all model outputs.",
    "audited_objects": [], "excluded_objects": []}
q["audited_objects"] += [[o["scene"], o["instance_id"]] for o in idx]
q["excluded_objects"] += [{"scene": idx[n]["scene"], "instance_id": idx[n]["instance_id"], "name": idx[n]["name"], "reason": r, "round": rnd}
                          for n, r in sorted(ex.items())]
p.write_text(json.dumps(q, indent=1))
print(len(q["excluded_objects"]), "excluded of", len(q["audited_objects"]))
