"""Write lock.json["recall"] (PLAN_recall.md decision rule met on dev). Refuses if already locked."""
import json, hashlib, datetime
from pathlib import Path
H = Path(__file__).resolve().parents[1]
lock = json.loads((H/'lock.json').read_text())
assert 'recall' not in lock, 'already locked'
sha = lambda p: hashlib.sha256((H/p).read_bytes()).hexdigest()
lock['recall'] = {
 "sources": ["qwen", "qwen640", "gdino2", "qtile"], "sam_masks": "all3", "selector": "identity",
 "d_rel": 0.15, "occ_tol": 0.10, "tau_lo": -2.0,
 "gate": {"rule": "stability (locked pilot gate)", "t4": 0.8, "t1": -2.0},
 "dev": {"loc3d@0.10": "201/207", "mask@0.3": "198/207", "cross": "51/57", "cross_F2": "26/57",
         "gate_coverage": "76/79", "gate_accepted": "67/76", "random_p95": 0.868, "configs_compared": 21},
 "dev_runs": ["results/recall_dev_cohort_20261130_030145", "results/recall_dev_cohort_v2_20261130_030145"],
 "modal_recall_py_sha256": sha('modal_recall.py'), "identity_py_sha256": sha('identity.py'),
 "analyze_py_sha256": sha('analyze.py'), "analyze_recall_py_sha256": sha('recall/analyze_recall.py'),
 "locked_at": datetime.datetime.now().isoformat(timespec='seconds')}
(H/'lock.json').write_text(json.dumps(lock, indent=1))
print(json.dumps(lock['recall'], indent=1))
