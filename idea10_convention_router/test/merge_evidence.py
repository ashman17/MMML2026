"""Merge the two test extraction halves unchanged into results/test_extract_merged/evidence.pkl (PLAN R1 log)."""
import pickle, sys
from pathlib import Path
P1 = Path(__file__).resolve().parents[1]
A, B = (pickle.loads((P1 / r / "evidence.pkl").read_bytes()) for r in sys.argv[1:3])
assert not set(A["ground"]) & set(B["ground"])
m = {"router": {}, "ground": {**A["ground"], **B["ground"]}, "meta": {"merged_from": [A["meta"], B["meta"]]}}
d = P1 / "results/test_extract_merged"; d.mkdir(exist_ok=True)
(d / "evidence.pkl").write_bytes(pickle.dumps(m)); print(len(m["ground"]), "items")
