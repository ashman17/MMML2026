"""facing_labels_raw.json (ok/flip/other_axis/none) + facing_proposed.json -> facing_labels.json (candidate index or 'none')."""
import json, sys, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import facing_gt as FG
raw = {k: v for k, v in json.loads((HERE / "facing_labels_raw.json").read_text()).items() if not k.startswith("_")}
prop = json.loads((HERE / "facing_proposed.json").read_text())
cands = json.loads((HERE / "facing_candidates.json").read_text())
items = FG.needed()
out = {}
for k, lab in raw.items():
    cs = cands[k]["cands"]; p = int(prop[k]) - 1
    if lab.startswith("none"):
        out[k] = "none"; continue
    if lab == "ok":
        idx = p
    elif lab == "flip":
        idx = next(i for i, c in enumerate(cs) if c["axis"] == cs[p]["axis"] and c["sign"] != cs[p]["sign"])
    elif lab == "other_axis":
        coh, iid = k.split(":"); g = items[(coh, iid)]["gt_evidence"]; v = g["object_view"]["C"]
        R21, t21 = np.asarray(g["R_21"]), np.asarray(g["t_21"])
        to_cam = (np.zeros(3) if v == 1 else -R21.T @ t21) - np.asarray(g["X"]["C"])
        idx = max((i for i, c in enumerate(cs) if c["axis"] != cs[p]["axis"]), key=lambda i: float(np.asarray(cs[i]["v_cv1"]) @ to_cam))
    out[k] = str(idx + 1)
assert set(out) == set(cands), set(cands) ^ set(out)
(HERE / "facing_labels.json").write_text(json.dumps(out, indent=1))
print(sum(v != "none" for v in out.values()), "with front of", len(out))
