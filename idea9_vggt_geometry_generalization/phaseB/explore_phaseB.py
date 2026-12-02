"""EXPLORATORY (not pre-registered): resolution effect per arm, and magnitude scale of each arm."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

IDEA9 = Path(__file__).resolve().parent.parent
R = json.loads((IDEA9 / "results/phaseB_rows.json").read_text())
d = lambda x, e=.05: "still" if abs(x) <= e else ("right" if x > 0 else "left")
r128 = {r["id"]: r for r in R["128"]}
r256 = {r["id"]: r for r in R["256"]}
out = {"resolution_effect": {}, "magnitude": {}}
for arm in ["v2", "cent_fixzbar_pred", "cent_fixzbar_cal", "fixzbar_cal", "full_cal"]:
    for name, sel in (("all", lambda r: True), ("divergent", lambda r: r["divergent"]), ("stills", lambda r: r["gold_scene"] == "still")):
        ids = [i for i in r128 if sel(r128[i])]
        a = [d(r128[i]["vals"][arm]) == r128[i]["gold_scene"] for i in ids]
        b = [d(r256[i]["vals"][arm]) == r256[i]["gold_scene"] for i in ids]
        w = sum((not x) and y for x, y in zip(a, b)); l = sum(x and not y for x, y in zip(a, b))
        out["resolution_effect"][f"{arm}|{name}"] = dict(n=len(ids), at128=sum(a), at256=sum(b), wins=w, losses=l,
                                                         mcnemar_p=binomtest(w, w + l).pvalue if w + l else 1.0)
for res, rows in R.items():
    mov = [r for r in rows if r["gold_scene"] != "still"]
    st = [r for r in rows if r["gold_scene"] == "still"]
    out["magnitude"][res] = {a: dict(mover_median_abs_ratio=float(np.median([abs(r["vals"][a]) / abs(r["truth"]) for r in mov])),
                                     still_median_abs=float(np.median([abs(r["vals"][a]) for r in st])))
                             for a in ["v2", "cent_fixzbar_pred", "cent_fixzbar_cal", "cent_fixzbar_trueK", "fixzbar_cal"]}
    out["magnitude"][res]["lift_flow_matched"] = sum(r["lift"].startswith("flow") for r in rows)
(IDEA9 / "results/phaseB_exploratory.json").write_text(json.dumps(out, indent=1))
for k, v in out["resolution_effect"].items():
    print(f"{k:32s} n={v['n']:2d} 128:{v['at128']:2d} 256:{v['at256']:2d}  W/L {v['wins']}/{v['losses']} p={v['mcnemar_p']:.4f}")
for res, m in out["magnitude"].items():
    print(res, {a: (round(x["mover_median_abs_ratio"], 2), round(x["still_median_abs"], 3)) if isinstance(x, dict) else x for a, x in m.items()})
