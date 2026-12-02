"""PLAN.md §6 gates on the held-out test sweep. Reads results/summary_test_full.json (score_sweep.py output).
  python -I idea10_vggt_input_hygiene/src/gates.py
"""
import json
from pathlib import Path

P4 = Path(__file__).resolve().parent.parent
lock = json.loads((P4 / "lock.json").read_text())
s = json.loads((P4 / "results/summary_test_full.json").read_text())
rule, cur = lock["locked_rule"], s["current_arm"]
A, C = s["arms"][rule], s["arms"][cur]
vc = s["vs_current"]
g1 = vc["rot_med"]["point"] <= 0.80 and vc["rot_med"]["ci"][1] < 1.00
g2_rows = {st: dict(locked=A["by_stratum"][st]["rot_med"], current=C["by_stratum"][st]["rot_med"],
                    ratio=A["by_stratum"][st]["rot_med"] / C["by_stratum"][st]["rot_med"])
           for st in ("arkit-portrait", "arkit-landscape", "re10k")}
g2 = all(r["ratio"] <= 1.10 for r in g2_rows.values())
g3 = vc["fm_rate_diff"]["point"] <= 0.02
out = dict(locked_rule=rule, current=cur,
           G1=dict(passed=g1, ratio=vc["rot_med"]["point"], ci=vc["rot_med"]["ci"],
                   locked=A["strat_mean"]["rot_med"], current=C["strat_mean"]["rot_med"]),
           G2=dict(passed=g2, strata=g2_rows),
           G3=dict(passed=g3, diff=vc["fm_rate_diff"]["point"], ci=vc["fm_rate_diff"]["ci"],
                   locked=A["strat_mean"]["fm_rate"], current=C["strat_mean"]["fm_rate"]),
           S1=dict(tdir=vc["tdir_med"], abslogf=vc["abslogf_med"], hint_acc_diff=vc["hint_acc_diff"],
                   hint_acc=dict(locked=A["strat_mean"]["hint_acc"], current=C["strat_mean"]["hint_acc"])),
           S2=s.get("nview_vs_2view"),
           rule_passes=g1 and g2 and g3,
           n=dict(pairs=A["n_pairs"], sets=A["n_sets"], units=vc["rot_med"]["n_units"]))
(P4 / "results/gates_test.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
