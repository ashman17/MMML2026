"""Dev preview of G2: on A3-accepted dev questions, A3 accuracy vs the better of F1/F2 on the same questions; plus
hybrids (A3 else F1/F2) and A0-based hybrids over all gold dev questions. Exact McNemar; scene-cluster bootstrap CI.

  conda run -n 11777-project python -I idea10_convention_router/dev/g2_dev.py ROUTE_RUN VLM_RUN
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P1 = HERE.parent
sys.path.insert(0, str(P1))
import stats  # noqa: E402


def main():
    rows = json.loads((P1 / sys.argv[1] / "dev_score.json").read_text())["arm_rows"]
    vlm = json.loads((P1 / sys.argv[2] / "vlm.json").read_text())
    mc = {json.loads(l)["key"]: json.loads(l) for l in (HERE / "mc.jsonl").read_text().splitlines()}
    for r in rows:
        gl = mc[r["key"]]["gold_letter"]
        r["F1"] = vlm["f1"][r["key"]]["pred"] == gl
        r["F2"] = vlm["f2"][r["key"]]["pred"] == gl
        r["A3_acc"] = bool(r["A2"].get("stab") and r["A2"].get("fit"))
        r["A0_acc"] = bool(r["A0"].get("stab"))
    acc = [r for r in rows if r["A3_acc"]]
    out = {"n_gold_questions": len(rows), "F1_all": stats.kn(sum(r["F1"] for r in rows), len(rows)),
           "F2_all": stats.kn(sum(r["F2"] for r in rows), len(rows)), "A3_coverage": stats.kn(len(acc), len(rows))}
    a3 = [r["A2"]["ok"] for r in acc]
    for fb in ("F1", "F2"):
        f = [r[fb] for r in acc]
        out[f"accepted_A3_vs_{fb}"] = {"A3": stats.kn(sum(a3), len(a3)), fb: stats.kn(sum(f), len(f)),
                                       "diff": round((sum(a3) - sum(f)) / max(1, len(a3)), 4),
                                       "mcnemar": stats.mcnemar_exact(a3, f),
                                       "ci95_scene_cluster": stats.cluster_boot_diff([r["scene"] for r in acc], a3, f)}
        hyb = [(r["A2"]["ok"] if r["A3_acc"] else r[fb]) for r in rows]
        hyb0 = [(r["A0"]["ok"] if r["A0_acc"] else r[fb]) for r in rows]
        out[f"hybrid_A3_{fb}"] = stats.kn(sum(hyb), len(rows))
        out[f"hybrid_A0_{fb}"] = stats.kn(sum(hyb0), len(rows))
        out[f"hybrid_A3_vs_A0_{fb}"] = {"mcnemar": stats.mcnemar_exact(hyb, hyb0),
                                        "ci95_scene_cluster": stats.cluster_boot_diff([r["scene"] for r in rows], hyb, hyb0)}
    (P1 / sys.argv[1] / "g2_dev.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, json.dumps(v, default=str)[:300])


if __name__ == "__main__":
    main()
