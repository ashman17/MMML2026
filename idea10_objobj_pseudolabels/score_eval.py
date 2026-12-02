"""Score arm predictions on an eval item set.

  python score_eval.py ITEMS_JSONL TAG ARM_FILE... [--ref A_s42] [--out results/eval_TAG_summary.json]

ARM_FILE names are results/eval/{TAG}_{ARM}_s{SEED}.jsonl stems, e.g. R_s0 A_s42 D_s42.
Items need: id, gold (letter), type (obj_obj | cam_obj | ...), stratum, conv, scene.
Per arm: accuracy by type / stratum / conv (Wilson). Paired vs --ref: exact McNemar + scene-cluster bootstrap.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p5stats as S  # noqa: E402


def main(argv):
    items_path, tag, *rest = argv
    ref, out = "A_s42", None
    arms = []
    i = 0
    while i < len(rest):
        if rest[i] == "--ref":
            ref, i = rest[i + 1], i + 2
        elif rest[i] == "--out":
            out, i = rest[i + 1], i + 2
        else:
            arms.append(rest[i])
            i += 1
    items = {r["id"]: r for r in (json.loads(l) for l in (HERE / items_path).read_text().splitlines() if l.strip())}
    preds = {}
    for a in arms:
        rows = [json.loads(l) for l in (HERE / "results" / "eval" / f"{tag}_{a}.jsonl").read_text().splitlines() if l.strip()]
        preds[a] = {r["id"]: r["pred"] == items[r["id"]]["gold"] for r in rows}
        assert set(preds[a]) == set(items), f"{a}: {len(preds[a])} preds vs {len(items)} items"
    groups = defaultdict(list)
    for iid, it in items.items():
        groups["all"].append(iid)
        groups[it["type"]].append(iid)
        groups[f"{it['type']}|{it['stratum']}"].append(iid)
        groups[f"{it['type']}|{it['conv']}"].append(iid)
        if "source" in it:
            groups[f"{it['type']}|{it['source']}"].append(iid)
    summ = {"tag": tag, "n_items": len(items), "arms": {}, "paired_vs_" + ref: {}}
    for a in arms:
        summ["arms"][a] = {g: S.fmt(sum(preds[a][i] for i in ids), len(ids)) for g, ids in sorted(groups.items())}
    if ref in preds:
        for a in arms:
            if a == ref:
                continue
            res = {}
            for g in ("all", "obj_obj", "cam_obj", "obj_obj|cross", "obj_obj|covis"):
                ids = groups.get(g, [])
                if not ids:
                    continue
                x = [preds[a][i] for i in ids]
                y = [preds[ref][i] for i in ids]
                n10, n01, p = S.mcnemar_exact(x, y)
                d, ci = S.cluster_boot_diff(x, y, [items[i]["scene"] for i in ids])
                res[g] = {"diff_pp": round(100 * d, 1), "scene_cluster_ci95_pp": [round(100 * c, 1) for c in ci],
                          f"{a}_only": n10, f"{ref}_only": n01, "mcnemar_p": round(p, 5), "n": len(ids)}
            summ["paired_vs_" + ref][a] = res
    out = out or f"results/eval_{tag}_summary.json"
    (HERE / out).write_text(json.dumps(summ, indent=1))
    rows = []
    for iid, it in items.items():
        rows.append({"id": iid, "type": it["type"], "stratum": it["stratum"], "conv": it["conv"], "scene": it["scene"],
                     "gold": it["gold"], **{a: preds[a][iid] for a in arms}})
    (HERE / out.replace("_summary.json", "_rows.jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
