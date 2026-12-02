"""Convert P0 dev (idea10_proxy_bench/dev, read-only) into this folder's E1 bundle.

  python eval_bundle.py            # -> data/eval/p0dev_noposes.jsonl + data/eval/p0dev/<id>/<k>.png
Rules (PLAN.md): drop any item whose scene is in data/train_scenes.txt or data/dev_scenes.txt; images are
resized exactly as P0's modal_baselines.build_bundle does (max side 768 for 2 images, 512 for >= 3,
LANCZOS), so every arm sees P0's pixels; question text = P0's prompt_question verbatim. Never reads test/.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
P0 = HERE.parent / "idea10_proxy_bench" / "dev"
OUT = HERE / "data" / "eval"


def main():
    mine = set((HERE / "data" / "train_scenes.txt").read_text().split()) | set((HERE / "data" / "dev_scenes.txt").read_text().split())
    items = [json.loads(l) for l in (P0 / "items.jsonl").read_text().splitlines() if l.strip()]
    rows, dropped = [], []
    for it in items:
        sid = str(it["scene"])
        if sid in mine or sid.removeprefix("ak_") in mine:  # P0 prefixes ARKit video ids with "ak_"
            dropped.append(it["id"])
            continue
        ms = 768 if len(it["images"]) == 2 else 512
        paths = []
        for k, p in enumerate(it["images"]):
            im = Image.open(P0 / p).convert("RGB")
            w, h = im.size
            if max(w, h) > ms:
                s = ms / max(w, h)
                im = im.resize((round(w * s), round(h * s)), Image.Resampling.LANCZOS)
            rel = f"p0dev/{it['id']}/{k}.png"
            (OUT / rel).parent.mkdir(parents=True, exist_ok=True)
            im.save(OUT / rel)
            paths.append(rel)
        rows.append({"item_id": it["id"], "images": paths, "q": it["prompt_question"], "gold": it["gold_letter"],
                     "meta": {"scene": str(it["scene"]), "type": it["type"], "family": it["subtype"],
                              "source": it.get("source"), "stratum": it.get("stratum")}})
    (OUT / "p0dev_noposes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    rep = {"n_items_p0": len(items), "n_kept": len(rows), "dropped_scene_overlap": dropped,
           "by_n_images": dict(collections.Counter(len(r["images"]) for r in rows)),
           "by_type": dict(collections.Counter(r["meta"]["type"] for r in rows)),
           "E1_multiview_n": sum(len(r["images"]) >= 3 for r in rows)}
    (HERE / "results" / "e1_bundle_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
