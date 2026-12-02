"""Blind-answerer packets (PLAN.md ambiguity audit, check 2).

  python -I tools/geo_sheet.py data/queue_dev.jsonl wording/specs_dev.full.jsonl wording/wordings_dev.jsonl audit/answerer_dev_in.jsonl

Each packet = worded question + lettered options (wording display order) + a numeric top-down sheet in a
randomly rotated, re-centred horizontal frame (gravity removed). No gold, no labels, no code.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import scene as S  # noqa: E402


def main(qpath, fullspec, wpath, outpath):
    items = [json.loads(l) for l in Path(qpath).read_text().splitlines()]
    disp = {json.loads(l)["wid"]: json.loads(l)["display_order_canonical"] for l in Path(fullspec).read_text().splitlines()}
    words = {json.loads(l)["wid"]: json.loads(l) for l in Path(wpath).read_text().splitlines()}
    hp = json.loads((S.P0 / "data" / "hypersim_pool.json").read_text())
    ap = json.loads((S.P0 / "data" / "arkit_pool.json").read_text())
    cache, out = {}, []
    for it in items:
        if it["qid"] not in words:
            continue
        sid = it["scene"]
        if sid not in cache:
            cache.clear()
            cache[sid] = S.open_scene(it["source"], sid[3:], hp if it["source"] == "hypersim" else ap)
        sc = cache[sid]
        th = (int(hashlib.sha256(f"sheet|{it['qid']}".encode()).hexdigest()[:8], 16) % 3600) / 10.0
        Rz = np.array([[math.cos(math.radians(th)), -math.sin(math.radians(th))], [math.sin(math.radians(th)), math.cos(math.radians(th))]])
        pts = [sc.frames[j]["c"][:2] for j in it["frames"]] + [sc.objects[o]["center"][:2] for o in it["roles"].values()]
        ctr = np.mean(pts, axis=0)
        P = lambda p: np.round(Rz @ (np.asarray(p[:2]) - ctr), 3).tolist()  # noqa: E731
        Dv = lambda v: np.round(Rz @ (np.asarray(v[:2]) / np.linalg.norm(v[:2])), 3).tolist()  # noqa: E731
        sheet = {"cameras": {f"image {i + 1}": {"position": P(sc.frames[j]["c"]), "height_m": round(float(sc.frames[j]["c"][2]), 2),
                                                "heading": Dv(sc.frames[j]["fwd"])} for i, j in enumerate(it["frames"])},
                 "objects": {}}
        for r, o in it["roles"].items():
            ob = sc.objects[o]
            e = {"position": P(ob["center"]), "height_m": round(float(ob["center"][2]), 2)}
            if r == "F":
                n = np.asarray(it["comp"]["F_normal"])
                e["front_normal"] = Dv(n)
            sheet["objects"][ob["name"]] = e
        w = words[it["qid"]]
        out.append({"aid": it["qid"], "question": w["stem"], "options": {"ABCD"[i]: t for i, t in enumerate(w["options"])},
                    "sheet": sheet})
    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    Path(outpath).write_text("".join(json.dumps(x) + "\n" for x in out))
    print(len(out), "packets ->", outpath)


if __name__ == "__main__":
    main(*sys.argv[1:])
