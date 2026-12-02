"""Fetch the RGB views of selected pairs into data/images/<pair_id>/view{1,2}.{jpg,png} and write a labeler manifest.

  python data_build/images.py SELECTION.jsonl OUT_MANIFEST.jsonl

Hypersim: tonemap.jpg (copied from idea8's local copy if present, else one HTTP range read of the scene zip;
ledger in data/fetch_ledger.jsonl). ARKitScenes: vga_wide PNG by range read, offsets from idea9's cached index.
SAT rows already carry img paths (modal_sat_export.py) and are passed through.
"""
from __future__ import annotations

import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
P5 = HERE.parent
MMML = P5.parent
I8 = MMML / "idea8_two_obj_routing"
I9 = MMML / "idea9_two_obj_transfer"
sys.path[:0] = [str(I8 / "cohort"), str(I9 / "stageB")]
import build_b as BB  # noqa: E402
from hypersim_remote import RemoteScene, append_ledger  # noqa: E402

IMG = P5 / "data" / "images"
HS_LOCAL = I8 / "data" / "hypersim"
HS_FETCH = P5 / "data" / "hypersim_rgb"
LEDGER = P5 / "data" / "fetch_ledger.jsonl"


def hs_job(rows):
    scene = rows[0]["scene"]
    need = []
    for r in rows:
        for f in r["frames"]:
            m = f"{scene}/images/scene_cam_00_final_preview/frame.{int(f):04d}.tonemap.jpg"
            if not (HS_LOCAL / m).exists() and not (HS_FETCH / m).exists():
                need.append(m)
    if need:
        rs = RemoteScene(scene)
        append_ledger(LEDGER, scene, rs.fetch(sorted(set(need)), HS_FETCH))
    out = []
    for r in rows:
        d = IMG / r["pair_id"]
        d.mkdir(parents=True, exist_ok=True)
        for k, f in enumerate(r["frames"], 1):
            m = f"{scene}/images/scene_cam_00_final_preview/frame.{int(f):04d}.tonemap.jpg"
            src = HS_LOCAL / m if (HS_LOCAL / m).exists() else HS_FETCH / m
            shutil.copyfile(src, d / f"view{k}.jpg")
        out.append({**r, "img1_path": f"data/images/{r['pair_id']}/view1.jpg", "img2_path": f"data/images/{r['pair_id']}/view2.jpg"})
    return out


def ak_job(rows):
    sid = rows[0]["scene"]
    BB.FOLD[sid] = rows[0]["fold"]
    iv = json.loads((I9 / "data_arkit/cache" / f"{sid}_vga_index.json").read_text())
    out = []
    for r in rows:
        d = IMG / r["pair_id"]
        d.mkdir(parents=True, exist_ok=True)
        for k, t in enumerate(r["frames"], 1):
            p = d / f"view{k}.png"
            if not p.exists():
                p.write_bytes(BB.fetch_member(BB.url(sid, "vga_wide.zip"), iv[t]))
        out.append({**r, "img1_path": f"data/images/{r['pair_id']}/view1.png", "img2_path": f"data/images/{r['pair_id']}/view2.png"})
    return out


def main(sel_path: str, out_path: str):
    rows = [json.loads(l) for l in (P5 / sel_path).read_text().splitlines() if l.strip()]
    groups: dict = {}
    for r in rows:
        if r["source"] != "sat":
            groups.setdefault((r["source"], r["scene"]), []).append(r)
    res = [r for r in rows if r["source"] == "sat"]
    with ThreadPoolExecutor(8) as ex:
        futs = [ex.submit(hs_job if src == "hypersim" else ak_job, g) for (src, _), g in groups.items()]
        for f in futs:
            res += f.result()
    order = {r["pair_id"]: i for i, r in enumerate(rows)}
    res.sort(key=lambda r: order[r["pair_id"]])
    (P5 / out_path).write_text("".join(json.dumps(r) + "\n" for r in res))
    print("wrote", len(res), "rows to", out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
