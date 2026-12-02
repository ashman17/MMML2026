"""Export static SAT_train image pairs for P5 labeling (CPU only).

Pool = the idea6 bootstrap pool definition (cam_motion pairs + obj_motion pairs with no object moved, in cache
order), restricted to positions >= 2500 so none of these pairs supplied the original 900 one-pass obj-obj
labels (which came from pool[:2500]). Selection: seeded hash order. Writes data/sat/<gidx>_{1,2}.png locally.

  conda run -n 11777-project modal run idea10_objobj_pseudolabels/modal_sat_export.py --npairs 140
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
app = modal.App("mmml-idea10-p5-sat-export")
i6_vol = modal.Volume.from_name("mmml-idea6-geoground-vggt").read_only()
img = modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.6.0", "pyarrow>=18.0.0", "numpy<2.3", "pillow")


@app.function(image=img, cpu=4, memory=65536, volumes={"/i6": i6_vol}, timeout=3600)
def export(n: int) -> dict:
    import pyarrow.parquet as pq
    import torch

    cache = torch.load("/i6/feature_cache/sat_train.pt", map_location="cpu", weights_only=False)
    meta = cache["meta"]
    cam = [i for i, m in enumerate(meta) if m["task_group"] == "cam_motion"]
    stat = [i for i, m in enumerate(meta) if m["task_group"] == "obj_motion" and int(m["obj_moved"]) == 0]
    pool = (cam + stat)[2500:]
    pool.sort(key=lambda p: hashlib.sha256(f"p5-sat|{meta[p]['sample_id']}".encode()).hexdigest())
    sel = pool[:n]
    gidx = {int(meta[p]["sample_id"].split("_")[-1]): p for p in sel}
    out, row = {}, 0
    pf = pq.ParquetFile("/i6/sat_parquet/SAT_train.parquet")
    for batch in pf.iter_batches(batch_size=128, columns=["image_bytes"]):
        col = None
        for i in range(batch.num_rows):
            if row + i in gidx:
                col = col or batch.column("image_bytes").to_pylist()
                ims = col[i]
                b = [x["bytes"] if isinstance(x, dict) else x for x in ims[:2]]
                out[row + i] = {"cache_pos": gidx[row + i], "img1": bytes(b[0]), "img2": bytes(b[1]),
                                "task_group": meta[gidx[row + i]]["task_group"]}
        row += batch.num_rows
        if len(out) == len(gidx):
            break
    return {"pool_size": len(pool), "pairs": out}


@app.local_entrypoint()
def main(npairs: int = 140):
    res = export.remote(npairs)
    d = HERE / "data" / "sat"
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for g, r in sorted(res["pairs"].items()):
        for k in (1, 2):
            (d / f"{g}_{k}.png").write_bytes(r[f"img{k}"])
        rows.append({"source": "sat", "scene": f"SAT_train_{g}", "gidx": g, "cache_pos": r["cache_pos"],
                     "task_group": r["task_group"], "split": "train", "cross_potential": False,
                     "pair_id": f"sa-{g}", "img1_path": f"data/sat/{g}_1.png", "img2_path": f"data/sat/{g}_2.png"})
    (HERE / "data" / "sat_pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("pool", res["pool_size"], "exported", len(rows))
