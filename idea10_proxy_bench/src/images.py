"""Fetch RGB frames for queued items and build recognizability contact sheets.

  python -I src/images.py fetch data/queue_dev.jsonl          # -> data/frames/<sid>/<key>.jpg
  python -I src/images.py sheets data/queue_dev.jsonl audit/recog_dev   # GT-mask crops of every named object
"""
from __future__ import annotations

import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
P0 = HERE.parent
ROOT = P0.parent
sys.path[:0] = [str(HERE), str(ROOT / "idea8_two_obj_routing" / "cohort")]
import arkit as AK  # noqa: E402

FR = P0 / "data" / "frames"
HS_RAW = P0 / "data" / "hypersim" / "raw"


def fpath(sid, key):
    return FR / sid / (key.replace(":", "_") + ".jpg")


def fetch_scene(args):
    sid, keys = args
    out = []
    try:
        if sid.startswith("hs_"):
            from hypersim_remote import RemoteScene
            s = sid[3:]
            need = [k for k in keys if not fpath(sid, k).exists()]
            if need:
                rs = RemoteScene(s)
                for k in need:
                    c, f = k.split(":")
                    m = f"{s}/images/scene_{c}_final_preview/frame.{int(f):04d}.tonemap.jpg"
                    rs.fetch([m], HS_RAW)
                    fpath(sid, k).parent.mkdir(parents=True, exist_ok=True)
                    Image.open(HS_RAW / m).convert("RGB").save(fpath(sid, k), quality=95)
        else:
            v = sid[3:]
            iv = json.loads((AK.CACHE / f"{v}_vga_index.json").read_text())
            for k in keys:
                if fpath(sid, k).exists():
                    continue
                fpath(sid, k).parent.mkdir(parents=True, exist_ok=True)
                Image.open(io.BytesIO(AK.fetch_member(AK.url(v, "vga_wide.zip"), iv[k]))).convert("RGB").save(fpath(sid, k), quality=95)
        out.append((sid, len(keys), None))
    except Exception as e:  # noqa: BLE001
        out.append((sid, 0, repr(e)[:200]))
    return out


def fetch(qpath):
    items = [json.loads(l) for l in Path(qpath).read_text().splitlines()]
    need = {}
    for it in items:
        need.setdefault(it["scene"], set()).update(it["frame_keys"])
    with ThreadPoolExecutor(8) as ex:
        for res in ex.map(fetch_scene, [(s, sorted(k)) for s, k in need.items()]):
            for r in res:
                if r[2]:
                    print("FAIL", r)
    miss = [(it["qid"], k) for it in items for k in it["frame_keys"] if not fpath(it["scene"], k).exists()]
    print("frames missing:", len(miss), miss[:5])


def h5(p):
    with h5py.File(p) as f:
        return f["dataset"][()]


def mask_for(sid, key, oid):
    if sid.startswith("hs_"):
        c, f = key.split(":")
        I = h5(HS_RAW / sid[3:] / "images" / f"scene_{c}_geometry_hdf5" / f"frame.{int(f):04d}.semantic_instance.hdf5")
        return I == oid
    v = sid[3:]
    z = np.load(AK.CACHE / f"{v}.npz")
    j = [str(t) for t in z["ts"]].index(key)
    b = AK.load_boxes(v)[oid]
    D = z["depth"][j].astype(np.float32)
    Pw = AK.backproject(D, AK.Klow(z["K"][j]), (z["R"][j], z["c"][j]))
    m = AK.inside(Pw, b) & (D > 0.05)
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((AK.VGA_W, AK.VGA_H), Image.Resampling.NEAREST)) > 127


def sheets(qpath, outdir):
    items = [json.loads(l) for l in Path(qpath).read_text().splitlines()]
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    objs = {}
    for it in items:
        for r, o in it["roles"].items():
            key = (it["scene"], o)
            if key in objs:
                objs[key]["items"].append(it["qid"])
                continue
            pxs = it["px"][r]
            j = int(np.argmax(pxs))
            objs[key] = {"scene": it["scene"], "oid": o, "name": it["names"][r], "label": it["labels"][r], "frame": it["frame_keys"][j],
                         "items": [it["qid"]]}
    keys = sorted(objs)
    tiles = []
    for n, k in enumerate(keys):
        ob = objs[k]
        ob["tile"] = n
        img = Image.open(fpath(ob["scene"], ob["frame"])).convert("RGB")
        m = mask_for(ob["scene"], ob["frame"], ob["oid"])
        ys, xs = np.nonzero(m)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        ov = np.asarray(img).copy()
        edge = m ^ np.roll(m, 1, 0) | m ^ np.roll(m, 1, 1)
        ov[edge] = [255, 0, 0]
        img = Image.fromarray(ov)
        dr = ImageDraw.Draw(img)
        dr.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=(255, 255, 0), width=3)
        img.thumbnail((360, 270))
        tile = Image.new("RGB", (360, 300), (0, 0, 0))
        tile.paste(img, (0, 30))
        ImageDraw.Draw(tile).text((4, 6), f"#{n} {ob['name']}", fill=(255, 255, 255), font=ImageFont.load_default(size=20))
        tiles.append(tile)
    per = 20
    for s in range(0, len(tiles), per):
        sheet = Image.new("RGB", (360 * 5, 300 * 4), (40, 40, 40))
        for i, t in enumerate(tiles[s:s + per]):
            sheet.paste(t, ((i % 5) * 360, (i // 5) * 300))
        sheet.save(outdir / f"sheet_{s // per:02d}.jpg", quality=85)
    (outdir / "objects.json").write_text(json.dumps([objs[k] for k in keys], indent=1))
    print(len(keys), "objects;", (len(tiles) + per - 1) // per, "sheets")


if __name__ == "__main__":
    {"fetch": fetch, "sheets": sheets}[sys.argv[1]](*sys.argv[2:])
