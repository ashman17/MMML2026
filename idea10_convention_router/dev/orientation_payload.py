"""Crops for the VLM facing route (dev): for each GT-front object, the candidate chosen by the locked selector (nearest
candidate lift to the selected position, in its view), box padded 30%, red outline, longest side <= 512 px.
Writes dev/orient_payload.jsonl ({key, png_b64, obj, view}) for modal_text.py --job orient.

  conda run -n 11777-project python -I idea10_convention_router/dev/orientation_payload.py
  conda run -n 11777-project python -I idea10_convention_router/dev/orientation_payload.py score RESULTS_DIR
"""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
P1 = HERE.parent
sys.path[:0] = [str(P1), str(HERE)]
import pipeline_v3 as P  # noqa: E402
import orientation as O  # noqa: E402
import frames_v3 as F  # noqa: E402
from frames_ceiling import load_evidence  # noqa: E402
from build_dev_specs import COHORTS  # noqa: E402
import analyze as A8  # noqa: E402


def selected_candidate(g, role="C"):
    cl = P.locked_cands(g["cands"].get(role, []))
    pos, info = P.SELECT(cl, "dp", g)
    if pos is None:
        return None, None
    v = info["views"][0]
    c = min((c for c in cl if c["view"] == v and c["lift"] is not None),
            key=lambda c: float(np.linalg.norm(np.asarray(c["lift"]["rep_dp"]) - pos)))
    return c, info


def crop(img: Image.Image, box):
    W, H = img.size
    x1, y1, x2, y2 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    pw, ph = 0.3 * (x2 - x1), 0.3 * (y2 - y1)
    X1, Y1, X2, Y2 = max(0, x1 - pw), max(0, y1 - ph), min(W, x2 + pw), min(H, y2 + ph)
    im = img.copy()
    ImageDraw.Draw(im).rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=max(2, int(0.006 * W)))
    im = im.crop((int(X1), int(Y1), int(X2), int(Y2)))
    im.thumbnail((512, 512))
    return im


def items_by_key():
    out = {}
    for coh, d in COHORTS.items():
        for l in (d / "items.jsonl").read_text().splitlines():
            it = json.loads(l)
            out[f"{coh}:{it['id']}"] = (coh, it)
    return out


def build():
    ev = load_evidence()
    fgt = json.loads((HERE / "facing_gt.json").read_text())
    its = items_by_key()
    rows = []
    for k, v in fgt.items():
        if v["facing_cv1"] is None:
            continue
        coh, it = its[k]
        c, info = selected_candidate(ev[coh][it["id"]])
        if c is None:
            continue
        img = Image.open(COHORTS[coh] / it["views"][c["view"] - 1]["image"]).convert("RGB")
        buf = io.BytesIO()
        crop(img, c["box"]).save(buf, "PNG")
        rows.append({"key": k, "png_b64": base64.b64encode(buf.getvalue()).decode(), "obj": v["object"], "view": c["view"]})
    (HERE / "orient_payload.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "crops")


def score(run):
    res = json.loads((P1 / run / "orient.json").read_text())["orient"]
    ev = load_evidence()
    fgt = json.loads((HERE / "facing_gt.json").read_text())
    pay = {json.loads(l)["key"]: json.loads(l) for l in (HERE / "orient_payload.jsonl").read_text().splitlines()}
    flat = {r["key"]: r for r in json.loads((P1 / "results/dev_orientation_flat.json").read_text())}
    out = []
    for k, r in res.items():
        coh, iid = k.split(":")
        g = ev[coh][iid]
        c, info = selected_candidate(g)
        up, _ = A8.fit_up(np.concatenate([g["clouds"][1]["dp"], g["clouds"][2]["dp"]], 0).astype(float), np.random.default_rng(0))
        R21 = np.asarray(g["pose"]["R21"])
        fwd = np.array([0, 0, 1.0]) if pay[k]["view"] == 1 else R21.T @ np.array([0, 0, 1.0])
        pts = np.concatenate(info["pts"], 0)
        raw = O.vlm_facing(r["letter"], fwd, up)
        snapped, ok = O.snap(raw, pts, up)
        gt = np.asarray(fgt[k]["facing_cv1"])
        def err(v):
            a, b = F.unit(F.ground(v, up)), F.unit(F.ground(gt, up))
            return round(float(np.degrees(np.arccos(np.clip(a @ b, -1, 1)))), 1)
        fl = flat.get(k, {})
        if fl.get("flat"):
            vv = info["views"][0]
            cc = np.zeros(3) if vv == 1 else -R21.T @ np.asarray(g["pose"]["t21"])
            comb = O.flat_facing(pts, up, cc)
        else:
            comb = snapped
        out.append({"key": k, "obj": fgt[k]["object"], "letter": r["letter"], "p": round(max(r["probs"].values()), 3),
                    "vlm_err": err(raw), "vlm_snap_err": err(snapped), "snapped": ok,
                    "flat": fl.get("flat"), "flat_err": fl.get("err_deg"),
                    "combined_err": err(comb), "facing_vec": comb.tolist()})
    (P1 / "results/dev_orientation.json").write_text(json.dumps(out, indent=1))
    for o in out:
        print(o)
    n = len(out)
    for key in ("vlm_err", "vlm_snap_err", "combined_err"):
        print(key, "<=30deg:", sum(o[key] is not None and o[key] <= 30 for o in out), "/", n)


if __name__ == "__main__":
    score(sys.argv[2]) if len(sys.argv) > 1 and sys.argv[1] == "score" else build()
