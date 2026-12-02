"""Hand-audit sheets for the frozen-candidate test items (before any wording or inference).
Per item: both views side by side, role masks outlined (A anchor blue, B target green, C third object red), labels;
facing items also get a top-down inset (camera-1 ground plane; camera 1 at bottom; GT front arrow on C).
Writes test/build/audit/<id>.jpg and sheet_XX.png (4 items per sheet)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
T = HERE.parent
AUD = HERE / "audit"
COL = {"A": (60, 140, 255), "B": (40, 230, 40), "C": (255, 50, 50)}


def outline(im, mask, col):
    m = Image.open(mask).convert("L").resize(im.size)
    e = np.asarray(m.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(5))) > 0
    a = np.asarray(im).copy()
    a[e] = col
    return Image.fromarray(a)


def inset(it, S=220):
    g = it["gt_evidence"]
    up = np.asarray(g["up"]); xs = np.array([1.0, 0, 0]); xs -= (xs @ up) * up; xs /= np.linalg.norm(xs)
    zs = np.cross(up, xs); zs = zs if zs[2] > 0 else -zs
    X = {k: np.asarray(v) for k, v in g["X"].items()}
    rad = max(1.0, max(float(np.hypot(v @ xs, v @ zs)) for v in X.values()) * 1.2)
    q = lambda p: (S / 2 + (p @ xs) / rad * S / 2, S - 8 - (p @ zs) / rad * (S - 16))  # noqa: E731
    im = Image.new("RGB", (S, S), (25, 25, 25)); d = ImageDraw.Draw(im)
    d.polygon([q(np.zeros(3)), q(rad * (0.6 * xs + zs)), q(rad * (-0.6 * xs + zs))], outline=(90, 90, 90))
    R21, t21 = np.asarray(g["R_21"]), np.asarray(g["t_21"])
    c2, f2 = -R21.T @ t21, R21.T @ np.array([0, 0, 1.0])
    d.line([q(c2), q(c2 + f2 * rad * 0.2)], fill="white", width=2)
    for k, v in X.items():
        a = q(v); d.ellipse([a[0] - 4, a[1] - 4, a[0] + 4, a[1] + 4], fill=COL[k])
    if "facing" in g:
        a, b = q(X["C"]), q(X["C"] + np.asarray(g["facing"]["C"]) * rad * 0.3)
        d.line([a, b], fill=(255, 255, 0), width=3); d.ellipse([b[0] - 4, b[1] - 4, b[0] + 4, b[1] + 4], fill=(255, 255, 0))
    return im


def main():
    AUD.mkdir(exist_ok=True)
    items = [json.loads(l) for l in (T / "items.jsonl").read_text().splitlines()]
    tiles = []
    for it in items:
        ims = []
        for j in (1, 2):
            im = Image.open(T / it["views"][j - 1]["image"]).convert("RGB")
            for r in ("A", "B", "C"):
                if it["gt_evidence"]["object_view"][r] == j:
                    im = outline(im, T / f"images/{it['id']}/mask_{r}.png", COL[r])
            im.thumbnail((640, 480)); ims.append(im)
        tile = Image.new("RGB", (1280, 510), "black"); tile.paste(ims[0], (0, 30)); tile.paste(ims[1], (640, 30))
        n = it["names"]
        ImageDraw.Draw(tile).text((6, 6), f"{it['id']} {it['convention']} {it['stratum']}  A(blue)={n['A']}  B(green)={n['B']}  "
                                          f"C(red)={n['C']}  {it['source']['scene']}", fill="yellow")
        if "facing" in it["gt_evidence"]:
            tile.paste(inset(it), (1280 - 220, 30))
        tile.save(AUD / f"{it['id']}.jpg", quality=85); tiles.append(tile)
    for s in range(0, len(tiles), 4):
        sheet = Image.new("RGB", (1280, 4 * 510), "black")
        for k, t in enumerate(tiles[s:s + 4]):
            sheet.paste(t, (0, k * 510))
        sheet.resize((960, 4 * 383)).save(AUD / f"sheet_{s // 4:02d}.png")
    print(len(tiles), "items")


if __name__ == "__main__":
    main()
