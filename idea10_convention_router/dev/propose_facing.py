"""Auto-proposed front for each dev facing object (thinner horizontal OBB axis, signed toward the viewing camera),
drawn as one long arrow for hand verification. Writes facing_proposed.json and facing_audit2/sheet_*.png."""
import json, sys, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import facing_gt as FG
items = FG.needed(); cands = json.loads((HERE / 'facing_candidates.json').read_text())
prop = {}
A2 = HERE / 'facing_audit2'; A2.mkdir(exist_ok=True)
for (coh, iid), it in sorted(items.items()):
    k = f"{coh}:{iid}"; cs = cands[k]["cands"]
    g = it["gt_evidence"]; view = g["object_view"]["C"]
    R21, t21 = np.asarray(g["R_21"]), np.asarray(g["t_21"])
    Xc = np.asarray(g["X"]["C"])
    to_cam = (np.zeros(3) if view == 1 else -R21.T @ t21) - Xc
    thin_axis = min({c["axis"] for c in cs}, key=lambda a: [c["extent"] for c in cs if c["axis"] == a][0])
    opts = [i for i, c in enumerate(cs) if c["axis"] == thin_axis]
    best = max(opts, key=lambda i: float(np.asarray(cs[i]["v_cv1"]) @ to_cam))
    prop[k] = str(best + 1)
    _, _, K = FG.candidates(coh, it)
    tov = (lambda p: p) if view == 1 else (lambda p: R21 @ p + t21)
    rv = (lambda v: v) if view == 1 else (lambda v: R21 @ v)
    im = Image.open(FG.COH[coh] / it["views"][view - 1]["image"]).convert("RGB"); dr = ImageDraw.Draw(im)
    px = lambda p: (K[0, 0] * p[0] / p[2] + K[0, 2], K[1, 1] * p[1] / p[2] + K[1, 2])
    c_v = tov(Xc); e_v = c_v + rv(np.asarray(cs[best]["v_cv1"])) * 1.0
    if e_v[2] < 0.1:
        e_v = c_v + rv(np.asarray(cs[best]["v_cv1"])) * 0.5 * c_v[2]
    a, b = px(c_v), px(e_v)
    dr.line([a, b], fill="red", width=9); dr.ellipse([b[0] - 12, b[1] - 12, b[0] + 12, b[1] + 12], fill="red")
    dr.ellipse([a[0] - 8, a[1] - 8, a[0] + 8, a[1] + 8], fill="yellow")
    # top-down inset (camera-1 ground plane: x right, z forward), camera at bottom centre
    up1 = np.asarray(g["up"]); xs = np.array([1.0, 0, 0]); xs -= (xs @ up1) * up1; xs /= np.linalg.norm(xs)
    zs = np.cross(xs, up1) * -1; zs -= (zs @ up1) * up1; zs /= np.linalg.norm(zs)
    if zs @ np.array([0, 0, 1.0]) < 0: zs = -zs
    S, W0 = 200, 200
    pts = [Xc] + [np.asarray(g["X"][r]) for r in g["X"]]
    rad = max(1.0, max(float(np.hypot(p_ @ xs, p_ @ zs)) for p_ in pts) * 1.15)
    q = lambda p_: (W0 / 2 + (p_ @ xs) / rad * W0 / 2, S - 10 - (p_ @ zs) / rad * (S - 20))
    inset = Image.new("RGB", (W0, S), (30, 30, 30)); di = ImageDraw.Draw(inset)
    di.polygon([q(np.zeros(3)), q(rad * (0.58 * xs + zs)), q(rad * (-0.58 * xs + zs))], outline=(90, 90, 90))
    ax = [np.asarray(c["v_cv1"]) for c in cs[::2]]; ex = [c["extent"] for c in cs[::2]]
    corn = [Xc + sa * ex[0] / 2 * ax[0] + sb * ex[1] / 2 * ax[1] for sa, sb in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    di.polygon([q(c_) for c_ in corn], outline=(255, 255, 0))
    for r_, col in (("A", (80, 160, 255)), ("B", (80, 255, 80))):
        if r_ in g["X"]:
            a_ = q(np.asarray(g["X"][r_])); di.ellipse([a_[0] - 3, a_[1] - 3, a_[0] + 3, a_[1] + 3], fill=col)
    a_, b_ = q(Xc), q(Xc + np.asarray(cs[best]["v_cv1"]) * rad * 0.25)
    di.line([a_, b_], fill="red", width=3); di.ellipse([b_[0] - 4, b_[1] - 4, b_[0] + 4, b_[1] + 4], fill="red")
    di.text((4, 4), f"cam{view}=v{view}", fill="white")
    if view == 2:
        c2 = -R21.T @ t21; f2 = R21.T @ np.array([0, 0, 1.0]); a_, b_ = q(c2), q(c2 + f2 * rad * 0.2)
        di.line([a_, b_], fill="white", width=2)
    im.thumbnail((640, 480)); im.paste(inset, (im.size[0] - W0, 0))
    im.save(A2 / f"{coh}_{iid}.jpg", quality=85)
(HERE / 'facing_proposed.json').write_text(json.dumps(prop, indent=1))
fs = sorted(A2.glob('h*.jpg')) + sorted(A2.glob('i*.jpg'))
for s in range(0, len(fs), 6):
    sheet = Image.new('RGB', (3 * 480, 2 * 380), 'black')
    for n, f in enumerate(fs[s:s + 6]):
        im = Image.open(f); im.thumbnail((480, 360)); x, y = (n % 3) * 480, (n // 3) * 380
        coh, iid = f.stem.split('_', 1)
        sheet.paste(im, (x, y + 20)); ImageDraw.Draw(sheet).text((x + 4, y + 4), f"{f.stem}  C={items[(coh, iid)]['spec']['premise']}", fill='yellow')
    sheet.save(A2 / f'sheet_{s // 6:02d}.png')
print(len(prop))
