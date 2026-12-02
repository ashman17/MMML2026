"""CPU feasibility count for two-object cross-view pairs on already-cached MOVi scenes (not a cohort)."""
import glob, json, sys
from collections import Counter
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

roots = sys.argv[1:]
stats = Counter()
ego_div = Counter()
card_margin = []
per_scene_cross = []
for root in roots:
    for f in sorted(glob.glob(f"{root}/*/meta.json")):
        d = f.rsplit("/", 1)[0]
        m = json.load(open(f))
        names = m["instances/asset_id"]; n = len(names)
        if n < 3:
            continue
        world = np.array(m["instances/positions"]).reshape(n, 24, 3)
        uv = np.array(m["instances/image_positions"]).reshape(n, 24, 2)
        origin = np.array(m["camera/positions"]).reshape(24, 3)
        quat = np.array(m["camera/quaternions"]).reshape(24, 4)
        basis = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix() @ np.diag([1.0, -1.0, -1.0])
        nc = Counter(names)
        exc = np.linalg.norm(world - world[:, :1], axis=-1).max(1)
        static = [o for o in range(n) if exc[o] <= 0.015 and nc[names[o]] == 1]
        stats["scenes"] += 1
        stats["static_unique_objs"] += len(static)
        segs = {}
        def vis(o, fr):
            if fr not in segs:
                segs[fr] = np.array(Image.open(f"{d}/segmentations-{fr}.png")).squeeze()
            px = int((segs[fr] == o + 1).sum())
            u = uv[o, fr]
            return px >= 75 and 0.05 < u.min() and u.max() < 0.95
        def invisible(o, fr):
            if fr not in segs:
                segs[fr] = np.array(Image.open(f"{d}/segmentations-{fr}.png")).squeeze()
            return int((segs[fr] == o + 1).sum()) < 10
        scene_cross = 0
        for a, b in [(0, 12), (0, 23), (6, 18), (11, 23)]:
            R = basis[b].T @ basis[a]
            turn = np.degrees(Rotation.from_matrix(R).magnitude())
            shift = np.linalg.norm(origin[b] - origin[a])
            if not (shift > 0.15 or turn > 3):
                stats["pairs_static_cam"] += 1
                continue
            stats["pairs_moving_cam"] += 1
            for A in static:
                for B in static:
                    if A == B or not vis(A, a) or not vis(B, b):
                        continue
                    cross = invisible(B, a) and invisible(A, b)
                    kind = "cross" if cross else ("covis" if vis(B, a) else "partial")
                    stats[f"AB_{kind}"] += 1
                    if cross:
                        scene_cross += 1
                    # egocentric view-a frame: x of B minus x of A in camera a
                    xa = basis[a].T @ (world[A, a] - origin[a]) if False else (world[A, a] - origin[a]) @ basis[a]
                    xb = (world[B, b] - origin[a]) @ basis[a]
                    gold_lr = np.sign(xb[0] - xa[0])
                    naive_lr = np.sign(uv[B, b, 0] - uv[A, a, 0])  # mixing views: what a 2D-only reader would do
                    margin_ok = abs(xb[0] - xa[0]) > 0.3
                    if margin_ok:
                        ego_div[(kind, "agree" if gold_lr == naive_lr else "diverge")] += 1
                    # cardinal frame via premise object C (static, any view): north := proj(C - A)
                    for C in static:
                        if C in (A, B):
                            continue
                        north = (world[C, 0] - world[A, 0])[:2]
                        v = (world[B, 0] - world[A, 0])[:2]
                        if np.linalg.norm(north) < 0.5 or np.linalg.norm(v) < 0.5:
                            continue
                        ang = np.degrees(np.arctan2(np.cross(north, v), north @ v))
                        # distance to nearest 45-degree 8-way sector boundary (sectors centered on 0,45,...)
                        card_margin.append(abs(((ang + 22.5) % 45) - 22.5) * -1 + 22.5)
                        break
        per_scene_cross.append(scene_cross)
print(dict(stats))
print({f"{k[0]}/{k[1]}": v for k, v in sorted(ego_div.items())})
cm = np.array(card_margin)
print("cardinal 8-way samples", len(cm), "frac margin>=10deg", round(float((cm >= 10).mean()), 3))
pc = np.array(per_scene_cross)
print("scenes with >=1 cross-view AB", int((pc > 0).sum()), "of", len(pc))
