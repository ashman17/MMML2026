"""Addendum A3 ambiguity check for camera-frame obj-obj items (ego, mv_ego).

Gold "nearer/farther" is defined by depth along camera k's ground-plane forward axis. A reader may instead compare
straight-line distances from camera k. An item is kept only if the distance reading agrees with gold, in both 3-D and
ground-plane distance (box centres), with a gap >= 0.3 m (the distance rule of PLAN.md).

  python -I tools/ego_dist_check.py data/queue_dev.jsonl audit/ego_dist_dev.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recompute import AKs, HS, right_of, v2  # noqa: E402
import math  # noqa: E402


def f2(f):
    f = v2(f)
    return f / np.linalg.norm(f)


def main(q, out):
    items = [json.loads(l) for l in Path(q).read_text().splitlines()]
    scenes, rows, drop = {}, [], []
    for it in items:
        if not it["subtype"].endswith("ego"):
            continue
        sid = it["scene"]
        if sid not in scenes:
            scenes[sid] = HS(sid[3:]) if it["source"] == "hypersim" else AKs(sid[3:])
        S = scenes[sid]
        c, f = S.cam(it["frame_keys"][it["params"]["k"] - 1])
        A, B = S.center(it["roles"]["A"]), S.center(it["roles"]["B"])
        d3 = float(np.linalg.norm(B - c) - np.linalg.norm(A - c))
        dg = float(np.linalg.norm((B - c)[:2]) - np.linalg.norm((A - c)[:2]))
        want_farther = it["gold"].endswith("farther")
        ok_d = all((d > 0) == want_farther and abs(d) >= 0.3 for d in (d3, dg))
        # A3b: image-angle reading of left/right (bearing of B vs A from camera k, both in front of the camera)
        fa, fb = float(v2(A - c) @ f2(f)), float(v2(B - c) @ f2(f))
        da = math.degrees(math.atan2(float(v2(A - c) @ right_of(f2(f))), fa))
        db = math.degrees(math.atan2(float(v2(B - c) @ right_of(f2(f))), fb))
        want_right = it["gold"].startswith("right")
        ok_a = fa > 0 and fb > 0 and ((db - da) > 0) == want_right and abs(db - da) >= 10.0
        ok = ok_d and ok_a
        rows.append({"qid": it["qid"], "gold": it["gold"], "dist_diff_3d": round(d3, 3), "dist_diff_ground": round(dg, 3),
                     "pass_distance_reading": ok_d, "bearing_A_deg": round(da, 1), "bearing_B_deg": round(db, 1),
                     "pass_angle_reading": ok_a, "pass": ok})
        if not ok:
            drop.append(it["qid"])
    Path(out).write_text(json.dumps({"rows": rows, "drop": drop}, indent=1))
    print(f"ego items {len(rows)}, drop {len(drop)}: {drop}")


if __name__ == "__main__":
    main(*sys.argv[1:])
