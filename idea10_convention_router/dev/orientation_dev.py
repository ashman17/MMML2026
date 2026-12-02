"""Dev check of orientation.py on the 26 objects with a hand-verified GT front (cached evidence, $0 for the geometric part).
For each object: selected candidate (locked identity selector) -> lifted points -> flat test -> flat facing (if flat).
Reports angular error vs GT. GT facing is in GT camera-1 coords and the estimate in VGGT camera-1 coords: both frames
are camera-1 OpenCV and VGGT has no scale or rotation ambiguity w.r.t. camera 1, so angles are comparable.
The VLM route needs a GPU crop call (dev/orientation_vlm_payload.jsonl is written for it)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P1 = HERE.parent
sys.path[:0] = [str(P1), str(HERE)]
import pipeline_v3 as P  # noqa: E402
import orientation as O  # noqa: E402
import frames_v3 as F  # noqa: E402
from frames_ceiling import load_evidence  # noqa: E402
import analyze as A8  # noqa: E402


def ang(a, b, up):
    a, b = F.unit(F.ground(a, up)), F.unit(F.ground(b, up))
    return math.degrees(math.acos(float(np.clip(a @ b, -1, 1))))


def main():
    ev = load_evidence()
    fgt = json.loads((HERE / "facing_gt.json").read_text())
    rows = []
    for k, v in fgt.items():
        if v["facing_cv1"] is None:
            continue
        coh, iid = k.split(":")
        g = ev[coh][iid]
        pos, info = P.SELECT(P.locked_cands(g["cands"].get("C", [])), "dp", g)
        rng = np.random.default_rng(0)
        cloud = np.concatenate([g["clouds"][1]["dp"], g["clouds"][2]["dp"]], 0).astype(float)
        up, _ = A8.fit_up(cloud, rng)
        row = {"key": k, "object": v["object"], "selected": pos is not None}
        if pos is not None:
            pts = np.concatenate(info["pts"], 0)
            view = info["views"][0]
            R21, t21 = np.asarray(g["pose"]["R21"]), np.asarray(g["pose"]["t21"])
            cc = np.zeros(3) if view == 1 else -R21.T @ t21
            flat = O.is_flat(pts, up)
            _, _, e1, e2 = O.horizontal_pca(pts, up)
            row.update(flat=bool(flat), ratio=round(e2 / max(e1, 1e-9), 3), view=view)
            if flat:
                est = O.flat_facing(pts, up, cc)
                row["err_deg"] = round(ang(est, np.asarray(v["facing_cv1"]), up), 1)
            # the oracle-mask variant (GT mask lift) for reference
            o = g["oracle"].get("C")
            if o is not None:
                po = np.asarray(o["pts_dp"], float)
                ov = o["view"]
                cco = np.zeros(3) if ov == 1 else -R21.T @ t21
                row["oracle_flat"] = bool(O.is_flat(po, up))
                if row["oracle_flat"]:
                    row["oracle_err_deg"] = round(ang(O.flat_facing(po, up, cco), np.asarray(v["facing_cv1"]), up), 1)
        rows.append(row)
    (P1 / "results/dev_orientation_flat.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r)
    fl = [r for r in rows if r.get("flat")]
    print(f"flat route used on {len(fl)}/{len(rows)}; err<=30deg: {sum(r['err_deg'] <= 30 for r in fl)}/{len(fl)}")


if __name__ == "__main__":
    main()
