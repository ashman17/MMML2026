"""Fit the identity-check parameters on SPENT dev cohorts only (PLAN_identity.md) and lock them.

  python fit_identity.py            -> prints grid, writes lock.json["identity"] (refuses if already locked)
  python fit_identity.py --dry      -> prints grid only
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "cohort"))
import analyze as A  # noqa: E402
import identity as ID  # noqa: E402

DEV_RUNS = [("results/run_full_20261129_233145", "cohort", ("calib", "test")),
            ("results/run_full_cohort_v2_v2_20261130_004330", "cohort_v2", ("test",))]
VGGT_DEV = "results/run_vggt_only_20261130_012227"
D_GRID, OCC_GRID, T_GRID = [0.10, 0.15, 0.25], [0.05, 0.10, 0.20], [-2.0, 0.0, 2.0, 4.0]


def dev_rows(d_rel, occ_tol):
    V = pickle.loads((HERE / VGGT_DEV / "evidence.pkl").read_bytes())["vggt"]
    A.SELECTOR = ID.make_selector(d_rel, occ_tol)
    rows = []
    for run, cohort, splits in DEV_RUNS:
        ev, items, paras = A.load(HERE / run, cohort)
        for iid, g in ev["ground"].items():
            g.setdefault("vggt", V[iid])
        for sp in splits:
            rows += A.build_rows(ev, items, paras, sp, "dp")
    A.SELECTOR = A.select_object
    return rows


def acc_id(r, t):
    p = r["pred"]
    return p["abstain"] is None and p["s1"] is not None and p["s1"] >= t


def main(dry: bool):
    best, table = None, []
    cache = {}
    for d in D_GRID:
        for o in OCC_GRID:
            rows = dev_rows(d, o)
            cache[(d, o)] = rows
            cr = [r for r in rows if r["stratum"] == "cross"]
            k = sum(r["pred"]["letter"] == r["gold"] for r in cr)
            table.append((d, o, k, len(cr), sum(r["pred"]["letter"] == r["gold"] for r in rows), len(rows)))
            key = (k, -abs(d - 0.15), -abs(o - 0.10))
            if best is None or key > best[0]:
                best = (key, d, o)
    for t in table:
        print(f"d_rel={t[0]:.2f} occ_tol={t[1]:.2f}  dev cross {t[2]}/{t[3]}  dev all {t[4]}/{t[5]}")
    _, d, o = best
    rows = cache[(d, o)]
    n = len(rows)
    gbest = None
    for t in T_GRID:
        a = [r for r in rows if acc_id(r, t)]
        cov = len(a) / n
        if cov < 0.5 or not a:
            continue
        accv = sum(r["pred"]["letter"] == r["gold"] for r in a) / len(a)
        print(f"  t_id={t:+.0f}: coverage {len(a)}/{n}  accepted acc {accv:.3f}")
        if gbest is None or (accv, cov) > gbest[0]:
            gbest = ((accv, cov), t)
    lock_entry = {"d_rel": d, "occ_tol": o, "t_id": gbest[1], "dev_accepted_acc": round(gbest[0][0], 3),
                  "dev_coverage": round(gbest[0][1], 3), "dev_items": n, "tau_lo": ID.TAU_LO,
                  "dev_runs": [r for r, _, _ in DEV_RUNS], "vggt_dev": VGGT_DEV}
    print("selected:", lock_entry)
    if dry:
        return
    lock = json.loads((HERE / "lock.json").read_text())
    if "identity" in lock:
        raise SystemExit("identity already locked")
    import datetime, hashlib
    lock_entry["identity_py_sha256"] = hashlib.sha256((HERE / "identity.py").read_bytes()).hexdigest()
    lock_entry["locked_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    lock["identity"] = lock_entry
    (HERE / "lock.json").write_text(json.dumps(lock, indent=1))
    print("locked")


if __name__ == "__main__":
    main("--dry" in sys.argv)
