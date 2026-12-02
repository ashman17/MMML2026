"""Gate G0 (integrity) on the frozen Hypersim cohort. CPU only.

(a) deterministic readout from GT evidence in camera-1 OpenCV coordinates == gold, for every item
(b) >= 50% of test cross-view items are divergent (identity-pose shortcut != gold)
(c) every item is from Hypersim (not an MMSI-Bench source); calib/test scenes disjoint
(d) image hashes match the manifest
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cohort"))
import frames as F  # noqa: E402

ITEMS = [json.loads(l) for l in (ROOT / "cohort/items.jsonl").read_text().splitlines() if l.strip()]
MMSI_SOURCES = {"scannet", "matterport3d", "nuscenes", "waymo", "agibot-world", "dtu", "davis 2017", "ego4d"}


def gt_readout(it):
    ev = it["gt_evidence"]
    X = {k: np.array(v) for k, v in ev["X"].items()}
    up = np.array(ev["up"])
    R21 = np.array(ev["R_21"])
    k = it["spec"]["ego_view"] or 1
    fwd = np.array([0.0, 0.0, 1.0]) if k == 1 else R21.T @ np.array([0.0, 0.0, 1.0])
    return F.readout(it["frame_type"], X["A"], X["B"], X.get("C"), fwd, up, list(it["options"].values()))


def test_a_gt_readout_exact():
    bad = [it["id"] for it in ITEMS if gt_readout(it) != it["gold"]]
    assert not bad, bad


def test_b_divergence_balance():
    cross = [it for it in ITEMS if it["split"] == "test" and it["stratum"] == "cross"]
    assert cross and sum(it["divergent"] for it in cross) / len(cross) >= 0.5


def test_c_sources_and_split():
    assert all(it["source"]["dataset"].lower() not in MMSI_SOURCES and it["source"]["dataset"] == "Hypersim" for it in ITEMS)
    cal = {it["source"]["scene"] for it in ITEMS if it["split"] == "calib"}
    tst = {it["source"]["scene"] for it in ITEMS if it["split"] == "test"}
    assert not (cal & tst)


def test_d_hashes():
    for it in ITEMS:
        for v in it["views"]:
            assert hashlib.sha256((ROOT / "cohort" / v["image"]).read_bytes()).hexdigest() == v["sha256"]


def test_gold_letter_consistent():
    for it in ITEMS:
        assert it["options"][it["gold_letter"]] == it["gold"]
