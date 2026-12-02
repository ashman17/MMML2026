"""N=2 pose text must equal idea6's format_vggt_heuristic_hint byte for byte; geometry helpers sanity."""
import math, random, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent)]
import mv_common as M
from idea6_geoground_vggt.labels import format_vggt_heuristic_hint

def rot_y(deg):
    a = math.radians(deg); return np.array([[math.cos(a),0,math.sin(a)],[0,1,0],[-math.sin(a),0,math.cos(a)]])

def test_two_view_identical():
    rng = np.random.default_rng(0)
    for _ in range(50):
        R = rot_y(rng.uniform(-90, 90)); t = rng.normal(size=3)
        assert M.format_pose_text([np.eye(3), R], [np.zeros(3), t]) == format_vggt_heuristic_hint(R, t)

def test_chain_rotation():
    # camera k turned right by 30*k degrees (world->cam rotation is R^T of camera yaw)
    Rs = [rot_y(-30*k) for k in range(4)]; ts = [np.zeros(3)]*4
    s = M.pose_summary(*M.rel(Rs, ts, 1, 3))
    assert abs(s["yaw_deg"] - 60) < 1e-6, s

def test_obj_quadrant():
    Rs = [np.eye(3), rot_y(-90)]; ts = [np.zeros(3), np.zeros(3)]
    x, _, z = M.to_cam(Rs, ts, 1, [0, 0, 2.0])   # object ahead of cam1; cam2 turned right 90 -> object on its left
    assert x < 0 and abs(z) < 1e-9

if __name__ == "__main__":
    for f in [test_two_view_identical, test_chain_rotation, test_obj_quadrant]:
        f(); print("ok", f.__name__)

def test_parser_matches_idea6():
    from idea6_geoground_vggt.mmsi_eval_utils import parse_answer_letter as P6
    for t in ["``B``", "`C`", "{D}", "A", "The answer is A", "A cat", "none", "", "``E`` B"]:
        assert M.parse_answer_letter(t) == P6(t), t
    print("ok parser")

if __name__ == "__main__":
    test_parser_matches_idea6()
