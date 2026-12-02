"""Unit tests for Idea 7 reference-frame grounder geometry, prompt parity, and confound isolation."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from idea7_ref_frame_grounder.geometry_utils import (
    VGGT_SIZE,
    align_pose_and_scale_on_bg_correspondences,
    box_norm_to_mask,
    check_static_camera_from_rgb_and_bg,
    classify_failure_mode,
    compute_content_rect,
    fixed_x,
    lift_region_3d,
    project_to_so3,
    read_geometry,
    relative_pose_from_vggt,
    scale_evidence,
    unproject_depth_map,
    world_points_to_local_cams,
)
from idea7_ref_frame_grounder.prompts_and_scoring import (
    PILOT_DIR,
    build_prompt,
    load_pilot_records,
    make_blinded_inputs,
    summarize_evidence_vs_verified,
)


class TestReferenceFrameGrounder(unittest.TestCase):
    def test_pilot_24_verified_parity_and_blinding(self):
        records = load_pilot_records()
        self.assertEqual(len(records), 24)

        # Verify blinding strips every ground-truth / answer / verification field
        blinded = make_blinded_inputs(records)
        self.assertEqual(len(blinded), 24)
        for item in blinded:
            self.assertEqual(
                set(item.keys()),
                {"id", "target", "img1_bytes", "img2_bytes", "size1", "size2"},
            )
            self.assertGreater(len(item["img1_bytes"]), 100)

        # Verified evidence must achieve 24/24 deterministic paired accuracy and 0 failures
        ver_by_id = {r["id"]: {"object": r["object"], "camera": r["camera"]} for r in records}
        summary = summarize_evidence_vs_verified(records, ver_by_id)
        self.assertEqual(summary["deterministic_readout"]["all"]["paired"], 24)
        self.assertEqual(summary["deterministic_readout"]["disagreement"]["paired"], 12)
        self.assertEqual(summary["deterministic_readout"]["both/disagreement"]["paired"], 4)
        self.assertEqual(summary["failure_taxonomy"]["total_failed_pairs"], 0)

    def test_byte_for_byte_prompt_parity_with_reader(self):
        # Import Codex's reader read-only to confirm 100% byte-for-byte prompt identity
        reader_dir = PROJECT_ROOT / "idea7_ref_frame_reader"
        sys.path.insert(0, str(reader_dir))
        import reader as codex_reader  # type: ignore

        records = load_pilot_records()
        for r in records:
            for arm in ("images", "object", "camera", "both", "structured"):
                for frame in ("image", "scene"):
                    ours = build_prompt(r["target"], r["object"], r["camera"], arm, frame)
                    theirs = codex_reader.prompt(r, arm, frame)
                    self.assertEqual(ours, theirs, f"Prompt mismatch on {r['id']} {arm} {frame}")

    def test_motivating_camera_pan_right_past_stationary_chair(self):
        # Camera 1 at origin looking +Z. Stationary chair at X1 = [0.0, 0.0, 5.0] (center of View 1).
        # Camera 2 pans RIGHT by +15 deg around +Y (OpenCV: +X right, +Y down, +Z forward).
        # A fixed point p1 transforms to Camera 2 as p2 = R_21 @ p1 + t_21.
        # Turning camera RIGHT (+yaw) rotates world points LEFT in Camera 2:
        #   d2_in_cam1 = [sin(theta), 0, cos(theta)] => R_21 = [[cos, 0, -sin], [0, 1, 0], [sin, 0, cos]]
        theta = math.radians(15.0)
        R_21 = np.array(
            [
                [math.cos(theta), 0.0, -math.sin(theta)],
                [0.0, 1.0, 0.0],
                [math.sin(theta), 0.0, math.cos(theta)],
            ],
            dtype=np.float64,
        )
        t_21 = np.zeros(3, dtype=np.float64)
        p1 = np.array([0.0, 0.0, 5.0], dtype=np.float64)
        p2 = R_21 @ p1 + t_21  # x2_cam2 = -5 * sin(15 deg) < 0 (shifted LEFT in image 2!)

        focal_norm = 1.0
        u1 = 0.5 + focal_norm * (p1[0] / p1[2])
        u2 = 0.5 + focal_norm * (p2[0] / p2[2])
        self.assertLess(u2 - u1, -0.20)  # Shifted strongly LEFT in image space

        ans = read_geometry(
            {"uv": [[u1, 0.5], [u2, 0.5]], "xyz_camera": [p1.tolist(), p2.tolist()]},
            {"R_21": R_21.tolist(), "t_21": t_21.tolist()},
        )
        self.assertEqual(ans, {"image": "left", "scene": "still"})

    def test_both_moving_opposite_direction(self):
        # Object moves LEFT in fixed scene (x1 = 0.0 -> x1_t2 = -0.30 at z = 6.0),
        # while camera pans LEFT by 10 deg (so static scene shifts RIGHT in image 2 faster than object moves left!).
        theta = math.radians(-10.0)  # camera pans left
        R_21 = np.array(
            [
                [math.cos(theta), 0.0, -math.sin(theta)],
                [0.0, 1.0, 0.0],
                [math.sin(theta), 0.0, math.cos(theta)],
            ],
            dtype=np.float64,
        )
        t_21 = np.zeros(3, dtype=np.float64)
        p1_scene = np.array([0.0, 0.0, 6.0])
        p2_scene = np.array([-0.30, 0.0, 6.0])  # moved LEFT in scene by -0.30
        p2_cam2 = R_21 @ p2_scene + t_21

        u1 = 0.5 + 1.0 * (p1_scene[0] / p1_scene[2])
        u2 = 0.5 + 1.0 * (p2_cam2[0] / p2_cam2[2])
        ans = read_geometry(
            {"uv": [[u1, 0.5], [u2, 0.5]], "xyz_camera": [p1_scene.tolist(), p2_cam2.tolist()]},
            {"R_21": R_21.tolist(), "t_21": t_21.tolist()},
        )
        self.assertEqual(ans, {"image": "right", "scene": "left"})

    def test_boundary_depth_bleed_cured_by_eroded_silhouette_median(self):
        # Stationary foreground object at Z = 4.0 inside a 60x60 silhouette in View 1 & View 2,
        # surrounded by background wall at Z = 9.0. Camera pans right by 12 deg.
        H = W = 128
        f = 128.0
        K = np.array([[f, 0.0, W / 2.0], [0.0, f, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        rect = compute_content_rect(W, H, grid_size=H)

        theta = math.radians(12.0)
        R_21 = project_to_so3(
            np.array(
                [
                    [math.cos(theta), 0.0, -math.sin(theta)],
                    [0.0, 1.0, 0.0],
                    [math.sin(theta), 0.0, math.cos(theta)],
                ]
            )
        )
        t_21 = np.array([0.4, 0.0, -0.2], dtype=np.float64)

        # True 3D object center in Cam 1 is [0.0, 0.0, 4.0]
        p1_true = np.array([0.0, 0.0, 4.0])
        p2_true = R_21 @ p1_true + t_21

        # Build synthetic depth maps with object silhouette (radius 14 px) at true Z, background at Z=9.0
        depth1 = np.full((H, W), 9.0, dtype=np.float64)
        depth2 = np.full((H, W), 9.0, dtype=np.float64)
        yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")

        cx1, cy1 = W / 2.0, H / 2.0
        sil1 = (xx - cx1) ** 2 + (yy - cy1) ** 2 <= 14**2
        depth1[sil1] = p1_true[2]

        proj2 = K @ p2_true
        cx2, cy2 = proj2[0] / proj2[2], proj2[1] / proj2[2]
        sil2 = (xx - cx2) ** 2 + (yy - cy2) ** 2 <= 14**2
        depth2[sil2] = p2_true[2]

        xyz1 = unproject_depth_map(depth1, K)
        xyz2 = unproject_depth_map(depth2, K)
        conf = np.ones((H, W), dtype=np.float64)

        # Asymmetric bbox in View 2 (slightly loose box spilling onto Z=9 background)
        loose_box1 = [(cx1 - 16) / W, (cy1 - 16) / H, (cx1 + 16) / W, (cy1 + 16) / H]
        loose_box2 = [(cx2 - 14) / W, (cy2 - 16) / H, (cx2 + 24) / W, (cy2 + 20) / H]
        m_box1 = box_norm_to_mask(loose_box1, rect, grid_size=H, inner_fraction=1.0)
        m_box2 = box_norm_to_mask(loose_box2, rect, grid_size=H, inner_fraction=1.0)

        # Naive box mean suffers severe depth lever-arm bleed -> false scene motion!
        p1_mean, _ = lift_region_3d(xyz1, conf, m_box1, rect, reducer="mean", erode_px=0)
        p2_mean, _ = lift_region_3d(xyz2, conf, m_box2, rect, reducer="mean", erode_px=0)
        x1_bad, x2_bad = fixed_x(
            {"uv": [[0.5, 0.5], [0.4, 0.5]], "xyz_camera": [p1_mean.tolist(), p2_mean.tolist()]},
            {"R_21": R_21.tolist(), "t_21": t_21.tolist()},
        )
        self.assertGreater(abs(x2_bad - x1_bad), 0.15)  # Hallucinates > 0.15 scene motion!

        # Eroded silhouette + upper_conf_median eliminates boundary bleed -> exact "still"!
        p1_clean, _ = lift_region_3d(xyz1, conf, sil1, rect, reducer="upper_conf_median", erode_px=2)
        p2_clean, _ = lift_region_3d(xyz2, conf, sil2, rect, reducer="upper_conf_median", erode_px=2)
        ans_clean = read_geometry(
            {"uv": [[cx1 / W, cy1 / H], [cx2 / W, cy2 / H]], "xyz_camera": [p1_clean.tolist(), p2_clean.tolist()]},
            {"R_21": R_21.tolist(), "t_21": t_21.tolist()},
        )
        self.assertEqual(ans_clean, {"image": "left", "scene": "still"})

    def test_vggt_world_to_local_and_scale_equivariance(self):
        rng = np.random.default_rng(42)
        R1 = project_to_so3(rng.normal(size=(3, 3)))
        t1 = rng.normal(size=3)
        R2 = project_to_so3(rng.normal(size=(3, 3)))
        t2 = rng.normal(size=3)
        ext = np.zeros((2, 3, 4), dtype=np.float64)
        ext[0, :, :3], ext[0, :, 3] = R1, t1
        ext[1, :, :3], ext[1, :, 3] = R2, t2

        R_21, t_21 = relative_pose_from_vggt(ext)
        # Fixed world point X_w must have zero scene shift after world_points_to_local_cams + fixed_x
        X_w = np.array([1.2, -0.7, 5.5])
        wp = np.broadcast_to(X_w, (2, 4, 4, 3)).copy()
        local_cams = world_points_to_local_cams(wp, ext)
        p1 = local_cams[0, 0, 0]
        p2 = local_cams[1, 0, 0]

        obj = {"uv": [[0.5, 0.5], [0.4, 0.5]], "xyz_camera": [p1.tolist(), p2.tolist()]}
        cam = {"R_21": R_21.tolist(), "t_21": t_21.tolist()}
        x1, x2 = fixed_x(obj, cam)
        self.assertAlmostEqual(x1, x2, places=9)

        # Scaling both obj and cam by s=7.0 keeps fixed_x difference 0
        s_obj, s_cam = scale_evidence(obj, cam, 7.0)
        sx1, sx2 = fixed_x(s_obj, s_cam)
        self.assertAlmostEqual(sx1, sx2, places=8)

    def test_static_camera_detector_ignores_moving_object(self):
        rng = np.random.default_rng(7)
        bg = rng.integers(30, 220, size=(128, 128, 3), dtype=np.uint8)
        im1 = bg.copy()
        im2 = bg.copy()
        # Moving object occupies 25x25 patch in different locations in im1 and im2
        im1[20:45, 20:45] = 250
        im2[20:45, 70:95] = 250
        is_static, q_diff = check_static_camera_from_rgb_and_bg(im1, im2)
        self.assertTrue(is_static)
        self.assertEqual(q_diff, 0.0)

    def test_ransac_bg_alignment_cures_head_scale_drift_and_moving_outliers(self):
        rng = np.random.default_rng(123)
        # 300 static background 3D points + 80 moving distractor outliers
        P1_static = np.column_stack(
            [rng.uniform(-2.5, 2.5, 300), rng.uniform(-2.0, 2.0, 300), rng.uniform(4.0, 9.0, 300)]
        )
        theta = math.radians(10.0)
        R_true = project_to_so3(
            np.array([[math.cos(theta), 0.0, -math.sin(theta)], [0.0, 1.0, 0.0], [math.sin(theta), 0.0, math.cos(theta)]])
        )
        t_true = np.array([0.85, -0.20, -0.45])
        alpha_true = 1.08  # View 2 depth_head is 8% deeper than View 1

        P2_static = alpha_true * (P1_static @ R_true.T + t_true[None, :]) + rng.normal(0.0, 0.008, size=P1_static.shape)
        P1_mov = np.column_stack([rng.uniform(-1.0, 1.0, 80), rng.uniform(-1.0, 1.0, 80), rng.uniform(5.0, 7.0, 80)])
        P2_mov = alpha_true * ((P1_mov + np.array([1.2, -0.5, 0.4])) @ R_true.T + t_true[None, :])

        P1_all = np.vstack([P1_static, P1_mov])
        P2_all = np.vstack([P2_static, P2_mov])

        # Suppose raw VGGT camera_head had 7 deg rotation bias and 20% translation mismatch
        phi = math.radians(17.0)
        R_bad = project_to_so3(
            np.array([[math.cos(phi), 0.0, -math.sin(phi)], [0.0, 1.0, 0.0], [math.sin(phi), 0.0, math.cos(phi)]])
        )
        t_bad = t_true * 1.25

        # Stationary target object in scene
        obj_p1 = np.array([0.3, 0.4, 6.0])
        obj_p2_raw = alpha_true * (R_true @ obj_p1 + t_true)

        # Raw VGGT head falsely predicts scene motion on stationary object!
        bad_ans = read_geometry(
            {"uv": [[0.55, 0.5], [0.42, 0.5]], "xyz_camera": [obj_p1.tolist(), obj_p2_raw.tolist()]},
            {"R_21": R_bad.tolist(), "t_21": t_bad.tolist()},
        )
        self.assertNotEqual(bad_ans["scene"], "still")

        # Self-consistent RANSAC background alignment recovers exact "still"!
        R_est, t_est, alpha_est, meta = align_pose_and_scale_on_bg_correspondences(P1_all, P2_all, R_bad, t_bad)
        obj_p2_corr = obj_p2_raw / alpha_est
        good_ans = read_geometry(
            {"uv": [[0.55, 0.5], [0.42, 0.5]], "xyz_camera": [obj_p1.tolist(), obj_p2_corr.tolist()]},
            {"R_21": R_est.tolist(), "t_21": t_est.tolist()},
        )
        self.assertEqual(good_ans, {"image": "left", "scene": "still"})
        self.assertGreater(meta["inlier_frac"], 0.70)


if __name__ == "__main__":
    unittest.main()
