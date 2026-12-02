"""Deterministic two-view 3D lifting, frame alignment, scale calibration, and failure taxonomy.

Follows the exact shared coordinate contract in `idea7_ref_frame_pilot/README.md` and
`idea7_ref_frame_reader/reader.py`:
  - `scene_frame == "fixed_view1_opencv"` (+x right, +y down, +z forward in View 1's camera).
  - `object.uv[i]` in [0, 1]^2 (+u right, +v down in original unpadded image coordinates).
  - `object.xyz_camera[i]` in View i's own OpenCV camera axes (+x right, +y down, +z forward).
  - `camera.R_21` (3x3 proper rotation) and `camera.t_21` (3-vector) transform any fixed scene
    point from View 1's camera frame to View 2's camera frame:
        p2 = R_21 @ p1 + t_21
    so lifting View 2's point back into the fixed View 1 scene frame is:
        p2_in_scene = R_21.T @ (p2 - t_21)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

IMAGE_EPS = 0.02
SCENE_EPS = 0.05
VGGT_SIZE = 518


def direction(delta: float, eps: float) -> str:
    """Exact 3-way horizontal displacement threshold matching `idea7_ref_frame_reader/reader.py`."""
    if abs(float(delta)) <= eps:
        return "still"
    return "right" if float(delta) > 0.0 else "left"


def fixed_x(obj: dict[str, Any], camera: dict[str, Any]) -> list[float]:
    """Exact horizontal scene-frame positions [x1, x2] in View 1's fixed OpenCV camera axes."""
    p1, p2 = np.asarray(obj["xyz_camera"], dtype=np.float64)
    rot = np.asarray(camera["R_21"], dtype=np.float64)
    t21 = np.asarray(camera["t_21"], dtype=np.float64)
    p2_scene = rot.T @ (p2 - t21)
    return [float(p1[0]), float(p2_scene[0])]


def fixed_xyz(obj: dict[str, Any], camera: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Full 3D positions (p1_scene, p2_scene) in View 1's fixed OpenCV camera axes."""
    p1, p2 = np.asarray(obj["xyz_camera"], dtype=np.float64)
    rot = np.asarray(camera["R_21"], dtype=np.float64)
    t21 = np.asarray(camera["t_21"], dtype=np.float64)
    return p1.copy(), rot.T @ (p2 - t21)


def read_geometry(
    obj: dict[str, Any],
    camera: dict[str, Any],
    image_eps: float = IMAGE_EPS,
    scene_eps: float = SCENE_EPS,
) -> dict[str, str]:
    """Exact deterministic readout matching `idea7_ref_frame_reader/reader.py`."""
    x1, x2 = fixed_x(obj, camera)
    u1, u2 = obj["uv"]
    return {
        "image": direction(float(u2[0]) - float(u1[0]), image_eps),
        "scene": direction(float(x2) - float(x1), scene_eps),
    }


def project_to_so3(mat: np.ndarray) -> np.ndarray:
    """Project a near-orthogonal 3x3 matrix onto exact SO(3) (det=+1, R.T @ R = I)."""
    m = np.asarray(mat, dtype=np.float64).reshape(3, 3)
    u, _, vt = np.linalg.svd(m)
    d = float(np.linalg.det(u @ vt))
    s = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    return u @ s @ vt


def rotation_angle_deg(R_a: np.ndarray, R_b: np.ndarray | None = None) -> float:
    """Geodesic angle on SO(3) in degrees between R_a and R_b (or between R_a and I if R_b is None)."""
    Ra = np.asarray(R_a, dtype=np.float64).reshape(3, 3)
    M = Ra if R_b is None else Ra @ np.asarray(R_b, dtype=np.float64).reshape(3, 3).T
    cos_theta = np.clip((float(np.trace(M)) - 1.0) * 0.5, -1.0, 1.0)
    return float(math.degrees(math.acos(cos_theta)))


def compute_content_rect(width: int, height: int, grid_size: int = VGGT_SIZE) -> np.ndarray:
    """Content rectangle [x0, y0, x1, y1] in square-padded `grid_size x grid_size` coordinates."""
    side = float(max(width, height))
    left = (side - width) * 0.5
    top = (side - height) * 0.5
    scale = float(grid_size) / side
    return np.array([left * scale, top * scale, (left + width) * scale, (top + height) * scale], dtype=np.float64)


def uv_to_grid_xy(uv: list[float] | np.ndarray, rect: np.ndarray) -> tuple[float, float]:
    """Map normalized [0, 1]^2 original-image (u, v) to square-padded grid pixel coordinates."""
    x0, y0, x1, y1 = [float(v) for v in rect]
    u, v = float(uv[0]), float(uv[1])
    return x0 + u * (x1 - x0), y0 + v * (y1 - y0)


def grid_xy_to_uv(gx: float, gy: float, rect: np.ndarray) -> list[float]:
    """Map square-padded grid pixel coordinates (gx, gy) back to normalized [0, 1]^2 original-image (u, v)."""
    x0, y0, x1, y1 = [float(v) for v in rect]
    u = (float(gx) - x0) / max(x1 - x0, 1e-8)
    v = (float(gy) - y0) / max(y1 - y0, 1e-8)
    return [float(np.clip(u, 0.0, 1.0)), float(np.clip(v, 0.0, 1.0))]


def relative_pose_from_vggt(extrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert VGGT 2-view extrinsics (2, 3, 4) into relative (R_21, t_21) with View 1 as scene origin.

    VGGT extrinsic E_i = [R_i | t_i] maps VGGT world coordinates X_w to View i camera coordinates:
        p_i = R_i @ X_w + t_i
    Eliminating X_w = R_1.T @ (p_1 - t_1) gives:
        p_2 = (R_2 @ R_1.T) @ p_1 + (t_2 - (R_2 @ R_1.T) @ t_1)
    """
    ext = np.asarray(extrinsics, dtype=np.float64).reshape(2, 3, 4)
    R1 = project_to_so3(ext[0, :, :3])
    t1 = ext[0, :, 3]
    R2_raw = project_to_so3(ext[1, :, :3])
    t2_raw = ext[1, :, 3]
    R_21 = project_to_so3(R2_raw @ R1.T)
    t_21 = t2_raw - R_21 @ t1
    return R_21, t_21


def unproject_depth_map(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Unproject a single-view (H, W) depth map with intrinsics K (3, 3) into local OpenCV camera XYZ (H, W, 3)."""
    d = np.asarray(depth, dtype=np.float64)
    H, W = d.shape
    K_inv_T = np.linalg.inv(np.asarray(K, dtype=np.float64).reshape(3, 3)).T
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    homog = np.stack([xx, yy, np.ones_like(xx)], axis=-1)
    rays = homog @ K_inv_T
    return rays * d[..., None]


def world_points_to_local_cams(world_pts: np.ndarray, extrinsics: np.ndarray) -> np.ndarray:
    """Transform VGGT `world_points` (2, H, W, 3) into each view's own local OpenCV camera axes (2, H, W, 3)."""
    wp = np.asarray(world_pts, dtype=np.float64)
    ext = np.asarray(extrinsics, dtype=np.float64).reshape(2, 3, 4)
    out = np.empty_like(wp)
    for i in range(2):
        Ri = project_to_so3(ext[i, :, :3])
        ti = ext[i, :, 3]
        out[i] = wp[i] @ Ri.T + ti
    return out


def erode_binary_mask(mask: np.ndarray, radius_px: int = 3, min_keep_pixels: int = 16) -> np.ndarray:
    """Pure-NumPy morphological erosion to strip boundary depth-bleed pixels while preserving small objects."""
    m = np.asarray(mask, dtype=bool)
    if radius_px <= 0 or int(m.sum()) <= min_keep_pixels * 2:
        return m
    H, W = m.shape
    eroded = m.copy()
    for _ in range(radius_px):
        if int(eroded.sum()) <= min_keep_pixels:
            break
        padded = np.pad(eroded, 1, mode="constant", constant_values=False)
        nxt = (
            padded[1:-1, 1:-1]
            & padded[:-2, 1:-1]
            & padded[2:, 1:-1]
            & padded[1:-1, :-2]
            & padded[1:-1, 2:]
        )
        if int(nxt.sum()) < min_keep_pixels:
            break
        eroded = nxt
    return eroded


def box_norm_to_mask(
    box_norm: list[float] | np.ndarray,
    rect: np.ndarray,
    grid_size: int = VGGT_SIZE,
    inner_fraction: float = 1.0,
) -> np.ndarray:
    """Convert normalized [u0, v0, u1, v1] in [0, 1] original image coords to a boolean grid mask."""
    u0, v0, u1, v1 = [float(x) for x in box_norm]
    cu, cv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    hu, hv = 0.5 * (u1 - u0) * inner_fraction, 0.5 * (v1 - v0) * inner_fraction
    gx0, gy0 = uv_to_grid_xy([max(0.0, cu - hu), max(0.0, cv - hv)], rect)
    gx1, gy1 = uv_to_grid_xy([min(1.0, cu + hu), min(1.0, cv + hv)], rect)

    ix0 = max(0, min(grid_size - 1, int(math.floor(gx0))))
    ix1 = max(ix0 + 1, min(grid_size, int(math.ceil(gx1))))
    iy0 = max(0, min(grid_size - 1, int(math.floor(gy0))))
    iy1 = max(iy0 + 1, min(grid_size, int(math.ceil(gy1))))

    mask = np.zeros((grid_size, grid_size), dtype=bool)
    mask[iy0:iy1, ix0:ix1] = True
    return mask


def mask_centroid_uv(mask: np.ndarray, rect: np.ndarray) -> list[float] | None:
    """Compute normalized [u, v] centroid in original image coordinates from a grid-space binary mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    gx = float(xs.mean()) + 0.5
    gy = float(ys.mean()) + 0.5
    return grid_xy_to_uv(gx, gy, rect)


def lift_region_3d(
    xyz_cam_map: np.ndarray,
    conf_map: np.ndarray,
    region_mask: np.ndarray,
    rect: np.ndarray,
    reducer: str = "upper_conf_median",
    erode_px: int = 0,
    min_points: int = 8,
) -> tuple[np.ndarray | None, dict[str, float]]:
    """Pool local-camera 3D coordinates (H, W, 3) inside `region_mask` with boundary/confidence filtering."""
    H, W, _ = xyz_cam_map.shape
    yy, xx = np.ogrid[:H, :W]
    x0, y0, x1, y1 = [float(v) for v in rect]
    in_content = (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
    valid = (
        in_content
        & np.isfinite(xyz_cam_map).all(axis=-1)
        & (xyz_cam_map[..., 2] > 1e-4)
        & np.isfinite(conf_map)
        & (conf_map > 0.0)
    )

    fg_raw = np.asarray(region_mask, dtype=bool) & valid
    if int(fg_raw.sum()) == 0:
        return None, {"n_pixels": 0, "depth_iqr_rel": float("nan"), "mean_conf": 0.0}

    z_all = xyz_cam_map[fg_raw, 2]
    q25, q75 = np.percentile(z_all, [25, 75])
    depth_iqr_rel = float((q75 - q25) / max(float(np.median(z_all)), 1e-6))

    fg = erode_binary_mask(fg_raw, radius_px=erode_px, min_keep_pixels=min_points) & valid
    if int(fg.sum()) < min_points:
        fg = fg_raw

    pts = xyz_cam_map[fg]
    cfs = conf_map[fg]

    if reducer == "mean":
        xyz = np.mean(pts, axis=0)
    elif reducer == "conf_weighted_mean":
        w = np.clip(cfs, 1e-4, 100.0)
        xyz = np.sum(pts * (w[:, None] / np.sum(w)), axis=0)
    elif reducer == "median":
        xyz = np.median(pts, axis=0)
    elif reducer == "upper_conf_median":
        med_c = float(np.median(cfs))
        keep = cfs >= med_c
        if int(keep.sum()) >= max(4, min_points // 2):
            pts = pts[keep]
            cfs = cfs[keep]
        # Also trim extreme background depth tail (> 80th percentile if bimodal boundary spill exists)
        if len(pts) >= 16:
            z_med = float(np.median(pts[:, 2]))
            # Foreground tabletop/room objects sit closer than occluded floor/wall behind their rim
            near_mask = pts[:, 2] <= z_med * 1.12
            if int(near_mask.sum()) >= 8:
                pts = pts[near_mask]
        xyz = np.median(pts, axis=0)
    else:
        raise ValueError(f"Unknown 3D reducer: {reducer}")

    return xyz.astype(np.float64), {
        "n_pixels": int(len(pts)),
        "depth_iqr_rel": round(depth_iqr_rel, 5),
        "mean_conf": round(float(np.mean(cfs)), 4),
    }


def scale_evidence(
    obj: dict[str, Any],
    camera: dict[str, Any],
    scale_factor: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Multiply `object.xyz_camera` and `camera.t_21` by positive `scale_factor` (leaves `uv` and `R_21` intact)."""
    s = float(scale_factor)
    assert s > 0.0 and math.isfinite(s), f"Invalid scale factor: {scale_factor}"
    scaled_obj = {
        "uv": [[float(c) for c in pt] for pt in obj["uv"]],
        "xyz_camera": [[float(c) * s for c in pt] for pt in obj["xyz_camera"]],
    }
    scaled_cam = {
        "R_21": [[float(c) for c in row] for row in camera["R_21"]],
        "t_21": [float(c) * s for c in camera["t_21"]],
    }
    return scaled_obj, scaled_cam


def check_static_camera_from_rgb_and_bg(
    rgb1: np.ndarray,
    rgb2: np.ndarray,
    fg_mask1: np.ndarray | None = None,
    fg_mask2: np.ndarray | None = None,
    pixel_diff_thresh: float = 2.0,
    static_quantile: float = 0.65,
) -> tuple[bool, float]:
    """Reference-free static-camera detector using background RGB quantile difference.

    In static-camera videos with moving foreground objects/shadows (e.g. MOVi-D, static DAVIS),
    >= 65% of the scene background is stationary (`|I2 - I1| ~ 0`), whereas any real camera pan
    or translation > 0.15 units / > 3 deg shifts textured background everywhere.
    """
    im1 = np.asarray(rgb1, dtype=np.float32)
    im2 = np.asarray(rgb2, dtype=np.float32)
    if im1.shape != im2.shape:
        return False, 999.0
    diff = np.mean(np.abs(im1 - im2), axis=-1)
    bg = np.ones(diff.shape, dtype=bool)
    if fg_mask1 is not None and fg_mask1.shape == diff.shape:
        bg &= ~np.asarray(fg_mask1, dtype=bool)
    if fg_mask2 is not None and fg_mask2.shape == diff.shape:
        bg &= ~np.asarray(fg_mask2, dtype=bool)
    vals = diff[bg] if int(bg.sum()) >= 64 else diff.reshape(-1)
    q_val = float(np.quantile(vals, static_quantile))
    return bool(q_val <= pixel_diff_thresh), round(q_val, 4)


def refine_pose_on_static_background(
    xyz_cam1: np.ndarray,
    xyz_cam2: np.ndarray,
    depth2: np.ndarray,
    K2: np.ndarray,
    conf1: np.ndarray,
    conf2: np.ndarray,
    R_21_init: np.ndarray,
    t_21_init: np.ndarray,
    fg_mask1: np.ndarray | None = None,
    fg_mask2: np.ndarray | None = None,
    rgb1: np.ndarray | None = None,
    rgb2: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Verify VGGT camera pose on static background and snap exact static cameras cleanly.

    1. If background pixels are stationary (quantile RGB diff <= 2.0/255), snaps (R_21=I, t_21=0)
       so moving foreground objects cannot induce spurious neural camera-pose drift.
    2. Otherwise computes cross-view background reprojection consistency in View 2 to audit
       camera-frame alignment quality without ground truth.
    """
    R_init = project_to_so3(R_21_init)
    t_init = np.asarray(t_21_init, dtype=np.float64).reshape(3)

    is_static_bg = False
    bg_rgb_q = float("nan")
    if rgb1 is not None and rgb2 is not None:
        is_static_bg, bg_rgb_q = check_static_camera_from_rgb_and_bg(rgb1, rgb2, fg_mask1, fg_mask2)

    if is_static_bg:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), {
            "static_camera_snapped": True,
            "bg_rgb_q65": bg_rgb_q,
            "reproj_inlier_frac": 1.0,
        }

    # Audit cross-view reprojection consistency on stride-8 background pixels
    H, W = depth2.shape
    bg1 = (conf1 > np.median(conf1)) & (xyz_cam1[..., 2] > 1e-4)
    if fg_mask1 is not None and fg_mask1.shape == (H, W):
        bg1 &= ~fg_mask1
    ys, xs = np.nonzero(bg1[::8, ::8])
    ys, xs = ys * 8, xs * 8
    if len(xs) < 16:
        return R_init, t_init, {
            "static_camera_snapped": False,
            "bg_rgb_q65": bg_rgb_q,
            "reproj_inlier_frac": 0.0,
        }

    pts1 = xyz_cam1[ys, xs]  # (M, 3)
    pts2_pred = pts1 @ R_init.T + t_init[None, :]
    in_front = pts2_pred[:, 2] > 1e-4
    pts2_pred = pts2_pred[in_front]
    if len(pts2_pred) < 16:
        return R_init, t_init, {
            "static_camera_snapped": False,
            "bg_rgb_q65": bg_rgb_q,
            "reproj_inlier_frac": 0.0,
        }

    proj = pts2_pred @ np.asarray(K2, dtype=np.float64).T
    uv = np.rint(proj[:, :2] / proj[:, 2:3]).astype(int)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    if int(inside.sum()) < 16:
        return R_init, t_init, {
            "static_camera_snapped": False,
            "bg_rgb_q65": bg_rgb_q,
            "reproj_inlier_frac": 0.0,
        }

    u, v = uv[inside, 0], uv[inside, 1]
    z_meas = depth2[v, u]
    z_pred = pts2_pred[inside, 2]
    rel_err = np.abs(z_pred - z_meas) / np.maximum(z_meas, 1e-6)
    inlier_frac = float(np.mean(rel_err <= 0.10))

    return R_init, t_init, {
        "static_camera_snapped": False,
        "bg_rgb_q65": bg_rgb_q,
        "reproj_inlier_frac": round(inlier_frac, 4),
    }


def kabsch_so3(P1: np.ndarray, P2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form Kabsch SE(3) solver minimizing sum ||P2 - (R @ P1 + t)||^2."""
    c1 = np.mean(P1, axis=0)
    c2 = np.mean(P2, axis=0)
    H = (P2 - c2).T @ (P1 - c1)
    R = project_to_so3(H)
    t = c2 - R @ c1
    return R, t


def align_pose_and_scale_on_bg_correspondences(
    P1_bg: np.ndarray,
    P2_bg: np.ndarray,
    R_vggt: np.ndarray,
    t_vggt: np.ndarray,
    inlier_rel_thresh: float = 0.025,
    n_ransac: int = 350,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
    """Self-consistent background 3D alignment eliminating `camera_head` vs `depth_head` drift.

    Given matched static/candidate background 3D points `P1_bg` (M, 3) in View 1's depth_head frame
    and `P2_bg` (M, 3) in View 2's depth_head frame:
      1. Estimates cross-view depth-scale factor `alpha_21` near 1.0 (clamped to [0.85, 1.18]) and
         rescales View 2 points `P2_corr = P2_bg / alpha_21` so both views share identical metric scale.
      2. Evaluates `R_vggt` (with robust median `t = median(P2_corr - R_vggt @ P1_bg)`) alongside
         `n_ransac` 3-point Kabsch hypotheses, selecting the rigid `(R_21, t_21)` with maximum
         static-background inliers (rejecting any moving distractor objects automatically).
      3. Refines `t_21 = median_inliers(P2_corr - R_21 @ P1_bg)` so static background points have
         exact zero median 3D residual in View 1's fixed scene frame.
    """
    R_init = project_to_so3(R_vggt)
    t_init = np.asarray(t_vggt, dtype=np.float64).reshape(3)
    M = len(P1_bg)
    if M < 24:
        return R_init, t_init, 1.0, {"n_matches": M, "inlier_frac": 0.0, "alpha_21": 1.0, "source": "vggt_fallback"}

    P1 = np.asarray(P1_bg, dtype=np.float64)
    P2 = np.asarray(P2_bg, dtype=np.float64)
    z_med = float(np.median(P1[:, 2]))
    abs_tol = max(1e-4, inlier_rel_thresh * z_med)

    # Estimate pairwise 3D distance scale ratio between View 2 and View 1 on random point pairs
    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, M, size=min(1500, M * 2))
    idx_b = rng.integers(0, M, size=min(1500, M * 2))
    d1 = np.linalg.norm(P1[idx_a] - P1[idx_b], axis=1)
    d2 = np.linalg.norm(P2[idx_a] - P2[idx_b], axis=1)
    valid_d = d1 > 0.08 * z_med
    if int(valid_d.sum()) >= 30:
        alpha_raw = float(np.median(d2[valid_d] / d1[valid_d]))
        alpha_21 = float(np.clip(alpha_raw, 0.85, 1.18))
    else:
        alpha_21 = 1.0

    P2_c = P2 / alpha_21

    # Subsample up to 1200 correspondences for fast vectorized RANSAC scoring
    if M > 1200:
        sub_idx = rng.choice(M, size=1200, replace=False)
        Q1, Q2 = P1[sub_idx], P2_c[sub_idx]
    else:
        Q1, Q2 = P1, P2_c

    def _score_R(R_cand: np.ndarray) -> tuple[int, float, np.ndarray]:
        diffs = Q2 - (Q1 @ R_cand.T)
        t_med = np.median(diffs, axis=0)
        res = np.linalg.norm(diffs - t_med[None, :], axis=1)
        inl = res <= abs_tol
        n_in = int(inl.sum())
        med_res = float(np.median(res))
        return n_in, med_res, t_med

    best_n, best_med, best_t = _score_R(R_init)
    best_R = R_init
    best_src = "vggt_R_bg_t"

    K_sub = len(Q1)
    for _ in range(n_ransac):
        tri = rng.choice(K_sub, size=3, replace=False)
        # Require non-collinear wide triangle for well-conditioned rotation
        e1 = Q1[tri[1]] - Q1[tri[0]]
        e2 = Q1[tri[2]] - Q1[tri[0]]
        if float(np.linalg.norm(np.cross(e1, e2))) < 0.01 * (z_med**2):
            continue
        R_c, _ = kabsch_so3(Q1[tri], Q2[tri])
        # Guard against degenerate reflection/flip far from plausible camera motion (>65 deg)
        if rotation_angle_deg(R_c, R_init) > 35.0:
            continue
        n_in, med_r, t_m = _score_R(R_c)
        if (n_in > best_n + max(8, int(0.03 * K_sub))) or (n_in >= best_n and med_r < best_med * 0.92):
            best_n, best_med, best_t, best_R = n_in, med_r, t_m, R_c
            best_src = "ransac_kabsch"

    # Final refinement on all inliers in full P1, P2_c
    all_diffs = P2_c - (P1 @ best_R.T)
    all_res = np.linalg.norm(all_diffs - best_t[None, :], axis=1)
    inliers = all_res <= abs_tol
    if int(inliers.sum()) >= 24 and best_src == "ransac_kabsch":
        R_ref, _ = kabsch_so3(P1[inliers], P2_c[inliers])
        if rotation_angle_deg(R_ref, best_R) <= 8.0:
            best_R = R_ref
        all_diffs = P2_c - (P1 @ best_R.T)
        all_res = np.linalg.norm(all_diffs - np.median(all_diffs[inliers], axis=0)[None, :], axis=1)
        inliers = all_res <= abs_tol

    if int(inliers.sum()) >= 12:
        final_t = np.median((P2_c - (P1 @ best_R.T))[inliers], axis=0)
    else:
        final_t = best_t

    return best_R, final_t, alpha_21, {
        "n_matches": int(M),
        "inlier_frac": round(float(inliers.mean()), 4),
        "alpha_21": round(float(alpha_21), 5),
        "bg_med_res_rel": round(float(np.median(all_res) / max(z_med, 1e-6)), 5),
        "source": best_src,
    }


def classify_failure_mode(
    verified_rec: dict[str, Any],
    pred_obj: dict[str, Any],
    pred_cam: dict[str, Any],
    image_eps: float = IMAGE_EPS,
    scene_eps: float = SCENE_EPS,
    uv_err_thresh: float = 0.08,
    rot_err_thresh_deg: float = 8.0,
) -> dict[str, Any]:
    """Explicit 3-axis failure taxonomy comparing predicted vs verified evidence via hybrid substitutions.

    Axes:
      1. `localization_identity`: 2D center error > `uv_err_thresh` in either view, OR substituting
         verified `uv` + lifting at verified 2D position fixes the deterministic readout.
      2. `camera_alignment`: Pose rotation error > `rot_err_thresh_deg` OR substituting verified
         `camera` (with scale-matched `object`) fixes the scene readout while localization passed.
      3. `depth_point_lifting`: Both 2D localization (<= `uv_err_thresh`) and camera pose pass,
         yet per-view 3D depth / surface-vs-center / scale lifting flips the scene readout.
    """
    gold = verified_rec["gold"]
    ver_obj = verified_rec["object"]
    ver_cam = verified_rec["camera"]

    pred_ans = read_geometry(pred_obj, pred_cam, image_eps=image_eps, scene_eps=scene_eps)
    img_ok = pred_ans["image"] == gold["image"]
    scn_ok = pred_ans["scene"] == gold["scene"]
    paired_ok = bool(img_ok and scn_ok)

    uv_pred = np.asarray(pred_obj["uv"], dtype=np.float64)
    uv_ver = np.asarray(ver_obj["uv"], dtype=np.float64)
    uv_errs = np.linalg.norm(uv_pred - uv_ver, axis=1)
    max_uv_err = float(np.max(uv_errs))

    R_pred = np.asarray(pred_cam["R_21"], dtype=np.float64)
    R_ver = np.asarray(ver_cam["R_21"], dtype=np.float64)
    rot_err = rotation_angle_deg(R_pred, R_ver)

    t_pred = np.asarray(pred_cam["t_21"], dtype=np.float64)
    t_ver = np.asarray(ver_cam["t_21"], dtype=np.float64)
    t_ver_norm = float(np.linalg.norm(t_ver))
    t_pred_norm = float(np.linalg.norm(t_pred))
    if t_ver_norm > 0.05 and t_pred_norm > 1e-6:
        cos_t = np.clip(float(np.dot(t_pred, t_ver) / (t_pred_norm * t_ver_norm)), -1.0, 1.0)
        trans_angle_deg = float(math.degrees(math.acos(cos_t)))
    else:
        trans_angle_deg = 0.0 if t_pred_norm <= 0.05 else 90.0

    # Scale-match pred_obj to ver_obj depth when testing hybrid `(pred_obj, ver_cam)`
    z_ver_med = float(np.median(np.asarray(ver_obj["xyz_camera"], dtype=np.float64)[:, 2]))
    z_pred_med = float(np.median(np.asarray(pred_obj["xyz_camera"], dtype=np.float64)[:, 2]))
    s_align = z_ver_med / max(z_pred_med, 1e-6)
    pred_obj_ver_scale, pred_cam_ver_scale = scale_evidence(pred_obj, pred_cam, s_align)

    ans_ver_obj_pred_cam = read_geometry(ver_obj, pred_cam_ver_scale, image_eps=image_eps, scene_eps=scene_eps)
    ans_pred_obj_ver_cam = read_geometry(pred_obj_ver_scale, ver_cam, image_eps=image_eps, scene_eps=scene_eps)
    ans_oracle_scaled = read_geometry(pred_obj_ver_scale, pred_cam_ver_scale, image_eps=image_eps, scene_eps=scene_eps)

    primary_axis = "none"
    sub_reason = "correct"
    if not paired_ok:
        if max_uv_err > uv_err_thresh or not img_ok:
            primary_axis = "localization_identity"
            if max_uv_err > 0.20:
                sub_reason = "wrong_instance_or_missed_target"
            else:
                sub_reason = "box_or_centroid_drift"
        elif rot_err > rot_err_thresh_deg or trans_angle_deg > 25.0 or (
            ans_pred_obj_ver_cam["scene"] == gold["scene"] and ans_ver_obj_pred_cam["scene"] != gold["scene"]
        ):
            primary_axis = "camera_alignment"
            sub_reason = "pose_rotation_or_translation_error"
        else:
            primary_axis = "depth_point_lifting"
            if ans_oracle_scaled["scene"] == gold["scene"]:
                sub_reason = "scale_deadband_mismatch"
            else:
                sub_reason = "boundary_depth_or_surface_center_offset"

    x1_p, x2_p = fixed_x(pred_obj, pred_cam)
    x1_v, x2_v = fixed_x(ver_obj, ver_cam)

    return {
        "id": verified_rec["id"],
        "regime": gold["regime"],
        "agreement": "agreement" if gold["image"] == gold["scene"] else "disagreement",
        "gold": gold,
        "pred": pred_ans,
        "paired_ok": paired_ok,
        "image_ok": img_ok,
        "scene_ok": scn_ok,
        "primary_failure_axis": primary_axis,
        "failure_subreason": sub_reason,
        "uv_err_view1": round(float(uv_errs[0]), 5),
        "uv_err_view2": round(float(uv_errs[1]), 5),
        "max_uv_err": round(max_uv_err, 5),
        "du_pred": round(float(uv_pred[1, 0] - uv_pred[0, 0]), 5),
        "du_ver": round(float(uv_ver[1, 0] - uv_ver[0, 0]), 5),
        "rot_err_deg": round(rot_err, 3),
        "trans_angle_deg": round(trans_angle_deg, 2),
        "t_pred_norm": round(t_pred_norm, 4),
        "t_ver_norm": round(t_ver_norm, 4),
        "scene_dx_pred": round(float(x2_p - x1_p), 5),
        "scene_dx_ver": round(float(x2_v - x1_v), 5),
        "oracle_scaled_scene_pred": ans_oracle_scaled["scene"],
        "ver_obj_pred_cam_scene": ans_ver_obj_pred_cam["scene"],
        "pred_obj_ver_cam_scene": ans_pred_obj_ver_cam["scene"],
    }
