"""Record exact v2 lifting support and compute label-free geometric corrections."""
import io

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter

from idea7_ref_frame_grounder.geometry_utils import erode_binary_mask


def fallback_pixels(xyz, conf, mask, rect):
    yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
    content = (xx >= rect[0]) & (xx < rect[2]) & (yy >= rect[1]) & (yy < rect[3])
    valid = content & np.isfinite(xyz).all(axis=-1) & (xyz[..., 2] > 1e-4)
    valid &= np.isfinite(conf) & (conf > 0)
    raw = mask & valid
    fg = erode_binary_mask(raw, radius_px=4, min_keep_pixels=8) & valid
    if fg.sum() < 8:
        fg = raw
    coords = np.argwhere(fg)
    if not len(coords):
        return coords
    confs = at(conf, coords)
    keep = confs >= np.median(confs)
    if keep.sum() >= 4:
        coords = coords[keep]
    if len(coords) >= 16:
        z = at(xyz[..., 2], coords)
        near = z <= float(np.median(z)) * 1.12
        if near.sum() >= 8:
            coords = coords[near]
    return coords


def at(grid, yx):
    return grid[yx[:, 0], yx[:, 1]]


def encode_case(vg, flow, masks, rects, map_xy, valid_flow, solo, duplicate, alpha, pred):
    yx1 = np.argwhere(valid_flow)
    yx2 = np.column_stack([at(map_xy[1], yx1), at(map_xy[0], yx1)])
    quality = np.minimum(at(vg["dconf"][0], yx1), at(vg["dconf"][1], yx2))
    keep = quality >= np.median(quality) if len(quality) else np.zeros(0, bool)
    if keep.sum() < 10:
        keep = np.ones(len(quality), bool)

    if pred["diagnostics"]["lift_source"].startswith("flow_matched"):
        pixels = yx1[keep], yx2[keep]
    else:
        pixels = tuple(fallback_pixels(xyz, conf, mask, rect) for xyz, conf, mask, rect
                       in zip(vg["xyz"], vg["dconf"], masks, rects))

    strict = (at(distance_transform_edt(masks[0]), yx1) >= 12) & (at(distance_transform_edt(masks[1]), yx2) >= 12)
    strict &= at(flow["fb_err"], yx1) <= 1.0
    buf = io.BytesIO()
    np.savez_compressed(
        buf, joint=vg["depth"], solo=solo, duplicate=duplicate, K=vg["K"],
        masks=masks, rects=rects, first=pixels[0].astype(np.uint16), second=pixels[1].astype(np.uint16),
        flow1=yx1.astype(np.uint16), flow2=yx2.astype(np.uint16),
        strict=strict, alpha=alpha, med_z=vg["med_z"],
    )
    return buf.getvalue()


def fixed_delta(points, camera):
    R = np.asarray(camera["R_21"])
    t = np.asarray(camera["t_21"])
    return float(((points[1] - t) @ R - points[0])[0])


def project_samples(depth, K, coords):
    yx = coords.astype(float)
    z = at(depth, coords)
    x = (yx[:, 1] - K[0, 2]) * z / K[0, 0]
    y = (yx[:, 0] - K[1, 2]) * z / K[1, 1]
    return np.column_stack((x, y, z))


def lift(depths, K, pixels, alpha, med_z):
    endpoints = []
    for depth, intr, coords in zip(depths, K, pixels):
        xyz = project_samples(depth, intr, coords)
        endpoints.append(np.median(xyz, axis=0) if len(xyz) else np.array([0., 0., med_z]))
    if len(pixels[1]):
        endpoints[1] /= alpha
    return np.array(endpoints) * (5 / med_z)


def background_anchor(joint, solo, masks, rects):
    """Match arbitrary single-view depth scale to joint units on far-from-target pixels."""
    anchored, diagnostics = [], []
    for j, s, mask, rect in zip(joint, solo, masks, rects):
        yy, xx = np.ogrid[:j.shape[0], :j.shape[1]]
        content = (xx >= rect[0]) & (xx < rect[2]) & (yy >= rect[1]) & (yy < rect[3])
        eligible = content & ~maximum_filter(mask, size=31)
        eligible &= np.isfinite(s) & np.isfinite(j) & (s > 1e-4) & (j > 1e-4)
        if eligible.sum() < 256:
            return None, []
        log_ratio = np.log(j[eligible] / s[eligible])
        shift = float(np.median(log_ratio))
        mad = float(np.median(np.abs(log_ratio - shift)))
        anchored.append(s * np.exp(shift))
        diagnostics.append(dict(n=int(eligible.sum()), log_mad=mad, factor=float(np.exp(shift))))
    return np.stack(anchored), diagnostics


def estimate_center(depths, K, masks, uv, rects, alpha, med_z):
    """Lift a silhouette centroid ray and add half the robust visible depth extent."""
    points = []
    for z, intr, mask, center, rect in zip(depths, K, masks, uv, rects):
        core = erode_binary_mask(mask, radius_px=8)
        samples = z[core & np.isfinite(z) & (z > 1e-4)]
        if len(samples) < 32:
            return None
        low, mid, high = np.quantile(samples, [.15, .5, .85])
        # Limit the offset to an apparent size estimate so distant background holes
        # cannot create an implausibly thick object.
        extent = 2 * mid * np.sqrt(mask.sum() / np.pi) / intr[0, 0]
        depth = mid + min((high - low) / 2, extent / 2)
        x = rect[0] + center[0] * (rect[2] - rect[0])
        y = rect[1] + center[1] * (rect[3] - rect[1])
        points.append(depth * np.array([(x - intr[0, 2]) / intr[0, 0],
                                        (y - intr[1, 2]) / intr[1, 1], 1.]))
    points[1] /= alpha
    return np.array(points) * (5 / med_z)


def candidates(case, pred):
    pixels = tuple(case[key].astype(int) for key in ("first", "second"))
    alpha, med_z = float(case["alpha"]), float(case["med_z"])
    joint, intr, masks, rects = (case[key] for key in ("joint", "K", "masks", "rects"))
    camera = pred["camera"]
    baseline = fixed_delta(np.asarray(pred["object"]["xyz_camera"]), camera)
    replay = fixed_delta(lift(joint, intr, pixels, alpha, med_z), camera)
    if not np.isclose(baseline, replay, atol=3e-6, rtol=1e-6):
        raise ValueError(f"Recorded v2 support does not replay: {pred['id']} {baseline} vs {replay}")
    uv = pred["object"]["uv"]
    du = float(uv[1][0] - uv[0][0])
    values = dict(v2=baseline, image_du=du)

    mono, diagnostics = background_anchor(joint, case["solo"], masks, rects)
    scale_ok = mono is not None and all(info["log_mad"] <= .15 for info in diagnostics)
    values["solo_valid"] = bool(scale_ok)
    values["solo"] = fixed_delta(lift(mono, intr, pixels, alpha, med_z), camera) if scale_ok else baseline

    is_flow = pred["diagnostics"]["lift_source"].startswith("flow_matched")
    clean = case["strict"]
    enough = is_flow and clean.sum() >= 32 and clean.mean() >= .10
    values["core_valid"] = bool(enough)
    if enough:
        clean_pixels = tuple(case[key][clean].astype(int) for key in ("flow1", "flow2"))
        values["core"] = fixed_delta(lift(joint, intr, clean_pixels, alpha, med_z), camera)
    else:
        values["core"] = baseline

    center = estimate_center(joint, intr, masks, uv, rects, alpha, med_z)
    values["extent_valid"] = center is not None
    values["extent"] = fixed_delta(center, camera) if center is not None else baseline
    return values
