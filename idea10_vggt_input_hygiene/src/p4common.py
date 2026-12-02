"""P4 shared code: VGGT input transforms, GT mapping, pose metrics, static-patch lift.

Used both inside the Modal worker (copied into the image) and offline by the scorer, so arms and metrics
are defined in exactly one place.

Pixel convention: integer pixel (u, v) is the centre of a pixel. PIL resizing a region of width w to W' maps
source u to u' = (u + 0.5) * W'/w - 0.5.
"""
from __future__ import annotations

import math

import numpy as np

GEOMS = ("pad", "crop", "aspect")
SIZES = (252, 336, 518)          # VGGT needs multiples of 14; 252 = 18 x 14 stands in for "256"
CURRENT = ("pad", 518)           # what every existing pipeline does (audit/PREPROCESSING_AUDIT.md)
PATCH, STRIDE, PER_PAIR = 24, 24, 8


def arm_key(geom: str, size: int, views: str) -> str:
    return f"{geom}@{size}|{views}"


def transform(geom: str, L: int, w: int, h: int) -> dict:
    """Return the VGGT input canvas size and the affine map source pixel -> canvas pixel.

    pad:    black-pad to a max(w,h) square (centred), resize to L x L      (the existing pipelines)
    crop:   centre-crop a min(w,h) square, resize to L x L
    aspect: resize the whole image to long side L, short side rounded to a multiple of 14 (no pad, no crop)
    """
    if geom == "pad":
        side = max(w, h)
        offx, offy = (side - w) // 2, (side - h) // 2
        W2 = H2 = L
        sx = sy = L / side
        box = None
    elif geom == "crop":
        s = min(w, h)
        left, top = (w - s) // 2, (h - s) // 2
        offx, offy = -left, -top
        W2 = H2 = L
        sx = sy = L / s
        box = (left, top, left + s, top + s)
    elif geom == "aspect":
        if w >= h:
            W2, H2 = L, max(14, int(round(h * L / w / 14.0)) * 14)
        else:
            W2, H2 = max(14, int(round(w * L / h / 14.0)) * 14), L
        offx = offy = 0
        sx, sy = W2 / w, H2 / h
        box = None
    else:
        raise ValueError(geom)
    return dict(geom=geom, L=L, W=W2, H=H2, sx=sx, sy=sy, offx=offx, offy=offy, box=box, src=(w, h))


def apply_image(im, tf):
    """PIL image -> canvas exactly as the arm defines it (bicubic, as the existing pipelines)."""
    from PIL import Image
    w, h = im.size
    assert (w, h) == tuple(tf["src"]), (im.size, tf["src"])
    if tf["geom"] == "pad":
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), (0, 0, 0))
        canvas.paste(im, ((side - w) // 2, (side - h) // 2))
        return canvas.resize((tf["W"], tf["H"]), Image.Resampling.BICUBIC)
    if tf["geom"] == "crop":
        return im.crop(tf["box"]).resize((tf["W"], tf["H"]), Image.Resampling.BICUBIC)
    return im.resize((tf["W"], tf["H"]), Image.Resampling.BICUBIC)


def map_xy(x, y, tf):
    x = (np.asarray(x, float) + tf["offx"] + 0.5) * tf["sx"] - 0.5
    y = (np.asarray(y, float) + tf["offy"] + 0.5) * tf["sy"] - 0.5
    return x, y


def map_K(K, tf):
    K = np.asarray(K, float)
    cx, cy = map_xy(K[0, 2], K[1, 2], tf)
    return np.array([[K[0, 0] * tf["sx"], 0, float(cx)], [0, K[1, 1] * tf["sy"], float(cy)], [0, 0, 1.0]])


def central_square(w, h):
    s = min(w, h)
    return (w - s) // 2, (h - s) // 2, s     # left, top, side: the region every arm sees


# ------------------------------------------------------------------ poses
def project_to_so3(R):
    U, _, Vt = np.linalg.svd(np.asarray(R, float))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def rel_from_ext(ext, i, j):
    """VGGT extrinsics E = [R|t] map world -> camera. Return (R_ji, t_ji): X_j = R_ji X_i + t_ji."""
    E = np.asarray(ext, float)
    Ri, ti = project_to_so3(E[i][:, :3]), E[i][:, 3]
    Rj, tj = project_to_so3(E[j][:, :3]), E[j][:, 3]
    R = project_to_so3(Rj @ Ri.T)
    return R, tj - R @ ti


def rel_from_c2w(Ri, ci, Rj, cj):
    """GT cameras as (R cam->world OpenCV, centre). Return (R_ji, t_ji) in the same convention."""
    Ri, Rj = np.asarray(Ri, float), np.asarray(Rj, float)
    R = Rj.T @ Ri
    t = Rj.T @ (np.asarray(ci, float) - np.asarray(cj, float))
    return R, t


def rot_err_deg(Ra, Rb):
    c = (np.trace(np.asarray(Ra).T @ np.asarray(Rb)) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def centre_in_first(R, t):
    """Camera j's centre in camera i's frame, from X_j = R X_i + t."""
    return -np.asarray(R).T @ np.asarray(t)


def angle_deg(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(a @ b / (na * nb), -1.0, 1.0))))


def pose_summary(R, t):
    """Same quantities as idea6 labels.vggt_pose_to_summary (the pose hint), written for (R_21, t_21)."""
    c2 = centre_in_first(R, t)
    d2 = np.asarray(R).T @ np.array([0.0, 0.0, 1.0])
    return dict(right=float(c2[0]), up=float(-c2[1]), forward=float(c2[2]),
                yaw_deg=float(math.degrees(math.atan2(d2[0], d2[2]))),
                pitch_deg=float(math.degrees(math.atan2(-d2[1], math.hypot(d2[0], d2[2])))),
                dist=float(np.linalg.norm(c2)))


# ------------------------------------------------------------------ static-patch lift (Idea 9 Phase C, 'full' geometry)
def lift_dx(K1, K2, R, t, x1, y1, z1, x2, y2, z2, scale):
    """Full lift with VGGT's own K, R, t, depth (self-consistent). Returns horizontal displacement in cam-1 units
    after the Phase C gauge (depth and t scaled by 5 / median view-1 depth)."""
    r1 = np.array([(x1 - K1[0, 2]) / K1[0, 0], (y1 - K1[1, 2]) / K1[1, 1], 1.0])
    r2 = np.array([(x2 - K2[0, 2]) / K2[0, 0], (y2 - K2[1, 2]) / K2[1, 1], 1.0])
    P1 = z1 * scale * r1
    P2 = (z2 * scale * r2 - np.asarray(t) * scale) @ np.asarray(R)
    return float(P2[0] - P1[0])
