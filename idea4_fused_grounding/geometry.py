"""VGGT export and deterministic two-view geometry in the first camera's frame."""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from idea4_visual_reasoning.data import sha256_file, write_json
from idea4_visual_reasoning.render import decode_image
from .selection import checked, digest, exclusive_output, seal

SIZE = 518
SETTINGS = {
    "size": SIZE, "preprocessing": "exif-rgb-black-square-bicubic-v1",
    "reprojection_stride": 16, "depth_relative_error": 0.10, "min_matches": 32,
    "min_match_fraction": 0.10, "relative_dead_zone": 0.02,
    "box_inner_fraction": 0.60, "min_object_points": 16,
}


def image_grid(raw):
    image = decode_image(raw)
    width, height = image.size
    side = max(width, height)
    left, top = (side - width) // 2, (side - height) // 2
    canvas = Image.new("RGB", (side, side))
    canvas.paste(image, (left, top))
    scale = SIZE / side
    rect = np.array([left, top, left + width, top + height], dtype=float) * scale
    return np.asarray(canvas.resize((SIZE, SIZE), Image.Resampling.BICUBIC)), rect


def artifact_key(image_hashes, config):
    return digest({"images": image_hashes, "geometry": config["sha256"]})


def _camera_input(sample):
    images, rects = zip(*(image_grid(raw) for raw in sample["images"]))
    return np.stack(images), np.stack(rects)


def mock_predict(pixels):
    size = pixels.shape[1]
    intrinsics = np.repeat([[[size, 0, size / 2], [0, size, size / 2], [0, 0, 1.0]]], 2, axis=0)
    poses = np.repeat(np.eye(4)[None, :3, :], 2, axis=0)
    poses[1, 0, 3] = -0.6
    depth = np.full((2, size, size), 4, dtype=np.float32)
    return intrinsics, poses, depth, np.ones_like(depth)


def _load_vggt(source, revision):
    if source is None or not re.fullmatch(r"[a-f0-9]{40}", revision or ""):
        raise ValueError("Real export requires --vggt-source and a full --vggt-revision weight SHA")
    source = source.resolve()
    git = ["git", "-C", str(source)]
    code_revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output([*git, "status", "--porcelain", "--", "vggt"], text=True).strip():
        raise ValueError("The VGGT package must match the checked-out commit")
    import torch
    from huggingface_hub import hf_hub_download

    if not torch.cuda.is_available():
        raise ValueError("VGGT geometry export requires CUDA")
    sys.path.insert(0, str(source))
    from vggt.models import vggt as model_module
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    if not Path(model_module.__file__).resolve().is_relative_to(source / "vggt"):
        raise ValueError("Imported VGGT did not come from --vggt-source")
    from safetensors.torch import load_file

    weight = hf_hub_download("facebook/VGGT-1B", "model.safetensors", revision=revision)
    model = model_module.VGGT().eval()
    model.load_state_dict(load_file(weight))
    model = model.to("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    def predict(pixels):
        images = torch.from_numpy(pixels).permute(0, 3, 1, 2).to("cuda").float() / 255
        with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
            output = model(images)
        poses, intrinsics = pose_encoding_to_extri_intri(output["pose_enc"].float(), images.shape[-2:])
        return tuple(t.detach().float().cpu().numpy() for t in (
            intrinsics[0], poses[0], output["depth"][0, ..., 0], output["depth_conf"][0],
        ))

    return predict, {
        "model": "facebook/VGGT-1B", "weights_revision": revision, "source_revision": code_revision,
        "dtype": str(dtype), "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
    }


def export(samples, out, source=None, revision=None, mock=False):
    with exclusive_output(out):
        _export(samples, out, source, revision, mock)


def _export(samples, out, source, revision, mock):
    predict, model = (mock_predict, {"model": "synthetic-plane"}) if mock else _load_vggt(source, revision)
    config = seal({
        "settings": SETTINGS, "model": model, "mock": mock,
        "exporter_sha256": sha256_file(Path(__file__)),
    })
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "geometry.json"
    if config_path.exists() and checked(config_path) != config:
        raise ValueError("Geometry settings changed; use a separate cache directory")
    write_json(config_path, config)
    for sample in samples.values():
        key = artifact_key(sample["image_hashes"], config)
        target = out / f"{key}.npz"
        if target.exists():
            read_geometry(target, key)
            continue
        pixels, rects = _camera_input(sample)
        start = time.monotonic()
        intrinsics, poses, depth, confidence = predict(pixels)
        payload = dict(intrinsics=intrinsics, poses=poses, depth=depth, confidence=confidence, rects=rects)
        validate(payload)
        metadata = {
            "key": key, "image_hashes": sample["image_hashes"],
            "latency_seconds": time.monotonic() - start,
        }
        with tempfile.NamedTemporaryFile(dir=out, suffix=".npz", delete=False) as handle:
            pending = Path(handle.name)
            try:
                np.savez_compressed(handle, **payload, metadata=json.dumps(metadata))
                handle.close()
                os.replace(pending, target)
            finally:
                pending.unlink(missing_ok=True)
        print(f"geometry {sample['id']} {key[:12]}", flush=True)


def validate(g):
    size = SIZE
    shapes = {
        "intrinsics": (2, 3, 3), "poses": (2, 3, 4), "depth": (2, size, size),
        "confidence": (2, size, size), "rects": (2, 4),
    }
    for key, shape in shapes.items():
        if g[key].shape != shape:
            raise ValueError(f"Invalid geometry shape for {key}: {g[key].shape}")
    rects = g["rects"]
    if (not np.isfinite(rects).all() or np.any(rects < 0) or np.any(rects > size + 1e-6)
            or np.any(rects[:, 2:] <= rects[:, :2])):
        raise ValueError("Invalid VGGT content rectangles")


def read_geometry(path, key):
    with np.load(path, allow_pickle=False) as archive:
        g = {name: archive[name] for name in ("intrinsics", "poses", "depth", "confidence", "rects")}
        g["metadata"] = json.loads(archive["metadata"].item())
    validate(g)
    if g["metadata"]["key"] != key:
        raise ValueError("Geometry artifact key mismatch")
    return g


def valid_pose(g):
    k, p = g["intrinsics"], g["poses"]
    r = p[:, :, :3]
    return bool(
        np.isfinite(k).all() and np.isfinite(p).all()
        and (k[:, 0, 0] > 0).all() and (k[:, 1, 1] > 0).all()
        and np.allclose(k[:, 2], [0, 0, 1], atol=1e-4)
        and np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-3)
        and np.allclose(np.linalg.det(r), 1, atol=1e-3)
    )


def centers(poses):
    return np.einsum("nji,nj->ni", poses[:, :, :3], -poses[:, :, 3])


def in_rect(x, y, rect):
    x0, y0, x1, y1 = rect
    return (x >= x0) & (y >= y0) & (x < x1) & (y < y1)


def unproject(g, view, x, y):
    depth = g["depth"][view, y, x]
    pixels = np.column_stack((x, y, np.ones(len(x))))
    points = (pixels @ np.linalg.inv(g["intrinsics"][view]).T) * depth[:, None]
    r, t = g["poses"][view, :, :3], g["poses"][view, :, 3]
    return (points - t) @ r


def to_camera(points, pose):
    return points @ pose[:, :3].T + pose[:, 3]


def valid_depth(g, view):
    depth, confidence = g["depth"][view], g["confidence"][view]
    yy, xx = np.ogrid[:SIZE, :SIZE]
    return np.isfinite(depth) & (depth > 0) & np.isfinite(confidence) & (confidence > 0) & in_rect(
        xx, yy, g["rects"][view],
    )


def _reprojection(g, masks, source, target):
    step = SETTINGS["reprojection_stride"]
    ys, xs = np.nonzero(masks[source][::step, ::step])
    xyz = to_camera(unproject(g, source, xs * step, ys * step), g["poses"][target])
    xyz = xyz[np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)]
    projected = xyz @ g["intrinsics"][target].T
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        uv = np.rint(projected[:, :2] / projected[:, 2, None])
    inside = in_rect(uv[:, 0], uv[:, 1], [0, 0, SIZE, SIZE])
    u, v = uv[inside].astype(int).T
    measured = g["depth"][target, v, u]
    comparable = masks[target][v, u]
    good = comparable & (np.abs(xyz[inside, 2] - measured) <= SETTINGS["depth_relative_error"] * measured)
    return {"samples": len(xs), "consistent": int(good.sum())}


def quality(g):
    if not valid_pose(g):
        return None, [], "invalid_camera_pose"
    masks = [valid_depth(g, view) for view in range(2)]
    if not all(mask.any() for mask in masks):
        return None, [], "missing_depth"
    checks = [_reprojection(g, masks, i, 1 - i) for i in range(2)]
    if any(
        c["consistent"] < max(SETTINGS["min_matches"], SETTINGS["min_match_fraction"] * c["samples"])
        for c in checks
    ):
        return None, checks, "weak_cross_view_reprojection"
    scales = [float(np.median(g["depth"][i][mask])) for i, mask in enumerate(masks)]
    return scales, checks, None


def box_points(g, box, source):
    rect = g["rects"][source]
    corners = np.array(box).reshape(2, 2) * (rect[2:] - rect[:2]) + rect[:2]
    center = corners.mean(axis=0)
    x0, y0 = center + (corners[0] - center) * SETTINGS["box_inner_fraction"]
    x1, y1 = center + (corners[1] - center) * SETTINGS["box_inner_fraction"]
    yy, xx = np.ogrid[:SIZE, :SIZE]
    mask = valid_depth(g, source) & in_rect(xx, yy, (x0, y0, x1, y1))
    confidence = g["confidence"][source]
    if mask.any():
        mask &= confidence >= np.median(confidence[mask])
    y, x = np.nonzero(mask)
    if len(x) < SETTINGS["min_object_points"]:
        return None
    points = unproject(g, source, x, y)
    return points if np.isfinite(points).all() else None


def supported_axes(points, scene_scale):
    bounds = np.quantile(points[:, [0, 2]], [0.25, 0.75], axis=0)
    epsilon = SETTINGS["relative_dead_zone"] * scene_scale
    result = []
    for axis, (negative, positive) in enumerate((("left_of", "right_of"), ("behind", "in_front_of"))):
        if bounds[1, axis] < -epsilon:
            result.append(negative)
        if bounds[0, axis] > epsilon:
            result.append(positive)
    return result
