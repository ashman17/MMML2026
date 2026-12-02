"""Act 8 Step 1: Wide-Baseline Real-Scene VLM x VGGT 3D Bootstrapping on RealEstate10K.

100% disjoint from MMSI-Bench (RealEstate10K = YouTube indoor real-estate walkthroughs; zero ScanNet,
ARKitScenes, nuScenes, or Waymo scenes). Zero external 3D/QA labels used for supervision — all 3D
point maps, camera poses, and object-to-camera / cross-view object-to-object relations are self-supervised
via frozen VGGT-1B + frozen Qwen3-VL-8B 2D box detection.

Key upgrades over Act 6 (which bootstrapped small-rotation synthetic SAT_train rooms):
  1. Natural wide-baseline indoor scenes (30-150 deg turns + room walkthroughs) where Image 1 objects
     genuinely end up BEHIND Camera 2 (natural `back left` / `back right` without artificial 180-deg phrasing).
  2. True CROSS-VIEW `Obj.-Obj.` 3D lifting: pairs an object detected in Image 1 with a distinct object
     detected in Image 2 via VGGT's shared 3D point cloud (Act 6 only paired same-image objects!).
"""

from __future__ import annotations

import base64
import collections
import io
import json
import math
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "mmml-idea6-act8-re10k-boot"
VOLUME_NAME = "mmml-idea6-geoground-vggt"
VOLUME_MOUNT = "/vol"

QWEN3_REPO = "Qwen/Qwen3-VL-8B-Instruct"
QWEN3_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
VGGT_REPO = "facebook/VGGT-1B"
VGGT_REV = "860abec7937da0a4c03c41d3c269c366e82abdf9"

GRID_SIZE = 8
VGGT_IMG_SIZE = 518
LOCAL_PKG_DIR = Path(__file__).resolve().parent

cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "huggingface_hub>=0.26.0", "pyarrow>=18.0.0", "pillow>=10.0.0", "numpy>=1.26.0,<2.3.0")
    .env({"HF_HOME": f"{VOLUME_MOUNT}/hf_cache"})
)

vggt_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        "huggingface_hub>=0.26.0",
        "safetensors>=0.4.5",
        "pyarrow>=18.0.0",
        "pillow>=10.0.0",
        "numpy>=1.26.0,<2.3.0",
        "einops>=0.8.0",
        "timm>=1.0.0",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/facebookresearch/vggt.git /opt/vggt",
        "python -c 'import sys; sys.path.insert(0, \"/opt/vggt\"); from vggt.models.vggt import VGGT; print(\"VGGT ok\")'",
    )
    .env({"HF_HOME": f"{VOLUME_MOUNT}/hf_cache", "PYTHONPATH": "/root"})
    .add_local_dir(str(LOCAL_PKG_DIR), remote_path="/root/idea6_geoground_vggt")
)

vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm>=0.11.0", "pyarrow>=18.0.0", "pillow>=10.0.0", "qwen-vl-utils>=0.0.10")
    .env({"HF_HOME": f"{VOLUME_MOUNT}/hf_cache", "VLLM_USE_V1": "1", "PYTHONPATH": "/root"})
    .add_local_dir(str(LOCAL_PKG_DIR), remote_path="/root/idea6_geoground_vggt")
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _rot_angle_deg(R: Any) -> float:
    import numpy as np

    tr = float(np.trace(R))
    return float(np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0))))


@app.function(image=cpu_image, cpu=4, memory=16384, volumes={VOLUME_MOUNT: vol}, timeout=1200)
def mine_re10k_wide_pairs(n_chunks: int = 120, max_pairs: int = 1600) -> dict[str, Any]:
    """Download RealEstate10K chunks and select 1 wide-baseline pair per indoor walkthrough scene."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import hf_hub_download

    out_dir = Path(VOLUME_MOUNT) / "act8_re10k"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pq = out_dir / "re10k_pairs.parquet"

    rows = []
    seen_keys = set()
    t0 = time.time()
    n_scenes_scanned = 0
    rot_angles = []

    for cid in range(n_chunks):
        fname = f"test/{cid:06d}.torch"
        try:
            p = hf_hub_download("Hualingchu/RealEstate10K_test", fname, repo_type="dataset")
            chunk = torch.load(p, map_location="cpu", weights_only=False)
        except Exception as e:
            print(f"Skip chunk {cid}: {e}")
            continue

        for sc in chunk:
            key = str(sc.get("key", f"c{cid}_{n_scenes_scanned}"))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            n_scenes_scanned += 1

            cams = sc["cameras"].float().numpy()
            imgs = sc["images"]
            n_f = len(imgs)
            if n_f < 15:
                continue

            w2c = cams[:, 6:18].reshape(-1, 3, 4)
            # Subsample candidate frame indices for fast O(k^2) search
            idxs = np.linspace(0, n_f - 1, min(18, n_f), dtype=int)
            # Score pairs: prefer wide rotation (35-130 deg) OR substantial forward walkthrough + moderate turn
            best_pair = None
            best_score = -1.0
            best_meta = None

            # Estimate clip camera path extent for translation normalization
            cam_centers = np.array([-w2c[k, :, :3].T @ w2c[k, :, 3] for k in idxs])
            span = float(np.linalg.norm(cam_centers - cam_centers.mean(axis=0), axis=1).max())
            if span < 1e-4:
                span = 1.0

            for a_i in range(len(idxs)):
                i = int(idxs[a_i])
                R_i, t_i = w2c[i, :, :3], w2c[i, :, 3]
                for b_i in range(a_i + 2, len(idxs)):
                    j = int(idxs[b_i])
                    R_j, t_j = w2c[j, :, :3], w2c[j, :, 3]
                    R_rel = R_j @ R_i.T
                    t_rel = t_j - R_rel @ t_i
                    rot_deg = _rot_angle_deg(R_rel)
                    # Camera j position in Camera i frame: +z is forward!
                    C_j_in_i = -R_rel.T @ t_rel
                    trans_norm = float(np.linalg.norm(C_j_in_i)) / span
                    fwd_norm = float(C_j_in_i[2]) / span

                    # Sweet spot for VGGT multi-view overlap + natural back quadrants:
                    # Either strong rotation (25-115 deg) or strong forward walkthrough (fwd_norm > 0.5)
                    if rot_deg > 125.0:
                        continue  # Avoid zero-overlap 180-deg pairs where VGGT cannot triangulate
                    rot_score = min(rot_deg, 90.0) / 45.0
                    walk_score = max(0.0, fwd_norm) * 1.2 + 0.4 * trans_norm
                    score = rot_score + walk_score
                    if score > best_score:
                        best_score = score
                        best_pair = (i, j)
                        best_meta = (rot_deg, float(fwd_norm), float(trans_norm), R_rel.tolist(), t_rel.tolist())

            if best_pair is None or best_meta is None:
                continue
            rot_deg, fwd_norm, trans_norm, R_rel_l, t_rel_l = best_meta
            # Require genuinely non-trivial camera motion (either >= 20 deg rotation OR strong walkthrough)
            if rot_deg < 20.0 and fwd_norm < 0.65:
                continue

            i, j = best_pair
            b1 = imgs[i].numpy().tobytes()
            b2 = imgs[j].numpy().tobytes()
            rows.append(
                {
                    "pair_idx": len(rows),
                    "scene_key": key,
                    "frame_i": int(i),
                    "frame_j": int(j),
                    "rot_deg_colmap": round(rot_deg, 2),
                    "fwd_norm": round(fwd_norm, 3),
                    "trans_norm": round(trans_norm, 3),
                    "R_colmap_json": json.dumps(R_rel_l),
                    "image_1_jpg": b1,
                    "image_2_jpg": b2,
                }
            )
            rot_angles.append(rot_deg)
            if len(rows) >= max_pairs:
                break

        if (cid + 1) % 20 == 0 or len(rows) >= max_pairs:
            print(f"[RE10K mine] chunks={cid+1}/{n_chunks} scanned={n_scenes_scanned} kept={len(rows)} ({time.time()-t0:.1f}s)")
        if len(rows) >= max_pairs:
            break

    pq.write_table(pa.Table.from_pylist(rows), out_pq)
    vol.commit()
    arr = np.array(rot_angles) if rot_angles else np.array([0.0])
    stats = {
        "n_chunks_scanned": cid + 1,
        "n_scenes_scanned": n_scenes_scanned,
        "n_pairs_kept": len(rows),
        "parquet_mb": round(out_pq.stat().st_size / 1e6, 2),
        "rot_deg_percentiles_10_25_50_75_90": [round(float(x), 1) for x in np.percentile(arr, [10, 25, 50, 75, 90])],
        "frac_rot_gt_35deg": round(float((arr >= 35.0).mean()), 3),
        "frac_rot_gt_60deg": round(float((arr >= 60.0).mean()), 3),
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "mine_stats.json").write_text(json.dumps(stats, indent=2))
    vol.commit()
    print(f"[RE10K mine] DONE: {json.dumps(stats)}")
    return stats


def _pad_to_square_rgb(raw_bytes: bytes) -> Any:
    from PIL import Image, ImageOps

    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
    w, h = im.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(im, ((side - w) // 2, (side - h) // 2))
    return canvas


@app.function(image=vggt_image, gpu="L40S", volumes={VOLUME_MOUNT: vol}, cpu=4, memory=32768, timeout=1800)
def extract_re10k_vggt() -> dict[str, Any]:
    """Run VGGT-1B on all mined RealEstate10K wide-baseline pairs and save dense 8x8 3D point maps + poses."""
    import sys

    import numpy as np
    import pyarrow.parquet as pq
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from safetensors.torch import load_file

    sys.path.insert(0, "/opt/vggt")
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    out_dir = Path(VOLUME_MOUNT) / "act8_re10k"
    tbl = pq.read_table(out_dir / "re10k_pairs.parquet")
    N = tbl.num_rows
    i1s = tbl["image_1_jpg"].to_pylist()
    i2s = tbl["image_2_jpg"].to_pylist()
    R_col_jsons = tbl["R_colmap_json"].to_pylist()
    rot_cols = tbl["rot_deg_colmap"].to_pylist()

    device = "cuda"
    weight_path = hf_hub_download(VGGT_REPO, "model.safetensors", revision=VGGT_REV)
    vggt = VGGT().eval()
    vggt.load_state_dict(load_file(weight_path))
    vggt.to(device)

    R2_list, t2_list, p1_list, p2_list, cf_list, rot_err_list = [], [], [], [], [], []
    t0 = time.time()

    for start in range(0, N, 4):
        end = min(start + 4, N)
        B = end - start
        arr = np.empty((B, 2, VGGT_IMG_SIZE, VGGT_IMG_SIZE, 3), dtype=np.uint8)
        for j in range(B):
            sq1 = _pad_to_square_rgb(i1s[start + j]).resize((VGGT_IMG_SIZE, VGGT_IMG_SIZE), Image.Resampling.BICUBIC)
            sq2 = _pad_to_square_rgb(i2s[start + j]).resize((VGGT_IMG_SIZE, VGGT_IMG_SIZE), Image.Resampling.BICUBIC)
            arr[j, 0] = np.asarray(sq1)
            arr[j, 1] = np.asarray(sq2)
        vggt_in = torch.from_numpy(arr).permute(0, 1, 4, 2, 3).to(device).float() / 255.0

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            agg_list, ps_idx = vggt.aggregator(vggt_in)
            pose_enc = vggt.camera_head(agg_list)[-1]
            world_pts, world_conf = vggt.point_head(agg_list, vggt_in, ps_idx)

        extrinsic, _ = pose_encoding_to_extri_intri(pose_enc.float(), (VGGT_IMG_SIZE, VGGT_IMG_SIZE))
        R1, t1 = extrinsic[:, 0, :, :3], extrinsic[:, 0, :, 3]
        R2_raw, t2_raw = extrinsic[:, 1, :, :3], extrinsic[:, 1, :, 3]
        R2 = torch.bmm(R2_raw, R1.transpose(1, 2))
        t2 = t2_raw - torch.bmm(R2, t1.unsqueeze(-1)).squeeze(-1)

        wp = world_pts.float().reshape(B, -1, 3)
        wp_c1 = (torch.bmm(wp, R1.transpose(1, 2)) + t1.unsqueeze(1)).reshape(B, 2, VGGT_IMG_SIZE, VGGT_IMG_SIZE, 3)
        wp_c2 = (torch.bmm(wp, R2_raw.transpose(1, 2)) + t2_raw.unsqueeze(1)).reshape(B, 2, VGGT_IMG_SIZE, VGGT_IMG_SIZE, 3)
        wc = world_conf.float().reshape(B, 2, VGGT_IMG_SIZE, VGGT_IMG_SIZE, 1)

        # Pool dense 518x518 point maps to 16x16 (finer than 8x8 for sharper indoor furniture lifting!)
        G = 16
        p1_pool = F.adaptive_avg_pool2d(wp_c1.reshape(B * 2, VGGT_IMG_SIZE, VGGT_IMG_SIZE, 3).permute(0, 3, 1, 2), (G, G)).permute(0, 2, 3, 1).reshape(B, 2, G, G, 3)
        p2_pool = F.adaptive_avg_pool2d(wp_c2.reshape(B * 2, VGGT_IMG_SIZE, VGGT_IMG_SIZE, 3).permute(0, 3, 1, 2), (G, G)).permute(0, 2, 3, 1).reshape(B, 2, G, G, 3)
        cf_pool = F.adaptive_avg_pool2d(wc.reshape(B * 2, VGGT_IMG_SIZE, VGGT_IMG_SIZE, 1).permute(0, 3, 1, 2), (G, G)).permute(0, 2, 3, 1).reshape(B, 2, G, G, 1)

        R2_np = R2.cpu().numpy()
        for j in range(B):
            R_col = np.asarray(json.loads(R_col_jsons[start + j]), dtype=np.float64)
            err = _rot_angle_deg(R2_np[j] @ R_col.T)
            rot_err_list.append(err)

        R2_list.append(R2.cpu().half())
        t2_list.append(t2.cpu().half())
        p1_list.append(p1_pool.cpu().half())
        p2_list.append(p2_pool.cpu().half())
        cf_list.append(cf_pool.cpu().half())

        if end % 200 == 0 or end == N:
            print(f"[RE10K VGGT] {end}/{N} ({time.time()-t0:.1f}s)")

    rot_err_arr = np.array(rot_err_list)
    out = {
        "R2": torch.cat(R2_list, dim=0),
        "t2": torch.cat(t2_list, dim=0),
        "pts_cam1": torch.cat(p1_list, dim=0),  # (N, 2, 16, 16, 3)
        "pts_cam2": torch.cat(p2_list, dim=0),  # (N, 2, 16, 16, 3)
        "pts_conf": torch.cat(cf_list, dim=0),  # (N, 2, 16, 16, 1)
        "rot_err_deg": rot_err_list,
        "rot_deg_colmap": rot_cols,
    }
    torch.save(out, out_dir / "re10k_vggt.pt")
    vol.commit()
    stats = {
        "n_pairs": N,
        "rot_err_percentiles_25_50_75_90": [round(float(x), 2) for x in np.percentile(rot_err_arr, [25, 50, 75, 90])],
        "frac_rot_err_le_15deg": round(float((rot_err_arr <= 15.0).mean()), 3),
        "frac_rot_err_le_25deg": round(float((rot_err_arr <= 25.0).mean()), 3),
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "vggt_stats.json").write_text(json.dumps(stats, indent=2))
    vol.commit()
    print(f"[RE10K VGGT] DONE: {json.dumps(stats)}")
    return stats


def _lift_box_16x16(box: list[float], p1_grid: Any, p2_grid: Any, cf_grid: Any) -> tuple[Any, Any, float] | None:
    import numpy as np

    G = p1_grid.shape[0]
    x1, y1, x2, y2 = box
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    hw, hh = 0.30 * (x2 - x1), 0.30 * (y2 - y1)
    ix1, ix2 = max(0.0, cx - hw), min(999.9, cx + hw)
    iy1, iy2 = max(0.0, cy - hh), min(999.9, cy + hh)

    c0 = int(ix1 / 1000.0 * G)
    c1 = min(G - 1, int(ix2 / 1000.0 * G))
    r0 = int(iy1 / 1000.0 * G)
    r1 = min(G - 1, int(iy2 / 1000.0 * G))

    sub_p1 = p1_grid[r0 : r1 + 1, c0 : c1 + 1].reshape(-1, 3).astype(np.float64)
    sub_p2 = p2_grid[r0 : r1 + 1, c0 : c1 + 1].reshape(-1, 3).astype(np.float64)
    sub_cf = np.clip(cf_grid[r0 : r1 + 1, c0 : c1 + 1].reshape(-1).astype(np.float64), 1e-4, 50.0)
    mean_cf = float(np.mean(sub_cf))
    if mean_cf < 1.0:
        return None
    w = sub_cf / np.sum(sub_cf)
    return np.sum(sub_p1 * w[:, None], axis=0), np.sum(sub_p2 * w[:, None], axis=0), mean_cf


@app.function(image=vllm_image, gpu="L40S", volumes={VOLUME_MOUNT: vol}, cpu=4, memory=32768, timeout=1800)
def bootstrap_re10k_3d_qa(max_rot_err: float = 20.0) -> dict[str, Any]:
    """Run frozen Qwen3-VL-8B 2D box detection on BOTH views of every RealEstate10K pair, then lift to
    3D for (a) natural front/back Cam.-Obj. QA and (b) TRUE cross-view Obj.-Obj. 3D QA!"""
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from PIL import Image
    from vllm import LLM, SamplingParams

    from idea6_geoground_vggt.modal_act6_bootstrap import DETECT_PROMPT, _pad_square_png_b64, _parse_detections

    out_dir = Path(VOLUME_MOUNT) / "act8_re10k"
    tbl = pq.read_table(out_dir / "re10k_pairs.parquet")
    vg = torch.load(out_dir / "re10k_vggt.pt", map_location="cpu", weights_only=False)

    i1s = tbl["image_1_jpg"].to_pylist()
    i2s = tbl["image_2_jpg"].to_pylist()
    rot_errs = vg["rot_err_deg"]
    p1_all = vg["pts_cam1"].float().numpy()  # (N, 2, 16, 16, 3)
    p2_all = vg["pts_cam2"].float().numpy()
    cf_all = vg["pts_conf"].float().numpy()[..., 0]  # (N, 2, 16, 16)

    good_idxs = [i for i, e in enumerate(rot_errs) if e <= max_rot_err]
    print(f"[RE10K boot] {len(good_idxs)}/{len(rot_errs)} pairs pass VGGT consistency <= {max_rot_err} deg")

    jobs = []
    for idx in good_idxs:
        jobs.append((idx, 0, _pad_square_png_b64(i1s[idx], size=512)))
        jobs.append((idx, 1, _pad_square_png_b64(i2s[idx], size=512)))

    llm = LLM(
        model=QWEN3_REPO,
        revision=QWEN3_REV,
        dtype="bfloat16",
        max_model_len=4096,
        limit_mm_per_prompt={"image": 1},
        gpu_memory_utilization=0.90,
        seed=0,
    )
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=200, seed=0)
    convs = [
        [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": b64}}, {"type": "text", "text": DETECT_PROMPT}]}]
        for _, _, b64 in jobs
    ]
    t0 = time.time()
    outputs = llm.chat(messages=convs, sampling_params=sp)
    print(f"[RE10K boot] vLLM 2D detection on {len(jobs)} images finished in {time.time()-t0:.1f}s")

    # Group lifted 3D objects by pair_idx and view_idx
    lifted_by_pair: dict[int, dict[int, list[dict[str, Any]]]] = collections.defaultdict(lambda: {0: [], 1: []})
    for (idx, view_idx, _), out in zip(jobs, outputs):
        txt = out.outputs[0].text if out.outputs else ""
        dets = _parse_detections(txt)
        for d in dets:
            res = _lift_box_16x16(d["bbox_2d"], p1_all[idx, view_idx], p2_all[idx, view_idx], cf_all[idx, view_idx])
            if res is None:
                continue
            X1, X2, cf = res
            lifted_by_pair[idx][view_idx].append({"label": d["label"], "X1": X1, "X2": X2, "conf": cf})

    def _quadrant(X: Any) -> str | None:
        x, _, z = float(X[0]), float(X[1]), float(X[2])
        r = math.hypot(x, z)
        if r < 1e-4:
            return None
        # Clear margin from axes (>= 12 deg away from 0/90/180/270!)
        if abs(x) / r < 0.20 or abs(z) / r < 0.20:
            return None
        fb = "front" if z > 0 else "back"
        lr = "right" if x > 0 else "left"
        return f"{fb} {lr}"

    def _cardinal_from_dxz(dx: float, dz: float) -> str | None:
        r = math.hypot(dx, dz)
        if r < 1e-4 or abs(dx) / r < 0.22 or abs(dz) / r < 0.22:
            return None
        ns = "north" if dz > 0 else "south"
        ew = "east" if dx > 0 else "west"
        return f"{ns}{ew}"

    cam_obj_recs = []
    cross_oo_recs = []
    co_quad_counts = collections.Counter()
    oo_cam1_quad_counts = collections.Counter()
    oo_card_counts = collections.Counter()

    for idx in good_idxs:
        objs_v0 = lifted_by_pair[idx][0]
        objs_v1 = lifted_by_pair[idx][1]
        # Compute pair median scene scale for margin checks
        med_scale = float(np.median(np.linalg.norm(p1_all[idx].reshape(-1, 3), axis=1)))
        if med_scale < 1e-3:
            continue

        # 1. Natural Cam.-Obj. records:
        #    Object detected in Image 1 -> queried relative to Camera 2 (X2)
        #    Object detected in Image 2 -> queried relative to Camera 1 (X1)
        labels_v0 = {o["label"] for o in objs_v0}
        labels_v1 = {o["label"] for o in objs_v1}
        for o in objs_v0:
            q = _quadrant(o["X2"])
            if q is not None and float(np.linalg.norm(o["X2"][[0, 2]])) >= 0.15 * med_scale:
                cam_obj_recs.append(
                    {
                        "pair_idx": idx,
                        "src_view": 1,
                        "query_cam": 2,
                        "label": o["label"],
                        "quadrant": q,
                        "X_query": [round(float(v), 4) for v in o["X2"]],
                        "conf": round(o["conf"], 2),
                    }
                )
                co_quad_counts[q] += 1
        for o in objs_v1:
            q = _quadrant(o["X1"])
            if q is not None and float(np.linalg.norm(o["X1"][[0, 2]])) >= 0.15 * med_scale:
                cam_obj_recs.append(
                    {
                        "pair_idx": idx,
                        "src_view": 2,
                        "query_cam": 1,
                        "label": o["label"],
                        "quadrant": q,
                        "X_query": [round(float(v), 4) for v in o["X1"]],
                        "conf": round(o["conf"], 2),
                    }
                )
                co_quad_counts[q] += 1

        # 2. TRUE CROSS-VIEW Obj.-Obj. records (Object A exclusively labeled in Image 1, Object B in Image 2!)
        for o1 in objs_v0:
            for o2 in objs_v1:
                if o1["label"] == o2["label"]:
                    continue
                # Avoid ambiguous same-class labels appearing in both views
                if o1["label"] in labels_v1 or o2["label"] in labels_v0:
                    continue
                d1 = o2["X1"] - o1["X1"]  # target(o2) relative to anchor(o1) in Camera 1 frame
                d2 = o2["X2"] - o1["X2"]  # target(o2) relative to anchor(o1) in Camera 2 frame
                dist_xz = math.hypot(float(d1[0]), float(d1[2]))
                if dist_xz < 0.20 * med_scale:
                    continue
                q_c1 = _quadrant(d1)
                q_c2 = _quadrant(d2)
                card_c1 = _cardinal_from_dxz(float(d1[0]), float(d1[2]))
                if q_c1 is None or card_c1 is None:
                    continue
                cross_oo_recs.append(
                    {
                        "pair_idx": idx,
                        "anchor_label": o1["label"],
                        "target_label": o2["label"],
                        "anchor_view": 1,
                        "target_view": 2,
                        "quad_cam1": q_c1,
                        "quad_cam2": q_c2,
                        "cardinal_cam1": card_c1,
                        "d_cam1": [round(float(v), 4) for v in d1],
                        "d_cam2": [round(float(v), 4) for v in d2],
                    }
                )
                oo_cam1_quad_counts[q_c1] += 1
                oo_card_counts[card_c1] += 1

    with (out_dir / "re10k_cam_obj.jsonl").open("w", encoding="utf-8") as f:
        for r in cam_obj_recs:
            f.write(json.dumps(r) + "\n")
    with (out_dir / "re10k_cross_obj_obj.jsonl").open("w", encoding="utf-8") as f:
        for r in cross_oo_recs:
            f.write(json.dumps(r) + "\n")
    vol.commit()

    stats = {
        "n_good_pairs": len(good_idxs),
        "n_cam_obj": len(cam_obj_recs),
        "cam_obj_natural_quadrants": dict(co_quad_counts),
        "n_cross_obj_obj": len(cross_oo_recs),
        "cross_obj_obj_cam1_quads": dict(oo_cam1_quad_counts),
        "cross_obj_obj_cardinals": dict(oo_card_counts),
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "re10k_boot_stats.json").write_text(json.dumps(stats, indent=2))
    vol.commit()
    print(f"[RE10K boot] DONE: {json.dumps(stats, indent=2)}")
    return stats


@app.local_entrypoint()
def main(step: str = "all"):
    out_dir = LOCAL_PKG_DIR / "outputs" / "act8_wide_baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    if step in ("mine", "all"):
        report["mine"] = mine_re10k_wide_pairs.remote(n_chunks=120, max_pairs=1600)
    if step in ("vggt", "all"):
        report["vggt"] = extract_re10k_vggt.remote()
    if step in ("boot", "all"):
        report["boot"] = bootstrap_re10k_3d_qa.remote(max_rot_err=20.0)
    (out_dir / "re10k_pipeline_stats.json").write_text(json.dumps(report, indent=2))
    print("\n=== ACT 8 RE10K BOOTSTRAP COMPLETE ===")
    print(json.dumps(report, indent=2))
