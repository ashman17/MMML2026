"""Phase 1: Extract and cache spatially aligned VGGT-1B + SigLIP2 multimodal features on Modal L40S.

Supports:
  - `--pilot` (32 samples, <30s, ~$0.03): verifies exact tensor shapes, zero NaNs, and throughput.
  - Full extraction: balanced 6,000 SAT-train pairs + all SAT-val (1,294), SAT-test (46),
    and BLINK Multi-view_Reasoning val (133) cached to `/vol/feature_cache/`.

Strict rules:
  - MMSI-Bench is NEVER touched here.
  - Queries never contain answer choices.
  - Both VGGT (518x518) and SigLIP2 (384x384) receive the EXACT same square-padded RGB images
    so the 8x8 pooled grids are pixel-for-pixel spatially aligned.
"""

from __future__ import annotations

import collections
import io
import json
import random
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "mmml-idea6-phase1-extract"
VOLUME_NAME = "mmml-idea6-geoground-vggt"
VOLUME_MOUNT = "/vol"

VGGT_REPO = "facebook/VGGT-1B"
VGGT_REV = "860abec7937da0a4c03c41d3c269c366e82abdf9"
SIGLIP_REPO = "google/siglip2-so400m-patch14-384"
SIGLIP_REV = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"

GRID_SIZE = 8
VGGT_IMG_SIZE = 518

LOCAL_PKG_DIR = Path(__file__).resolve().parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "transformers>=4.49.0,<5.0.0",
        "accelerate>=1.0.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.26.0",
        "einops>=0.8.0",
        "timm>=1.0.0",
        "pyarrow>=18.0.0",
        "pillow>=10.0.0",
        "numpy>=1.26.0,<2.3.0",
        "datasets>=3.0.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/facebookresearch/vggt.git /opt/vggt",
        "pip install --no-deps -e /opt/vggt",
    )
    .env(
        {
            "HF_HOME": f"{VOLUME_MOUNT}/hf_cache",
            "HF_DATASETS_CACHE": f"{VOLUME_MOUNT}/hf_cache/datasets",
            "PYTHONPATH": "/root",
        }
    )
    .add_local_dir(str(LOCAL_PKG_DIR), remote_path="/root/idea6_geoground_vggt")
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def pad_to_square_rgb(img: Any) -> Any:
    from PIL import Image, ImageOps

    im = ImageOps.exif_transpose(img).convert("RGB")
    w, h = im.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(im, ((side - w) // 2, (side - h) // 2))
    return canvas


def decode_image_item(raw: Any) -> Any:
    from PIL import Image

    if isinstance(raw, Image.Image):
        return pad_to_square_rgb(raw)
    if isinstance(raw, dict) and "bytes" in raw:
        raw = raw["bytes"]
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return pad_to_square_rgb(Image.open(io.BytesIO(bytes(raw))))
    raise TypeError(f"Unsupported image item type: {type(raw)}")


def _load_sat_samples(
    parquet_path: Path,
    max_cam: int | None,
    max_obj: int | None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Read 2-image SAT samples using batched PyArrow (avoids Arrow >2GB nested list overflow).

    If max_cam / max_obj are given, performs deterministic class-balanced sampling across
    the 7 camera-motion classes and across (static vs moved x 4 directions) for obj_movement.
    """
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from idea6_geoground_vggt.labels import parse_sat_row

    pf = pq.ParquetFile(parquet_path)

    # Pass 1 (fast, no image decoding): scan metadata columns to select balanced row indices
    meta_cols = ["question_type", "question", "answers", "correct_answer"]
    has_img = "image_bytes" in pf.schema_arrow.names
    assert has_img, f"Missing image_bytes in {parquet_path}"

    cam_buckets: dict[str, list[int]] = collections.defaultdict(list)
    obj_buckets: dict[str, list[int]] = collections.defaultdict(list)
    parsed_by_idx: dict[int, Any] = {}

    row_idx = 0
    for batch in pf.iter_batches(batch_size=128, columns=meta_cols + ["image_bytes"]):
        n = batch.num_rows
        lens = pc.list_value_length(batch.column("image_bytes")).to_pylist()
        qts = batch.column("question_type").to_pylist()
        qs = batch.column("question").to_pylist()
        anss = batch.column("answers").to_pylist()
        golds = batch.column("correct_answer").to_pylist()

        for i in range(n):
            n_img = int(lens[i]) if lens[i] is not None else 0
            if n_img == 2:
                tgt = parse_sat_row(qts[i], qs[i], anss[i] or [], golds[i], n_img)
                if tgt is not None:
                    parsed_by_idx[row_idx] = tgt
                    if tgt.task_group == "cam_motion":
                        cam_buckets[tgt.raw_label].append(row_idx)
                    else:
                        if tgt.obj_moved == 0:
                            bkey = "static"
                        else:
                            bkey = f"moved_{tgt.obj_lat}_{tgt.obj_depth}"
                        obj_buckets[bkey].append(row_idx)
            row_idx += 1

    rng = random.Random(seed)
    selected_indices: set[int] = set()

    # Sample camera motion balanced across classes
    if max_cam is None:
        for idxs in cam_buckets.values():
            selected_indices.update(idxs)
    else:
        keys = sorted(cam_buckets.keys())
        per_bucket = max(1, max_cam // max(1, len(keys)))
        leftover_pool: list[int] = []
        picked_cam: list[int] = []
        for k in keys:
            pool = list(cam_buckets[k])
            rng.shuffle(pool)
            take = pool[:per_bucket]
            picked_cam.extend(take)
            leftover_pool.extend(pool[per_bucket:])
        if len(picked_cam) < max_cam and leftover_pool:
            rng.shuffle(leftover_pool)
            picked_cam.extend(leftover_pool[: max_cam - len(picked_cam)])
        selected_indices.update(picked_cam[:max_cam])

    # Sample object motion: 50% static, 50% moved balanced across (lat, depth) quadrants
    if max_obj is None:
        for idxs in obj_buckets.values():
            selected_indices.update(idxs)
    else:
        static_pool = list(obj_buckets.get("static", []))
        rng.shuffle(static_pool)
        n_static = min(len(static_pool), max_obj // 2)
        picked_obj = static_pool[:n_static]

        moved_keys = sorted(k for k in obj_buckets if k != "static")
        rem = max_obj - len(picked_obj)
        per_m = max(1, rem // max(1, len(moved_keys)))
        m_leftover: list[int] = []
        for k in moved_keys:
            pool = list(obj_buckets[k])
            rng.shuffle(pool)
            picked_obj.extend(pool[:per_m])
            m_leftover.extend(pool[per_m:])
        if len(picked_obj) < max_obj and m_leftover:
            rng.shuffle(m_leftover)
            picked_obj.extend(m_leftover[: max_obj - len(picked_obj)])
        selected_indices.update(picked_obj[:max_obj])

    print(
        f"[{parquet_path.name}] Selected {len(selected_indices)} 2-image samples "
        f"(cam buckets={ {k: len(v) for k, v in cam_buckets.items()} }, "
        f"obj buckets={ {k: len(v) for k, v in obj_buckets.items()} })"
    )

    # Pass 2: read image bytes ONLY for selected indices
    samples: list[dict[str, Any]] = []
    row_idx = 0
    for batch in pf.iter_batches(batch_size=128, columns=["image_bytes"]):
        n = batch.num_rows
        batch_indices = [i for i in range(n) if (row_idx + i) in selected_indices]
        if batch_indices:
            imgs_col = batch.column("image_bytes").to_pylist()
            for i in batch_indices:
                gidx = row_idx + i
                tgt = parsed_by_idx[gidx]
                pair = imgs_col[i]
                samples.append(
                    {
                        "sample_id": f"{parquet_path.stem}_{gidx}",
                        "img1_raw": pair[0],
                        "img2_raw": pair[1],
                        "target": tgt,
                    }
                )
        row_idx += n

    return samples


def _load_blink_multiview(max_rows: int | None = None) -> list[dict[str, Any]]:
    from datasets import load_dataset
    from idea6_geoground_vggt.labels import parse_blink_multiview_row

    ds = load_dataset("BLINK-Benchmark/BLINK", "Multi-view_Reasoning", split="val")
    samples: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        tgt = parse_blink_multiview_row(row["question"], row["choices"], row["answer"])
        if tgt is None:
            continue
        samples.append(
            {
                "sample_id": str(row.get("idx", f"blink_mv_{i}")),
                "img1_raw": row["image_1"],
                "img2_raw": row["image_2"],
                "target": tgt,
            }
        )
        if max_rows is not None and len(samples) >= max_rows:
            break
    print(f"[BLINK Multi-view_Reasoning val] Loaded {len(samples)} 2-image samples")
    return samples


class DualBackboneExtractor:
    """Runs frozen VGGT-1B + frozen SigLIP2-SO400M on spatially aligned square-padded image pairs."""

    def __init__(self, device: str = "cuda"):
        import sys
        import torch
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoProcessor

        sys.path.insert(0, "/opt/vggt")
        from vggt.models.vggt import VGGT
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        self.device = device
        self.pose_encoding_to_extri_intri = pose_encoding_to_extri_intri

        print(f"Loading VGGT-1B ({VGGT_REV[:10]})...")
        weight_path = hf_hub_download(VGGT_REPO, "model.safetensors", revision=VGGT_REV)
        self.vggt = VGGT().eval()
        self.vggt.load_state_dict(load_file(weight_path))
        self.vggt.to(device)

        print(f"Loading SigLIP2 ({SIGLIP_REV[:10]})...")
        self.siglip_proc = AutoProcessor.from_pretrained(SIGLIP_REPO, revision=SIGLIP_REV)
        self.siglip = AutoModel.from_pretrained(
            SIGLIP_REPO, revision=SIGLIP_REV, torch_dtype=torch.bfloat16
        ).eval().to(device)

    def extract_batch(self, batch_samples: list[dict[str, Any]]) -> dict[str, Any]:
        import numpy as np
        import torch
        import torch.nn.functional as F
        from PIL import Image

        B = len(batch_samples)
        sq_imgs_1 = [decode_image_item(s["img1_raw"]) for s in batch_samples]
        sq_imgs_2 = [decode_image_item(s["img2_raw"]) for s in batch_samples]
        queries = [s["target"].query_text for s in batch_samples]

        # 1. VGGT-1B forward pass: (B, 2, 3, 518, 518) in [0, 1]
        vggt_arr = np.empty((B, 2, VGGT_IMG_SIZE, VGGT_IMG_SIZE, 3), dtype=np.uint8)
        for i in range(B):
            vggt_arr[i, 0] = np.asarray(
                sq_imgs_1[i].resize((VGGT_IMG_SIZE, VGGT_IMG_SIZE), Image.Resampling.BICUBIC)
            )
            vggt_arr[i, 1] = np.asarray(
                sq_imgs_2[i].resize((VGGT_IMG_SIZE, VGGT_IMG_SIZE), Image.Resampling.BICUBIC)
            )
        vggt_in = torch.from_numpy(vggt_arr).permute(0, 1, 4, 2, 3).to(self.device).float() / 255.0

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            agg_tokens_list, patch_start_idx = self.vggt.aggregator(vggt_in)
            pose_enc = self.vggt.camera_head(agg_tokens_list)[-1]
            world_points, world_points_conf = self.vggt.point_head(
                agg_tokens_list, vggt_in, patch_start_idx
            )

        # Camera extrinsics in fp32: (B, 2, 3, 4), Camera 1 is world origin
        extrinsic, _ = self.pose_encoding_to_extri_intri(
            pose_enc.float(), (VGGT_IMG_SIZE, VGGT_IMG_SIZE)
        )
        # Ensure Camera 1 is exact identity by computing relative transform T_2 <- T_1
        # T_cam1->world = inv(E1); T_world->cam2 = E2 => E_rel = E2 @ inv(E1)
        R1 = extrinsic[:, 0, :, :3]  # (B, 3, 3)
        t1 = extrinsic[:, 0, :, 3]   # (B, 3)
        R2_raw = extrinsic[:, 1, :, :3]
        t2_raw = extrinsic[:, 1, :, 3]
        R2 = torch.bmm(R2_raw, R1.transpose(1, 2))  # (B, 3, 3)
        t2 = t2_raw - torch.bmm(R2, t1.unsqueeze(-1)).squeeze(-1)  # (B, 3)

        # Pool VGGT last-layer tokens: cam token (index 0) & patch tokens (37x37 -> 8x8)
        last_tok = agg_tokens_list[-1].float()  # (B, 2, patch_start_idx + 1369, 2048)
        vggt_cam = last_tok[:, :, 0, :]  # (B, 2, 2048)
        patch_tok = last_tok[:, :, patch_start_idx:, :]  # (B, 2, H_p*W_p, 2048)
        side_p = int(round(patch_tok.shape[2] ** 0.5))
        assert side_p * side_p == patch_tok.shape[2], f"Non-square VGGT patches: {patch_tok.shape}"
        patch_tok_2d = patch_tok.reshape(B * 2, side_p, side_p, -1).permute(0, 3, 1, 2)
        vggt_patch = (
            F.adaptive_avg_pool2d(patch_tok_2d, (GRID_SIZE, GRID_SIZE))
            .permute(0, 2, 3, 1)
            .reshape(B, 2, GRID_SIZE * GRID_SIZE, -1)
        )  # (B, 2, 64, 2048)

        # Pool dense 3D world_points (B, 2, 518, 518, 3) & confidence (B, 2, 518, 518) -> 8x8
        wp = world_points.float()  # (B, 2, H, W, 3)
        wc = world_points_conf.float().clamp(min=1e-4)  # (B, 2, H, W)
        # Transform world_points into exact Camera 1 frame (in case E1 != I numerically)
        wp_flat = wp.reshape(B, -1, 3)
        wp_c1 = torch.bmm(wp_flat, R1.transpose(1, 2)) + t1.unsqueeze(1)
        wp_c1 = wp_c1.reshape(B * 2, VGGT_IMG_SIZE, VGGT_IMG_SIZE, 3).permute(0, 3, 1, 2)
        wc_2d = wc.reshape(B * 2, 1, VGGT_IMG_SIZE, VGGT_IMG_SIZE)

        # Confidence-weighted spatial pooling of 3D coordinates
        num_c1 = F.adaptive_avg_pool2d(wp_c1 * wc_2d, (GRID_SIZE, GRID_SIZE))
        den_c = F.adaptive_avg_pool2d(wc_2d, (GRID_SIZE, GRID_SIZE)).clamp(min=1e-4)
        pts_cam1 = (num_c1 / den_c).permute(0, 2, 3, 1).reshape(B, 2, GRID_SIZE * GRID_SIZE, 3)
        pts_conf = den_c.permute(0, 2, 3, 1).reshape(B, 2, GRID_SIZE * GRID_SIZE, 1)

        # Transform pts_cam1 into Camera 2's coordinate frame: X_cam2 = R2 @ X_cam1 + t2
        pts_cam1_flat = pts_cam1.reshape(B, 2 * GRID_SIZE * GRID_SIZE, 3)
        pts_cam2 = (
            torch.bmm(pts_cam1_flat, R2.transpose(1, 2)) + t2.unsqueeze(1)
        ).reshape(B, 2, GRID_SIZE * GRID_SIZE, 3)

        # 2. SigLIP2-SO400M forward pass on exact same square-padded images + neutral text queries
        flat_imgs = []
        for i in range(B):
            flat_imgs.append(sq_imgs_1[i])
            flat_imgs.append(sq_imgs_2[i])

        img_inputs = self.siglip_proc(images=flat_imgs, return_tensors="pt")
        txt_inputs = self.siglip_proc(
            text=queries, padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        )
        img_inputs = {k: v.to(self.device) for k, v in img_inputs.items()}
        txt_inputs = {k: v.to(self.device) for k, v in txt_inputs.items()}

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            vis_out = self.siglip.vision_model(pixel_values=img_inputs["pixel_values"])
            sig_tok = vis_out.last_hidden_state.float()  # (B*2, 729, 1152)
            q_emb = self.siglip.get_text_features(**txt_inputs).float()  # (B, 1152)

        side_s = int(round(sig_tok.shape[1] ** 0.5))
        assert side_s * side_s == sig_tok.shape[1], f"Non-square SigLIP2 patches: {sig_tok.shape}"
        sig_2d = sig_tok.reshape(B * 2, side_s, side_s, -1).permute(0, 3, 1, 2)
        siglip_patch = (
            F.adaptive_avg_pool2d(sig_2d, (GRID_SIZE, GRID_SIZE))
            .permute(0, 2, 3, 1)
            .reshape(B, 2, GRID_SIZE * GRID_SIZE, -1)
        )  # (B, 2, 64, 1152)

        return {
            "vggt_patch": vggt_patch.cpu().to(torch.float16),
            "vggt_cam": vggt_cam.cpu().to(torch.float16),
            "pts_cam1": pts_cam1.cpu().to(torch.float16),
            "pts_cam2": pts_cam2.cpu().to(torch.float16),
            "pts_conf": pts_conf.cpu().to(torch.float16),
            "R2": R2.cpu().to(torch.float32),
            "t2": t2.cpu().to(torch.float32),
            "siglip_patch": siglip_patch.cpu().to(torch.float16),
            "query_emb": q_emb.cpu().to(torch.float16),
        }


def _extract_and_save_split(
    extractor: DualBackboneExtractor,
    split_name: str,
    samples: list[dict[str, Any]],
    out_dir: Path,
    batch_size: int = 4,
) -> dict[str, Any]:
    import torch

    out_path = out_dir / f"{split_name}.pt"
    if out_path.exists():
        print(f"[{split_name}] Already cached at {out_path}; skipping.")
        return {"split": split_name, "skipped": True, "path": str(out_path)}

    t0 = time.time()
    buf: dict[str, list[torch.Tensor]] = collections.defaultdict(list)
    target_keys = ["cam_lat", "cam_fwd", "cam_yaw", "cam_static", "obj_moved", "obj_lat", "obj_depth"]
    tgt_lists: dict[str, list[int]] = {k: [] for k in target_keys}
    meta: list[dict[str, Any]] = []

    N = len(samples)
    for start in range(0, N, batch_size):
        chunk = samples[start : start + batch_size]
        feats = extractor.extract_batch(chunk)
        for k, v in feats.items():
            if not torch.isfinite(v.float()).all():
                raise ValueError(f"Non-finite values in {split_name} feature {k} at idx {start}")
            buf[k].append(v)
        for s in chunk:
            t = s["target"]
            for tk in target_keys:
                tgt_lists[tk].append(int(getattr(t, tk)))
            meta.append({"sample_id": s["sample_id"], **t.to_dict()})

        done = min(start + batch_size, N)
        if done % 200 == 0 or done == N:
            dt = time.time() - t0
            print(f"[{split_name}] {done}/{N} pairs extracted ({done / max(dt, 1e-6):.2f} pairs/s)")

    payload = {k: torch.cat(vs, dim=0) for k, vs in buf.items()}
    payload["targets"] = {k: torch.tensor(v, dtype=torch.long) for k, v in tgt_lists.items()}
    payload["meta"] = meta
    payload["config"] = {
        "vggt_repo": VGGT_REPO,
        "vggt_rev": VGGT_REV,
        "siglip_repo": SIGLIP_REPO,
        "siglip_rev": SIGLIP_REV,
        "grid_size": GRID_SIZE,
    }

    tmp_path = out_dir / f".{split_name}.pt.tmp"
    torch.save(payload, tmp_path)
    tmp_path.replace(out_path)
    dt = time.time() - t0
    size_mb = out_path.stat().st_size / 1e6
    shapes = {k: list(v.shape) for k, v in payload.items() if isinstance(v, torch.Tensor)}
    print(f"[{split_name}] Saved {out_path} ({size_mb:.1f} MB) in {dt:.1f}s | shapes={shapes}")
    return {
        "split": split_name,
        "n_samples": N,
        "seconds": round(dt, 2),
        "pairs_per_sec": round(N / max(dt, 1e-6), 2),
        "size_mb": round(size_mb, 2),
        "shapes": shapes,
    }


@app.function(
    image=image,
    gpu="L40S",
    volumes={VOLUME_MOUNT: vol},
    cpu=4,
    memory=32768,
    timeout=3600,
)
def run_extraction(pilot: bool = True, n_train_cam: int = 3600, n_train_obj: int = 2400) -> dict:
    sat_dir = Path(VOLUME_MOUNT) / "sat_parquet"
    out_dir = Path(VOLUME_MOUNT) / ("feature_cache_pilot" if pilot else "feature_cache")
    out_dir.mkdir(parents=True, exist_ok=True)

    extractor = DualBackboneExtractor(device="cuda")
    stats: dict[str, Any] = {"pilot": pilot, "splits": {}}

    if pilot:
        val_samples = _load_sat_samples(sat_dir / "SAT_val.parquet", max_cam=8, max_obj=8, seed=42)
        blink_samples = _load_blink_multiview(max_rows=16)
        stats["splits"]["pilot_sat_val"] = _extract_and_save_split(
            extractor, "pilot_sat_val", val_samples, out_dir, batch_size=4
        )
        stats["splits"]["pilot_blink_mv"] = _extract_and_save_split(
            extractor, "pilot_blink_mv", blink_samples, out_dir, batch_size=4
        )
        vol.commit()
        return stats

    # Full Phase 1 extraction (strictly non-MMSI!)
    # 1. Real-image validation sets first (fast)
    sat_test_samples = _load_sat_samples(sat_dir / "SAT_test.parquet", max_cam=None, max_obj=None)
    stats["splits"]["sat_test"] = _extract_and_save_split(
        extractor, "sat_test", sat_test_samples, out_dir, batch_size=4
    )
    vol.commit()

    blink_samples = _load_blink_multiview(max_rows=None)
    stats["splits"]["blink_mv"] = _extract_and_save_split(
        extractor, "blink_mv", blink_samples, out_dir, batch_size=4
    )
    vol.commit()

    # 2. In-domain SAT validation (all 1,294 2-image pairs)
    sat_val_samples = _load_sat_samples(sat_dir / "SAT_val.parquet", max_cam=None, max_obj=None)
    stats["splits"]["sat_val"] = _extract_and_save_split(
        extractor, "sat_val", sat_val_samples, out_dir, batch_size=4
    )
    vol.commit()

    # 3. Balanced SAT training split (6,000 2-image pairs: 3,600 cam_motion + 2,400 obj_motion)
    sat_train_samples = _load_sat_samples(
        sat_dir / "SAT_train.parquet", max_cam=n_train_cam, max_obj=n_train_obj, seed=42
    )
    stats["splits"]["sat_train"] = _extract_and_save_split(
        extractor, "sat_train", sat_train_samples, out_dir, batch_size=4
    )
    vol.commit()

    (out_dir / "extract_stats.json").write_text(json.dumps(stats, indent=2))
    vol.commit()
    return stats


@app.local_entrypoint()
def main(pilot: bool = True, n_train_cam: int = 3600, n_train_obj: int = 2400):
    stats = run_extraction.remote(pilot=pilot, n_train_cam=n_train_cam, n_train_obj=n_train_obj)
    fname = "phase1_pilot_stats.json" if pilot else "phase1_extract_stats.json"
    out_path = Path(__file__).resolve().parent / fname
    out_path.write_text(json.dumps(stats, indent=2))
    print("\n=== EXTRACTION STATS ===")
    print(json.dumps(stats, indent=2))
