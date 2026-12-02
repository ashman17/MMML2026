"""Phases 3 & 4 (RUN ONLY AFTER GATE 1 PASSES): Held-out MMSI-Bench Evaluation.

Strict anti-leakage protocol:
- Only an answer-free bundle (`mmsi_target_inputs.parquet`, containing id, question_type,
  question, stem, and 768px PNG images — NO gold answers) is uploaded to Modal.
- Grounding models receive ONLY (Image 1, Image 2, stem) — NEVER A/B/C/D options.
- Frozen Qwen/Qwen3-VL-8B-Instruct (pinned revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b)
  evaluates all 5 controlled conditions on the exact same 329 held-out MMSI-Bench items:
    1. raw
    2. vggt_heuristic
    3. no_vggt
    4. shuffled
    5. geoground_vggt
- Scoring happens strictly locally post-hoc via `mmsi_eval_utils.score_predictions()`.
"""

from __future__ import annotations

import base64
import collections
import io
import json
import random
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "mmml-idea6-phase34-mmsi-eval"
VOLUME_NAME = "mmml-idea6-geoground-vggt"
VOLUME_MOUNT = "/vol"

VGGT_REPO = "facebook/VGGT-1B"
VGGT_REV = "860abec7937da0a4c03c41d3c269c366e82abdf9"
SIGLIP_REPO = "google/siglip2-so400m-patch14-384"
SIGLIP_REV = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"

QWEN3_REPO = "Qwen/Qwen3-VL-8B-Instruct"
QWEN3_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
QWEN25_REPO = "Qwen/Qwen2.5-VL-7B-Instruct"
QWEN25_REV = "cc594898137f460bfe9f0759e9844b3ce807cfb5"

GRID_SIZE = 8
VGGT_IMG_SIZE = 518

LOCAL_PKG_DIR = Path(__file__).resolve().parent

# Reuse exact Phase 1 image layer stack for VGGT + SigLIP2 (cached on Modal!)
vggt_image = (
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

# Dedicated clean vLLM image for Qwen3-VL-8B / Qwen2.5-VL-7B inference
vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm>=0.11.0",
        "pyarrow>=18.0.0",
        "pillow>=10.0.0",
        "qwen-vl-utils>=0.0.10",
    )
    .env(
        {
            "HF_HOME": f"{VOLUME_MOUNT}/hf_cache",
            "VLLM_USE_V1": "1",
            "PYTHONPATH": "/root",
        }
    )
    .add_local_dir(str(LOCAL_PKG_DIR), remote_path="/root/idea6_geoground_vggt")
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _pad_to_square_rgb(raw_png: bytes) -> Any:
    from PIL import Image, ImageOps

    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_png))).convert("RGB")
    w, h = im.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(im, ((side - w) // 2, (side - h) // 2))
    return canvas


@app.function(
    image=vggt_image,
    gpu="L40S",
    volumes={VOLUME_MOUNT: vol},
    cpu=4,
    memory=32768,
    timeout=1800,
)
def extract_mmsi_and_generate_groundings(
    bundle_bytes: bytes,
    conf_threshold: float = 0.55,
    ckpt_tag: str = "",
) -> list[dict[str, Any]]:
    """Phase 3: Extract VGGT+SigLIP2 on 329 answer-free MMSI items & generate all grounding strings."""
    import sys
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoProcessor

    from idea6_geoground_vggt.labels import (
        extract_target_object_query,
        format_learned_grounding,
        format_vggt_heuristic_hint,
    )
    from idea6_geoground_vggt.model import GeoGroundVGGT

    sys.path.insert(0, "/opt/vggt")
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    eval_dir = Path(VOLUME_MOUNT) / "mmsi_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = eval_dir / "mmsi_target_inputs.parquet"
    bundle_path.write_bytes(bundle_bytes)

    tbl = pq.read_table(bundle_path)
    N = tbl.num_rows
    ids = tbl["id"].to_pylist()
    cats = tbl["question_type"].to_pylist()
    stems = tbl["stem"].to_pylist()
    img1s = tbl["image_1_png"].to_pylist()
    img2s = tbl["image_2_png"].to_pylist()
    print(f"Loaded {N} answer-free MMSI-Bench target items.")

    feat_cache_path = eval_dir / "mmsi_features.pt"
    if feat_cache_path.exists():
        print(f"Reusing cached MMSI features from {feat_cache_path}")
        feats = torch.load(feat_cache_path, map_location="cpu", weights_only=False)
    else:
        device = "cuda"
        print("Loading VGGT-1B + SigLIP2...")
        weight_path = hf_hub_download(VGGT_REPO, "model.safetensors", revision=VGGT_REV)
        vggt = VGGT().eval()
        vggt.load_state_dict(load_file(weight_path))
        vggt.to(device)

        siglip_proc = AutoProcessor.from_pretrained(SIGLIP_REPO, revision=SIGLIP_REV)
        siglip = AutoModel.from_pretrained(
            SIGLIP_REPO, revision=SIGLIP_REV, torch_dtype=torch.bfloat16
        ).eval().to(device)

        buf = collections.defaultdict(list)
        batch_size = 4
        t0 = time.time()
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            B = end - start
            sq1 = [_pad_to_square_rgb(img1s[i]) for i in range(start, end)]
            sq2 = [_pad_to_square_rgb(img2s[i]) for i in range(start, end)]
            q_batch = [extract_target_object_query(stems[i]) for i in range(start, end)]

            vggt_arr = np.empty((B, 2, VGGT_IMG_SIZE, VGGT_IMG_SIZE, 3), dtype=np.uint8)
            for j in range(B):
                vggt_arr[j, 0] = np.asarray(sq1[j].resize((VGGT_IMG_SIZE, VGGT_IMG_SIZE), Image.Resampling.BICUBIC))
                vggt_arr[j, 1] = np.asarray(sq2[j].resize((VGGT_IMG_SIZE, VGGT_IMG_SIZE), Image.Resampling.BICUBIC))
            vggt_in = torch.from_numpy(vggt_arr).permute(0, 1, 4, 2, 3).to(device).float() / 255.0

            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                agg_list, ps_idx = vggt.aggregator(vggt_in)
                pose_enc = vggt.camera_head(agg_list)[-1]
                world_pts, world_conf = vggt.point_head(agg_list, vggt_in, ps_idx)

            extrinsic, _ = pose_encoding_to_extri_intri(pose_enc.float(), (VGGT_IMG_SIZE, VGGT_IMG_SIZE))
            R1, t1 = extrinsic[:, 0, :, :3], extrinsic[:, 0, :, 3]
            R2_raw, t2_raw = extrinsic[:, 1, :, :3], extrinsic[:, 1, :, 3]
            R2 = torch.bmm(R2_raw, R1.transpose(1, 2))
            t2 = t2_raw - torch.bmm(R2, t1.unsqueeze(-1)).squeeze(-1)

            last_tok = agg_list[-1].float()
            vggt_cam = last_tok[:, :, 0, :]
            patch_tok = last_tok[:, :, ps_idx:, :]
            side_p = int(round(patch_tok.shape[2] ** 0.5))
            patch_2d = patch_tok.reshape(B * 2, side_p, side_p, -1).permute(0, 3, 1, 2)
            vggt_patch = (
                F.adaptive_avg_pool2d(patch_2d, (GRID_SIZE, GRID_SIZE))
                .permute(0, 2, 3, 1)
                .reshape(B, 2, GRID_SIZE * GRID_SIZE, -1)
            )

            wp = world_pts.float().reshape(B, -1, 3)
            wp_c1 = (torch.bmm(wp, R1.transpose(1, 2)) + t1.unsqueeze(1)).reshape(
                B * 2, VGGT_IMG_SIZE, VGGT_IMG_SIZE, 3
            ).permute(0, 3, 1, 2)
            wc_2d = world_conf.float().clamp(min=1e-4).reshape(B * 2, 1, VGGT_IMG_SIZE, VGGT_IMG_SIZE)
            num_c1 = F.adaptive_avg_pool2d(wp_c1 * wc_2d, (GRID_SIZE, GRID_SIZE))
            den_c = F.adaptive_avg_pool2d(wc_2d, (GRID_SIZE, GRID_SIZE)).clamp(min=1e-4)
            pts_cam1 = (num_c1 / den_c).permute(0, 2, 3, 1).reshape(B, 2, GRID_SIZE * GRID_SIZE, 3)
            pts_conf = den_c.permute(0, 2, 3, 1).reshape(B, 2, GRID_SIZE * GRID_SIZE, 1)
            pts_cam2 = (
                torch.bmm(pts_cam1.reshape(B, 2 * GRID_SIZE * GRID_SIZE, 3), R2.transpose(1, 2))
                + t2.unsqueeze(1)
            ).reshape(B, 2, GRID_SIZE * GRID_SIZE, 3)

            flat_imgs = []
            for j in range(B):
                flat_imgs.extend([sq1[j], sq2[j]])
            img_in = {k: v.to(device) for k, v in siglip_proc(images=flat_imgs, return_tensors="pt").items()}
            txt_in = {
                k: v.to(device)
                for k, v in siglip_proc(
                    text=q_batch, padding="max_length", max_length=64, truncation=True, return_tensors="pt"
                ).items()
            }
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                sig_tok = siglip.vision_model(pixel_values=img_in["pixel_values"]).last_hidden_state.float()
                q_emb = siglip.get_text_features(**txt_in).float()
            side_s = int(round(sig_tok.shape[1] ** 0.5))
            sig_2d = sig_tok.reshape(B * 2, side_s, side_s, -1).permute(0, 3, 1, 2)
            siglip_patch = (
                F.adaptive_avg_pool2d(sig_2d, (GRID_SIZE, GRID_SIZE))
                .permute(0, 2, 3, 1)
                .reshape(B, 2, GRID_SIZE * GRID_SIZE, -1)
            )

            buf["vggt_patch"].append(vggt_patch.cpu().to(torch.float16))
            buf["vggt_cam"].append(vggt_cam.cpu().to(torch.float16))
            buf["pts_cam1"].append(pts_cam1.cpu().to(torch.float16))
            buf["pts_cam2"].append(pts_cam2.cpu().to(torch.float16))
            buf["pts_conf"].append(pts_conf.cpu().to(torch.float16))
            buf["R2"].append(R2.cpu().to(torch.float32))
            buf["t2"].append(t2.cpu().to(torch.float32))
            buf["siglip_patch"].append(siglip_patch.cpu().to(torch.float16))
            buf["query_emb"].append(q_emb.cpu().to(torch.float16))

        feats = {k: torch.cat(v, dim=0) for k, v in buf.items()}
        feats["ids"] = ids
        feats["categories"] = cats
        torch.save(feats, feat_cache_path)
        print(f"Extracted {N} MMSI items in {time.time() - t0:.1f}s")

    # Run trained checkpoints (`full`, `no_vggt`) on cached MMSI features
    ckpt_dir = Path(VOLUME_MOUNT) / "checkpoints"
    preds_by_mode: dict[str, list[dict[str, Any]]] = {}
    feat_keys = [
        "vggt_patch", "vggt_cam", "pts_cam1", "pts_cam2", "pts_conf",
        "R2", "t2", "siglip_patch", "query_emb",
    ]

    for mode in ("full", "no_vggt"):
        suffix = f"_{ckpt_tag}" if ckpt_tag else ""
        ckpt_path = ckpt_dir / f"geoground_{mode}{suffix}.pt"
        if not ckpt_path.exists():
            ckpt_path = ckpt_dir / f"geoground_{mode}.pt"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = GeoGroundVGGT(**ckpt["model_kwargs"]).to("cuda").eval()
        model.load_state_dict(ckpt["state_dict"])

        mode_preds: list[dict[str, Any]] = []
        with torch.no_grad():
            for start in range(0, N, 64):
                end = min(start + 64, N)
                b = {k: feats[k][start:end].to("cuda") for k in feat_keys}
                out = model(**b)
                p_cam_lat = F.softmax(out["cam_lat"], dim=-1).cpu().tolist()
                p_cam_fwd = F.softmax(out["cam_fwd"], dim=-1).cpu().tolist()
                p_cam_yaw = F.softmax(out["cam_yaw"], dim=-1).cpu().tolist()
                p_cam_static = F.softmax(out["cam_static"], dim=-1)[:, 1].cpu().tolist()
                p_obj_moved = F.softmax(out["obj_moved"], dim=-1)[:, 1].cpu().tolist()
                p_obj_lat = F.softmax(out["obj_lat"], dim=-1).cpu().tolist()
                p_obj_depth = F.softmax(out["obj_depth"], dim=-1).cpu().tolist()
                c1 = out["obj_3d_cam1"].cpu().tolist()
                c2 = out["obj_3d_cam2"].cpu().tolist()
                aconf = out["obj_attn_conf"].cpu().tolist()

                for j in range(end - start):
                    mode_preds.append(
                        {
                            "p_cam_lat": p_cam_lat[j],
                            "p_cam_fwd": p_cam_fwd[j],
                            "p_cam_yaw": p_cam_yaw[j],
                            "p_cam_static": p_cam_static[j],
                            "p_obj_moved": p_obj_moved[j],
                            "p_obj_lat": p_obj_lat[j],
                            "p_obj_depth": p_obj_depth[j],
                            "obj_3d_cam1": c1[j],
                            "obj_3d_cam2": c2[j],
                            "obj_attn_conf": aconf[j],
                        }
                    )
        preds_by_mode[mode] = mode_preds

    # Build deterministic within-category derangement for the `shuffled` control
    rng = random.Random(12345)
    by_cat_idx: dict[str, list[int]] = collections.defaultdict(list)
    for i, c in enumerate(cats):
        by_cat_idx[c].append(i)
    shuffle_map: dict[int, int] = {}
    for c, idxs in by_cat_idx.items():
        shifted = list(idxs)
        rng.shuffle(shifted)
        # Ensure strict derangement (no item gets its own grounding)
        for k in range(len(idxs)):
            if shifted[k] == idxs[k]:
                swap_j = (k + 1) % len(idxs)
                shifted[k], shifted[swap_j] = shifted[swap_j], shifted[k]
        for orig_i, shuf_i in zip(idxs, shifted):
            shuffle_map[orig_i] = shuf_i

    grounding_records: list[dict[str, Any]] = []
    R2_np = feats["R2"].numpy()
    t2_np = feats["t2"].numpy()

    for i in range(N):
        txt_heur = format_vggt_heuristic_hint(R2_np[i], t2_np[i])
        txt_full = format_learned_grounding(
            preds_by_mode["full"][i],
            category=cats[i],
            confidence_threshold=conf_threshold,
            include_object_3d=True,
        )
        txt_no_vggt = format_learned_grounding(
            preds_by_mode["no_vggt"][i],
            category=cats[i],
            confidence_threshold=conf_threshold,
            include_object_3d=False,
        )
        grounding_records.append(
            {
                "id": ids[i],
                "category": cats[i],
                "vggt_heuristic": txt_heur,
                "geoground_vggt": txt_full,
                "no_vggt": txt_no_vggt,
                "preds_full": preds_by_mode["full"][i],
                "preds_no_vggt": preds_by_mode["no_vggt"][i],
            }
        )

    # Attach shuffled equal-format grounding from a different item in the same category
    for i in range(N):
        grounding_records[i]["shuffled"] = grounding_records[shuffle_map[i]]["geoground_vggt"]

    out_path = eval_dir / "groundings.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for rec in grounding_records:
            f.write(json.dumps(rec) + "\n")
    vol.commit()
    return grounding_records


@app.function(
    image=vllm_image,
    gpu="L40S",
    volumes={VOLUME_MOUNT: vol},
    cpu=4,
    memory=32768,
    timeout=2400,
)
def run_vllm_eval(
    model_family: str = "qwen3",
    conditions: tuple[str, ...] = ("raw", "vggt_heuristic", "no_vggt", "shuffled", "geoground_vggt"),
    max_tokens: int = 64,
    brief_cot: bool = False,
) -> list[dict[str, Any]]:
    """Phase 4: Run frozen Qwen3-VL-8B (or Qwen2.5-VL-7B) across all controlled conditions via vLLM."""
    import pyarrow.parquet as pq
    from vllm import LLM, SamplingParams
    from idea6_geoground_vggt.mmsi_eval_utils import POST_PROMPT

    eval_dir = Path(VOLUME_MOUNT) / "mmsi_eval"
    tbl = pq.read_table(eval_dir / "mmsi_target_inputs.parquet")
    N = tbl.num_rows
    ids = tbl["id"].to_pylist()
    cats = tbl["question_type"].to_pylist()
    questions = tbl["question"].to_pylist()
    img1s = tbl["image_1_png"].to_pylist()
    img2s = tbl["image_2_png"].to_pylist()

    ground_by_id: dict[int, dict[str, Any]] = {}
    with (eval_dir / "groundings.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ground_by_id[int(r["id"])] = r

    if model_family == "qwen3":
        model_id, revision = QWEN3_REPO, QWEN3_REV
    elif model_family == "qwen25":
        model_id, revision = QWEN25_REPO, QWEN25_REV
    else:
        raise ValueError(f"Unknown model_family: {model_family}")

    print(f"Starting vLLM engine for {model_id} @ {revision[:10]} (N={N}, conditions={conditions})")
    llm = LLM(
        model=model_id,
        revision=revision,
        dtype="bfloat16",
        max_model_len=8192,
        limit_mm_per_prompt={"image": 2},
        gpu_memory_utilization=0.90,
        seed=0,
    )

    if brief_cot:
        suffix_prompt = (
            "\nBriefly explain your spatial reasoning in 2-3 sentences using the images "
            "(and grounding evidence if provided), then end with the final option letter enclosed in ``."
        )
    else:
        suffix_prompt = POST_PROMPT

    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=max_tokens,
        seed=0,
    )

    # Pre-encode PNG data URLs once per item
    img_urls = []
    for i in range(N):
        u1 = "data:image/png;base64," + base64.b64encode(img1s[i]).decode("ascii")
        u2 = "data:image/png;base64," + base64.b64encode(img2s[i]).decode("ascii")
        img_urls.append((u1, u2))

    all_records: list[dict[str, Any]] = []
    for cond in conditions:
        t0 = time.time()
        conversations = []
        for i in range(N):
            u1, u2 = img_urls[i]
            content: list[dict[str, Any]] = [
                {"type": "text", "text": "Image 1:"},
                {"type": "image_url", "image_url": {"url": u1}},
                {"type": "text", "text": "Image 2:"},
                {"type": "image_url", "image_url": {"url": u2}},
            ]
            if cond != "raw":
                g_txt = ground_by_id[ids[i]][cond]
                content.append({"type": "text", "text": g_txt})
            content.append({"type": "text", "text": questions[i] + suffix_prompt})
            conversations.append([{"role": "user", "content": content}])

        outputs = llm.chat(messages=conversations, sampling_params=sampling_params)
        dt = time.time() - t0
        print(f"[{model_family} | {cond}] Completed {N} items in {dt:.1f}s ({N / max(dt, 1e-6):.2f} items/s)")

        for i, out in enumerate(outputs):
            text = out.outputs[0].text if out.outputs else ""
            p_tok = len(out.prompt_token_ids) if getattr(out, "prompt_token_ids", None) is not None else None
            c_tok = len(out.outputs[0].token_ids) if out.outputs else None
            all_records.append(
                {
                    "model": model_id,
                    "revision": revision,
                    "condition": cond,
                    "brief_cot": brief_cot,
                    "id": ids[i],
                    "category": cats[i],
                    "response_text": text,
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                }
            )

    tag = f"{model_family}_{'cot' if brief_cot else 'direct'}"
    pred_path = eval_dir / f"predictions_{tag}.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")
    vol.commit()
    return all_records


@app.local_entrypoint()
def main(
    conf_threshold: float = 0.65,
    model_family: str = "qwen3",
    brief_cot: bool = False,
    max_tokens: int = 64,
    skip_extract: bool = False,
):
    import sys

    sys.path.insert(0, str(LOCAL_PKG_DIR.parent))
    from idea6_geoground_vggt.mmsi_eval_utils import build_answer_free_bundle, score_predictions

    repo_root = LOCAL_PKG_DIR.parent
    mmsi_parquet = repo_root / "data" / "MMSI_Bench.parquet"
    local_out = LOCAL_PKG_DIR / "outputs"
    local_out.mkdir(parents=True, exist_ok=True)
    bundle_path = local_out / "mmsi_target_inputs.parquet"

    if not skip_extract:
        info = build_answer_free_bundle(mmsi_parquet, bundle_path)
        print("Prepared answer-free MMSI-Bench bundle:", json.dumps(info, indent=2))
        groundings = extract_mmsi_and_generate_groundings.remote(
            bundle_bytes=bundle_path.read_bytes(),
            conf_threshold=conf_threshold,
        )
        g_path = local_out / "mmsi_groundings.jsonl"
        with g_path.open("w", encoding="utf-8") as f:
            for g in groundings:
                f.write(json.dumps(g) + "\n")
        print(f"Saved {len(groundings)} grounding records to {g_path}")

    preds = run_vllm_eval.remote(
        model_family=model_family,
        max_tokens=max_tokens,
        brief_cot=brief_cot,
    )
    tag = f"{model_family}_{'cot' if brief_cot else 'direct'}"
    pred_path = local_out / f"mmsi_predictions_{tag}.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for r in preds:
            f.write(json.dumps(r) + "\n")
    print(f"Saved {len(preds)} predictions to {pred_path}")

    summary_path = local_out / f"mmsi_summary_{tag}.json"
    summary = score_predictions(mmsi_parquet, pred_path, out_json=summary_path)
    print(f"\n=== MMSI-BENCH HELD-OUT TEST SUMMARY ({tag}) ===")
    for cond, d in summary["conditions"].items():
        print(
            f"  {cond:16s} | overall={d['overall_acc']:.4f} ({d['overall_correct']}/{d['n']}) "
            f"| sup3={d['supervised_3cat_acc']} | cam_pos2={d['cam_pos_2cat_acc']}"
        )
        for cat, cd in d["by_category"].items():
            print(f"      {cat:40s}: {cd['acc']:.4f} ({cd['correct']}/{cd['n']})")
    print("\n=== PAIRED COMPARISONS (overall) ===")
    for comp, cd in summary["paired_comparisons"].items():
        ov = cd["overall"]
        print(
            f"  {comp:32s}: diff={ov['mean_diff']:+.4f} "
            f"95%CI=[{ov['ci95_low']:+.4f}, {ov['ci95_high']:+.4f}] "
            f"(+{ov['corrected']}/-{ov['introduced']}, McNemar p={ov['mcnemar_p']})"
        )
