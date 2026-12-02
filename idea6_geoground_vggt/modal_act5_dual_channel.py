"""Act 5: Unified Dual-Channel 3D Grounding (Continuous Latent VGGT Tokens + Explicit Pose Text)
+ Zero-Shot Generalization Probe on Untouched MMSI-Bench `Positional Relationship (Obj.–Obj.)` (N=94).

Directly tests whether a single unified multimodal model resolves the Act 4 double dissociation
without any hand-coded category routing, across BOTH Direct decoding and Brief-CoT:
  1. `lora_plus_pose_text` : Matched Control — SAT LoRA + continuous VGGT pose text + 34 dummy tokens (NO dense 3D latent tokens)
  2. `aligned_latent_only` : Latent-Only Control — Stage-1 aligned 34 continuous VGGT tokens + gentle LoRA (NO pose text)
  3. `dual_channel_vggt`   : Unified Dual-Channel (Ours) — Stage-1 aligned 34 continuous VGGT tokens + pose text + gentle LoRA
                             (trained with 25% RGB dropout + 25% pose-text dropout so both channels are actively fused!)

Also extracts VGGT features and runs frozen `raw` + `vggt_heuristic` baselines (Direct & Brief-CoT)
on the untouched 94 two-image `Positional Relationship (Obj.–Obj.)` items (total N=423 MMSI test items).
"""

from __future__ import annotations

import base64
import collections
import io
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "mmml-idea6-act5-dual-channel"
VOLUME_NAME = "mmml-idea6-geoground-vggt"
VOLUME_MOUNT = "/vol"

VGGT_REPO = "facebook/VGGT-1B"
VGGT_REV = "860abec7937da0a4c03c41d3c269c366e82abdf9"
QWEN3_REPO = "Qwen/Qwen3-VL-8B-Instruct"
QWEN3_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"

GRID_SIZE = 8
VGGT_IMG_SIZE = 518
LOCAL_PKG_DIR = Path(__file__).resolve().parent

BRIEF_COT_SUFFIX = (
    "\nBriefly explain your spatial reasoning in 2-3 sentences using the images "
    "(and grounding evidence if provided), then end with the final option letter enclosed in ``."
)

# Reuse exact cached Modal images!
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
    .env({"HF_HOME": f"{VOLUME_MOUNT}/hf_cache", "PYTHONPATH": "/root"})
    .add_local_dir(str(LOCAL_PKG_DIR), remote_path="/root/idea6_geoground_vggt")
)

vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm>=0.11.0",
        "pyarrow>=18.0.0",
        "pillow>=10.0.0",
        "qwen-vl-utils>=0.0.10",
    )
    .env({"HF_HOME": f"{VOLUME_MOUNT}/hf_cache", "VLLM_USE_V1": "1", "PYTHONPATH": "/root"})
    .add_local_dir(str(LOCAL_PKG_DIR), remote_path="/root/idea6_geoground_vggt")
)

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        "transformers>=4.57.0,<5.0.0",
        "accelerate>=1.3.0",
        "peft>=0.14.0",
        "huggingface_hub>=0.26.0",
        "safetensors>=0.4.5",
        "pyarrow>=18.0.0",
        "pillow>=10.0.0",
        "numpy>=1.26.0,<2.3.0",
        "datasets>=3.0.0",
        "qwen-vl-utils>=0.0.10",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
    )
    .env(
        {
            "HF_HOME": f"{VOLUME_MOUNT}/hf_cache",
            "HF_DATASETS_CACHE": f"{VOLUME_MOUNT}/hf_cache/datasets",
            "PYTHONPATH": "/root",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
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
    timeout=900,
)
def extract_obj_obj_vggt(bundle_bytes: bytes) -> dict[str, Any]:
    """Step 1: Extract VGGT-1B 3D features on the 94 untouched MMSI `Pos. Obj.–Obj.` items."""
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

    eval_dir = Path(VOLUME_MOUNT) / "mmsi_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    bpath = eval_dir / "mmsi_obj_obj_inputs.parquet"
    bpath.write_bytes(bundle_bytes)
    fpath = eval_dir / "mmsi_obj_obj_features.pt"

    tbl = pq.read_table(bpath)
    N = tbl.num_rows
    if fpath.exists():
        print(f"Reusing cached {fpath} ({N} items)")
        return {"n_items": N, "cached": True}

    ids = tbl["id"].to_pylist()
    cats = tbl["question_type"].to_pylist()
    img1s = tbl["image_1_png"].to_pylist()
    img2s = tbl["image_2_png"].to_pylist()

    device = "cuda"
    weight_path = hf_hub_download(VGGT_REPO, "model.safetensors", revision=VGGT_REV)
    vggt = VGGT().eval()
    vggt.load_state_dict(load_file(weight_path))
    vggt.to(device)

    buf = collections.defaultdict(list)
    t0 = time.time()
    for start in range(0, N, 4):
        end = min(start + 4, N)
        B = end - start
        sq1 = [_pad_to_square_rgb(img1s[i]) for i in range(start, end)]
        sq2 = [_pad_to_square_rgb(img2s[i]) for i in range(start, end)]
        arr = np.empty((B, 2, VGGT_IMG_SIZE, VGGT_IMG_SIZE, 3), dtype=np.uint8)
        for j in range(B):
            arr[j, 0] = np.asarray(sq1[j].resize((VGGT_IMG_SIZE, VGGT_IMG_SIZE), Image.Resampling.BICUBIC))
            arr[j, 1] = np.asarray(sq2[j].resize((VGGT_IMG_SIZE, VGGT_IMG_SIZE), Image.Resampling.BICUBIC))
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

        last_tok = agg_list[-1].float()
        vggt_cam = last_tok[:, :, 0, :]
        patch_tok = last_tok[:, :, ps_idx:, :]
        side_p = int(round(patch_tok.shape[2] ** 0.5))
        vggt_patch = (
            F.adaptive_avg_pool2d(
                patch_tok.reshape(B * 2, side_p, side_p, -1).permute(0, 3, 1, 2),
                (GRID_SIZE, GRID_SIZE),
            )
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

        buf["vggt_patch"].append(vggt_patch.cpu().to(torch.float16))
        buf["vggt_cam"].append(vggt_cam.cpu().to(torch.float16))
        buf["pts_cam1"].append(pts_cam1.cpu().to(torch.float16))
        buf["pts_cam2"].append(pts_cam2.cpu().to(torch.float16))
        buf["pts_conf"].append(pts_conf.cpu().to(torch.float16))
        buf["R2"].append(R2.cpu().to(torch.float32))
        buf["t2"].append(t2.cpu().to(torch.float32))

    feats = {k: torch.cat(v, dim=0) for k, v in buf.items()}
    feats["ids"] = ids
    feats["categories"] = cats
    torch.save(feats, fpath)
    vol.commit()
    dt = time.time() - t0
    print(f"Extracted {N} Obj-Obj MMSI items in {dt:.1f}s")
    return {"n_items": N, "seconds": round(dt, 1), "cached": False}


@app.function(
    image=vllm_image,
    gpu="L40S",
    volumes={VOLUME_MOUNT: vol},
    cpu=4,
    memory=32768,
    timeout=900,
)
def eval_obj_obj_frozen_baselines() -> list[dict[str, Any]]:
    """Step 3: Evaluate frozen Qwen3-VL-8B (`raw` & `vggt_heuristic`, Direct & Brief-CoT) on 94 Obj-Obj items."""
    import pyarrow.parquet as pq
    import torch
    from vllm import LLM, SamplingParams
    from idea6_geoground_vggt.labels import format_vggt_heuristic_hint
    from idea6_geoground_vggt.mmsi_eval_utils import POST_PROMPT

    eval_dir = Path(VOLUME_MOUNT) / "mmsi_eval"
    tbl = pq.read_table(eval_dir / "mmsi_obj_obj_inputs.parquet")
    feats = torch.load(eval_dir / "mmsi_obj_obj_features.pt", map_location="cpu", weights_only=False)
    N = tbl.num_rows
    ids = tbl["id"].to_pylist()
    cats = tbl["question_type"].to_pylist()
    qs = tbl["question"].to_pylist()
    i1s = tbl["image_1_png"].to_pylist()
    i2s = tbl["image_2_png"].to_pylist()
    R2_np, t2_np = feats["R2"].numpy(), feats["t2"].numpy()

    llm = LLM(
        model=QWEN3_REPO,
        revision=QWEN3_REV,
        dtype="bfloat16",
        max_model_len=8192,
        limit_mm_per_prompt={"image": 2},
        gpu_memory_utilization=0.90,
        seed=0,
    )
    img_urls = [
        (
            "data:image/png;base64," + base64.b64encode(i1s[i]).decode("ascii"),
            "data:image/png;base64," + base64.b64encode(i2s[i]).decode("ascii"),
        )
        for i in range(N)
    ]
    pose_txts = [format_vggt_heuristic_hint(R2_np[i], t2_np[i]) for i in range(N)]

    all_recs = []
    for regime, suffix, max_tok in [("direct", POST_PROMPT, 64), ("cot", BRIEF_COT_SUFFIX, 256)]:
        sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tok, seed=0)
        for cond in ("raw", "vggt_heuristic"):
            convs = []
            for i in range(N):
                u1, u2 = img_urls[i]
                content: list[dict[str, Any]] = [
                    {"type": "text", "text": "Image 1:"},
                    {"type": "image_url", "image_url": {"url": u1}},
                    {"type": "text", "text": "Image 2:"},
                    {"type": "image_url", "image_url": {"url": u2}},
                ]
                if cond == "vggt_heuristic":
                    content.append({"type": "text", "text": pose_txts[i]})
                content.append({"type": "text", "text": qs[i] + suffix})
                convs.append([{"role": "user", "content": content}])
            outs = llm.chat(messages=convs, sampling_params=sp)
            for i, o in enumerate(outs):
                txt = o.outputs[0].text if o.outputs else ""
                c_tok = len(o.outputs[0].token_ids) if o.outputs else 0
                all_recs.append(
                    {
                        "condition": cond,
                        "regime": regime,
                        "id": int(ids[i]),
                        "category": cats[i],
                        "response_text": txt,
                        "completion_tokens": c_tok,
                    }
                )
    return all_recs


def _make_dual_messages(
    im1: Any,
    im2: Any,
    question_text: str,
    geo_placeholder_str: str,
    pose_text: str | None,
    suffix: str,
) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = [
        {"type": "text", "text": "Image 1:"},
        {"type": "image", "image": im1},
        {"type": "text", "text": "Image 2:"},
        {"type": "image", "image": im2},
    ]
    if pose_text is not None:
        parts.append({"type": "text", "text": f"\n{pose_text}"})
    parts.append({"type": "text", "text": f"\n3D scene geometry tokens: {geo_placeholder_str}\n{question_text}{suffix}"})
    return [{"role": "user", "content": parts}]


def _make_cot_rationale(meta: dict[str, Any], gold_letter: str, swapped: bool) -> str:
    """Deterministic concise spatial rationale for 25% CoT training mix (zero external LLM, zero MMSI)."""
    from idea6_geoground_vggt.modal_pivot_c_continuous import SWAPPED_CAM_LABEL

    if meta["task_group"] == "cam_motion":
        raw_lbl = str(meta["raw_label"]).strip().lower()
        lbl = SWAPPED_CAM_LABEL.get(raw_lbl, raw_lbl) if swapped else raw_lbl
        return (
            f"Comparing Image 1 and Image 2 with the 3D scene geometry, the camera {lbl} "
            f"between the two views. This matches option {gold_letter}.\n``{gold_letter}``"
        )
    obj = meta.get("object_phrase") or "the target object"
    if int(meta["obj_moved"]) == 0:
        return (
            f"Checking the 3D layout across Image 1 and Image 2, the {obj} stayed in the same "
            f"3D location (no objects moved). This matches option {gold_letter}.\n``{gold_letter}``"
        )
    lat = int(meta["obj_lat"])
    dep = int(meta["obj_depth"])
    if swapped:
        lat = 1 - lat if lat in (0, 1) else lat
        dep = 1 - dep if dep in (0, 1) else dep
    lat_s = "left" if lat == 0 else "right"
    dep_s = "toward the camera" if dep == 0 else "away from the camera"
    return (
        f"Tracking the {obj} in 3D from Image 1 to Image 2, it moved {lat_s} and {dep_s}. "
        f"This matches option {gold_letter}.\n``{gold_letter}``"
    )


@app.function(
    image=train_image,
    gpu="A100-80GB",
    volumes={VOLUME_MOUNT: vol},
    cpu=4,
    memory=49152,
    timeout=3600,
)
def train_and_eval_act5(
    condition: str = "dual_channel_vggt",  # "lora_plus_pose_text" | "aligned_latent_only" | "dual_channel_vggt"
    n_train: int = 2400,
    img_dropout: float = 0.25,
    pose_dropout: float = 0.25,
    cot_train_frac: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    """Step 2: Train one Act 5 condition & evaluate on SAT_test, BLINK-mv, and all 423 MMSI items (Direct + CoT)."""
    import pyarrow.parquet as pq
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from idea6_geoground_vggt.labels import format_vggt_heuristic_hint
    from idea6_geoground_vggt.mmsi_eval_utils import POST_PROMPT, parse_answer_letter
    from idea6_geoground_vggt.modal_pivot_c_continuous import (
        _load_sat_images_by_global_idx,
        _make_4opt_sat_question,
        _resize_pil,
        _slice_vggt,
        _swap_single_vggt_se3,
    )
    from idea6_geoground_vggt.vggt_projector import (
        NUM_GEO_TOKENS,
        ContinuousVGGTProjector,
        inject_geo_tokens_hook,
    )

    assert condition in ("lora_plus_pose_text", "aligned_latent_only", "dual_channel_vggt")
    use_vggt_tokens = condition in ("aligned_latent_only", "dual_channel_vggt")
    use_pose_text = condition in ("lora_plus_pose_text", "dual_channel_vggt")
    proj_mode = "vggt" if use_vggt_tokens else "no_vggt"

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    device = "cuda"

    print(
        f"=== Act 5 [{condition}] (n_train={n_train}, vggt_tok={use_vggt_tokens}, "
        f"pose_txt={use_pose_text}, cot_frac={cot_train_frac}, seed={seed}) ==="
    )

    processor = AutoProcessor.from_pretrained(QWEN3_REPO, revision=QWEN3_REV)
    tokenizer = processor.tokenizer
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        QWEN3_REPO,
        revision=QWEN3_REV,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    for p in base_model.parameters():
        p.requires_grad = False

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    embed_module = model.get_input_embeddings()

    placeholder_tok = "<|box_start|>"
    placeholder_id = tokenizer.convert_tokens_to_ids(placeholder_tok)
    geo_placeholder_str = placeholder_tok * NUM_GEO_TOKENS
    llm_hidden_dim = int(embed_module.weight.shape[1])
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    projector = ContinuousVGGTProjector(
        llm_hidden_dim=llm_hidden_dim,
        vggt_dim=2048,
        d_mid=512,
        in_grid=8,
        out_grid=4,
        mode=proj_mode,  # type: ignore[arg-type]
    ).to(device=device, dtype=torch.float32)

    # Load pre-aligned Stage-1 VGGT projector weights whenever vggt tokens are active!
    if use_vggt_tokens:
        s1_path = Path(VOLUME_MOUNT) / "pivot_c_aligned" / "stage1_aligned_projector.pt"
        assert s1_path.exists(), f"Missing Stage-1 aligned projector at {s1_path}"
        projector.load_state_dict(torch.load(s1_path, map_location=device, weights_only=False))
        print(f"Loaded Stage-1 aligned projector from {s1_path} (geo_scale={float(projector.geo_scale.item()):.4f})")

    # Load balanced 2,400 SAT_train pairs (exact same distribution & seed as Act 4!)
    cache_dir = Path(VOLUME_MOUNT) / "feature_cache"
    sat_dir = Path(VOLUME_MOUNT) / "sat_parquet"
    train_cache = torch.load(cache_dir / "sat_train.pt", map_location="cpu", weights_only=False)
    train_meta = train_cache["meta"]

    cam_idxs = [i for i, m in enumerate(train_meta) if m["task_group"] == "cam_motion"]
    obj_idxs = [i for i, m in enumerate(train_meta) if m["task_group"] == "obj_motion"]
    rng.shuffle(cam_idxs)
    rng.shuffle(obj_idxs)
    half = n_train // 2
    sel_train = cam_idxs[:half] + obj_idxs[: (n_train - half)]
    rng.shuffle(sel_train)
    gidx_by_pos = {pos: int(train_meta[pos]["sample_id"].split("_")[-1]) for pos in sel_train}
    train_imgs = _load_sat_images_by_global_idx(sat_dir / "SAT_train.parquet", set(gidx_by_pos.values()), max_side=448)

    opt = torch.optim.AdamW(
        [
            {"params": projector.parameters(), "lr": 2e-4, "weight_decay": 1e-2},
            {"params": [p for p in model.parameters() if p.requires_grad], "lr": 5e-5, "weight_decay": 1e-2},
        ]
    )
    grad_accum = 8
    total_opt = math.ceil(len(sel_train) / grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt, eta_min=5e-6)

    blank_im = Image.new("RGB", (224, 224), (128, 128, 128))
    model.train()
    projector.train()
    opt.zero_grad(set_to_none=True)
    t_train = time.time()

    for step_i, pos in enumerate(sel_train, start=1):
        meta = train_meta[pos]
        im1, im2 = train_imgs[gidx_by_pos[pos]]
        vf = _slice_vggt(train_cache, pos, device)
        do_swap = rng.random() < 0.5
        if do_swap:
            im1, im2 = im2, im1
            vf = _swap_single_vggt_se3(vf)

        q_text, gold_letter = _make_4opt_sat_question(meta, swapped=do_swap, rng=rng)

        # Modality dropout on cam_motion forces active reliance on geometric channels
        if meta["task_group"] == "cam_motion" and rng.random() < img_dropout:
            im1_in, im2_in = blank_im, blank_im
        else:
            im1_in, im2_in = im1, im2

        # Pose text channel (in dual_channel_vggt, apply 25% pose_dropout so latent 3D tokens stay active!)
        pose_txt = None
        if use_pose_text:
            drop_pose = (condition == "dual_channel_vggt") and (rng.random() < pose_dropout)
            if not drop_pose:
                pose_txt = format_vggt_heuristic_hint(vf["R2"][0].cpu().numpy(), vf["t2"][0].cpu().numpy())

        # 75% Direct + 25% Brief-CoT target mix (apples-to-apples across all 3 conditions!)
        is_cot = rng.random() < cot_train_frac
        suffix = BRIEF_COT_SUFFIX if is_cot else POST_PROMPT
        target_str = _make_cot_rationale(meta, gold_letter, do_swap) if is_cot else f"``{gold_letter}``"

        user_msgs = _make_dual_messages(im1_in, im2_in, q_text, geo_placeholder_str, pose_txt, suffix)
        full_msgs = user_msgs + [{"role": "assistant", "content": [{"type": "text", "text": target_str}]}]
        ptxt = processor.apply_chat_template(user_msgs, tokenize=False, add_generation_prompt=True)
        ftxt = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        pinp = processor(text=[ptxt], images=[im1_in, im2_in], return_tensors="pt")
        finp = {k: v.to(device) for k, v in processor(text=[ftxt], images=[im1_in, im2_in], return_tensors="pt").items()}
        plen = int(pinp["input_ids"].shape[1])
        lbls = finp["input_ids"].clone()
        lbls[:, :plen] = -100

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gtok = projector(**vf)
            with inject_geo_tokens_hook(embed_module, placeholder_id, gtok):
                out = model(**finp, labels=lbls)
            loss = out.loss / float(grad_accum)

        loss.backward()
        if step_i % grad_accum == 0 or step_i == len(sel_train):
            all_p = list(projector.parameters()) + [p for p in model.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(all_p, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if step_i % 400 == 0 or step_i == len(sel_train):
                gs = float(projector.geo_scale.item()) if hasattr(projector, "geo_scale") else 0.0
                print(
                    f"[{condition}] step {step_i}/{len(sel_train)} loss={float(out.loss.item()):.4f} "
                    f"geo_scale={gs:.4f} ({step_i/max(time.time()-t_train,1e-6):.2f} ex/s)"
                )

    train_secs = time.time() - t_train
    del train_imgs
    torch.cuda.empty_cache()

    # Save checkpoint on volume for reproducibility
    save_dir = Path(VOLUME_MOUNT) / "act5" / f"{condition}_seed{seed}"
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"condition": condition, "proj_mode": proj_mode, "state_dict": projector.state_dict()}, save_dir / "projector.pt")
    model.save_pretrained(save_dir / "lora_adapter")

    # =========================================================================
    # EVALUATION: Real Validation + ALL 423 Held-Out MMSI-Bench Items (Direct & Brief-CoT!)
    # =========================================================================
    model.eval()
    projector.eval()

    def _predict_one(im1: Any, im2: Any, q_text: str, vf: dict[str, Any], brief_cot: bool) -> dict[str, Any]:
        pose_txt = format_vggt_heuristic_hint(vf["R2"][0].cpu().numpy(), vf["t2"][0].cpu().numpy()) if use_pose_text else None
        suffix = BRIEF_COT_SUFFIX if brief_cot else POST_PROMPT
        max_new = 160 if brief_cot else 16
        msgs = _make_dual_messages(im1, im2, q_text, geo_placeholder_str, pose_txt, suffix)
        ptxt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = {k: v.to(device) for k, v in processor(text=[ptxt], images=[im1, im2], return_tensors="pt").items()}
        plen = int(inp["input_ids"].shape[1])
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gtok = projector(**vf)
            with inject_geo_tokens_hook(embed_module, placeholder_id, gtok):
                gids = model.generate(**inp, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id)
        gen_toks = gids[0, plen:]
        resp = tokenizer.decode(gen_toks, skip_special_tokens=True).strip()
        pred, _ = parse_answer_letter(resp)
        return {"response_text": resp, "pred": pred, "completion_tokens": int(gen_toks.shape[0])}

    # 1. Real-image validation: SAT_test (46) & BLINK-mv (133)
    sat_test_cache = torch.load(cache_dir / "sat_test.pt", map_location="cpu", weights_only=False)
    st_meta = sat_test_cache["meta"]
    st_gidxs = {int(m["sample_id"].split("_")[-1]) for m in st_meta}
    st_imgs = _load_sat_images_by_global_idx(sat_dir / "SAT_test.parquet", st_gidxs, max_side=512)
    erng = random.Random(999)
    st_oc = st_nc = st_oo = st_no = 0
    for i, m in enumerate(st_meta):
        im1, im2 = st_imgs[int(m["sample_id"].split("_")[-1])]
        qt, gold = _make_4opt_sat_question(m, swapped=False, rng=erng)
        r = _predict_one(im1, im2, qt, _slice_vggt(sat_test_cache, i, device), brief_cot=False)
        if m["task_group"] == "cam_motion":
            st_oc += int(r["pred"] == gold)
            st_nc += 1
        else:
            st_oo += int(r["pred"] == gold)
            st_no += 1

    blink_cache = torch.load(cache_dir / "blink_mv.pt", map_location="cpu", weights_only=False)
    blink_ds = load_dataset("BLINK-Benchmark/BLINK", "Multi-view_Reasoning", split="val")
    bl_o = 0
    for i in range(len(blink_cache["meta"])):
        row = blink_ds[i]
        im1, im2 = _resize_pil(row["image_1"], 512), _resize_pil(row["image_2"], 512)
        qt = (
            "The images are frames from a video of a static scene. "
            "Is the camera moving left or right from Image 1 to Image 2?\n"
            "Options: A: left, B: right"
        )
        gold = str(row["answer"]).strip().upper().strip("()")
        r = _predict_one(im1, im2, qt, _slice_vggt(blink_cache, i, device), brief_cot=False)
        bl_o += int(r["pred"] == gold)

    # 2. All 423 held-out MMSI-Bench two-image items (329 core + 94 untouched Obj-Obj) under Direct + Brief-CoT
    eval_dir = Path(VOLUME_MOUNT) / "mmsi_eval"
    bundles = [
        (pq.read_table(eval_dir / "mmsi_target_inputs.parquet"), torch.load(eval_dir / "mmsi_features.pt", map_location="cpu", weights_only=False)),
        (pq.read_table(eval_dir / "mmsi_obj_obj_inputs.parquet"), torch.load(eval_dir / "mmsi_obj_obj_features.pt", map_location="cpu", weights_only=False)),
    ]

    all_mmsi_preds: list[dict[str, Any]] = []
    eval_times: dict[str, float] = {}
    mean_comp_toks: dict[str, float] = {}

    for regime, is_cot in [("direct", False), ("cot", True)]:
        te = time.time()
        toks_list = []
        done = 0
        total_items = sum(t.num_rows for t, _ in bundles)
        for tbl, feats in bundles:
            ids = tbl["id"].to_pylist()
            cats = tbl["question_type"].to_pylist()
            qs = tbl["question"].to_pylist()
            i1s = tbl["image_1_png"].to_pylist()
            i2s = tbl["image_2_png"].to_pylist()
            for i in range(tbl.num_rows):
                im1, im2 = _resize_pil(i1s[i], 768), _resize_pil(i2s[i], 768)
                r = _predict_one(im1, im2, qs[i], _slice_vggt(feats, i, device), brief_cot=is_cot)
                toks_list.append(r["completion_tokens"])
                all_mmsi_preds.append(
                    {
                        "condition": condition,
                        "regime": regime,
                        "seed": seed,
                        "id": int(ids[i]),
                        "category": cats[i],
                        "response_text": r["response_text"],
                        "completion_tokens": r["completion_tokens"],
                    }
                )
                done += 1
                if done % 150 == 0 or done == total_items:
                    print(
                        f"[{condition} | {regime}] MMSI {done}/{total_items} "
                        f"({done/max(time.time()-te,1e-6):.2f} it/s, avg_tok={sum(toks_list)/len(toks_list):.1f})"
                    )
        eval_times[regime] = round(time.time() - te, 1)
        mean_comp_toks[regime] = round(sum(toks_list) / max(1, len(toks_list)), 1)

    summary = {
        "condition": condition,
        "seed": seed,
        "n_train": len(sel_train),
        "train_seconds": round(train_secs, 1),
        "geo_scale_final": round(float(projector.geo_scale.item()), 4) if hasattr(projector, "geo_scale") else None,
        "sat_test_real_4opt": {
            "cam_acc": round(st_oc / max(1, st_nc), 4),
            "obj_acc": round(st_oo / max(1, st_no), 4),
        },
        "blink_mv_real": {"acc": round(bl_o / len(blink_cache["meta"]), 4), "n": len(blink_cache["meta"])},
        "mmsi_eval_seconds": eval_times,
        "mmsi_mean_completion_tokens": mean_comp_toks,
    }
    (save_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with (save_dir / "mmsi_preds.jsonl").open("w", encoding="utf-8") as f:
        for r in all_mmsi_preds:
            f.write(json.dumps(r) + "\n")
    vol.commit()
    return {"summary": summary, "mmsi_predictions": all_mmsi_preds}


@app.local_entrypoint()
def main(
    step: str = "all",  # "prep_obj_obj" | "train_eval" | "all"
    n_train: int = 2400,
    seed: int = 42,
):
    import sys

    sys.path.insert(0, str(LOCAL_PKG_DIR.parent))
    from idea6_geoground_vggt.mmsi_eval_utils import build_answer_free_bundle

    repo_root = LOCAL_PKG_DIR.parent
    mmsi_parquet = repo_root / "data" / "MMSI_Bench.parquet"
    out_dir = LOCAL_PKG_DIR / "outputs" / "act5_dual_channel"
    out_dir.mkdir(parents=True, exist_ok=True)

    if step in ("prep_obj_obj", "all"):
        bundle_path = out_dir / "mmsi_obj_obj_inputs.parquet"
        info = build_answer_free_bundle(
            mmsi_parquet,
            bundle_path,
            categories=("Positional Relationship (Obj.–Obj.)",),
        )
        print("Built answer-free Obj-Obj bundle:", json.dumps(info, indent=2))
        ext_stats = extract_obj_obj_vggt.remote(bundle_path.read_bytes())
        print("Obj-Obj VGGT extraction:", json.dumps(ext_stats, indent=2))
        base_recs = eval_obj_obj_frozen_baselines.remote()
        b_out = out_dir / "mmsi_obj_obj_frozen_baselines.jsonl"
        with b_out.open("w", encoding="utf-8") as f:
            for r in base_recs:
                f.write(json.dumps(r) + "\n")
        print(f"Saved {len(base_recs)} frozen Obj-Obj baseline records to {b_out}")

    if step in ("train_eval", "all"):
        conds = ["lora_plus_pose_text", "aligned_latent_only", "dual_channel_vggt"]
        handles = {
            c: train_and_eval_act5.spawn(condition=c, n_train=n_train, seed=seed)
            for c in conds
        }
        summaries = {}
        all_preds = []
        for c in conds:
            res = handles[c].get()
            summaries[c] = res["summary"]
            all_preds.extend(res["mmsi_predictions"])
            (out_dir / f"summary_{c}_seed{seed}.json").write_text(json.dumps(res["summary"], indent=2))

        p_out = out_dir / f"mmsi_preds_act5_seed{seed}.jsonl"
        with p_out.open("w", encoding="utf-8") as f:
            for r in all_preds:
                f.write(json.dumps(r) + "\n")
        (out_dir / f"summaries_all_seed{seed}.json").write_text(json.dumps(summaries, indent=2))
        print("\n=== ACT 5 SUMMARIES ===")
        print(json.dumps(summaries, indent=2))
