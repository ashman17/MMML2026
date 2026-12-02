"""Pivot C (Triggered by Gate 2): Continuous VGGT-to-Qwen3-VL Geometric Token Injection.

Replaces the lossy discrete SAT text-classifier bottleneck with K=34 continuous VGGT-1B
3D geometric tokens injected directly into Qwen3-VL-8B-Instruct's embedding space via an
MRoPE-safe forward hook on `embed_tokens`.

Strict experimental controls (identical 4-option SAT_train data, identical 34-token prompt,
identical seed/optimizer/steps; MMSI-Bench is strictly held-out test-only):
  1. `proj_only_vggt` : Frozen Qwen3-VL-8B + Trainable ContinuousVGGTProjector ONLY
  2. `lora_no_vggt`   : Qwen3-VL-8B + LoRA (r=16) + 34 constant learnable prefix tokens (ZERO VGGT)
  3. `lora_plus_vggt` : Qwen3-VL-8B + LoRA (r=16) + ContinuousVGGTProjector (Joint Multimodal!)

Evaluates every trained model on:
  - In-domain `SAT_val` (200 balanced 4-option items)
  - Real-image `SAT_test` (46 two-image items) & `BLINK Multi-view_Reasoning` (133 items)
  - Held-out `MMSI-Bench` 329 target items (scored strictly locally post-hoc!).
"""

from __future__ import annotations

import io
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "mmml-idea6-pivot-c-continuous"
VOLUME_NAME = "mmml-idea6-geoground-vggt"
VOLUME_MOUNT = "/vol"

QWEN3_REPO = "Qwen/Qwen3-VL-8B-Instruct"
QWEN3_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"

LOCAL_PKG_DIR = Path(__file__).resolve().parent

image = (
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

CAM_MOTION_POOL = [
    "moved left",
    "moved right",
    "moved backward",
    "rotated left",
    "rotated right",
    "rotated left and moved forward",
    "rotated right and moved forward",
    "rotated left and moved backward",
    "rotated right and moved backward",
    "did not move",
]

SWAPPED_CAM_LABEL = {
    "moved left": "moved right",
    "moved right": "moved left",
    "rotated left": "rotated right",
    "rotated right": "rotated left",
    "rotated left and moved forward": "rotated right and moved backward",
    "rotated right and moved forward": "rotated left and moved backward",
    "did not move": "did not move",
}


def _resize_pil(raw: Any, max_side: int = 512) -> Any:
    from PIL import Image, ImageOps

    if isinstance(raw, Image.Image):
        im = raw
    else:
        if isinstance(raw, dict) and "bytes" in raw:
            raw = raw["bytes"]
        im = Image.open(io.BytesIO(bytes(raw)))
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        s = max_side / float(max(w, h))
        im = im.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.Resampling.LANCZOS)
    return im


def _make_4opt_sat_question(
    meta: dict[str, Any], swapped: bool, rng: random.Random
) -> tuple[str, str]:
    """Build a balanced 4-option (A/B/C/D) spatial QA prompt from a SAT meta record.

    Eliminates 2-option {A,B} letter-prior collapse when transferring to 4-option MMSI-Bench.
    Returns (full_question_with_options, gold_letter).
    """
    task_group = meta["task_group"]
    raw_lbl = str(meta["raw_label"]).strip().lower()

    if task_group == "cam_motion":
        gold = SWAPPED_CAM_LABEL.get(raw_lbl, raw_lbl) if swapped else raw_lbl
        distractors = [c for c in CAM_MOTION_POOL if c != gold]
        rng.shuffle(distractors)
        opts = [gold] + distractors[:3]
        rng.shuffle(opts)
        stem = (
            "The images are taken from two viewpoints in sequence. "
            "How did the camera move or rotate from Image 1 to Image 2?"
        )
    else:
        obj = meta.get("object_phrase") or "the object"
        all_dirs = [
            f"{obj} moved left and toward the camera",
            f"{obj} moved right and toward the camera",
            f"{obj} moved left and away from the camera",
            f"{obj} moved right and away from the camera",
            "no objects moved",
        ]
        if int(meta["obj_moved"]) == 0:
            gold = "no objects moved"
        else:
            lat = int(meta["obj_lat"])
            dep = int(meta["obj_depth"])
            if swapped:
                lat = 1 - lat if lat in (0, 1) else lat
                dep = 1 - dep if dep in (0, 1) else dep
            lat_s = "left" if lat == 0 else "right"
            dep_s = "toward the camera" if dep == 0 else "away from the camera"
            gold = f"{obj} moved {lat_s} and {dep_s}"
        distractors = [c for c in all_dirs if c != gold]
        rng.shuffle(distractors)
        opts = [gold] + distractors[:3]
        rng.shuffle(opts)
        stem = (
            f"These two photos were taken in sequence. Focus on the {obj}. "
            f"Did the {obj} move from Image 1 to Image 2, and if so in which direction?"
        )

    letters = "ABCD"
    gold_letter = letters[opts.index(gold)]
    opt_str = ", ".join(f"{letters[i]}: {opts[i]}" for i in range(4))
    return f"{stem}\nOptions: {opt_str}", gold_letter


def _load_sat_images_by_global_idx(parquet_path: Path, target_gidxs: set[int], max_side: int = 448) -> dict[int, tuple[Any, Any]]:
    """Read ONLY the needed 2-image pairs from SAT parquet via batched PyArrow."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    out: dict[int, tuple[Any, Any]] = {}
    row_idx = 0
    for batch in pf.iter_batches(batch_size=128, columns=["image_bytes"]):
        n = batch.num_rows
        needed = [i for i in range(n) if (row_idx + i) in target_gidxs]
        if needed:
            col = batch.column("image_bytes").to_pylist()
            for i in needed:
                pair = col[i]
                out[row_idx + i] = (_resize_pil(pair[0], max_side), _resize_pil(pair[1], max_side))
        row_idx += n
        if len(out) == len(target_gidxs):
            break
    return out


def _swap_single_vggt_se3(item_feats: dict[str, Any]) -> dict[str, Any]:
    """Exact SE(3) inverse for a single cached VGGT feature dict (batch size 1)."""
    import torch

    R = item_feats["R2"].float()  # (1, 3, 3)
    t = item_feats["t2"].float()  # (1, 3)
    R_inv = R.transpose(1, 2)
    t_inv = -torch.bmm(R_inv, t.unsqueeze(-1)).squeeze(-1)
    return {
        "vggt_patch": item_feats["vggt_patch"][:, [1, 0]],
        "vggt_cam": item_feats["vggt_cam"][:, [1, 0]],
        "pts_cam1": item_feats["pts_cam2"][:, [1, 0]],
        "pts_cam2": item_feats["pts_cam1"][:, [1, 0]],
        "pts_conf": item_feats["pts_conf"][:, [1, 0]],
        "R2": R_inv,
        "t2": t_inv,
    }


def _slice_vggt(cache: dict[str, Any], idx: int, device: str) -> dict[str, Any]:
    return {
        k: cache[k][idx : idx + 1].to(device)
        for k in ("vggt_patch", "vggt_cam", "pts_cam1", "pts_cam2", "pts_conf", "R2", "t2")
    }


def _build_qwen3_messages(
    img1: Any, img2: Any, question_text: str, geo_placeholder_str: str, post_prompt: str
) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Image 1:"},
                {"type": "image", "image": img1},
                {"type": "text", "text": "Image 2:"},
                {"type": "image", "image": img2},
                {"type": "text", "text": f"\n3D scene geometry tokens: {geo_placeholder_str}\n{question_text}{post_prompt}"},
            ],
        }
    ]


@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={VOLUME_MOUNT: vol},
    cpu=4,
    memory=49152,
    timeout=3600,
)
def train_and_evaluate_condition(
    condition: str = "lora_plus_vggt",  # "proj_only_vggt" | "lora_no_vggt" | "lora_plus_vggt"
    n_train: int = 2400,
    pilot: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    import pyarrow.parquet as pq
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from idea6_geoground_vggt.mmsi_eval_utils import POST_PROMPT, parse_answer_letter
    from idea6_geoground_vggt.vggt_projector import (
        NUM_GEO_TOKENS,
        ContinuousVGGTProjector,
        inject_geo_tokens_hook,
    )

    assert condition in ("proj_only_vggt", "lora_no_vggt", "lora_plus_vggt")
    use_lora = condition in ("lora_no_vggt", "lora_plus_vggt")
    proj_mode = "no_vggt" if condition == "lora_no_vggt" else "vggt"

    if pilot:
        n_train = 24

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    device = "cuda"

    t_start = time.time()
    print(f"=== Pivot C [{condition}] (pilot={pilot}, n_train={n_train}, lora={use_lora}, proj={proj_mode}) ===")

    # 1. Load Qwen3-VL-8B-Instruct + Processor
    processor = AutoProcessor.from_pretrained(QWEN3_REPO, revision=QWEN3_REV)
    tokenizer = processor.tokenizer
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        QWEN3_REPO,
        revision=QWEN3_REV,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)

    # Pick a clean special placeholder token guaranteed absent from QA text
    placeholder_tok = "<|box_start|>"
    placeholder_id = tokenizer.convert_tokens_to_ids(placeholder_tok)
    assert isinstance(placeholder_id, int) and placeholder_id >= 0, f"Bad placeholder id: {placeholder_id}"
    geo_placeholder_str = placeholder_tok * NUM_GEO_TOKENS
    # Verify exact tokenization produces exactly NUM_GEO_TOKENS copies
    test_ids = tokenizer.encode(geo_placeholder_str, add_special_tokens=False)
    assert len(test_ids) == NUM_GEO_TOKENS and all(x == placeholder_id for x in test_ids), (
        f"Placeholder tokenization mismatch: {len(test_ids)}"
    )

    llm_hidden_dim = int(base_model.get_input_embeddings().weight.shape[1])
    print(f"Loaded {QWEN3_REPO} | hidden_dim={llm_hidden_dim} | placeholder_id={placeholder_id}")

    # Freeze base weights first
    for p in base_model.parameters():
        p.requires_grad = False

    if use_lora:
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_cfg)
        model.print_trainable_parameters()
    else:
        model = base_model

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    embed_module = model.get_input_embeddings()

    projector = ContinuousVGGTProjector(
        llm_hidden_dim=llm_hidden_dim,
        vggt_dim=2048,
        d_mid=512,
        in_grid=8,
        out_grid=4,
        mode=proj_mode,  # type: ignore[arg-type]
    ).to(device=device, dtype=torch.float32)

    n_proj_params = sum(p.numel() for p in projector.parameters() if p.requires_grad)
    print(f"Projector ({proj_mode}) trainable params: {n_proj_params:,}")

    # 2. Load cached SAT_train features + select balanced n_train subset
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

    # Map sample_id -> parquet global row index and load only those RGB images
    gidx_by_pos = {pos: int(train_meta[pos]["sample_id"].split("_")[-1]) for pos in sel_train}
    print(f"Loading {len(sel_train)} SAT_train image pairs from parquet...")
    train_imgs = _load_sat_images_by_global_idx(sat_dir / "SAT_train.parquet", set(gidx_by_pos.values()), max_side=448)
    print(f"Loaded {len(train_imgs)} image pairs in {time.time() - t_start:.1f}s")

    # 3. Optimizer (higher LR for projector, standard LoRA LR for VLM)
    proj_lr = 1e-3 if not use_lora else 5e-4
    param_groups = [{"params": projector.parameters(), "lr": proj_lr, "weight_decay": 1e-2}]
    if use_lora:
        lora_params = [p for p in model.parameters() if p.requires_grad]
        param_groups.append({"params": lora_params, "lr": 1e-4, "weight_decay": 1e-2})

    grad_accum = 8 if not pilot else 4
    total_opt_steps = max(1, math.ceil(len(sel_train) / grad_accum))
    warmup_steps = max(1, int(0.08 * total_opt_steps))
    optimizer = torch.optim.AdamW(param_groups)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    # Letter token IDs for fast exact log-prob scoring during eval
    letter_ids = {L: tokenizer.encode(L, add_special_tokens=False)[-1] for L in "ABCD"}

    # 4. Training loop (1 clean epoch over balanced 4-option SAT_train + 50% SE(3) view-swap!)
    model.train()
    projector.train()
    optimizer.zero_grad(set_to_none=True)

    loss_log: list[float] = []
    running_loss = 0.0
    opt_step = 0
    t_train = time.time()

    for step_i, pos in enumerate(sel_train, start=1):
        meta = train_meta[pos]
        gidx = gidx_by_pos[pos]
        im1, im2 = train_imgs[gidx]
        vfeats = _slice_vggt(train_cache, pos, device)

        do_swap = rng.random() < 0.5
        if do_swap:
            im1, im2 = im2, im1
            vfeats = _swap_single_vggt_se3(vfeats)

        q_text, gold_letter = _make_4opt_sat_question(meta, swapped=do_swap, rng=rng)
        target_str = f"``{gold_letter}``"

        user_msgs = _build_qwen3_messages(im1, im2, q_text, geo_placeholder_str, POST_PROMPT)
        full_msgs = user_msgs + [{"role": "assistant", "content": [{"type": "text", "text": target_str}]}]

        prompt_txt = processor.apply_chat_template(user_msgs, tokenize=False, add_generation_prompt=True)
        full_txt = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

        prompt_inp = processor(text=[prompt_txt], images=[im1, im2], return_tensors="pt")
        full_inp = processor(text=[full_txt], images=[im1, im2], return_tensors="pt")

        prompt_len = int(prompt_inp["input_ids"].shape[1])
        full_inp = {k: v.to(device) for k, v in full_inp.items()}
        labels = full_inp["input_ids"].clone()
        labels[:, :prompt_len] = -100

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            geo_tokens = projector(**vfeats)  # (1, 34, H)
            with inject_geo_tokens_hook(embed_module, placeholder_id, geo_tokens):
                out = model(**full_inp, labels=labels)
            loss = out.loss / float(grad_accum)

        loss.backward()
        running_loss += float(out.loss.detach().item())

        if step_i % grad_accum == 0 or step_i == len(sel_train):
            all_params = list(projector.parameters()) + (
                [p for p in model.parameters() if p.requires_grad] if use_lora else []
            )
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

            if opt_step % (2 if pilot else 25) == 0 or step_i == len(sel_train):
                avg_l = running_loss / max(1, (step_i % (grad_accum * (2 if pilot else 25))) or (grad_accum * (2 if pilot else 25)))
                # Simple rolling average over last batch window
                loss_log.append(round(float(out.loss.detach().item()), 4))
                dt = time.time() - t_train
                g_scale = float(projector.geo_scale.detach().item()) if hasattr(projector, "geo_scale") else 0.0
                print(
                    f"[{condition}] step {step_i}/{len(sel_train)} (opt {opt_step}/{total_opt_steps}) "
                    f"loss={float(out.loss.detach().item()):.4f} geo_scale={g_scale:.4f} ({step_i/max(dt,1e-6):.2f} ex/s)"
                )
                running_loss = 0.0

    train_secs = time.time() - t_train
    del train_imgs
    torch.cuda.empty_cache()

    # Save lightweight checkpoint (projector + LoRA adapter only!)
    out_dir = Path(VOLUME_MOUNT) / "pivot_c" / (f"pilot_{condition}" if pilot else condition)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"condition": condition, "proj_mode": proj_mode, "state_dict": projector.state_dict()}, out_dir / "projector.pt")
    if use_lora:
        model.save_pretrained(out_dir / "lora_adapter")

    # 5. Evaluation helper (greedy generation + exact A/B/C/D first-letter log-probs)
    model.eval()
    projector.eval()

    def _predict_one(im1: Any, im2: Any, q_text: str, vfeats: dict[str, Any]) -> dict[str, Any]:
        user_msgs = _build_qwen3_messages(im1, im2, q_text, geo_placeholder_str, POST_PROMPT)
        prompt_txt = processor.apply_chat_template(user_msgs, tokenize=False, add_generation_prompt=True)
        inp = processor(text=[prompt_txt], images=[im1, im2], return_tensors="pt")
        inp = {k: v.to(device) for k, v in inp.items()}
        p_len = int(inp["input_ids"].shape[1])

        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            geo_tokens = projector(**vfeats)
            with inject_geo_tokens_hook(embed_module, placeholder_id, geo_tokens):
                gen_ids = model.generate(
                    **inp,
                    max_new_tokens=16,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
        resp = tokenizer.decode(gen_ids[0, p_len:], skip_special_tokens=True).strip()
        pred, pat_idx = parse_answer_letter(resp)
        return {"response_text": resp, "pred": pred, "pattern_idx": pat_idx}

    eval_summary: dict[str, Any] = {
        "condition": condition,
        "pilot": pilot,
        "n_train": len(sel_train),
        "train_seconds": round(train_secs, 1),
        "geo_scale_final": round(float(projector.geo_scale.detach().item()), 4) if hasattr(projector, "geo_scale") else None,
        "loss_log": loss_log,
    }

    # 5a-0. In-domain SAT_val 4-option check (100 balanced items: 50 cam + 50 obj)
    if not pilot:
        sat_val_cache = torch.load(cache_dir / "sat_val.pt", map_location="cpu", weights_only=False)
        sv_meta = sat_val_cache["meta"]
        sv_cam = [i for i, m in enumerate(sv_meta) if m["task_group"] == "cam_motion"][:50]
        sv_obj = [i for i, m in enumerate(sv_meta) if m["task_group"] == "obj_motion"][:50]
        sv_sel = sv_cam + sv_obj
        sv_gidxs = {int(sv_meta[i]["sample_id"].split("_")[-1]) for i in sv_sel}
        sv_imgs = _load_sat_images_by_global_idx(sat_dir / "SAT_val.parquet", sv_gidxs, max_side=448)
        sv_rng = random.Random(777)
        sv_ok_c = sv_n_c = sv_ok_o = sv_n_o = 0
        for i in sv_sel:
            m = sv_meta[i]
            gidx = int(m["sample_id"].split("_")[-1])
            im1, im2 = sv_imgs[gidx]
            q_text, gold = _make_4opt_sat_question(m, swapped=False, rng=sv_rng)
            res = _predict_one(im1, im2, q_text, _slice_vggt(sat_val_cache, i, device))
            ok = int(res["pred"] == gold)
            if m["task_group"] == "cam_motion":
                sv_ok_c += ok
                sv_n_c += 1
            else:
                sv_ok_o += ok
                sv_n_o += 1
        eval_summary["sat_val_4opt_100"] = {
            "cam_acc": round(sv_ok_c / max(1, sv_n_c), 4),
            "cam_n": sv_n_c,
            "obj_acc": round(sv_ok_o / max(1, sv_n_o), 4),
            "obj_n": sv_n_o,
        }
        del sv_imgs

    # 5a. Real-image validation: SAT_test (46 pairs) & BLINK Multi-view_Reasoning (133 pairs)
    sat_test_cache = torch.load(cache_dir / "sat_test.pt", map_location="cpu", weights_only=False)
    st_meta = sat_test_cache["meta"]
    st_gidxs = {int(m["sample_id"].split("_")[-1]) for m in st_meta}
    st_imgs = _load_sat_images_by_global_idx(sat_dir / "SAT_test.parquet", st_gidxs, max_side=512)
    eval_rng = random.Random(999)

    st_ok_cam = st_n_cam = st_ok_obj = st_n_obj = 0
    st_limit = 8 if pilot else len(st_meta)
    for i in range(st_limit):
        m = st_meta[i]
        gidx = int(m["sample_id"].split("_")[-1])
        im1, im2 = st_imgs[gidx]
        q_text, gold = _make_4opt_sat_question(m, swapped=False, rng=eval_rng)
        res = _predict_one(im1, im2, q_text, _slice_vggt(sat_test_cache, i, device))
        ok = int(res["pred"] == gold)
        if m["task_group"] == "cam_motion":
            st_ok_cam += ok
            st_n_cam += 1
        else:
            st_ok_obj += ok
            st_n_obj += 1

    eval_summary["sat_test_real_4opt"] = {
        "cam_acc": round(st_ok_cam / max(1, st_n_cam), 4),
        "cam_n": st_n_cam,
        "obj_acc": round(st_ok_obj / max(1, st_n_obj), 4),
        "obj_n": st_n_obj,
    }

    # BLINK Multi-view_Reasoning (133 real pairs)
    blink_cache = torch.load(cache_dir / "blink_mv.pt", map_location="cpu", weights_only=False)
    blink_ds = load_dataset("BLINK-Benchmark/BLINK", "Multi-view_Reasoning", split="val")
    bl_ok = bl_n = 0
    bl_limit = 8 if pilot else len(blink_cache["meta"])
    for i in range(bl_limit):
        row = blink_ds[i]
        im1, im2 = _resize_pil(row["image_1"], 512), _resize_pil(row["image_2"], 512)
        q_text = (
            "The images are frames from a video of a static scene. "
            "Is the camera moving left or right from Image 1 to Image 2?\n"
            "Options: A: left, B: right"
        )
        gold = str(row["answer"]).strip().upper().strip("()")
        res = _predict_one(im1, im2, q_text, _slice_vggt(blink_cache, i, device))
        bl_ok += int(res["pred"] == gold)
        bl_n += 1
    eval_summary["blink_mv_real"] = {"acc": round(bl_ok / max(1, bl_n), 4), "n": bl_n}
    print(f"[{condition}] Real val: SAT_test_4opt={eval_summary['sat_test_real_4opt']} | BLINK_mv={eval_summary['blink_mv_real']}")

    # 5b. Held-out MMSI-Bench 329 target items (answer-free; scored strictly locally!)
    mmsi_dir = Path(VOLUME_MOUNT) / "mmsi_eval"
    mmsi_tbl = pq.read_table(mmsi_dir / "mmsi_target_inputs.parquet")
    mmsi_feats = torch.load(mmsi_dir / "mmsi_features.pt", map_location="cpu", weights_only=False)
    mmsi_ids = mmsi_tbl["id"].to_pylist()
    mmsi_cats = mmsi_tbl["question_type"].to_pylist()
    mmsi_qs = mmsi_tbl["question"].to_pylist()
    mmsi_i1 = mmsi_tbl["image_1_png"].to_pylist()
    mmsi_i2 = mmsi_tbl["image_2_png"].to_pylist()

    mmsi_limit = 8 if pilot else len(mmsi_ids)
    mmsi_preds: list[dict[str, Any]] = []
    t_eval = time.time()
    for i in range(mmsi_limit):
        im1 = _resize_pil(mmsi_i1[i], 768)
        im2 = _resize_pil(mmsi_i2[i], 768)
        res = _predict_one(im1, im2, mmsi_qs[i], _slice_vggt(mmsi_feats, i, device))
        mmsi_preds.append(
            {
                "condition": condition,
                "id": int(mmsi_ids[i]),
                "category": mmsi_cats[i],
                "response_text": res["response_text"],
            }
        )
        if (i + 1) % 80 == 0 or (i + 1) == mmsi_limit:
            print(f"[{condition}] MMSI eval {i+1}/{mmsi_limit} ({(i+1)/max(time.time()-t_eval,1e-6):.2f} it/s)")

    eval_summary["mmsi_eval_seconds"] = round(time.time() - t_eval, 1)
    (out_dir / "eval_summary.json").write_text(json.dumps(eval_summary, indent=2))
    with (out_dir / "mmsi_predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in mmsi_preds:
            f.write(json.dumps(r) + "\n")
    vol.commit()
    return {"summary": eval_summary, "mmsi_predictions": mmsi_preds}


@app.local_entrypoint()
def main(
    condition: str = "all",
    n_train: int = 2400,
    pilot: bool = False,
    seed: int = 42,
):
    import sys

    sys.path.insert(0, str(LOCAL_PKG_DIR.parent))
    from idea6_geoground_vggt.mmsi_eval_utils import score_predictions

    conds = ["proj_only_vggt", "lora_no_vggt", "lora_plus_vggt"] if condition == "all" else [condition]
    handles = {
        c: train_and_evaluate_condition.spawn(
            condition=c,
            n_train=n_train,
            pilot=pilot,
            seed=seed,
        )
        for c in conds
    }

    out_dir = LOCAL_PKG_DIR / "outputs" / "pivot_c"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_mmsi_preds: list[dict[str, Any]] = []
    all_summaries: dict[str, Any] = {}

    for c in conds:
        res = handles[c].get()
        tag = f"pilot_{c}" if pilot else c
        all_summaries[c] = res["summary"]
        (out_dir / f"summary_{tag}.json").write_text(json.dumps(res["summary"], indent=2))
        pred_path = out_dir / f"mmsi_preds_{tag}.jsonl"
        with pred_path.open("w", encoding="utf-8") as f:
            for r in res["mmsi_predictions"]:
                f.write(json.dumps(r) + "\n")
        all_mmsi_preds.extend(res["mmsi_predictions"])

    print("\n=== PIVOT C RUN SUMMARIES ===")
    print(json.dumps(all_summaries, indent=2))

    if not pilot:
        mmsi_parquet = LOCAL_PKG_DIR.parent / "data" / "MMSI_Bench.parquet"
        # Combine Pivot C predictions with Phase 4 baselines for unified paired statistics!
        combined_path = out_dir / "mmsi_preds_combined_all.jsonl"
        phase4_path = LOCAL_PKG_DIR / "outputs" / "mmsi_predictions_qwen3_direct.jsonl"
        with combined_path.open("w", encoding="utf-8") as out_f:
            if phase4_path.exists():
                out_f.write(phase4_path.read_text(encoding="utf-8"))
            for r in all_mmsi_preds:
                out_f.write(json.dumps(r) + "\n")

        scored = score_predictions(mmsi_parquet, combined_path, out_json=out_dir / "mmsi_scored_combined.json")
        print("\n=== UNIFIED HELD-OUT MMSI-BENCH COMPARISON (N=329) ===")
        for cond, d in scored["conditions"].items():
            print(
                f"  {cond:18s} | overall={d['overall_acc']:.4f} ({d['overall_correct']}/{d['n']}) "
                f"| parsed={d['parsed_rate']:.3f}"
            )
            for cat, cd in d["by_category"].items():
                print(f"      {cat:40s}: {cd['acc']:.4f} ({cd['correct']}/{cd['n']})")
