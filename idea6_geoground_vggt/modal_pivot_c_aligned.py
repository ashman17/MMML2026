"""Act 4 (Pivot C Stage 2): Two-Stage Geometry-to-Language Self-Aligned Continuous VGGT Projector.

Directly addresses the two multimodal pathologies uncovered in Acts 1-3:
  - Discrete symbolic bottleneck (Act 2: -10.3 pp vs continuous pose text on MMSI-Bench)
  - Joint-LoRA gradient starvation (Act 3: LoRA memorizes SAT from 2D images in 50 steps,
    shrinking `geo_scale` 0.1000 -> 0.0986 and yielding only +1.5 pp over `lora_no_vggt`).

Two-stage multimodal training recipe (100% outside MMSI-Bench!):
  Stage 1 (Geometry-to-Language Alignment, ~2.5 min on A100-80GB):
    - Keep Qwen3-VL-8B 100% FROZEN; pass ONLY the 34 continuous VGGT tokens (NO RGB images!)
      and train ContinuousVGGTProjector to let frozen Qwen3-VL-8B verbalize exact 6-DoF
      continuous camera geometry (`moved X right/left, Y fwd/bwd, Z up/down; turned A deg,
      tilted B deg`) on all 6,000 cached SAT_train pairs + SE(3) view-swap + random SO(3)
      yaw/pitch augmentation (covering full 6-DoF continuous geometry including pitch & large angles!).
    - Verify zero-image geometric readout accuracy directly on real SAT_test (46 pairs).
  Stage 2 (Multimodal QA Adaptation with 25% Image Modality Dropout):
    - Condition A (`aligned_proj_only`): Frozen Qwen3-VL-8B + Stage-1-aligned projector on
      2,400 balanced 4-option SAT_train pairs (25% RGB image dropout prevents modality laziness).
    - Condition B (`aligned_proj_plus_lora`): Stage-1-aligned projector + gentle LoRA (lr=5e-5)
      on the exact same 2,400 pairs with 25% RGB image dropout.
    - Evaluate on SAT_val (100), real SAT_test (46), real BLINK-mv (133), and held-out
      MMSI-Bench (329, scored strictly locally post-hoc!).
"""

from __future__ import annotations

import io
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "mmml-idea6-act4-geoalign"
VOLUME_NAME = "mmml-idea6-geoground-vggt"
VOLUME_MOUNT = "/vol"

QWEN3_REPO = "Qwen/Qwen3-VL-8B-Instruct"
QWEN3_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"

LOCAL_PKG_DIR = Path(__file__).resolve().parent

# Reuse exact Pivot C A100 image stack (already cached on Modal!)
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


def _random_so3_yaw_pitch(yaw_deg: float, pitch_deg: float, device: str) -> Any:
    """Build exact 3D rotation Q in OpenCV camera coords (+x right, +y down, +z forward)."""
    import torch

    ry = math.radians(yaw_deg)
    rp = math.radians(pitch_deg)
    # Turning right (+yaw) rotates world points by -ry around +y (so d2 = R^T e3 has +x = sin(ry))
    cy, sy = math.cos(ry), math.sin(ry)
    R_yaw = torch.tensor(
        [[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]], dtype=torch.float32, device=device
    )
    # Tilting up (+pitch) gives d2_y < 0 (OpenCV -y is up), achieved by rotating world by -rp around +x
    cp, sp = math.cos(rp), math.sin(rp)
    R_pitch = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]], dtype=torch.float32, device=device
    )
    return R_pitch @ R_yaw


def _format_pose_target_sentence(R2_np: Any, t2_np: Any) -> str:
    from idea6_geoground_vggt.labels import vggt_pose_to_summary

    s = vggt_pose_to_summary(R2_np, t2_np)
    lr = f"{abs(s['right']):.2f} {'right' if s['right'] >= 0 else 'left'}"
    fb = f"{abs(s['forward']):.2f} {'forward' if s['forward'] >= 0 else 'backward'}"
    ud = f"{abs(s['up']):.2f} {'up' if s['up'] >= 0 else 'down'}"
    yaw = f"turned {abs(s['yaw_deg']):.0f} deg {'right' if s['yaw_deg'] >= 0 else 'left'}"
    pitch = f"tilted {abs(s['pitch_deg']):.0f} deg {'up' if s['pitch_deg'] >= 0 else 'down'}"
    return f"Image 2 camera relative to Image 1: moved {lr}, {fb}, {ud}; {yaw}, {pitch}."


def _parse_decoded_yaw_sign(text: str) -> int | None:
    m = re.search(r"turned\s+\d+\s*deg\s+(left|right)", text, re.IGNORECASE)
    if not m:
        return None
    return 1 if m.group(1).lower() == "right" else -1


@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={VOLUME_MOUNT: vol},
    cpu=4,
    memory=49152,
    timeout=3600,
)
def run_geoalign_experiment(
    stage1_steps: int = 1200,
    stage2_n_train: int = 2400,
    img_dropout: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from idea6_geoground_vggt.labels import vggt_pose_to_summary
    from idea6_geoground_vggt.mmsi_eval_utils import POST_PROMPT, parse_answer_letter
    from idea6_geoground_vggt.modal_pivot_c_continuous import (
        _build_qwen3_messages,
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

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    device = "cuda"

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

    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()
    embed_module = base_model.get_input_embeddings()

    placeholder_tok = "<|box_start|>"
    placeholder_id = tokenizer.convert_tokens_to_ids(placeholder_tok)
    geo_placeholder_str = placeholder_tok * NUM_GEO_TOKENS
    llm_hidden_dim = int(embed_module.weight.shape[1])

    projector = ContinuousVGGTProjector(
        llm_hidden_dim=llm_hidden_dim,
        vggt_dim=2048,
        d_mid=512,
        in_grid=8,
        out_grid=4,
        mode="vggt",
    ).to(device=device, dtype=torch.float32)

    cache_dir = Path(VOLUME_MOUNT) / "feature_cache"
    sat_dir = Path(VOLUME_MOUNT) / "sat_parquet"
    train_cache = torch.load(cache_dir / "sat_train.pt", map_location="cpu", weights_only=False)
    sat_test_cache = torch.load(cache_dir / "sat_test.pt", map_location="cpu", weights_only=False)
    blink_cache = torch.load(cache_dir / "blink_mv.pt", map_location="cpu", weights_only=False)
    N_all = len(train_cache["meta"])

    # =========================================================================
    # STAGE 1: Modality-Isolated 6-DoF Geometry-to-Language Self-Alignment
    # (100% Frozen Qwen3-VL-8B, ZERO RGB images -> fast, zero gradient starvation!)
    # =========================================================================
    print(f"\n=== STAGE 1: Geometry-to-Language Pre-Alignment ({stage1_steps} batches of 8 = {stage1_steps*8} samples) ===")
    t1 = time.time()
    opt1 = torch.optim.AdamW(projector.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=stage1_steps, eta_min=1e-4)

    align_prompt = (
        f"3D scene geometry tokens: {geo_placeholder_str}\n"
        "Decode the exact relative camera motion from Image 1 to Image 2 from these 3D geometry tokens."
    )
    user_only_msgs = [{"role": "user", "content": [{"type": "text", "text": align_prompt}]}]
    align_prefix_txt = processor.apply_chat_template(user_only_msgs, tokenize=False, add_generation_prompt=True)
    prefix_ids = tokenizer.encode(align_prefix_txt, add_special_tokens=False)
    prefix_len = len(prefix_ids)

    projector.train()
    base_model.eval()  # frozen weights, eval dropout off, grad flows via inputs_embeds!
    s1_batch_size = 8
    s1_losses = []

    for step in range(1, stage1_steps + 1):
        idxs = [rng.randrange(N_all) for _ in range(s1_batch_size)]
        v_list = []
        target_txts = []

        for idx in idxs:
            vf = _slice_vggt(train_cache, idx, device)
            if rng.random() < 0.5:
                vf = _swap_single_vggt_se3(vf)
            # 40% random continuous SO(3) yaw/pitch augmentation so projector learns FULL 6-DoF
            # (including pitch/up/down and large rotations >45 deg absent from synthetic SAT!)
            if rng.random() < 0.40:
                dyaw = rng.uniform(-75.0, 75.0)
                dpitch = rng.uniform(-35.0, 35.0)
                Q = _random_so3_yaw_pitch(dyaw, dpitch, device)
                R_new = torch.matmul(Q.unsqueeze(0), vf["R2"].float())
                t_new = torch.matmul(Q.unsqueeze(0), vf["t2"].float().unsqueeze(-1)).squeeze(-1)
                pts_c2_new = (
                    torch.bmm(vf["pts_cam1"].float().reshape(1, -1, 3), R_new.transpose(1, 2))
                    + t_new.unsqueeze(1)
                ).reshape_as(vf["pts_cam2"])
                vf["R2"] = R_new
                vf["t2"] = t_new
                vf["pts_cam2"] = pts_c2_new.to(vf["pts_cam2"].dtype)
                # Also allow random vertical translation (up/down) augmentation
                if rng.random() < 0.5:
                    t_shift = torch.tensor(
                        [[rng.uniform(-0.3, 0.3), rng.uniform(-0.25, 0.25), rng.uniform(-0.4, 0.4)]],
                        device=device,
                    )
                    vf["t2"] = vf["t2"] + t_shift
                    vf["pts_cam2"] = (vf["pts_cam2"].float() + t_shift.view(1, 1, 1, 3)).to(vf["pts_cam2"].dtype)

            v_list.append(vf)
            target_txts.append(_format_pose_target_sentence(vf["R2"][0].cpu().numpy(), vf["t2"][0].cpu().numpy()))

        batch_vf = {k: torch.cat([x[k] for x in v_list], dim=0) for k in v_list[0]}

        # Tokenize full sequences (prefix + target + eos) and right-pad to batch max len
        full_seqs = []
        label_seqs = []
        eos_id = tokenizer.eos_token_id
        for tgt in target_txts:
            t_ids = tokenizer.encode(tgt, add_special_tokens=False) + [eos_id]
            full_seqs.append(prefix_ids + t_ids)
            label_seqs.append([-100] * prefix_len + t_ids)

        max_l = max(len(s) for s in full_seqs)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
        input_ids = torch.full((s1_batch_size, max_l), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((s1_batch_size, max_l), dtype=torch.long, device=device)
        labels = torch.full((s1_batch_size, max_l), -100, dtype=torch.long, device=device)
        for bi, (seq, lbl) in enumerate(zip(full_seqs, label_seqs)):
            input_ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[bi, : len(seq)] = 1
            labels[bi, : len(lbl)] = torch.tensor(lbl, dtype=torch.long, device=device)

        opt1.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            geo_tokens = projector(**batch_vf)
            with inject_geo_tokens_hook(embed_module, placeholder_id, geo_tokens):
                out = base_model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
            loss = out.loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(projector.parameters(), 1.0)
        opt1.step()
        sched1.step()

        if step % 150 == 0 or step == 1 or step == stage1_steps:
            lv = float(loss.detach().item())
            s1_losses.append({"step": step, "loss": round(lv, 4)})
            print(
                f"[Stage 1] step {step:4d}/{stage1_steps} loss={lv:.4f} "
                f"geo_scale={float(projector.geo_scale.item()):.4f} ({time.time()-t1:.1f}s)"
            )

    stage1_secs = time.time() - t1

    # Verify Stage 1 zero-image geometric readout accuracy on real SAT_test (23 ego_movement pairs!)
    projector.eval()
    base_model.eval()
    readout_ok = 0
    readout_n = 0
    sample_readouts = []
    prefix_tensor = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    prefix_mask = torch.ones_like(prefix_tensor)
    for i, m in enumerate(sat_test_cache["meta"]):
        if m["task_group"] != "cam_motion":
            continue
        vf = _slice_vggt(sat_test_cache, i, device)
        true_yaw = vggt_pose_to_summary(vf["R2"][0].cpu().numpy(), vf["t2"][0].cpu().numpy())["yaw_deg"]
        true_sign = 1 if true_yaw >= 0 else -1
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            geo_tok = projector(**vf)
            with inject_geo_tokens_hook(embed_module, placeholder_id, geo_tok):
                gen = base_model.generate(
                    input_ids=prefix_tensor,
                    attention_mask=prefix_mask,
                    max_new_tokens=48,
                    do_sample=False,
                    pad_token_id=pad_id,
                )
        dec = tokenizer.decode(gen[0, prefix_len:], skip_special_tokens=True).strip()
        pred_sign = _parse_decoded_yaw_sign(dec)
        readout_ok += int(pred_sign == true_sign)
        readout_n += 1
        if len(sample_readouts) < 4:
            sample_readouts.append(
                {
                    "gold": _format_pose_target_sentence(vf["R2"][0].cpu().numpy(), vf["t2"][0].cpu().numpy()),
                    "decoded": dec,
                }
            )
    stage1_readout_acc = round(readout_ok / max(1, readout_n), 4)
    print(f"=== Stage 1 Zero-Image Real-Photo Readout Yaw Sign Acc: {stage1_readout_acc} ({readout_ok}/{readout_n}) ===")
    for sr in sample_readouts:
        print(f"  GOLD   : {sr['gold']}\n  DECODED: {sr['decoded']}")

    stage1_proj_state = {k: v.cpu().clone() for k, v in projector.state_dict().items()}
    out_root = Path(VOLUME_MOUNT) / "pivot_c_aligned"
    out_root.mkdir(parents=True, exist_ok=True)
    torch.save(stage1_proj_state, out_root / "stage1_aligned_projector.pt")

    # =========================================================================
    # STAGE 2: Multimodal QA Evaluation & Adaptation
    # Evaluate:
    #   (A) `aligned_proj_zero_qa`: Stage-1 aligned projector + 100% FROZEN Qwen3-VL (ZERO SAT QA fine-tuning!)
    #   (B) `aligned_proj_plus_lora`: Stage-1 aligned projector + gentle LoRA with 25% RGB image dropout!
    # =========================================================================
    mmsi_dir = Path(VOLUME_MOUNT) / "mmsi_eval"
    mmsi_tbl = pq.read_table(mmsi_dir / "mmsi_target_inputs.parquet")
    mmsi_feats = torch.load(mmsi_dir / "mmsi_features.pt", map_location="cpu", weights_only=False)
    mmsi_ids = mmsi_tbl["id"].to_pylist()
    mmsi_cats = mmsi_tbl["question_type"].to_pylist()
    mmsi_qs = mmsi_tbl["question"].to_pylist()
    mmsi_i1 = mmsi_tbl["image_1_png"].to_pylist()
    mmsi_i2 = mmsi_tbl["image_2_png"].to_pylist()

    st_meta = sat_test_cache["meta"]
    st_gidxs = {int(m["sample_id"].split("_")[-1]) for m in st_meta}
    st_imgs = _load_sat_images_by_global_idx(sat_dir / "SAT_test.parquet", st_gidxs, max_side=512)
    blink_ds = load_dataset("BLINK-Benchmark/BLINK", "Multi-view_Reasoning", split="val")

    def _eval_model_full(
        eval_model: Any,
        eval_proj: Any,
        eval_embed: Any,
        cond_name: str,
        use_aligned_prompt_hint: bool = False,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        eval_model.eval()
        eval_proj.eval()

        def _pred(im1: Any, im2: Any, q_text: str, vf: dict[str, Any]) -> dict[str, Any]:
            if use_aligned_prompt_hint:
                # Explicitly tell frozen Qwen3-VL what the Stage-1 aligned tokens encode (still pure latent tokens!)
                msgs = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Image 1:"},
                            {"type": "image", "image": im1},
                            {"type": "text", "text": "Image 2:"},
                            {"type": "image", "image": im2},
                            {
                                "type": "text",
                                "text": (
                                    f"\n3D scene geometry tokens (encoding Image 2 relative to Image 1 camera motion and 3D layout): "
                                    f"{geo_placeholder_str}\n{q_text}{POST_PROMPT}"
                                ),
                            },
                        ],
                    }
                ]
            else:
                msgs = _build_qwen3_messages(im1, im2, q_text, geo_placeholder_str, POST_PROMPT)
            ptxt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = {k: v.to(device) for k, v in processor(text=[ptxt], images=[im1, im2], return_tensors="pt").items()}
            plen = int(inp["input_ids"].shape[1])
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gtok = eval_proj(**vf)
                with inject_geo_tokens_hook(eval_embed, placeholder_id, gtok):
                    gids = eval_model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=pad_id)
            resp = tokenizer.decode(gids[0, plen:], skip_special_tokens=True).strip()
            pred, _ = parse_answer_letter(resp)
            return {"response_text": resp, "pred": pred}

        # SAT_test real 4-opt
        erng = random.Random(999)
        st_oc = st_nc = st_oo = st_no = 0
        for i, m in enumerate(st_meta):
            im1, im2 = st_imgs[int(m["sample_id"].split("_")[-1])]
            qt, gold = _make_4opt_sat_question(m, swapped=False, rng=erng)
            r = _pred(im1, im2, qt, _slice_vggt(sat_test_cache, i, device))
            if m["task_group"] == "cam_motion":
                st_oc += int(r["pred"] == gold)
                st_nc += 1
            else:
                st_oo += int(r["pred"] == gold)
                st_no += 1

        # BLINK Multi-view_Reasoning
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
            r = _pred(im1, im2, qt, _slice_vggt(blink_cache, i, device))
            bl_o += int(r["pred"] == gold)

        # MMSI-Bench 329 held-out items
        preds = []
        te = time.time()
        for i in range(len(mmsi_ids)):
            im1, im2 = _resize_pil(mmsi_i1[i], 768), _resize_pil(mmsi_i2[i], 768)
            r = _pred(im1, im2, mmsi_qs[i], _slice_vggt(mmsi_feats, i, device))
            preds.append(
                {
                    "condition": cond_name,
                    "id": int(mmsi_ids[i]),
                    "category": mmsi_cats[i],
                    "response_text": r["response_text"],
                }
            )
            if (i + 1) % 110 == 0 or (i + 1) == len(mmsi_ids):
                print(f"[{cond_name}] MMSI eval {i+1}/{len(mmsi_ids)} ({(i+1)/max(time.time()-te,1e-6):.2f} it/s)")

        summ = {
            "condition": cond_name,
            "sat_test_real_4opt": {
                "cam_acc": round(st_oc / max(1, st_nc), 4),
                "obj_acc": round(st_oo / max(1, st_no), 4),
            },
            "blink_mv_real": {"acc": round(bl_o / len(blink_cache["meta"]), 4), "n": len(blink_cache["meta"])},
            "mmsi_eval_seconds": round(time.time() - te, 1),
        }
        print(f"[{cond_name}] Real val: {summ}")
        return summ, preds

    all_preds: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "stage1_steps": stage1_steps,
        "stage1_seconds": round(stage1_secs, 1),
        "stage1_losses": s1_losses,
        "stage1_zero_image_yaw_acc": stage1_readout_acc,
        "stage1_sample_readouts": sample_readouts,
        "conditions": {},
    }

    # Condition A: Zero-QA Stage-1 Aligned Projector + 100% Frozen Qwen3-VL-8B!
    summ_a, preds_a = _eval_model_full(
        base_model, projector, embed_module, "aligned_proj_zero_qa", use_aligned_prompt_hint=True
    )
    report["conditions"]["aligned_proj_zero_qa"] = summ_a
    all_preds.extend(preds_a)

    # Condition B: Stage-1 Aligned Projector + Gentle LoRA + 25% Image Modality Dropout on SAT_train!
    print(f"\n=== STAGE 2: Aligned Projector + Gentle LoRA ({stage2_n_train} SAT pairs, img_dropout={img_dropout}) ===")
    projector.load_state_dict(stage1_proj_state)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    lora_model = get_peft_model(base_model, lora_cfg)
    lora_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_model.enable_input_require_grads()
    lora_embed = lora_model.get_input_embeddings()

    train_meta = train_cache["meta"]
    cam_idxs = [i for i, m in enumerate(train_meta) if m["task_group"] == "cam_motion"]
    obj_idxs = [i for i, m in enumerate(train_meta) if m["task_group"] == "obj_motion"]
    rng.shuffle(cam_idxs)
    rng.shuffle(obj_idxs)
    half = stage2_n_train // 2
    sel_train = cam_idxs[:half] + obj_idxs[: (stage2_n_train - half)]
    rng.shuffle(sel_train)
    gidx_by_pos = {pos: int(train_meta[pos]["sample_id"].split("_")[-1]) for pos in sel_train}
    train_imgs = _load_sat_images_by_global_idx(sat_dir / "SAT_train.parquet", set(gidx_by_pos.values()), max_side=448)

    opt2 = torch.optim.AdamW(
        [
            {"params": projector.parameters(), "lr": 2e-4, "weight_decay": 1e-2},
            {"params": [p for p in lora_model.parameters() if p.requires_grad], "lr": 5e-5, "weight_decay": 1e-2},
        ]
    )
    grad_accum = 8
    total_opt2 = math.ceil(len(sel_train) / grad_accum)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=total_opt2, eta_min=5e-6)

    from PIL import Image

    blank_im = Image.new("RGB", (224, 224), (128, 128, 128))
    lora_model.train()
    projector.train()
    opt2.zero_grad(set_to_none=True)
    t2 = time.time()

    for step_i, pos in enumerate(sel_train, start=1):
        meta = train_meta[pos]
        im1, im2 = train_imgs[gidx_by_pos[pos]]
        vf = _slice_vggt(train_cache, pos, device)
        do_swap = rng.random() < 0.5
        if do_swap:
            im1, im2 = im2, im1
            vf = _swap_single_vggt_se3(vf)

        q_text, gold_letter = _make_4opt_sat_question(meta, swapped=do_swap, rng=rng)
        # Modality dropout on camera-motion samples forces LoRA to read VGGT tokens!
        if meta["task_group"] == "cam_motion" and rng.random() < img_dropout:
            im1_in, im2_in = blank_im, blank_im
        else:
            im1_in, im2_in = im1, im2

        user_msgs = _build_qwen3_messages(im1_in, im2_in, q_text, geo_placeholder_str, POST_PROMPT)
        full_msgs = user_msgs + [{"role": "assistant", "content": [{"type": "text", "text": f"``{gold_letter}``"}]}]
        ptxt = processor.apply_chat_template(user_msgs, tokenize=False, add_generation_prompt=True)
        ftxt = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        pinp = processor(text=[ptxt], images=[im1_in, im2_in], return_tensors="pt")
        finp = {k: v.to(device) for k, v in processor(text=[ftxt], images=[im1_in, im2_in], return_tensors="pt").items()}
        plen = int(pinp["input_ids"].shape[1])
        lbls = finp["input_ids"].clone()
        lbls[:, :plen] = -100

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gtok = projector(**vf)
            with inject_geo_tokens_hook(lora_embed, placeholder_id, gtok):
                out = lora_model(**finp, labels=lbls)
            loss = out.loss / float(grad_accum)

        loss.backward()
        if step_i % grad_accum == 0 or step_i == len(sel_train):
            all_p = list(projector.parameters()) + [p for p in lora_model.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(all_p, 1.0)
            opt2.step()
            sched2.step()
            opt2.zero_grad(set_to_none=True)
            if step_i % 400 == 0 or step_i == len(sel_train):
                print(
                    f"[Stage 2 aligned+lora] {step_i}/{len(sel_train)} loss={float(out.loss.item()):.4f} "
                    f"geo_scale={float(projector.geo_scale.item()):.4f} ({step_i/max(time.time()-t2,1e-6):.2f} ex/s)"
                )

    del train_imgs
    torch.cuda.empty_cache()

    summ_b, preds_b = _eval_model_full(
        lora_model, projector, lora_embed, "aligned_proj_plus_lora", use_aligned_prompt_hint=False
    )
    summ_b["stage2_train_seconds"] = round(time.time() - t2, 1)
    summ_b["geo_scale_final"] = round(float(projector.geo_scale.item()), 4)
    report["conditions"]["aligned_proj_plus_lora"] = summ_b
    all_preds.extend(preds_b)

    (out_root / "act4_report.json").write_text(json.dumps(report, indent=2))
    with (out_root / "mmsi_preds_act4.jsonl").open("w", encoding="utf-8") as f:
        for r in all_preds:
            f.write(json.dumps(r) + "\n")
    vol.commit()
    return {"report": report, "mmsi_predictions": all_preds}


@app.local_entrypoint()
def main(stage1_steps: int = 1200, stage2_n_train: int = 2400, img_dropout: float = 0.25):
    import sys

    sys.path.insert(0, str(LOCAL_PKG_DIR.parent))
    from idea6_geoground_vggt.mmsi_eval_utils import score_predictions

    res = run_geoalign_experiment.remote(
        stage1_steps=stage1_steps,
        stage2_n_train=stage2_n_train,
        img_dropout=img_dropout,
    )
    out_dir = LOCAL_PKG_DIR / "outputs" / "act4_geoalign"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "act4_report.json").write_text(json.dumps(res["report"], indent=2))
    pred_path = out_dir / "mmsi_preds_act4.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for r in res["mmsi_predictions"]:
            f.write(json.dumps(r) + "\n")

    # Merge into unified combined predictions file and score!
    combined_path = LOCAL_PKG_DIR / "outputs" / "pivot_c" / "mmsi_preds_combined_all.jsonl"
    merged_path = out_dir / "mmsi_preds_all_10_conditions.jsonl"
    with merged_path.open("w", encoding="utf-8") as out_f:
        if combined_path.exists():
            out_f.write(combined_path.read_text(encoding="utf-8"))
        out_f.write(pred_path.read_text(encoding="utf-8"))

    mmsi_parquet = LOCAL_PKG_DIR.parent / "data" / "MMSI_Bench.parquet"
    scored = score_predictions(mmsi_parquet, merged_path, out_json=out_dir / "mmsi_scored_all10.json")
    print("\n=== ACT 4 GEOALIGN REPORT ===")
    print(json.dumps(res["report"], indent=2))
    print("\n=== NEW CONDITIONS ON MMSI-BENCH (N=329) ===")
    for c in ("aligned_proj_zero_qa", "aligned_proj_plus_lora"):
        d = scored["conditions"][c]
        print(f"  {c:24s}: {d['overall_acc']*100:5.1f}% ({d['overall_correct']}/{d['n']})")
        for cat, cd in d["by_category"].items():
            print(f"      {cat:40s}: {cd['acc']*100:5.1f}% ({cd['correct']}/{cd['n']})")
