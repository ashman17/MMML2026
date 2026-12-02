"""Act 6 Step 2: Object+Camera 3D Stage-1b Pre-Alignment + 3-Way Controlled Stage-2 Training
on VLM x VGGT Bootstrapped 3D Grounding Data (100% outside MMSI-Bench!).

Step 2a (`run_stage1b_obj_cam_align`, ~3.5 min on A100-80GB):
  - Continues zero-image pre-alignment of `ContinuousVGGTProjector` into frozen `Qwen3-VL-8B`
    on 50% 6-DoF Camera Pose decoding + 50% Dense 3D Patch-to-Camera-2 4-quadrant decoding
    (with random SO(3) yaw in [-180, +180] deg so all 4 quadrants front/back x left/right are
    equally balanced!). Verifies zero-image 4-quadrant readout accuracy on real `SAT_test`.

Step 2b (`train_and_eval_act6`, 3x A100-80GB in parallel, ~22 min):
  - Trains 3 strictly controlled conditions on the EXACT same 3,600 balanced 4-option pairs
    (1,000 SAT cam_motion + 800 SAT obj_motion + 900 VLMxVGGT Cam.-Obj. + 900 VLMxVGGT Obj.-Obj.;
    pure Direct POST_PROMPT to avoid Act 5's short-CoT template collapse):
      1. `boot_lora_no_vggt`      : Bootstrapped data + LoRA + 34 dummy tokens (NO VGGT)
      2. `boot_lora_pose_text`    : Bootstrapped data + LoRA + continuous VGGT pose text + 34 dummy tokens
      3. `boot_dual_channel_vggt` : Bootstrapped data + LoRA + continuous VGGT pose text +
                                    Stage-1b Object+Camera-aligned 34 continuous VGGT 3D tokens
  - Evaluates all 3 on real `SAT_test` (46), real `BLINK-mv` (133), and all 423 held-out
    MMSI-Bench two-image items (329 core + 94 `Pos. Obj.–Obj.`).
"""

from __future__ import annotations

import collections
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "mmml-idea6-act6-boot-train"
VOLUME_NAME = "mmml-idea6-geoground-vggt"
VOLUME_MOUNT = "/vol"

QWEN3_REPO = "Qwen/Qwen3-VL-8B-Instruct"
QWEN3_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"

LOCAL_PKG_DIR = Path(__file__).resolve().parent

# Reuse exact cached A100 training image!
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

QUAD_OPPOSITE = {
    "front left": "back right",
    "front right": "back left",
    "back left": "front right",
    "back right": "front left",
}
ALL_QUADS = ["front left", "front right", "back left", "back right"]

# Compass rotation (steps of 90 deg clockwise: N->E->S->W)
CARDINAL_RING = ["northeast", "southeast", "southwest", "northwest"]


def _rotate_cardinal(cardinal: str, cw_quarter_turns: int) -> str:
    idx = CARDINAL_RING.index(cardinal)
    return CARDINAL_RING[(idx + cw_quarter_turns) % 4]


def _make_cam_obj_qa(rec: dict[str, Any], reverse_facing: bool, rng: random.Random) -> tuple[str, str]:
    """Build a balanced 4-quadrant Cam.–Obj. QA from a VLMxVGGT bootstrapped record."""
    lbl = rec["label"]
    qcam = int(rec["query_cam"])
    cam_phrase = "the second photo" if qcam == 2 else "the first photo"
    quad = QUAD_OPPOSITE[rec["quadrant"]] if reverse_facing else rec["quadrant"]

    if not reverse_facing:
        stem = f"When you took {cam_phrase}, where was the {lbl} located relative to you?"
    else:
        stem = (
            f"Suppose you stood where {cam_phrase} was taken, but turned 180 degrees to face "
            f"the exact opposite direction. Where was the {lbl} located relative to you?"
        )
    opts = list(ALL_QUADS)
    rng.shuffle(opts)
    letters = "ABCD"
    gold = letters[opts.index(quad)]
    opt_str = ", ".join(f"{letters[i]}: {opts[i]}" for i in range(4))
    return f"{stem}\nOptions: {opt_str}", gold


def _make_obj_obj_qa(rec: dict[str, Any], rng: random.Random) -> tuple[str, str]:
    """Build a balanced 4-option Obj.–Obj. QA (compass or rotated frame) from a bootstrapped record."""
    tgt = rec["target_label"]
    anc = rec["anchor_label"]
    base_card = rec["cardinal"]

    # Rotate reference frame cleanly so model learns true coordinate rotation (not just fixed N=+z!)
    rot_choices = [
        (0, "the viewing direction of Image 1 is north"),
        (1, "the viewing direction of Image 1 is east"),
        (2, "the viewing direction of Image 1 is south"),
        (3, "the viewing direction of Image 1 is west"),
    ]
    cw_turns, frame_desc = rng.choice(rot_choices)
    gold_card = _rotate_cardinal(base_card, cw_turns)

    stem = (
        f"Assuming {frame_desc}, in which direction is the {tgt} located "
        f"relative to the {anc}?"
    )
    opts = [c.capitalize() for c in CARDINAL_RING]
    rng.shuffle(opts)
    letters = "ABCD"
    gold = letters[opts.index(gold_card.capitalize())]
    opt_str = ", ".join(f"{letters[i]}: {opts[i]}" for i in range(4))
    return f"{stem}\nOptions: {opt_str}", gold


@app.function(
    image=train_image,
    gpu="A100-80GB",
    volumes={VOLUME_MOUNT: vol},
    cpu=4,
    memory=49152,
    timeout=1800,
)
def run_stage1b_obj_cam_align(steps: int = 1200, seed: int = 42) -> dict[str, Any]:
    """Stage 1b: Align 34 continuous VGGT tokens to BOTH 6-DoF camera pose AND dense 3D 4-quadrant object coords."""
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from idea6_geoground_vggt.modal_pivot_c_aligned import (
        _format_pose_target_sentence,
        _parse_decoded_yaw_sign,
        _random_so3_yaw_pitch,
    )
    from idea6_geoground_vggt.modal_pivot_c_continuous import _slice_vggt, _swap_single_vggt_se3
    from idea6_geoground_vggt.labels import vggt_pose_to_summary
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
        QWEN3_REPO, revision=QWEN3_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    for p in base_model.parameters():
        p.requires_grad = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()
    base_model.eval()
    embed_module = base_model.get_input_embeddings()

    placeholder_tok = "<|box_start|>"
    placeholder_id = tokenizer.convert_tokens_to_ids(placeholder_tok)
    geo_placeholder_str = placeholder_tok * NUM_GEO_TOKENS
    llm_hidden_dim = int(embed_module.weight.shape[1])
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    projector = ContinuousVGGTProjector(
        llm_hidden_dim=llm_hidden_dim, vggt_dim=2048, d_mid=512, in_grid=8, out_grid=4, mode="vggt"
    ).to(device=device, dtype=torch.float32)

    s1_prev = Path(VOLUME_MOUNT) / "pivot_c_aligned" / "stage1_aligned_projector.pt"
    if s1_prev.exists():
        projector.load_state_dict(torch.load(s1_prev, map_location=device, weights_only=False))
        print(f"Initialized Stage 1b from {s1_prev} (geo_scale={float(projector.geo_scale.item()):.4f})")

    cache_dir = Path(VOLUME_MOUNT) / "feature_cache"
    train_cache = torch.load(cache_dir / "sat_train.pt", map_location="cpu", weights_only=False)
    sat_test_cache = torch.load(cache_dir / "sat_test.pt", map_location="cpu", weights_only=False)
    N_all = len(train_cache["meta"])

    opt = torch.optim.AdamW(projector.parameters(), lr=8e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

    def _prefix_ids_for(user_text: str) -> list[int]:
        msgs = [{"role": "user", "content": [{"type": "text", "text": user_text}]}]
        txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return tokenizer.encode(txt, add_special_tokens=False)

    pose_prompt = (
        f"3D scene geometry tokens: {geo_placeholder_str}\n"
        "Decode the exact relative camera motion from Image 1 to Image 2 from these 3D geometry tokens."
    )
    pose_prefix_ids = _prefix_ids_for(pose_prompt)

    # Pre-cache the 16 grid-cell query prefixes (4x4 spatial grid matching projector's 32 spatial tokens!)
    grid_prefix_cache: dict[tuple[int, int], list[int]] = {}
    for r4 in range(4):
        for c4 in range(4):
            qtxt = (
                f"3D scene geometry tokens: {geo_placeholder_str}\n"
                f"Decode the 3D quadrant (front left, front right, back left, or back right) of "
                f"Image 1 grid cell (row {r4}, col {c4}) relative to Camera 2."
            )
            grid_prefix_cache[(r4, c4)] = _prefix_ids_for(qtxt)

    projector.train()
    batch_size = 8
    t0 = time.time()
    loss_hist = []

    for step in range(1, steps + 1):
        v_list = []
        full_seqs = []
        label_seqs = []

        for _ in range(batch_size):
            idx = rng.randrange(N_all)
            vf = _slice_vggt(train_cache, idx, device)
            if rng.random() < 0.5:
                vf = _swap_single_vggt_se3(vf)

            is_obj_task = rng.random() < 0.50
            if is_obj_task:
                # Apply random yaw in [-180, +180] deg so all 4 Camera-2 quadrants (front/back x left/right) occur equally!
                dyaw = rng.uniform(-180.0, 180.0)
                dpitch = rng.uniform(-25.0, 25.0)
                Q = _random_so3_yaw_pitch(dyaw, dpitch, device)
                R_new = torch.matmul(Q.unsqueeze(0), vf["R2"].float())
                t_new = torch.matmul(Q.unsqueeze(0), vf["t2"].float().unsqueeze(-1)).squeeze(-1)
                # Also random translation shift so origin shifts past objects cleanly
                t_shift = torch.tensor([[rng.uniform(-0.6, 0.6), 0.0, rng.uniform(-0.8, 0.8)]], device=device)
                t_new = t_new + t_shift
                pts_c2_new = (
                    torch.bmm(vf["pts_cam1"].float().reshape(1, -1, 3), R_new.transpose(1, 2))
                    + t_new.unsqueeze(1)
                ).reshape_as(vf["pts_cam2"])
                vf["R2"] = R_new
                vf["t2"] = t_new
                vf["pts_cam2"] = pts_c2_new.to(vf["pts_cam2"].dtype)

                # Pick a random 4x4 cell in Image 1 and compute its exact Camera-2 3D quadrant!
                p2_8 = vf["pts_cam2"][0, 0].float().reshape(8, 8, 3)
                p2_4 = p2_8.reshape(4, 2, 4, 2, 3).mean(dim=(1, 3))  # (4, 4, 3)
                r4, c4 = rng.randrange(4), rng.randrange(4)
                x2, _, z2 = float(p2_4[r4, c4, 0].item()), float(p2_4[r4, c4, 1].item()), float(p2_4[r4, c4, 2].item())
                quad = f"{'front' if z2 >= 0 else 'back'} {'right' if x2 >= 0 else 'left'}"
                p_ids = grid_prefix_cache[(r4, c4)]
                t_ids = tokenizer.encode(quad, add_special_tokens=False) + [eos_id]
            else:
                if rng.random() < 0.40:
                    Q = _random_so3_yaw_pitch(rng.uniform(-75.0, 75.0), rng.uniform(-35.0, 35.0), device)
                    R_new = torch.matmul(Q.unsqueeze(0), vf["R2"].float())
                    t_new = torch.matmul(Q.unsqueeze(0), vf["t2"].float().unsqueeze(-1)).squeeze(-1)
                    pts_c2_new = (
                        torch.bmm(vf["pts_cam1"].float().reshape(1, -1, 3), R_new.transpose(1, 2))
                        + t_new.unsqueeze(1)
                    ).reshape_as(vf["pts_cam2"])
                    vf["R2"], vf["t2"], vf["pts_cam2"] = R_new, t_new, pts_c2_new.to(vf["pts_cam2"].dtype)
                tgt = _format_pose_target_sentence(vf["R2"][0].cpu().numpy(), vf["t2"][0].cpu().numpy())
                p_ids = pose_prefix_ids
                t_ids = tokenizer.encode(tgt, add_special_tokens=False) + [eos_id]

            v_list.append(vf)
            full_seqs.append(p_ids + t_ids)
            label_seqs.append([-100] * len(p_ids) + t_ids)

        batch_vf = {k: torch.cat([x[k] for x in v_list], dim=0) for k in v_list[0]}
        max_l = max(len(s) for s in full_seqs)
        input_ids = torch.full((batch_size, max_l), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((batch_size, max_l), dtype=torch.long, device=device)
        labels = torch.full((batch_size, max_l), -100, dtype=torch.long, device=device)
        for bi, (seq, lbl) in enumerate(zip(full_seqs, label_seqs)):
            input_ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[bi, : len(seq)] = 1
            labels[bi, : len(lbl)] = torch.tensor(lbl, dtype=torch.long, device=device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gtok = projector(**batch_vf)
            with inject_geo_tokens_hook(embed_module, placeholder_id, gtok):
                out = base_model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
            loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(projector.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 200 == 0 or step == 1 or step == steps:
            lv = float(loss.detach().item())
            loss_hist.append({"step": step, "loss": round(lv, 4)})
            print(
                f"[Stage 1b] step {step:4d}/{steps} loss={lv:.4f} "
                f"geo_scale={float(projector.geo_scale.item()):.4f} ({time.time()-t0:.1f}s)"
            )

    # Verify zero-image readout on BOTH (a) real SAT_test yaw sign AND (b) real SAT_test 4-quadrant 3D cell readout!
    projector.eval()
    yaw_ok = yaw_n = 0
    quad_ok = quad_n = 0
    pose_t = torch.tensor([pose_prefix_ids], dtype=torch.long, device=device)
    pose_m = torch.ones_like(pose_t)

    for i, m in enumerate(sat_test_cache["meta"]):
        vf = _slice_vggt(sat_test_cache, i, device)
        if m["task_group"] == "cam_motion":
            true_yaw = vggt_pose_to_summary(vf["R2"][0].cpu().numpy(), vf["t2"][0].cpu().numpy())["yaw_deg"]
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gt = projector(**vf)
                with inject_geo_tokens_hook(embed_module, placeholder_id, gt):
                    gen = base_model.generate(input_ids=pose_t, attention_mask=pose_m, max_new_tokens=40, do_sample=False, pad_token_id=pad_id)
            dec = tokenizer.decode(gen[0, len(pose_prefix_ids) :], skip_special_tokens=True).strip()
            yaw_ok += int(_parse_decoded_yaw_sign(dec) == (1 if true_yaw >= 0 else -1))
            yaw_n += 1

        # Test 2 rotated 4-quadrant cell readouts per real SAT_test scene (92 total probes!)
        for _ in range(2):
            vf_r = {k: v.clone() for k, v in vf.items()}
            Q = _random_so3_yaw_pitch(rng.uniform(-180.0, 180.0), rng.uniform(-20.0, 20.0), device)
            R_new = torch.matmul(Q.unsqueeze(0), vf_r["R2"].float())
            t_new = torch.matmul(Q.unsqueeze(0), vf_r["t2"].float().unsqueeze(-1)).squeeze(-1)
            pts_c2_new = (
                torch.bmm(vf_r["pts_cam1"].float().reshape(1, -1, 3), R_new.transpose(1, 2)) + t_new.unsqueeze(1)
            ).reshape_as(vf_r["pts_cam2"])
            vf_r["R2"], vf_r["t2"], vf_r["pts_cam2"] = R_new, t_new, pts_c2_new.to(vf_r["pts_cam2"].dtype)
            p2_4 = vf_r["pts_cam2"][0, 0].float().reshape(8, 8, 3).reshape(4, 2, 4, 2, 3).mean(dim=(1, 3))
            r4, c4 = rng.randrange(4), rng.randrange(4)
            x2, z2 = float(p2_4[r4, c4, 0].item()), float(p2_4[r4, c4, 2].item())
            gold_q = f"{'front' if z2 >= 0 else 'back'} {'right' if x2 >= 0 else 'left'}"
            p_ids = grid_prefix_cache[(r4, c4)]
            pt = torch.tensor([p_ids], dtype=torch.long, device=device)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gt = projector(**vf_r)
                with inject_geo_tokens_hook(embed_module, placeholder_id, gt):
                    gen = base_model.generate(input_ids=pt, attention_mask=torch.ones_like(pt), max_new_tokens=8, do_sample=False, pad_token_id=pad_id)
            dec_q = tokenizer.decode(gen[0, len(p_ids) :], skip_special_tokens=True).strip().lower()
            quad_ok += int(gold_q in dec_q)
            quad_n += 1

    out_dir = Path(VOLUME_MOUNT) / "act6_bootstrap"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "stage1b_obj_cam_projector.pt"
    torch.save(projector.state_dict(), ckpt_path)
    res = {
        "steps": steps,
        "seconds": round(time.time() - t0, 1),
        "geo_scale_final": round(float(projector.geo_scale.item()), 4),
        "sat_test_zero_image_yaw_acc": round(yaw_ok / max(1, yaw_n), 4),
        "sat_test_zero_image_4quad_acc": round(quad_ok / max(1, quad_n), 4),
        "quad_n": quad_n,
        "losses": loss_hist,
    }
    (out_dir / "stage1b_report.json").write_text(json.dumps(res, indent=2))
    vol.commit()
    print("=== STAGE 1b REPORT ===", json.dumps(res, indent=2))
    return res


@app.function(
    image=train_image,
    gpu="A100-80GB",
    volumes={VOLUME_MOUNT: vol},
    cpu=4,
    memory=49152,
    timeout=3600,
)
def train_and_eval_act6(
    condition: str = "boot_dual_channel_vggt",  # "boot_lora_no_vggt" | "boot_lora_pose_text" | "boot_dual_channel_vggt"
    seed: int = 42,
) -> dict[str, Any]:
    """Stage 2: Controlled 3-way training on 3,600 balanced SAT + VLMxVGGT bootstrapped 3D pairs (Direct only)."""
    import pyarrow.parquet as pq
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from idea6_geoground_vggt.labels import format_vggt_heuristic_hint
    from idea6_geoground_vggt.mmsi_eval_utils import POST_PROMPT, parse_answer_letter
    from idea6_geoground_vggt.modal_act5_dual_channel import _make_dual_messages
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

    assert condition in ("boot_lora_no_vggt", "boot_lora_pose_text", "boot_dual_channel_vggt")
    use_vggt_tokens = condition == "boot_dual_channel_vggt"
    use_pose_text = condition in ("boot_lora_pose_text", "boot_dual_channel_vggt")
    proj_mode = "vggt" if use_vggt_tokens else "no_vggt"

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    device = "cuda"

    processor = AutoProcessor.from_pretrained(QWEN3_REPO, revision=QWEN3_REV)
    tokenizer = processor.tokenizer
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        QWEN3_REPO, revision=QWEN3_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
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
        llm_hidden_dim=llm_hidden_dim, vggt_dim=2048, d_mid=512, in_grid=8, out_grid=4, mode=proj_mode  # type: ignore[arg-type]
    ).to(device=device, dtype=torch.float32)

    boot_dir = Path(VOLUME_MOUNT) / "act6_bootstrap"
    if use_vggt_tokens:
        s1b_path = boot_dir / "stage1b_obj_cam_projector.pt"
        projector.load_state_dict(torch.load(s1b_path, map_location=device, weights_only=False))
        print(f"[{condition}] Loaded Stage-1b Object+Camera projector (geo_scale={float(projector.geo_scale.item()):.4f})")

    # Build exact balanced 3,600 training mixture:
    #   1,000 SAT cam_motion + 800 SAT obj_motion + 900 Bootstrapped Cam.-Obj. (50% reverse-facing!) + 900 Bootstrapped Obj.-Obj.
    cache_dir = Path(VOLUME_MOUNT) / "feature_cache"
    sat_dir = Path(VOLUME_MOUNT) / "sat_parquet"
    train_cache = torch.load(cache_dir / "sat_train.pt", map_location="cpu", weights_only=False)
    train_meta = train_cache["meta"]

    cam_idxs = [i for i, m in enumerate(train_meta) if m["task_group"] == "cam_motion"]
    obj_idxs = [i for i, m in enumerate(train_meta) if m["task_group"] == "obj_motion"]
    rng.shuffle(cam_idxs)
    rng.shuffle(obj_idxs)

    cam_obj_all = [json.loads(l) for l in (boot_dir / "cam_obj_bootstrapped.jsonl").read_text().splitlines() if l.strip()]
    obj_obj_all = [json.loads(l) for l in (boot_dir / "obj_obj_bootstrapped.jsonl").read_text().splitlines() if l.strip()]
    rng.shuffle(cam_obj_all)
    rng.shuffle(obj_obj_all)

    # Balance Cam.-Obj. across front-left / front-right (450 normal) + back-left / back-right (450 reverse-facing)
    co_fl = [r for r in cam_obj_all if r["quadrant"] == "front left"]
    co_fr = [r for r in cam_obj_all if r["quadrant"] == "front right"]
    sel_co = [(r, False) for r in co_fl[:225]] + [(r, False) for r in co_fr[:225]]
    sel_co += [(r, True) for r in co_fl[225:450]] + [(r, True) for r in co_fr[225:450]]

    # Balance Obj.-Obj. across all 4 cardinals (225 each = 900)
    by_card = collections.defaultdict(list)
    for r in obj_obj_all:
        by_card[r["cardinal"]].append(r)
    sel_oo = []
    for c_name in CARDINAL_RING:
        sel_oo.extend(by_card[c_name][:225])

    train_items: list[dict[str, Any]] = []
    for pos in cam_idxs[:1000]:
        train_items.append({"kind": "sat_cam", "cache_pos": pos, "gidx": int(train_meta[pos]["sample_id"].split("_")[-1])})
    for pos in obj_idxs[:800]:
        train_items.append({"kind": "sat_obj", "cache_pos": pos, "gidx": int(train_meta[pos]["sample_id"].split("_")[-1])})
    for rec, rev in sel_co:
        train_items.append({"kind": "boot_cam_obj", "cache_pos": rec["cache_pos"], "gidx": rec["gidx"], "rec": rec, "rev": rev})
    for rec in sel_oo:
        train_items.append({"kind": "boot_obj_obj", "cache_pos": rec["cache_pos"], "gidx": rec["gidx"], "rec": rec})
    rng.shuffle(train_items)

    needed_gidxs = {it["gidx"] for it in train_items}
    print(f"[{condition}] Loading {len(needed_gidxs)} unique SAT_train pairs for {len(train_items)} training items...")
    train_imgs = _load_sat_images_by_global_idx(sat_dir / "SAT_train.parquet", needed_gidxs, max_side=448)

    opt = torch.optim.AdamW(
        [
            {"params": projector.parameters(), "lr": 2e-4, "weight_decay": 1e-2},
            {"params": [p for p in model.parameters() if p.requires_grad], "lr": 5e-5, "weight_decay": 1e-2},
        ]
    )
    grad_accum = 8
    total_opt = math.ceil(len(train_items) / grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt, eta_min=5e-6)

    blank_im = Image.new("RGB", (224, 224), (128, 128, 128))
    model.train()
    projector.train()
    opt.zero_grad(set_to_none=True)
    t_train = time.time()

    for step_i, it in enumerate(train_items, start=1):
        pos = it["cache_pos"]
        im1, im2 = train_imgs[it["gidx"]]
        vf = _slice_vggt(train_cache, pos, device)
        kind = it["kind"]

        if kind in ("sat_cam", "sat_obj"):
            do_swap = rng.random() < 0.5
            if do_swap:
                im1, im2 = im2, im1
                vf = _swap_single_vggt_se3(vf)
            q_text, gold_letter = _make_4opt_sat_question(train_meta[pos], swapped=do_swap, rng=rng)
            if kind == "sat_cam" and rng.random() < 0.25:
                im1_in, im2_in = blank_im, blank_im
            else:
                im1_in, im2_in = im1, im2
        elif kind == "boot_cam_obj":
            q_text, gold_letter = _make_cam_obj_qa(it["rec"], reverse_facing=it["rev"], rng=rng)
            im1_in, im2_in = im1, im2
        else:
            q_text, gold_letter = _make_obj_obj_qa(it["rec"], rng=rng)
            im1_in, im2_in = im1, im2

        pose_txt = None
        if use_pose_text:
            drop_pose = (condition == "boot_dual_channel_vggt") and (rng.random() < 0.25)
            if not drop_pose:
                pose_txt = format_vggt_heuristic_hint(vf["R2"][0].cpu().numpy(), vf["t2"][0].cpu().numpy())

        user_msgs = _make_dual_messages(im1_in, im2_in, q_text, geo_placeholder_str, pose_txt, POST_PROMPT)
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
            with inject_geo_tokens_hook(embed_module, placeholder_id, gtok):
                out = model(**finp, labels=lbls)
            loss = out.loss / float(grad_accum)

        loss.backward()
        if step_i % grad_accum == 0 or step_i == len(train_items):
            all_p = list(projector.parameters()) + [p for p in model.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(all_p, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if step_i % 600 == 0 or step_i == len(train_items):
                gs = float(projector.geo_scale.item()) if hasattr(projector, "geo_scale") else 0.0
                print(
                    f"[{condition}] step {step_i}/{len(train_items)} loss={float(out.loss.item()):.4f} "
                    f"geo_scale={gs:.4f} ({step_i/max(time.time()-t_train,1e-6):.2f} ex/s)"
                )

    train_secs = time.time() - t_train
    del train_imgs
    torch.cuda.empty_cache()

    save_dir = Path(VOLUME_MOUNT) / "act6_models" / f"{condition}_seed{seed}"
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"condition": condition, "proj_mode": proj_mode, "state_dict": projector.state_dict()}, save_dir / "projector.pt")
    model.save_pretrained(save_dir / "lora_adapter")

    # Evaluation: Real SAT_test (46) + BLINK-mv (133) + ALL 423 held-out MMSI items (Direct decoding)
    model.eval()
    projector.eval()

    def _pred_one(im1: Any, im2: Any, q_text: str, vf: dict[str, Any]) -> dict[str, Any]:
        pose_txt = format_vggt_heuristic_hint(vf["R2"][0].cpu().numpy(), vf["t2"][0].cpu().numpy()) if use_pose_text else None
        msgs = _make_dual_messages(im1, im2, q_text, geo_placeholder_str, pose_txt, POST_PROMPT)
        ptxt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = {k: v.to(device) for k, v in processor(text=[ptxt], images=[im1, im2], return_tensors="pt").items()}
        plen = int(inp["input_ids"].shape[1])
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gtok = projector(**vf)
            with inject_geo_tokens_hook(embed_module, placeholder_id, gtok):
                gids = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=pad_id)
        resp = tokenizer.decode(gids[0, plen:], skip_special_tokens=True).strip()
        pred, _ = parse_answer_letter(resp)
        return {"response_text": resp, "pred": pred}

    # SAT_test real
    sat_test_cache = torch.load(cache_dir / "sat_test.pt", map_location="cpu", weights_only=False)
    st_meta = sat_test_cache["meta"]
    st_imgs = _load_sat_images_by_global_idx(sat_dir / "SAT_test.parquet", {int(m["sample_id"].split("_")[-1]) for m in st_meta}, max_side=512)
    erng = random.Random(999)
    st_oc = st_nc = st_oo = st_no = 0
    for i, m in enumerate(st_meta):
        im1, im2 = st_imgs[int(m["sample_id"].split("_")[-1])]
        qt, gold = _make_4opt_sat_question(m, swapped=False, rng=erng)
        r = _pred_one(im1, im2, qt, _slice_vggt(sat_test_cache, i, device))
        if m["task_group"] == "cam_motion":
            st_oc += int(r["pred"] == gold)
            st_nc += 1
        else:
            st_oo += int(r["pred"] == gold)
            st_no += 1

    # BLINK-mv real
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
        r = _pred_one(im1, im2, qt, _slice_vggt(blink_cache, i, device))
        bl_o += int(r["pred"] == gold)

    # All 423 held-out MMSI items
    eval_dir = Path(VOLUME_MOUNT) / "mmsi_eval"
    bundles = [
        (pq.read_table(eval_dir / "mmsi_target_inputs.parquet"), torch.load(eval_dir / "mmsi_features.pt", map_location="cpu", weights_only=False)),
        (pq.read_table(eval_dir / "mmsi_obj_obj_inputs.parquet"), torch.load(eval_dir / "mmsi_obj_obj_features.pt", map_location="cpu", weights_only=False)),
    ]
    preds = []
    te = time.time()
    for tbl, feats in bundles:
        ids = tbl["id"].to_pylist()
        cats = tbl["question_type"].to_pylist()
        qs = tbl["question"].to_pylist()
        i1s = tbl["image_1_png"].to_pylist()
        i2s = tbl["image_2_png"].to_pylist()
        for i in range(tbl.num_rows):
            im1, im2 = _resize_pil(i1s[i], 768), _resize_pil(i2s[i], 768)
            r = _pred_one(im1, im2, qs[i], _slice_vggt(feats, i, device))
            preds.append(
                {
                    "condition": condition,
                    "regime": "direct",
                    "seed": seed,
                    "id": int(ids[i]),
                    "category": cats[i],
                    "response_text": r["response_text"],
                }
            )
    eval_secs = time.time() - te

    summ = {
        "condition": condition,
        "seed": seed,
        "n_train": len(train_items),
        "train_seconds": round(train_secs, 1),
        "eval_seconds": round(eval_secs, 1),
        "geo_scale_final": round(float(projector.geo_scale.item()), 4) if hasattr(projector, "geo_scale") else None,
        "sat_test_real_4opt": {
            "cam_acc": round(st_oc / max(1, st_nc), 4),
            "obj_acc": round(st_oo / max(1, st_no), 4),
        },
        "blink_mv_real": {"acc": round(bl_o / len(blink_cache["meta"]), 4), "n": len(blink_cache["meta"])},
    }
    (save_dir / "summary.json").write_text(json.dumps(summ, indent=2))
    with (save_dir / "mmsi_preds.jsonl").open("w", encoding="utf-8") as f:
        for r in preds:
            f.write(json.dumps(r) + "\n")
    vol.commit()
    print(f"[{condition}] DONE: {json.dumps(summ)}")
    return {"summary": summ, "mmsi_predictions": preds}


@app.local_entrypoint()
def main(step: str = "all", seed: int = 42, conds_csv: str = "boot_lora_no_vggt,boot_lora_pose_text,boot_dual_channel_vggt"):
    out_dir = LOCAL_PKG_DIR / "outputs" / "act6_bootstrap"
    out_dir.mkdir(parents=True, exist_ok=True)

    if step in ("stage1b", "all"):
        s1b = run_stage1b_obj_cam_align.remote(steps=1200, seed=seed)
        (out_dir / "stage1b_report.json").write_text(json.dumps(s1b, indent=2))
        print("\n=== STAGE 1b COMPLETE ===")
        print(json.dumps(s1b, indent=2))

    if step in ("train", "all"):
        conds = [c.strip() for c in conds_csv.split(",") if c.strip()]
        handles = {c: train_and_eval_act6.spawn(condition=c, seed=seed) for c in conds}
        summaries = {}
        all_preds = []
        for c in conds:
            res = handles[c].get()
            summaries[c] = res["summary"]
            all_preds.extend(res["mmsi_predictions"])
            (out_dir / f"summary_{c}_seed{seed}.json").write_text(json.dumps(res["summary"], indent=2))

        p_out = out_dir / f"mmsi_preds_act6_seed{seed}.jsonl"
        with p_out.open("w", encoding="utf-8") as f:
            for r in all_preds:
                f.write(json.dumps(r) + "\n")
        (out_dir / f"summaries_act6_seed{seed}.json").write_text(json.dumps(summaries, indent=2))
        print("\n=== ACT 6 STAGE 2 SUMMARIES ===")
        print(json.dumps(summaries, indent=2))
