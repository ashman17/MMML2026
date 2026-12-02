"""Act 8 Step 2: Wide-Baseline RealEstate10K + SAT VLM x VGGT 3D Grounding Training & Full 1,000-Item Eval.

Directly tests the 3 open scientific hypotheses from Acts 6 & 7a on Qwen3-VL-8B-Instruct:
  H1 (Cure small-rotation `front`-bias on Pos. Cam.-Obj.):
      Includes 600 100%-natural, 4-quadrant-balanced RealEstate10K Cam.-Obj. pairs (150 each of
      front-left, front-right, back-left, back-right) where `back` arises NATURALLY from real
      wide-baseline indoor camera motion/rotation (no artificial "turned 180 deg" cue!).
  H2 (Unlock cross-view Pos. Obj.-Obj., N=94):
      Replaces Act 6's same-image SAT Obj.-Obj. with 1,000 TRUE CROSS-VIEW RealEstate10K Obj.-Obj.
      pairs (Object A in Image 1, Object B in Image 2) balanced across all 4 quadrants via exact
      anchor/target swap symmetry and diverse viewer-egocentric + compass-rotated framings.
  H3 (Eliminate 34-token wrapper overhead on multi-image MSR):
      Drops the 34 dummy `<|box_start|>` tokens completely (pure clean LoRA prompt) and evaluates
      on ALL 1,000 held-out MMSI-Bench items (Core 329 + Pos. Obj.-Obj. 94 + Rest 577).

Two strictly controlled conditions (identical 3,600 training pairs, identical optimizer/LoRA):
  1. `re10k_wb_lora_no_vggt`   : Training-time wide-baseline VLMxVGGT distillation ONLY (zero VGGT at test)
  2. `re10k_wb_lora_pose_text` : Training-time distillation + continuous VGGT pose text (2-img items)
"""

from __future__ import annotations

import collections
import io
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "mmml-idea6-act8-re10k-train"
VOLUME_NAME = "mmml-idea6-geoground-vggt"
VOLUME_MOUNT = "/vol"

QWEN3_REPO = "Qwen/Qwen3-VL-8B-Instruct"
QWEN3_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"

LOCAL_PKG_DIR = Path(__file__).resolve().parent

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

ALL_QUADS = ["front left", "front right", "back left", "back right"]
QUAD_OPPOSITE = {
    "front left": "back right",
    "front right": "back left",
    "back left": "front right",
    "back right": "front left",
}
CARDINAL_RING = ["northeast", "southeast", "southwest", "northwest"]
CARDINAL_OPPOSITE = {
    "northeast": "southwest",
    "southwest": "northeast",
    "northwest": "southeast",
    "southeast": "northwest",
}


def _rotate_cardinal(cardinal: str, cw_turns: int) -> str:
    return CARDINAL_RING[(CARDINAL_RING.index(cardinal) + cw_turns) % 4]


def _make_natural_re10k_cam_obj_qa(rec: dict[str, Any], rng: random.Random) -> tuple[str, str]:
    """Natural wide-baseline Cam.-Obj. QA (NO artificial 180-deg phrasing — back quadrants are real!)."""
    lbl = rec["label"]
    qcam = int(rec["query_cam"])
    quad = rec["quadrant"]
    cam_phrase = "the second photo" if qcam == 2 else "the first photo"
    templates = [
        f"When you took {cam_phrase}, where was the {lbl} located relative to you?",
        f"From the camera position in Image {qcam}, in which direction is the {lbl} located?",
        f"If you stand where Image {qcam} was captured and face forward, where is the {lbl} relative to you?",
    ]
    stem = rng.choice(templates)
    opts = list(ALL_QUADS)
    rng.shuffle(opts)
    letters = "ABCD"
    gold = letters[opts.index(quad)]
    opt_str = ", ".join(f"{letters[i]}: {opts[i]}" for i in range(4))
    return f"{stem}\nOptions: {opt_str}", gold


def _make_cross_obj_obj_qa(rec: dict[str, Any], swap_anchor_target: bool, rng: random.Random) -> tuple[str, str]:
    """Diverse 3D cross-view Obj.-Obj. QA (50% viewer-egocentric in Cam 1/2 frame, 50% compass-rotated)."""
    if swap_anchor_target:
        anc, tgt = rec["target_label"], rec["anchor_label"]
        q1 = QUAD_OPPOSITE[rec["quad_cam1"]]
        q2 = QUAD_OPPOSITE[rec["quad_cam2"]] if rec.get("quad_cam2") else None
        card1 = CARDINAL_OPPOSITE[rec["cardinal_cam1"]]
    else:
        anc, tgt = rec["anchor_label"], rec["target_label"]
        q1 = rec["quad_cam1"]
        q2 = rec.get("quad_cam2")
        card1 = rec["cardinal_cam1"]

    # 55% viewer-egocentric (Camera 1 or Camera 2 frame), 45% compass-rotated frame
    if rng.random() < 0.55:
        use_cam2 = (q2 is not None) and (rng.random() < 0.45)
        q_ans = q2 if use_cam2 else q1
        cam_id = 2 if use_cam2 else 1
        templates = [
            f"From the perspective of Image {cam_id}, where is the {tgt} located relative to the {anc}?",
            f"Looking from the camera viewpoint in Image {cam_id}, in which quadrant relative to the {anc} is the {tgt}?",
            f"Using the viewing direction of Image {cam_id} as forward, where is the {tgt} relative to the {anc}?",
        ]
        stem = rng.choice(templates)
        opts = list(ALL_QUADS)
        rng.shuffle(opts)
        letters = "ABCD"
        gold = letters[opts.index(q_ans)]
        opt_str = ", ".join(f"{letters[i]}: {opts[i]}" for i in range(4))
        return f"{stem}\nOptions: {opt_str}", gold
    else:
        rot_choices = [
            (0, "the viewing direction of Image 1 is north"),
            (1, "the viewing direction of Image 1 is east"),
            (2, "the viewing direction of Image 1 is south"),
            (3, "the viewing direction of Image 1 is west"),
        ]
        cw_turns, frame_desc = rng.choice(rot_choices)
        gold_card = _rotate_cardinal(card1, cw_turns)
        stem = f"Assuming {frame_desc}, in which direction is the {tgt} located relative to the {anc}?"
        opts = [c.capitalize() for c in CARDINAL_RING]
        rng.shuffle(opts)
        letters = "ABCD"
        gold = letters[opts.index(gold_card.capitalize())]
        opt_str = ", ".join(f"{letters[i]}: {opts[i]}" for i in range(4))
        return f"{stem}\nOptions: {opt_str}", gold


def _make_clean_messages(imgs: list[Any], question_text: str, pose_text: str | None, suffix: str) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for k, im in enumerate(imgs, start=1):
        parts.append({"type": "text", "text": f"Image {k}:"})
        parts.append({"type": "image", "image": im})
    if pose_text is not None:
        parts.append({"type": "text", "text": f"\n{pose_text}"})
    parts.append({"type": "text", "text": f"\n{question_text}{suffix}"})
    return [{"role": "user", "content": parts}]


@app.function(
    image=train_image,
    gpu="A100-80GB",
    volumes={VOLUME_MOUNT: vol},
    cpu=4,
    memory=49152,
    timeout=3600,
)
def train_and_eval_act8(
    condition: str = "re10k_wb_lora_pose_text",  # "re10k_wb_lora_no_vggt" | "re10k_wb_lora_pose_text"
    seed: int = 42,
) -> dict[str, Any]:
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from idea6_geoground_vggt.labels import format_vggt_heuristic_hint
    from idea6_geoground_vggt.mmsi_eval_utils import POST_PROMPT, parse_answer_letter
    from idea6_geoground_vggt.modal_act6_train import _make_cam_obj_qa
    from idea6_geoground_vggt.modal_pivot_c_continuous import (
        _load_sat_images_by_global_idx,
        _make_4opt_sat_question,
        _resize_pil,
        _slice_vggt,
        _swap_single_vggt_se3,
    )

    assert condition in ("re10k_wb_lora_no_vggt", "re10k_wb_lora_pose_text")
    use_pose_text = condition == "re10k_wb_lora_pose_text"

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    device = "cuda"

    processor = AutoProcessor.from_pretrained(QWEN3_REPO, revision=QWEN3_REV)
    tokenizer = processor.tokenizer
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        QWEN3_REPO, revision=QWEN3_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    for p in base_model.parameters():
        p.requires_grad = False

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    # Load SAT + Act 6 SAT Cam-Obj + Act 8 RealEstate10K wide-baseline Cam-Obj & Cross-View Obj-Obj
    cache_dir = Path(VOLUME_MOUNT) / "feature_cache"
    sat_dir = Path(VOLUME_MOUNT) / "sat_parquet"
    boot6_dir = Path(VOLUME_MOUNT) / "act6_bootstrap"
    re10k_dir = Path(VOLUME_MOUNT) / "act8_re10k"

    train_cache = torch.load(cache_dir / "sat_train.pt", map_location="cpu", weights_only=False)
    train_meta = train_cache["meta"]
    re10k_tbl = pq.read_table(re10k_dir / "re10k_pairs.parquet")
    re10k_vg = torch.load(re10k_dir / "re10k_vggt.pt", map_location="cpu", weights_only=False)
    re10k_i1s = re10k_tbl["image_1_jpg"].to_pylist()
    re10k_i2s = re10k_tbl["image_2_jpg"].to_pylist()
    re10k_R2 = re10k_vg["R2"].float().numpy()
    re10k_t2 = re10k_vg["t2"].float().numpy()

    cam_idxs = [i for i, m in enumerate(train_meta) if m["task_group"] == "cam_motion"]
    obj_idxs = [i for i, m in enumerate(train_meta) if m["task_group"] == "obj_motion"]
    rng.shuffle(cam_idxs)
    rng.shuffle(obj_idxs)

    # 1. RealEstate10K 100%-natural 4-quadrant balanced Cam.-Obj. (600 items: 150 per quadrant!)
    re_co_recs = [json.loads(l) for l in (re10k_dir / "re10k_cam_obj.jsonl").read_text().splitlines() if l.strip()]
    re_by_q: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in re_co_recs:
        re_by_q[r["quadrant"]].append(r)
    sel_re_co = []
    for q in ALL_QUADS:
        pool = re_by_q[q]
        rng.shuffle(pool)
        # Oversample slightly if back_left=147 < 150 so all 4 quadrants have exact 150!
        picked = [pool[k % len(pool)] for k in range(150)]
        sel_re_co.extend(picked)

    # 2. SAT Cam.-Obj. (400 items: 200 natural front + 200 explicit 180-deg turn)
    sat_co_recs = [json.loads(l) for l in (boot6_dir / "cam_obj_bootstrapped.jsonl").read_text().splitlines() if l.strip()]
    sat_by_q: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in sat_co_recs:
        sat_by_q[r["quadrant"]].append(r)
    for v in sat_by_q.values():
        rng.shuffle(v)
    sel_sat_co = []
    for q in ["front left", "front right"]:
        for r in sat_by_q[q][:100]:
            sel_sat_co.append((r, False))
        for r in sat_by_q[q][100:200]:
            sel_sat_co.append((r, True))

    # 3. TRUE CROSS-VIEW RealEstate10K Obj.-Obj. (1,000 items, exact 4-quadrant balance via anchor/target swap!)
    re_oo_recs = [json.loads(l) for l in (re10k_dir / "re10k_cross_obj_obj.jsonl").read_text().splitlines() if l.strip()]
    oo_expanded: dict[str, list[tuple[dict[str, Any], bool]]] = collections.defaultdict(list)
    for r in re_oo_recs:
        oo_expanded[r["quad_cam1"]].append((r, False))
        oo_expanded[QUAD_OPPOSITE[r["quad_cam1"]]].append((r, True))
    sel_re_oo: list[tuple[dict[str, Any], bool]] = []
    for q in ALL_QUADS:
        pool = oo_expanded[q]
        rng.shuffle(pool)
        sel_re_oo.extend(pool[:250])

    train_items: list[dict[str, Any]] = []
    for pos in cam_idxs[:1000]:
        train_items.append({"kind": "sat_cam", "cache_pos": pos, "gidx": int(train_meta[pos]["sample_id"].split("_")[-1])})
    for pos in obj_idxs[:600]:
        train_items.append({"kind": "sat_obj", "cache_pos": pos, "gidx": int(train_meta[pos]["sample_id"].split("_")[-1])})
    for rec in sel_re_co:
        train_items.append({"kind": "re10k_cam_obj", "pair_idx": int(rec["pair_idx"]), "rec": rec})
    for rec, rev in sel_sat_co:
        train_items.append({"kind": "sat_cam_obj", "cache_pos": rec["cache_pos"], "gidx": rec["gidx"], "rec": rec, "rev": rev})
    for rec, sw in sel_re_oo:
        train_items.append({"kind": "re10k_cross_oo", "pair_idx": int(rec["pair_idx"]), "rec": rec, "swap": sw})
    rng.shuffle(train_items)

    needed_sat_gidxs = {it["gidx"] for it in train_items if "gidx" in it}
    print(f"[{condition}] Total train items={len(train_items)} (loading {len(needed_sat_gidxs)} SAT pairs)...")
    sat_imgs = _load_sat_images_by_global_idx(sat_dir / "SAT_train.parquet", needed_sat_gidxs, max_side=448)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5, weight_decay=1e-2)
    grad_accum = 8
    total_opt = math.ceil(len(train_items) / grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt, eta_min=5e-6)

    blank_im = Image.new("RGB", (224, 224), (128, 128, 128))
    model.train()
    opt.zero_grad(set_to_none=True)
    t_train = time.time()

    for step_i, it in enumerate(train_items, start=1):
        kind = it["kind"]
        if kind in ("sat_cam", "sat_obj"):
            pos = it["cache_pos"]
            im1, im2 = sat_imgs[it["gidx"]]
            vf = _slice_vggt(train_cache, pos, device)
            do_swap = rng.random() < 0.5
            if do_swap:
                im1, im2 = im2, im1
                vf = _swap_single_vggt_se3(vf)
            q_text, gold_letter = _make_4opt_sat_question(train_meta[pos], swapped=do_swap, rng=rng)
            im1_in, im2_in = (blank_im, blank_im) if (kind == "sat_cam" and rng.random() < 0.25) else (im1, im2)
            R2_np, t2_np = vf["R2"][0].cpu().numpy(), vf["t2"][0].cpu().numpy()
        elif kind == "sat_cam_obj":
            pos = it["cache_pos"]
            im1_in, im2_in = sat_imgs[it["gidx"]]
            vf = _slice_vggt(train_cache, pos, device)
            q_text, gold_letter = _make_cam_obj_qa(it["rec"], reverse_facing=it["rev"], rng=rng)
            R2_np, t2_np = vf["R2"][0].cpu().numpy(), vf["t2"][0].cpu().numpy()
        elif kind == "re10k_cam_obj":
            pidx = it["pair_idx"]
            im1_in = _resize_pil(re10k_i1s[pidx], 448)
            im2_in = _resize_pil(re10k_i2s[pidx], 448)
            q_text, gold_letter = _make_natural_re10k_cam_obj_qa(it["rec"], rng=rng)
            R2_np, t2_np = re10k_R2[pidx], re10k_t2[pidx]
        else:  # re10k_cross_oo
            pidx = it["pair_idx"]
            im1_in = _resize_pil(re10k_i1s[pidx], 448)
            im2_in = _resize_pil(re10k_i2s[pidx], 448)
            q_text, gold_letter = _make_cross_obj_obj_qa(it["rec"], swap_anchor_target=it["swap"], rng=rng)
            R2_np, t2_np = re10k_R2[pidx], re10k_t2[pidx]

        pose_txt = format_vggt_heuristic_hint(R2_np, t2_np) if use_pose_text else None
        user_msgs = _make_clean_messages([im1_in, im2_in], q_text, pose_txt, POST_PROMPT)
        full_msgs = user_msgs + [{"role": "assistant", "content": [{"type": "text", "text": f"``{gold_letter}``"}]}]
        ptxt = processor.apply_chat_template(user_msgs, tokenize=False, add_generation_prompt=True)
        ftxt = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        pinp = processor(text=[ptxt], images=[im1_in, im2_in], return_tensors="pt")
        finp = {k: v.to(device) for k, v in processor(text=[ftxt], images=[im1_in, im2_in], return_tensors="pt").items()}
        plen = int(pinp["input_ids"].shape[1])
        lbls = finp["input_ids"].clone()
        lbls[:, :plen] = -100

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**finp, labels=lbls)
            loss = out.loss / float(grad_accum)
        loss.backward()

        if step_i % grad_accum == 0 or step_i == len(train_items):
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if step_i % 600 == 0 or step_i == len(train_items):
                print(
                    f"[{condition}] step {step_i}/{len(train_items)} loss={float(out.loss.item()):.4f} "
                    f"({step_i/max(time.time()-t_train,1e-6):.2f} ex/s)"
                )

    train_secs = time.time() - t_train
    del sat_imgs
    torch.cuda.empty_cache()

    save_dir = Path(VOLUME_MOUNT) / "act8_models" / f"{condition}_seed{seed}"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir / "lora_adapter")

    # Evaluate on SAT_test (46), BLINK-mv (133), and ALL 1,000 MMSI-Bench items!
    model.eval()

    def _pred(imgs: list[Any], q_text: str, pose_txt: str | None) -> dict[str, Any]:
        msgs = _make_clean_messages(imgs, q_text, pose_txt, POST_PROMPT)
        ptxt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = {k: v.to(device) for k, v in processor(text=[ptxt], images=imgs, return_tensors="pt").items()}
        plen = int(inp["input_ids"].shape[1])
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gids = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=pad_id)
        resp = tokenizer.decode(gids[0, plen:], skip_special_tokens=True).strip()
        pred, _ = parse_answer_letter(resp)
        return {"response_text": resp, "pred": pred}

    # SAT_test (46)
    sat_test_cache = torch.load(cache_dir / "sat_test.pt", map_location="cpu", weights_only=False)
    st_meta = sat_test_cache["meta"]
    st_imgs = _load_sat_images_by_global_idx(
        sat_dir / "SAT_test.parquet", {int(m["sample_id"].split("_")[-1]) for m in st_meta}, max_side=512
    )
    erng = random.Random(999)
    st_oc = st_nc = st_oo = st_no = 0
    for i, m in enumerate(st_meta):
        im1, im2 = st_imgs[int(m["sample_id"].split("_")[-1])]
        qt, gold = _make_4opt_sat_question(m, swapped=False, rng=erng)
        vf = _slice_vggt(sat_test_cache, i, device)
        pt = format_vggt_heuristic_hint(vf["R2"][0].cpu().numpy(), vf["t2"][0].cpu().numpy()) if use_pose_text else None
        r = _pred([im1, im2], qt, pt)
        if m["task_group"] == "cam_motion":
            st_oc += int(r["pred"] == gold)
            st_nc += 1
        else:
            st_oo += int(r["pred"] == gold)
            st_no += 1

    # BLINK-mv (133)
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
        vf = _slice_vggt(blink_cache, i, device)
        pt = format_vggt_heuristic_hint(vf["R2"][0].cpu().numpy(), vf["t2"][0].cpu().numpy()) if use_pose_text else None
        r = _pred([im1, im2], qt, pt)
        bl_o += int(r["pred"] == gold)

    # ALL 1,000 held-out MMSI items (329 core + 94 obj-obj + 577 rest)
    eval_dir = Path(VOLUME_MOUNT) / "mmsi_eval"
    preds = []
    te = time.time()

    for pq_name, feat_name in [
        ("mmsi_target_inputs.parquet", "mmsi_features.pt"),
        ("mmsi_obj_obj_inputs.parquet", "mmsi_obj_obj_features.pt"),
    ]:
        tbl = pq.read_table(eval_dir / pq_name)
        feats = torch.load(eval_dir / feat_name, map_location="cpu", weights_only=False)
        ids, cats, qs = tbl["id"].to_pylist(), tbl["question_type"].to_pylist(), tbl["question"].to_pylist()
        i1s, i2s = tbl["image_1_png"].to_pylist(), tbl["image_2_png"].to_pylist()
        for i in range(tbl.num_rows):
            im1, im2 = _resize_pil(i1s[i], 768), _resize_pil(i2s[i], 768)
            vf = _slice_vggt(feats, i, device)
            pt = format_vggt_heuristic_hint(vf["R2"][0].cpu().numpy(), vf["t2"][0].cpu().numpy()) if use_pose_text else None
            r = _pred([im1, im2], qs[i], pt)
            preds.append({"condition": condition, "seed": seed, "id": int(ids[i]), "category": cats[i], "response_text": r["response_text"]})

    rest_tbl = pq.read_table(eval_dir / "mmsi_rest577_inputs.parquet")
    rest_poses = json.loads((eval_dir / "mmsi_rest577_poses.json").read_text())
    r_ids, r_cats, r_qs = rest_tbl["id"].to_pylist(), rest_tbl["question_type"].to_pylist(), rest_tbl["question"].to_pylist()
    r_imgs = rest_tbl["images_png"].to_pylist()
    for i in range(rest_tbl.num_rows):
        iid = int(r_ids[i])
        pils = [Image.open(io.BytesIO(b)).convert("RGB") for b in r_imgs[i]]
        pt = None
        if use_pose_text and len(pils) == 2 and str(iid) in rest_poses:
            p = rest_poses[str(iid)]
            pt = format_vggt_heuristic_hint(np.asarray(p["R2"], dtype=np.float64), np.asarray(p["t2"], dtype=np.float64))
        r = _pred(pils, r_qs[i], pt)
        preds.append({"condition": condition, "seed": seed, "id": iid, "category": r_cats[i], "response_text": r["response_text"]})
        if (i + 1) % 200 == 0:
            print(f"[{condition} eval rest577] {i+1}/577 ({time.time()-te:.1f}s)")

    eval_secs = time.time() - te
    summ = {
        "condition": condition,
        "seed": seed,
        "n_train": len(train_items),
        "n_mmsi_eval": len(preds),
        "train_seconds": round(train_secs, 1),
        "eval_seconds": round(eval_secs, 1),
        "sat_test_real_4opt": {"cam_acc": round(st_oc / max(1, st_nc), 4), "obj_acc": round(st_oo / max(1, st_no), 4)},
        "blink_mv_real": {"acc": round(bl_o / len(blink_cache["meta"]), 4), "n": len(blink_cache["meta"])},
    }
    (save_dir / "summary.json").write_text(json.dumps(summ, indent=2))
    vol.commit()
    print(f"[{condition}] DONE: {json.dumps(summ)}")
    return {"summary": summ, "mmsi_predictions": preds}


@app.local_entrypoint()
def main(seed: int = 42):
    out_dir = LOCAL_PKG_DIR / "outputs" / "act8_wide_baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    conds = ["re10k_wb_lora_no_vggt", "re10k_wb_lora_pose_text"]
    handles = {c: train_and_eval_act8.spawn(condition=c, seed=seed) for c in conds}
    summaries = {}
    all_preds = []
    for c in conds:
        res = handles[c].get()
        summaries[c] = res["summary"]
        all_preds.extend(res["mmsi_predictions"])
    with (out_dir / f"mmsi_preds_act8_full1000_seed{seed}.jsonl").open("w", encoding="utf-8") as f:
        for r in all_preds:
            f.write(json.dumps(r) + "\n")
    (out_dir / f"summaries_act8_seed{seed}.json").write_text(json.dumps(summaries, indent=2))
    print("\n=== ACT 8 WIDE-BASELINE TRAINING & FULL 1000-ITEM EVAL COMPLETE ===")
    print(json.dumps(summaries, indent=2))
