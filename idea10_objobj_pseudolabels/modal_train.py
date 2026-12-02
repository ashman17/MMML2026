"""P5 training + evaluation. Training = copy of idea6 modal_act6_train.train_and_eval_act6, condition
boot_lora_pose_text, with (a) the 900 original one-pass obj-obj items replaced by a P5 item file and (b) the MMSI
evaluation REMOVED (no MMSI file is mounted, read or referenced). Everything else is unchanged: rank-16 LoRA
(alpha 32, dropout 0.05, q/k/v/o/gate/up/down), lr 5e-5 (LoRA) / 2e-4 (no_vggt prefix), AdamW wd 0.01, cosine to
5e-6, grad-accum 8, 1 epoch, images max side 448, pose text on every item, SAT swap + 25% blank cam items,
the same RNG call sequence for selecting the 1,000 SAT cam / 800 SAT obj / 900 cam-obj items.

Evaluation = idea6 Act 7a protocol (= P0 protocol): 'Image k:' + image, pose text for 2-image items, 34 dummy geo
tokens (no_vggt prefix) for LoRA arms, stem + options + POST_PROMPT, greedy 16 tokens, parse_answer_letter.

  modal run idea10_objobj_pseudolabels/modal_train.py::train --arm B --seed 42
  modal run idea10_objobj_pseudolabels/modal_train.py::evaluate --arm A --seed 42 --items idev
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

HERE = Path(__file__).resolve().parent
MMML = HERE.parent
I6 = MMML / "idea6_geoground_vggt"
QWEN3_REPO = "Qwen/Qwen3-VL-8B-Instruct"
QWEN3_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0", "torchvision==0.21.0", "transformers>=4.57.0,<5.0.0", "accelerate>=1.3.0", "peft>=0.14.0",
        "huggingface_hub>=0.26.0", "safetensors>=0.4.5", "pyarrow>=18.0.0", "pillow>=10.0.0", "numpy>=1.26.0,<2.3.0",
        "datasets>=3.0.0", "qwen-vl-utils>=0.0.10", "sentencepiece>=0.2.0", "protobuf>=4.25.0",
    )
    .env({"HF_HOME": "/i6/hf_cache", "HF_HUB_OFFLINE": "1", "PYTHONPATH": "/root",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(str(I6), remote_path="/root/idea6_geoground_vggt", ignore=["outputs", "figures", "tables", "__pycache__", "*.jsonl", "*preds*", "*.parquet", "*.pt"])
)
app = modal.App("mmml-idea10-p5-train")
i6_vol = modal.Volume.from_name("mmml-idea6-geoground-vggt").read_only()
p5_vol = modal.Volume.from_name("mmml-idea10-p5", create_if_missing=True)

CARDINAL_RING = ["northeast", "southeast", "southwest", "northwest"]
ARMS = {"O": "objobj_O900.jsonl", "B": "objobj_G900.jsonl", "C": "objobj_G1800.jsonl",  # cancelled (L1 failed)
        "D": "objobj_GT900.jsonl", "S": "objobj_GTSHUF900.jsonl"}  # Addendum A2: GT labels / shuffled control


def _open_img(path: str, max_side: int):
    from PIL import Image

    from idea6_geoground_vggt.modal_pivot_c_continuous import _resize_pil
    return _resize_pil(Image.open(path).convert("RGB"), max_side)


@app.function(image=train_image, gpu="A100-80GB", volumes={"/i6": i6_vol, "/p5": p5_vol}, cpu=4, memory=49152, timeout=3 * 3600)
def train(arm: str, seed: int = 42, limit: int = 0) -> dict[str, Any]:
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from idea6_geoground_vggt.labels import format_vggt_heuristic_hint
    from idea6_geoground_vggt.mmsi_eval_utils import POST_PROMPT
    from idea6_geoground_vggt.modal_act5_dual_channel import _make_dual_messages
    from idea6_geoground_vggt.modal_act6_train import _make_cam_obj_qa
    from idea6_geoground_vggt.modal_pivot_c_continuous import (_load_sat_images_by_global_idx, _make_4opt_sat_question,
                                                               _slice_vggt, _swap_single_vggt_se3)
    from idea6_geoground_vggt.vggt_projector import NUM_GEO_TOKENS, ContinuousVGGTProjector, inject_geo_tokens_hook

    assert arm in ARMS, arm
    condition = "boot_lora_pose_text"
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    device = "cuda"

    processor = AutoProcessor.from_pretrained(QWEN3_REPO, revision=QWEN3_REV)
    tokenizer = processor.tokenizer
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        QWEN3_REPO, revision=QWEN3_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    for p in base_model.parameters():
        p.requires_grad = False
    lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                          task_type="CAUSAL_LM")
    model = get_peft_model(base_model, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    embed_module = model.get_input_embeddings()
    placeholder_tok = "<|box_start|>"
    placeholder_id = tokenizer.convert_tokens_to_ids(placeholder_tok)
    geo_placeholder_str = placeholder_tok * NUM_GEO_TOKENS
    llm_hidden_dim = int(embed_module.weight.shape[1])
    projector = ContinuousVGGTProjector(llm_hidden_dim=llm_hidden_dim, vggt_dim=2048, d_mid=512, in_grid=8, out_grid=4,
                                        mode="no_vggt").to(device=device, dtype=torch.float32)

    # ---- identical selection code / RNG sequence to Act 6
    boot_dir = Path("/i6/act6_bootstrap")
    train_cache = torch.load("/i6/feature_cache/sat_train.pt", map_location="cpu", weights_only=False)
    train_meta = train_cache["meta"]
    cam_idxs = [i for i, m in enumerate(train_meta) if m["task_group"] == "cam_motion"]
    obj_idxs = [i for i, m in enumerate(train_meta) if m["task_group"] == "obj_motion"]
    rng.shuffle(cam_idxs)
    rng.shuffle(obj_idxs)
    cam_obj_all = [json.loads(l) for l in (boot_dir / "cam_obj_bootstrapped.jsonl").read_text().splitlines() if l.strip()]
    obj_obj_all = [json.loads(l) for l in (boot_dir / "obj_obj_bootstrapped.jsonl").read_text().splitlines() if l.strip()]
    rng.shuffle(cam_obj_all)
    rng.shuffle(obj_obj_all)  # kept so every later draw matches Act 6; the original obj-obj items are not used
    co_fl = [r for r in cam_obj_all if r["quadrant"] == "front left"]
    co_fr = [r for r in cam_obj_all if r["quadrant"] == "front right"]
    sel_co = [(r, False) for r in co_fl[:225]] + [(r, False) for r in co_fr[:225]]
    sel_co += [(r, True) for r in co_fl[225:450]] + [(r, True) for r in co_fr[225:450]]

    p5_items = [json.loads(l) for l in (Path("/p5/train_items") / ARMS[arm]).read_text().splitlines() if l.strip()]
    train_items: list[dict[str, Any]] = []
    for pos in cam_idxs[:1000]:
        train_items.append({"kind": "sat_cam", "cache_pos": pos, "gidx": int(train_meta[pos]["sample_id"].split("_")[-1])})
    for pos in obj_idxs[:800]:
        train_items.append({"kind": "sat_obj", "cache_pos": pos, "gidx": int(train_meta[pos]["sample_id"].split("_")[-1])})
    for rec, rev in sel_co:
        train_items.append({"kind": "boot_cam_obj", "cache_pos": rec["cache_pos"], "gidx": rec["gidx"], "rec": rec, "rev": rev})
    for it in p5_items:
        train_items.append({"kind": "p5_obj_obj", **it})
    rng.shuffle(train_items)
    if limit:
        train_items = train_items[:limit]
    counts = collections.Counter(it["kind"] for it in train_items)
    print(f"[{arm} s{seed}] items: {dict(counts)}")

    needed = {it["gidx"] for it in train_items if it["kind"] != "p5_obj_obj"}
    train_imgs = _load_sat_images_by_global_idx(Path("/i6/sat_parquet/SAT_train.parquet"), needed, max_side=448)
    p5_cache: dict[str, Any] = {}

    def p5_imgs(it):
        if it["pair_id"] not in p5_cache:
            p5_cache[it["pair_id"]] = (_open_img("/p5/" + it["img1"], 448), _open_img("/p5/" + it["img2"], 448))
        return p5_cache[it["pair_id"]]

    opt = torch.optim.AdamW([
        {"params": projector.parameters(), "lr": 2e-4, "weight_decay": 1e-2},
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": 5e-5, "weight_decay": 1e-2},
    ])
    grad_accum = 8
    total_opt = math.ceil(len(train_items) / grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt, eta_min=5e-6)
    blank_im = Image.new("RGB", (224, 224), (128, 128, 128))
    dummy_vf = {
        "vggt_patch": torch.zeros((1, 2, 64, 2048), device=device), "vggt_cam": torch.zeros((1, 2, 2048), device=device),
        "pts_cam1": torch.zeros((1, 2, 64, 3), device=device), "pts_cam2": torch.zeros((1, 2, 64, 3), device=device),
        "pts_conf": torch.zeros((1, 2, 64, 1), device=device), "R2": torch.eye(3, device=device).unsqueeze(0),
        "t2": torch.zeros((1, 3), device=device)}
    model.train()
    projector.train()
    opt.zero_grad(set_to_none=True)
    t_train = time.time()
    losses = collections.defaultdict(list)
    for step_i, it in enumerate(train_items, start=1):
        kind = it["kind"]
        if kind == "p5_obj_obj":
            im1, im2 = p5_imgs(it)
            vf = dummy_vf  # no_vggt projector ignores vf (returns its learned prefix)
            q_text, gold_letter = it["q_text"], it["gold"]
            pose_txt = format_vggt_heuristic_hint(np.asarray(it["R2"], float), np.asarray(it["t2"], float))
            im1_in, im2_in = im1, im2
        else:
            pos = it["cache_pos"]
            im1, im2 = train_imgs[it["gidx"]]
            vf = _slice_vggt(train_cache, pos, device)
            if kind in ("sat_cam", "sat_obj"):
                do_swap = rng.random() < 0.5
                if do_swap:
                    im1, im2 = im2, im1
                    vf = _swap_single_vggt_se3(vf)
                q_text, gold_letter = _make_4opt_sat_question(train_meta[pos], swapped=do_swap, rng=rng)
                im1_in, im2_in = (blank_im, blank_im) if (kind == "sat_cam" and rng.random() < 0.25) else (im1, im2)
            else:
                q_text, gold_letter = _make_cam_obj_qa(it["rec"], reverse_facing=it["rev"], rng=rng)
                im1_in, im2_in = im1, im2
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
        losses[kind].append(float(out.loss.item()))
        if step_i % grad_accum == 0 or step_i == len(train_items):
            all_p = list(projector.parameters()) + [p for p in model.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(all_p, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        if step_i % 600 == 0 or step_i == len(train_items):
            print(f"[{arm} s{seed}] step {step_i}/{len(train_items)} " + " ".join(
                f"{k}={np.mean(v[-200:]):.3f}" for k, v in losses.items()) + f" ({step_i / (time.time() - t_train):.2f} ex/s)", flush=True)
    train_secs = time.time() - t_train
    save_dir = Path("/p5/models") / f"{arm}_seed{seed}{'_limit' + str(limit) if limit else ''}"
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"condition": condition, "proj_mode": "no_vggt", "state_dict": projector.state_dict()}, save_dir / "projector.pt")
    model.save_pretrained(save_dir / "lora_adapter")
    summ = {"arm": arm, "seed": seed, "n_train": len(train_items), "counts": dict(counts), "train_seconds": round(train_secs, 1),
            "loss_last200": {k: round(float(np.mean(v[-200:])), 4) for k, v in losses.items()}}
    (save_dir / "summary.json").write_text(json.dumps(summ, indent=2))
    p5_vol.commit()
    return summ


@app.function(image=train_image, gpu="A100-80GB", volumes={"/i6": i6_vol, "/p5": p5_vol}, cpu=4, memory=49152, timeout=3 * 3600)
def run_eval(arm: str, seed: int, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """arm: 'R' raw (no LoRA, no pose text) | 'A' original Act 6 adapter | O/B/C P5 adapters."""
    import numpy as np
    import torch
    from peft import PeftModel
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from idea6_geoground_vggt.labels import format_vggt_heuristic_hint
    from idea6_geoground_vggt.mmsi_eval_utils import POST_PROMPT, parse_answer_letter
    from idea6_geoground_vggt.modal_act7a_full1000 import _make_multi_messages
    from idea6_geoground_vggt.modal_pivot_c_continuous import _resize_pil
    from idea6_geoground_vggt.vggt_projector import NUM_GEO_TOKENS, ContinuousVGGTProjector, inject_geo_tokens_hook

    device = "cuda"
    processor = AutoProcessor.from_pretrained(QWEN3_REPO, revision=QWEN3_REV)
    tokenizer = processor.tokenizer
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    base = Qwen3VLForConditionalGeneration.from_pretrained(QWEN3_REPO, revision=QWEN3_REV, torch_dtype=torch.bfloat16,
                                                           attn_implementation="sdpa").to(device).eval()
    is_lora = arm != "R"
    if is_lora:
        ckpt = Path("/i6/act6_models/boot_lora_pose_text_seed%d" % seed) if arm == "A" else Path(f"/p5/models/{arm}_seed{seed}")
        model = PeftModel.from_pretrained(base, ckpt / "lora_adapter").eval()
        embed_module = model.get_input_embeddings()
        placeholder_id = tokenizer.convert_tokens_to_ids("<|box_start|>")
        geo_placeholder_str = "<|box_start|>" * NUM_GEO_TOKENS
        pj = torch.load(ckpt / "projector.pt", map_location=device, weights_only=False)
        projector = ContinuousVGGTProjector(llm_hidden_dim=int(embed_module.weight.shape[1]), vggt_dim=2048, d_mid=512,
                                            in_grid=8, out_grid=4, mode=pj["proj_mode"]).to(device=device, dtype=torch.float32)
        projector.load_state_dict(pj["state_dict"])
        projector.eval()
        dummy_vf = {
            "vggt_patch": torch.zeros((1, 2, 64, 2048), device=device), "vggt_cam": torch.zeros((1, 2, 2048), device=device),
            "pts_cam1": torch.zeros((1, 2, 64, 3), device=device), "pts_cam2": torch.zeros((1, 2, 64, 3), device=device),
            "pts_conf": torch.zeros((1, 2, 64, 1), device=device), "R2": torch.eye(3, device=device).unsqueeze(0),
            "t2": torch.zeros((1, 3), device=device)}
    else:
        model, geo_placeholder_str = base, None
    out = []
    t0 = time.time()
    for it in items:
        n = len(it["images"])
        ms = 768 if n == 2 else 512
        pil = [_resize_pil(Image.open(io.BytesIO(b)).convert("RGB"), ms) for b in it["images"]]
        pose_txt = None
        if is_lora and n == 2 and it.get("pose"):
            pose_txt = format_vggt_heuristic_hint(np.asarray(it["pose"]["R2"], float), np.asarray(it["pose"]["t2"], float))
        msgs = _make_multi_messages(pil, it["question"], geo_placeholder_str, pose_txt, POST_PROMPT)
        ptxt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = {k: v.to(device) for k, v in processor(text=[ptxt], images=pil, return_tensors="pt").items()}
        plen = int(inp["input_ids"].shape[1])
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if is_lora:
                with inject_geo_tokens_hook(embed_module, placeholder_id, projector(**dummy_vf)):
                    g = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=pad_id)
            else:
                g = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=pad_id)
        resp = tokenizer.decode(g[0, plen:], skip_special_tokens=True).strip()
        out.append({"id": it["id"], "arm": arm, "seed": seed if is_lora else 0, "response": resp,
                    "pred": parse_answer_letter(resp)[0]})
    print(f"[eval {arm} s{seed}] {len(items)} items {time.time() - t0:.0f}s")
    return out


@app.local_entrypoint()
def main(mode: str = "train", arm: str = "B", seed: int = 42, limit: int = 0, items: str = "", tag: str = ""):
    if mode == "train":
        res = train.remote(arm, seed, limit)
        d = HERE / "results" / "train"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{arm}_seed{seed}{'_limit' + str(limit) if limit else ''}.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
    else:  # eval: items = path (relative to this folder) of a jsonl with id, image_paths, question, pose
        rows = [json.loads(l) for l in (HERE / items).read_text().splitlines() if l.strip()]
        if limit:
            rows = rows[:limit]
        payload = [{"id": r["id"], "question": r["question"], "pose": r.get("pose"),
                    "images": [(HERE / p).read_bytes() if not Path(p).is_absolute() else Path(p).read_bytes() for p in r["image_paths"]]}
                   for r in rows]
        res = run_eval.remote(arm, seed, payload)
        d = HERE / "results" / "eval"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{tag}_{arm}_s{seed}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res))
        print("saved", len(res))
