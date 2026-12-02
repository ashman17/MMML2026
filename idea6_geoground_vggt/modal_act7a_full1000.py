"""Act 7a: Full 1,000-Item MMSI-Bench Regression & Zero-Shot Transfer Check.

Evaluates our saved Act 6 checkpoints (`boot_lora_no_vggt` and `boot_lora_pose_text`, both
seed=42 and seed=123) alongside frozen `raw` and `vggt_heuristic` baselines on the remaining
577 MMSI-Bench items (Attribute Appr/Meas, Pos. Cam-Reg / Obj-Reg / Reg-Reg, and MSR),
then merges locally with the already-evaluated 423 items for complete 1,000-item coverage.

Strict anti-leakage boundary:
- Only (`id`, `question_type`, `question`, `images`) are sent to Modal; gold `answer` NEVER leaves local disk.
- For 2-image items (387 of the 577), VGGT-1B extracts relative camera pose (R2, t2) on L40S.
- For >=3-image items (190 items, mostly MSR), no 2-view pose text is injected (clean OOD handling).
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "mmml-idea6-act7a-full1000"
VOLUME_NAME = "mmml-idea6-geoground-vggt"
VOLUME_MOUNT = "/vol"

QWEN3_REPO = "Qwen/Qwen3-VL-8B-Instruct"
QWEN3_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
VGGT_REPO = "facebook/VGGT-1B"
VGGT_REV = "860abec7937da0a4c03c41d3c269c366e82abdf9"

LOCAL_PKG_DIR = Path(__file__).resolve().parent

# Reuse exact cached images from prior acts!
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


def _make_multi_messages(
    imgs: list[Any],
    question_text: str,
    geo_placeholder_str: str | None,
    pose_text: str | None,
    suffix: str,
) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for k, im in enumerate(imgs, start=1):
        parts.append({"type": "text", "text": f"Image {k}:"})
        parts.append({"type": "image", "image": im})
    if pose_text is not None:
        parts.append({"type": "text", "text": f"\n{pose_text}"})
    if geo_placeholder_str is not None:
        parts.append(
            {"type": "text", "text": f"\n3D scene geometry tokens: {geo_placeholder_str}\n{question_text}{suffix}"}
        )
    else:
        parts.append({"type": "text", "text": f"\n{question_text}{suffix}"})
    return [{"role": "user", "content": parts}]


@app.function(
    image=vggt_image,
    gpu="L40S",
    volumes={VOLUME_MOUNT: vol},
    cpu=4,
    memory=32768,
    timeout=900,
)
def extract_rest577_vggt(bundle_bytes: bytes) -> dict[str, Any]:
    """Save answer-free rest-577 bundle on volume and extract VGGT relative poses for all 2-image items."""
    import sys

    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from safetensors.torch import load_file

    sys.path.insert(0, "/opt/vggt")
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    eval_dir = Path(VOLUME_MOUNT) / "mmsi_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    bpath = eval_dir / "mmsi_rest577_inputs.parquet"
    bpath.write_bytes(bundle_bytes)
    pose_path = eval_dir / "mmsi_rest577_poses.json"

    tbl = pq.read_table(bpath)
    ids = tbl["id"].to_pylist()
    imgs_col = tbl["images_png"].to_pylist()
    two_img_idxs = [i for i, ims in enumerate(imgs_col) if len(ims) == 2]
    print(f"[rest577] Total items={len(ids)}, 2-image items={len(two_img_idxs)}, >=3-image={len(ids)-len(two_img_idxs)}")

    device = "cuda"
    vggt_ckpt = hf_hub_download(repo_id=VGGT_REPO, filename="model.safetensors", revision=VGGT_REV)
    vggt = VGGT()
    vggt.load_state_dict(load_file(vggt_ckpt), strict=True)
    vggt = vggt.to(device).eval()

    poses: dict[str, dict[str, Any]] = {}
    t0 = time.time()
    for k, row_i in enumerate(two_img_idxs, start=1):
        im1 = _pad_to_square_rgb(imgs_col[row_i][0]).resize((518, 518), Image.Resampling.BICUBIC)
        im2 = _pad_to_square_rgb(imgs_col[row_i][1]).resize((518, 518), Image.Resampling.BICUBIC)
        arr1 = np.asarray(im1, dtype=np.float32) / 255.0
        arr2 = np.asarray(im2, dtype=np.float32) / 255.0
        inp = torch.from_numpy(np.stack([arr1, arr2], axis=0)).permute(0, 3, 1, 2).unsqueeze(0).to(device)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            agg_tokens, _ = vggt.aggregator(inp)
            pose_enc = vggt.camera_head(agg_tokens)[-1]
            extri, _ = pose_encoding_to_extri_intri(pose_enc, inp.shape[-2:])
        ext = extri[0].float().cpu().numpy()  # (2, 3, 4)
        R1, t1 = ext[0, :, :3], ext[0, :, 3]
        R2_raw, t2_raw = ext[1, :, :3], ext[1, :, 3]
        # Express Camera 2 in Camera 1 frame (matching Phase 1 & Act 5)
        R_rel = R2_raw @ R1.T
        t_rel = t2_raw - R_rel @ t1
        poses[str(int(ids[row_i]))] = {
            "R2": R_rel.tolist(),
            "t2": t_rel.tolist(),
        }
        if k % 100 == 0 or k == len(two_img_idxs):
            print(f"[rest577 VGGT] {k}/{len(two_img_idxs)} ({time.time()-t0:.1f}s)")

    pose_path.write_text(json.dumps(poses))
    vol.commit()
    return {"n_total": len(ids), "n_two_img": len(two_img_idxs), "seconds": round(time.time() - t0, 1)}


@app.function(
    image=train_image,
    gpu="A100-80GB",
    volumes={VOLUME_MOUNT: vol},
    cpu=4,
    memory=49152,
    timeout=2400,
)
def eval_rest577_condition(
    condition: str,  # "raw" | "vggt_heuristic" | "boot_lora_no_vggt" | "boot_lora_pose_text"
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate one condition on the remaining 577 MMSI-Bench items."""
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from peft import PeftModel
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from idea6_geoground_vggt.labels import format_vggt_heuristic_hint
    from idea6_geoground_vggt.mmsi_eval_utils import POST_PROMPT
    from idea6_geoground_vggt.vggt_projector import (
        NUM_GEO_TOKENS,
        ContinuousVGGTProjector,
        inject_geo_tokens_hook,
    )

    device = "cuda"
    eval_dir = Path(VOLUME_MOUNT) / "mmsi_eval"
    tbl = pq.read_table(eval_dir / "mmsi_rest577_inputs.parquet")
    poses = json.loads((eval_dir / "mmsi_rest577_poses.json").read_text())

    processor = AutoProcessor.from_pretrained(QWEN3_REPO, revision=QWEN3_REV)
    tokenizer = processor.tokenizer
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        QWEN3_REPO,
        revision=QWEN3_REV,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    base_model.eval()

    is_lora = condition in ("boot_lora_no_vggt", "boot_lora_pose_text")
    use_pose_text = condition in ("vggt_heuristic", "boot_lora_pose_text")
    geo_placeholder_str = None
    placeholder_id = -1
    projector = None
    dummy_vf = None

    if is_lora:
        ckpt_dir = Path(VOLUME_MOUNT) / "act6_models" / f"{condition}_seed{seed}"
        model = PeftModel.from_pretrained(base_model, ckpt_dir / "lora_adapter")
        model.eval()
        embed_module = model.get_input_embeddings()
        placeholder_tok = "<|box_start|>"
        placeholder_id = tokenizer.convert_tokens_to_ids(placeholder_tok)
        geo_placeholder_str = placeholder_tok * NUM_GEO_TOKENS
        llm_hidden_dim = int(embed_module.weight.shape[1])
        ckpt = torch.load(ckpt_dir / "projector.pt", map_location=device, weights_only=False)
        projector = ContinuousVGGTProjector(
            llm_hidden_dim=llm_hidden_dim, vggt_dim=2048, d_mid=512, in_grid=8, out_grid=4, mode=ckpt["proj_mode"]
        ).to(device=device, dtype=torch.float32)
        projector.load_state_dict(ckpt["state_dict"])
        projector.eval()
        dummy_vf = {
            "vggt_patch": torch.zeros((1, 2, 64, 2048), device=device),
            "vggt_cam": torch.zeros((1, 2, 2048), device=device),
            "pts_cam1": torch.zeros((1, 2, 64, 3), device=device),
            "pts_cam2": torch.zeros((1, 2, 64, 3), device=device),
            "pts_conf": torch.zeros((1, 2, 64, 1), device=device),
            "R2": torch.eye(3, device=device).unsqueeze(0),
            "t2": torch.zeros((1, 3), device=device),
        }
    else:
        model = base_model
        embed_module = None

    ids = tbl["id"].to_pylist()
    cats = tbl["question_type"].to_pylist()
    qs = tbl["question"].to_pylist()
    imgs_col = tbl["images_png"].to_pylist()

    preds: list[dict[str, Any]] = []
    t0 = time.time()
    for i in range(tbl.num_rows):
        item_id = int(ids[i])
        pil_imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in imgs_col[i]]
        pose_txt = None
        if use_pose_text and len(pil_imgs) == 2 and str(item_id) in poses:
            p = poses[str(item_id)]
            pose_txt = format_vggt_heuristic_hint(np.asarray(p["R2"], dtype=np.float64), np.asarray(p["t2"], dtype=np.float64))

        msgs = _make_multi_messages(pil_imgs, qs[i], geo_placeholder_str, pose_txt, POST_PROMPT)
        ptxt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = {k: v.to(device) for k, v in processor(text=[ptxt], images=pil_imgs, return_tensors="pt").items()}
        plen = int(inp["input_ids"].shape[1])

        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if is_lora:
                gtok = projector(**dummy_vf)
                with inject_geo_tokens_hook(embed_module, placeholder_id, gtok):
                    gids = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=pad_id)
            else:
                gids = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=pad_id)

        resp = tokenizer.decode(gids[0, plen:], skip_special_tokens=True).strip()
        preds.append(
            {
                "condition": condition,
                "seed": seed if is_lora else 0,
                "id": item_id,
                "category": cats[i],
                "n_imgs": len(pil_imgs),
                "response_text": resp,
            }
        )
        if (i + 1) % 100 == 0 or (i + 1) == tbl.num_rows:
            print(f"[{condition} s{seed}] {i+1}/{tbl.num_rows} ({time.time()-t0:.1f}s)")

    return {
        "condition": condition,
        "seed": seed if is_lora else 0,
        "n_items": len(preds),
        "seconds": round(time.time() - t0, 1),
        "predictions": preds,
    }


def _build_rest577_bundle_local(mmsi_parquet: Path, out_parquet: Path) -> bytes:
    """Build answer-free bundle of the 577 MMSI-Bench items outside Core 329 + Pos. Obj.-Obj. 94."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image, ImageOps

    already_cats = {
        "Motion (Cam.)",
        "Positional Relationship (Cam.–Cam.)",
        "Motion (Obj.)",
        "Positional Relationship (Cam.–Obj.)",
        "Positional Relationship (Obj.–Obj.)",
    }
    tbl = pq.read_table(mmsi_parquet, columns=["id", "question_type", "question", "images"])
    rows = []
    for i in range(tbl.num_rows):
        cat = str(tbl["question_type"][i].as_py())
        raw_imgs = tbl["images"][i].as_py()
        if cat in already_cats and len(raw_imgs) == 2:
            continue
        max_side = 768 if len(raw_imgs) == 2 else 512
        norm_bytes = []
        for raw in raw_imgs:
            if isinstance(raw, dict) and "bytes" in raw:
                raw = raw["bytes"]
            im = ImageOps.exif_transpose(Image.open(io.BytesIO(bytes(raw)))).convert("RGB")
            w, h = im.size
            if max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                im = im.resize(
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    Image.Resampling.LANCZOS,
                )
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            norm_bytes.append(buf.getvalue())
        rows.append(
            {
                "id": int(tbl["id"][i].as_py()),
                "question_type": cat,
                "question": str(tbl["question"][i].as_py()),
                "images_png": norm_bytes,
            }
        )
    rows.sort(key=lambda r: r["id"])
    assert len(rows) == 577, f"Expected 577 remaining items, got {len(rows)}"
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), out_parquet)
    print(f"Built answer-free rest577 bundle: {out_parquet} ({out_parquet.stat().st_size/1e6:.1f} MB)")
    return out_parquet.read_bytes()


@app.local_entrypoint()
def main():
    mmsi_parquet = LOCAL_PKG_DIR.parent / "data" / "MMSI_Bench.parquet"
    out_dir = LOCAL_PKG_DIR / "outputs" / "act7a_full1000"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / "mmsi_rest577_inputs.parquet"
    bundle_bytes = _build_rest577_bundle_local(mmsi_parquet, bundle_path)

    print("=== Step 1: Extract VGGT poses for 387 remaining 2-image items ===")
    vggt_info = extract_rest577_vggt.remote(bundle_bytes)
    print(json.dumps(vggt_info, indent=2))

    print("=== Step 2: Evaluate all 6 conditions in parallel on A100-80GB ===")
    jobs = [
        ("raw", 0),
        ("vggt_heuristic", 0),
        ("boot_lora_no_vggt", 42),
        ("boot_lora_no_vggt", 123),
        ("boot_lora_pose_text", 42),
        ("boot_lora_pose_text", 123),
    ]
    handles = {
        f"{cond}_s{seed}": eval_rest577_condition.spawn(condition=cond, seed=seed)
        for cond, seed in jobs
    }
    summary = {}
    for key, h in handles.items():
        res = h.get()
        p_out = out_dir / f"preds_rest577_{key}.jsonl"
        with p_out.open("w", encoding="utf-8") as f:
            for r in res["predictions"]:
                f.write(json.dumps(r) + "\n")
        summary[key] = {"n_items": res["n_items"], "seconds": res["seconds"]}
        print(f"Saved {p_out} ({res['n_items']} items, {res['seconds']}s)")

    (out_dir / "run_summary.json").write_text(json.dumps({"vggt": vggt_info, "eval": summary}, indent=2))
    print("\n=== ACT 7a MODAL COMPLETE ===")
    print(json.dumps(summary, indent=2))
