"""Dev-only baselines on the proxy benchmark (PLAN.md "Dev baselines").

Arms: raw Qwen3-VL-8B; Idea 6 Act 6 boot_lora_pose_text seed 42 (VGGT pose text on 2-image items, none on >= 3).
Protocol copied from idea6_geoground_vggt/modal_act7a_full1000.py (message format, image sizes, VGGT pad-to-square
518 input, format_vggt_heuristic_hint, dummy geo tokens for the no_vggt projector, greedy 16 tokens).
Only answer-free bundles (id, question text, images) leave this machine; gold stays local.

  modal run modal_baselines.py --split dev --limit 5      # smoke
  modal run modal_baselines.py --split dev                # full dev (asks first)
The script refuses split=test.
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "mmml-idea10-proxy-bench"
IDEA6_VOL = "mmml-idea6-geoground-vggt"   # mounted READ-ONLY: only act6_models/boot_lora_pose_text_seed42 is read
OWN_VOL = "mmml-idea10-proxy-bench"
QWEN3_REPO, QWEN3_REV = "Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
VGGT_REPO, VGGT_REV = "facebook/VGGT-1B", "860abec7937da0a4c03c41d3c269c366e82abdf9"

HERE = Path(__file__).resolve().parent
IDEA6 = HERE.parent / "idea6_geoground_vggt"

vggt_image = (
    modal.Image.debian_slim(python_version="3.11").apt_install("git")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", "huggingface_hub>=0.26.0", "safetensors>=0.4.5", "pillow>=10.0.0",
                 "numpy>=1.26.0,<2.3.0", "einops>=0.8.0", "timm>=1.0.0")
    .run_commands("git clone --depth 1 https://github.com/facebookresearch/vggt.git /opt/vggt")
    .env({"HF_HOME": "/own/hf_cache"})
)
qwen_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", "transformers>=4.57.0,<5.0.0", "accelerate>=1.3.0", "peft>=0.14.0",
                 "huggingface_hub>=0.26.0", "safetensors>=0.4.5", "pillow>=10.0.0", "numpy>=1.26.0,<2.3.0", "qwen-vl-utils>=0.0.10",
                 "sentencepiece>=0.2.0", "protobuf>=4.25.0")
    .env({"HF_HOME": "/own/hf_cache", "PYTHONPATH": "/root", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file(str(IDEA6 / "labels.py"), "/root/idea6_geoground_vggt/labels.py")
    .add_local_file(str(IDEA6 / "mmsi_eval_utils.py"), "/root/idea6_geoground_vggt/mmsi_eval_utils.py")
    .add_local_file(str(IDEA6 / "vggt_projector.py"), "/root/idea6_geoground_vggt/vggt_projector.py")
    .add_local_file(str(IDEA6 / "model.py"), "/root/idea6_geoground_vggt/model.py")
    .add_local_file(str(IDEA6 / "__init__.py"), "/root/idea6_geoground_vggt/__init__.py")
)
app = modal.App(APP_NAME)
vol6 = modal.Volume.from_name(IDEA6_VOL).read_only()
own = modal.Volume.from_name(OWN_VOL, create_if_missing=True)


def _pad_to_square(im):
    from PIL import Image
    w, h = im.size
    s = max(w, h)
    c = Image.new("RGB", (s, s), (0, 0, 0))
    c.paste(im, ((s - w) // 2, (s - h) // 2))
    return c


def _make_multi_messages(imgs, question_text, geo_placeholder_str, pose_text, suffix):  # = idea6 Act 7a
    parts: list[dict[str, Any]] = []
    for k, im in enumerate(imgs, start=1):
        parts.append({"type": "text", "text": f"Image {k}:"})
        parts.append({"type": "image", "image": im})
    if pose_text is not None:
        parts.append({"type": "text", "text": f"\n{pose_text}"})
    if geo_placeholder_str is not None:
        parts.append({"type": "text", "text": f"\n3D scene geometry tokens: {geo_placeholder_str}\n{question_text}{suffix}"})
    else:
        parts.append({"type": "text", "text": f"\n{question_text}{suffix}"})
    return [{"role": "user", "content": parts}]


@app.function(image=vggt_image, gpu="L40S", volumes={"/own": own}, cpu=4, memory=32768, timeout=1800)
def vggt_poses(bundle: list[dict]) -> dict:
    import sys

    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from safetensors.torch import load_file
    sys.path.insert(0, "/opt/vggt")
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    m = VGGT()
    m.load_state_dict(load_file(hf_hub_download(VGGT_REPO, "model.safetensors", revision=VGGT_REV)), strict=True)
    m = m.to("cuda").eval()
    own.commit()
    out, t0 = {}, time.time()
    for r in bundle:
        if len(r["images_png"]) != 2:
            continue
        arrs = [np.asarray(_pad_to_square(Image.open(io.BytesIO(b)).convert("RGB")).resize((518, 518), Image.Resampling.BICUBIC),
                           dtype=np.float32) / 255.0 for b in r["images_png"]]
        inp = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).unsqueeze(0).to("cuda")
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            agg, _ = m.aggregator(inp)
            enc = m.camera_head(agg)[-1]
            ext, _ = pose_encoding_to_extri_intri(enc, inp.shape[-2:])
        e = ext[0].float().cpu().numpy()
        R1, t1, R2, t2 = e[0, :, :3], e[0, :, 3], e[1, :, :3], e[1, :, 3]
        Rr = R2 @ R1.T
        out[r["id"]] = {"R2": Rr.tolist(), "t2": (t2 - Rr @ t1).tolist()}
    return {"poses": out, "seconds": round(time.time() - t0, 1)}


@app.function(image=qwen_image, gpu="A100-80GB", volumes={"/vol6": vol6, "/own": own}, cpu=4, memory=49152, timeout=3600)
def eval_arm(bundle: list[dict], poses: dict, condition: str) -> dict:
    import numpy as np
    import torch
    from peft import PeftModel
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from idea6_geoground_vggt.labels import format_vggt_heuristic_hint
    from idea6_geoground_vggt.mmsi_eval_utils import POST_PROMPT
    from idea6_geoground_vggt.vggt_projector import NUM_GEO_TOKENS, ContinuousVGGTProjector, inject_geo_tokens_hook

    assert condition in ("raw", "boot_lora_pose_text_s42")
    proc = AutoProcessor.from_pretrained(QWEN3_REPO, revision=QWEN3_REV)
    tok = proc.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    base = Qwen3VLForConditionalGeneration.from_pretrained(QWEN3_REPO, revision=QWEN3_REV, torch_dtype=torch.bfloat16,
                                                           attn_implementation="sdpa").to("cuda").eval()
    own.commit()
    lora = condition != "raw"
    geo_str, pid, projector, dummy = None, -1, None, None
    if lora:
        ck = Path("/vol6/act6_models/boot_lora_pose_text_seed42")
        model = PeftModel.from_pretrained(base, ck / "lora_adapter").eval()
        emb = model.get_input_embeddings()
        ph = "<|box_start|>"
        pid = tok.convert_tokens_to_ids(ph)
        geo_str = ph * NUM_GEO_TOKENS
        c = torch.load(ck / "projector.pt", map_location="cuda", weights_only=False)
        assert c["proj_mode"] == "no_vggt", c["proj_mode"]
        projector = ContinuousVGGTProjector(llm_hidden_dim=int(emb.weight.shape[1]), vggt_dim=2048, d_mid=512, in_grid=8, out_grid=4,
                                            mode=c["proj_mode"]).to(device="cuda", dtype=torch.float32)
        projector.load_state_dict(c["state_dict"])
        projector.eval()
        d = "cuda"
        dummy = {"vggt_patch": torch.zeros((1, 2, 64, 2048), device=d), "vggt_cam": torch.zeros((1, 2, 2048), device=d),
                 "pts_cam1": torch.zeros((1, 2, 64, 3), device=d), "pts_cam2": torch.zeros((1, 2, 64, 3), device=d),
                 "pts_conf": torch.zeros((1, 2, 64, 1), device=d), "R2": torch.eye(3, device=d).unsqueeze(0), "t2": torch.zeros((1, 3), device=d)}
    else:
        model, emb = base, None
    preds, t0 = [], time.time()
    for r in bundle:
        imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in r["images_png"]]
        pose_txt = None
        if lora and len(imgs) == 2 and r["id"] in poses:
            p = poses[r["id"]]
            pose_txt = format_vggt_heuristic_hint(np.asarray(p["R2"], float), np.asarray(p["t2"], float))
        msgs = _make_multi_messages(imgs, r["question"], geo_str, pose_txt, POST_PROMPT)
        ptxt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = {k: v.to("cuda") for k, v in proc(text=[ptxt], images=imgs, return_tensors="pt").items()}
        plen = int(inp["input_ids"].shape[1])
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if lora:
                with inject_geo_tokens_hook(emb, pid, projector(**dummy)):
                    g = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=pad_id)
            else:
                g = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=pad_id)
        preds.append({"id": r["id"], "condition": condition, "n_imgs": len(imgs), "pose_text": pose_txt,
                      "response_text": tok.decode(g[0, plen:], skip_special_tokens=True).strip()})
    return {"condition": condition, "seconds": round(time.time() - t0, 1), "predictions": preds}


def build_bundle(items: list[dict], root: Path) -> list[dict]:
    from PIL import Image
    out = []
    for it in items:
        ms = 768 if len(it["images"]) == 2 else 512
        bs = []
        for p in it["images"]:
            im = Image.open(root / p).convert("RGB")
            w, h = im.size
            if max(w, h) > ms:
                s = ms / max(w, h)
                im = im.resize((round(w * s), round(h * s)), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            bs.append(buf.getvalue())
        out.append({"id": it["id"], "question": it["prompt_question"], "images_png": bs})
    return out


@app.local_entrypoint()
def main(split: str = "dev", limit: int = 0, tag: str = ""):
    if split != "dev":
        raise SystemExit("refusing: this task runs baselines on dev only")
    root = HERE / split
    items = [json.loads(l) for l in (root / "items.jsonl").read_text().splitlines()]
    if limit:  # smoke: evenly spaced items so every type (and the >= 3-image path) is exercised
        step = max(1, len(items) // limit)
        items = items[::step][:limit]
    bundle = build_bundle(items, root)
    tag = tag or ("smoke" if limit else "full")
    out = HERE / "results" / f"dev_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    pv = vggt_poses.remote(bundle)
    (out / "vggt_poses.json").write_text(json.dumps(pv, indent=1))
    hs = {c: eval_arm.spawn(bundle, pv["poses"], c) for c in ("raw", "boot_lora_pose_text_s42")}
    for c, h in hs.items():
        res = h.get()
        (out / f"preds_{c}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in res["predictions"]))
        print(c, len(res["predictions"]), "items", res["seconds"], "s")
    print("saved to", out)
