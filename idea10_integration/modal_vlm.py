"""idea10 P6 VLM arms on Modal: N-view VGGT poses, then raw / orig / c answers. Every arm runs in the SAME job
configuration: gpu L40S, one item at a time (batch size 1), bf16 weights + bf16 autocast, sdpa attention, greedy,
max_new_tokens 16, identical images and prompt builder. Protocol = P3 modal_train.evaluate (copied):

  raw   frozen Qwen3-VL-8B, images + question, no pose text, no geo tokens          (P0 / P3 "raw")
  orig  idea6 boot_lora_pose_text seed 42 + 34 learned prefix tokens; pose text on 2-image items only
        (act7a convention = P0's baseline protocol = P3 "a_nopose")
  c     P3 multi-view adapter c seed 42 + prefix tokens; N-view pose text on every item (P3 "c")

Poses: P3 modal_labelgen.vggt_eval_bundle (copied): black pad to square, 518 px BICUBIC, VGGT-1B pinned, poses
relative to Image 1. Images: P0 rule (768 px max side for 2 images, 512 for >= 3; resized locally by common.py).
Only answer-free bundles (ids, question+options text, images) are uploaded to the volume.

  modal volume put mmml-idea10-integration idea10_integration/payloads/<split>_vlm /bundles/<split>
  conda run -n 11777-project modal run idea10_integration/modal_vlm.py::poses --split dev [--limit 5]
  conda run -n 11777-project modal run idea10_integration/modal_vlm.py::arms --split dev --arms raw,orig,c --tag run1 [--limit 5]
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
MMML = HERE.parent
IDEA6 = MMML / "idea6_geoground_vggt"
QWEN3_REPO, QWEN3_REV = "Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
VGGT_REPO, VGGT_REV = "facebook/VGGT-1B", "860abec7937da0a4c03c41d3c269c366e82abdf9"

qwen_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", "transformers>=4.57.0,<5.0.0", "accelerate>=1.3.0",
                 "peft>=0.14.0", "huggingface_hub>=0.26.0", "safetensors>=0.4.5", "pillow>=10.0.0",
                 "numpy>=1.26.0,<2.3.0", "qwen-vl-utils>=0.0.10", "sentencepiece>=0.2.0", "protobuf>=4.25.0")
    .env({"HF_HOME": "/vol6/hf_cache", "HF_HUB_OFFLINE": "1", "PYTHONPATH": "/root",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file(str(IDEA6 / "__init__.py"), "/root/idea6_geoground_vggt/__init__.py")
    .add_local_file(str(IDEA6 / "labels.py"), "/root/idea6_geoground_vggt/labels.py")
    .add_local_file(str(IDEA6 / "model.py"), "/root/idea6_geoground_vggt/model.py")
    .add_local_file(str(IDEA6 / "vggt_projector.py"), "/root/idea6_geoground_vggt/vggt_projector.py")
    .add_local_file(str(MMML / "idea10_multiview_adapter" / "mv_common.py"), "/root/mv_common.py")
)
vggt_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", "huggingface_hub>=0.26.0", "safetensors>=0.4.5",
                 "pillow>=10.0.0", "numpy>=1.26.0,<2.3.0", "einops>=0.8.0", "timm>=1.0.0")
    .run_commands("git clone --depth 1 https://github.com/facebookresearch/vggt.git /opt/vggt")
    .env({"HF_HOME": "/vol6/hf_cache", "HF_HUB_OFFLINE": "1"})
)
app = modal.App("mmml-idea10-p6-vlm")
own = modal.Volume.from_name("mmml-idea10-integration", create_if_missing=True)
vol6 = modal.Volume.from_name("mmml-idea6-geoground-vggt").read_only()
vol3 = modal.Volume.from_name("mmml-idea10-multiview-adapter").read_only()
CKPT = {"orig": "/vol6/act6_models/boot_lora_pose_text_seed42", "c": "/vol3/models/c_seed42"}


def _rows(split: str, limit: int):
    rows = [json.loads(l) for l in Path(f"/own/bundles/{split}/rows.jsonl").read_text().splitlines() if l.strip()]
    return rows[:limit] if limit else rows


@app.function(image=vggt_image, gpu="L40S", volumes={"/own": own, "/vol6": vol6}, cpu=4, memory=32768, timeout=3600)
def vggt_poses(split: str, limit: int = 0) -> dict:
    import sys

    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from safetensors.torch import load_file
    sys.path.insert(0, "/opt/vggt")
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    def pad_square(im, fill=(0, 0, 0)):
        w, h = im.size
        s = max(w, h)
        c = Image.new("RGB", (s, s), fill)
        c.paste(im, ((s - w) // 2, (s - h) // 2))
        return c

    model = VGGT()
    model.load_state_dict(load_file(hf_hub_download(VGGT_REPO, "model.safetensors", revision=VGGT_REV)), strict=True)
    model = model.to("cuda").eval()
    rows, out = _rows(split, limit), {}
    for r in rows:
        ims = [pad_square(Image.open(f"/own/bundles/{split}/{p}").convert("RGB")).resize((518, 518), Image.Resampling.BICUBIC)
               for p in r["images"]]
        x = torch.from_numpy(np.stack([np.asarray(im, np.float32) / 255.0 for im in ims])).permute(0, 3, 1, 2)[None].cuda()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            agg, _ = model.aggregator(x)
            pose_enc = model.camera_head(agg)[-1]
        ext, _ = pose_encoding_to_extri_intri(pose_enc.float(), x.shape[-2:])
        ext = ext[0].cpu().numpy().astype(np.float64)
        R1, t1 = ext[0, :, :3], ext[0, :, 3]
        out[r["item_id"]] = {"R": [(e[:, :3] @ R1.T).tolist() for e in ext],
                             "t": [(e[:, 3] - (e[:, :3] @ R1.T) @ t1).tolist() for e in ext]}
    name = f"/own/bundles/{split}/poses" + (f"_lim{limit}" if limit else "") + ".json"
    Path(name).write_text(json.dumps(out))
    own.commit()
    return {"n": len(out), "out": name, "poses": out}


@app.function(image=qwen_image, gpu="L40S", volumes={"/own": own, "/vol6": vol6, "/vol3": vol3}, cpu=4, memory=65536,
              timeout=3 * 3600, max_containers=3)
def answer(arm: str, split: str, limit: int = 0) -> dict:
    import numpy as np
    import torch
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    import mv_common as M
    from idea6_geoground_vggt.vggt_projector import NUM_GEO_TOKENS, ContinuousVGGTProjector, inject_geo_tokens_hook

    own.reload()
    proc = AutoProcessor.from_pretrained(QWEN3_REPO, revision=QWEN3_REV)
    base = Qwen3VLForConditionalGeneration.from_pretrained(QWEN3_REPO, revision=QWEN3_REV, torch_dtype=torch.bfloat16,
                                                           attn_implementation="sdpa").to("cuda")
    proj = None
    model = base.eval()
    if arm != "raw":
        hid = int(base.get_input_embeddings().weight.shape[1])
        proj = ContinuousVGGTProjector(llm_hidden_dim=hid, vggt_dim=2048, d_mid=512, in_grid=8, out_grid=4,
                                       mode="no_vggt").to("cuda", torch.float32)
        ck = Path(CKPT[arm])
        model = PeftModel.from_pretrained(base, ck / "lora_adapter").eval()
        sd = torch.load(ck / "projector.pt", map_location="cuda", weights_only=False)
        assert sd["proj_mode"] == "no_vggt"
        proj.load_state_dict(sd["state_dict"])
        proj.eval()
    tok = proc.tokenizer
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ph = "<|box_start|>" * NUM_GEO_TOKENS if proj is not None else None
    ph_id = tok.convert_tokens_to_ids("<|box_start|>")
    poses = json.loads(Path(f"/own/bundles/{split}/poses" + (f"_lim{limit}" if limit else "") + ".json").read_text())
    out, t0 = [], time.time()
    for r in _rows(split, limit):
        ims = [Image.open(f"/own/bundles/{split}/{p}").convert("RGB") for p in r["images"]]
        n = len(ims)
        use_pose = arm == "c" or (arm == "orig" and n == 2)
        P = poses[r["item_id"]]
        pose = M.format_pose_text(np.asarray(P["R"]), np.asarray(P["t"])) if use_pose else None
        msgs = M.make_messages(ims, r["q"], ph, pose)
        pt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = {k: v.to("cuda") for k, v in proc(text=[pt], images=ims, return_tensors="pt").items()}
        plen = int(inp["input_ids"].shape[1])
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if proj is not None:
                with inject_geo_tokens_hook(model.get_input_embeddings(), ph_id, proj.base_prefix):
                    g = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=pad)
            else:
                g = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=pad)
        resp = tok.decode(g[0, plen:], skip_special_tokens=True).strip()
        pred, _ = M.parse_answer_letter(resp)
        out.append({"arm": arm, "item_id": r["item_id"], "n_images": n, "pose_text": use_pose, "pred": pred, "response": resp})
    return {"arm": arm, "rows": out, "seconds": round(time.time() - t0, 1), "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__}


@app.local_entrypoint()
def poses(split: str = "dev", limit: int = 0):
    res = vggt_poses.remote(split, limit)
    p =HERE / "results" / (f"{split}_poses" + (f"_lim{limit}" if limit else "") + ".json")
    p.write_text(json.dumps(res["poses"]))
    print(res["n"], "poses ->", p)


@app.local_entrypoint()
def arms(split: str = "dev", arms: str = "raw,orig,c", tag: str = "run1", limit: int = 0):
    names = arms.split(",")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    d = HERE / "results" / f"{split}_vlm_{tag}_{'smoke' if limit else 'full'}_{stamp}"
    d.mkdir(parents=True, exist_ok=True)
    with modal.enable_output():
        for res in answer.starmap([(a, split, limit) for a in names]):
            (d / f"{res['arm']}.json").write_text(json.dumps(res, indent=1))
            print(res["arm"], res["gpu"], res["seconds"], "s", len(res["rows"]), "rows;",
                  sum(r["pred"] is None for r in res["rows"]), "unparsed")
    print("saved", d)
