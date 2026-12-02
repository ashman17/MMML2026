"""F1 / F2 baselines (idea10 P1), copied from idea8 modal_pilot.py (F1 = raw Qwen3-VL-8B, F2 = idea6 Act 8
re10k_wb_lora_pose_text seed 42 + VGGT pose text), idea6 message format via idea6_compat (imported unchanged).

Payload (built locally, answer-free): {"images": {item_key: [jpg1, jpg2]}, "rows": [{"key", "item", "question", "options",
"pose_text"}]}. pose_text is computed locally from the evidence VGGT pose with idea6_compat.format_vggt_heuristic_hint.

  conda run -n 11777-project modal run idea10_convention_router/modal_vlm.py --payload dev/vlm_payload.pkl --tag dev_vlm [--limit 5]
"""
from __future__ import annotations

import io
import pickle
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
I8 = HERE.parent / "idea8_two_obj_routing"
QWEN_REPO = "Qwen/Qwen3-VL-8B-Instruct"
QWEN_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
ACT8_ADAPTER = "/i6/act8_models/re10k_wb_lora_pose_text_seed42/lora_adapter"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", "transformers==4.57.3", "accelerate==1.10.1", "peft>=0.14.0,<0.18.0",
                 "safetensors>=0.4.5", "huggingface_hub>=0.28.0", "pillow==11.3.0", "numpy>=1.26.0,<2.3.0", "qwen-vl-utils>=0.0.10")
    .env({"HF_HOME": "/vol/hf_cache", "PYTHONPATH": "/root/pkg"})
    .add_local_file(str(I8 / "idea6_compat.py"), "/root/pkg/idea6_compat.py")
)
app = modal.App("mmml-idea10-p1-vlm")
i6_vol = modal.Volume.from_name("mmml-idea6-geoground-vggt").read_only()
out_vol = modal.Volume.from_name("mmml-idea10-p1", create_if_missing=True)


@app.function(image=image, gpu="L40S", cpu=4, memory=49152, volumes={"/i6": i6_vol, "/vol": out_vol},
              timeout=5400, max_containers=1, retries=0)
def answer(payload: dict) -> dict:
    import torch
    from PIL import Image, ImageOps
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    import idea6_compat as C
    snap = Path(f"/i6/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/{QWEN_REV}")
    qpath, qkw = (str(snap), {}) if (snap / "config.json").exists() else (QWEN_REPO, {"revision": QWEN_REV})
    proc = AutoProcessor.from_pretrained(qpath, **qkw)
    tok = proc.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    imgs = {k: [C.resize_pil(ImageOps.exif_transpose(Image.open(io.BytesIO(b))).convert("RGB")) for b in v]
            for k, v in payload["images"].items()}
    out = {"f1": {}, "f2": {}}
    t = time.monotonic()

    def run(model, msgs, ims):
        ptxt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = {k: x.to("cuda") for k, x in proc(text=[ptxt], images=ims, return_tensors="pt").items()}
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            g = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=pad_id)
        return tok.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    qwen = Qwen3VLForConditionalGeneration.from_pretrained(qpath, torch_dtype=torch.bfloat16, attn_implementation="sdpa", **qkw).eval().to("cuda")
    for r in payload["rows"]:
        ims = imgs[r["item"]]
        raw = run(qwen, C.make_clean_messages(ims, C.mc_question(r["question"], r["options"]), None, C.POST_PROMPT), ims)
        out["f1"][r["key"]] = {"raw": raw, "pred": C.parse_answer_letter(raw)[0]}
    del qwen
    torch.cuda.empty_cache()
    from peft import PeftModel
    base = Qwen3VLForConditionalGeneration.from_pretrained(qpath, torch_dtype=torch.bfloat16, attn_implementation="sdpa", **qkw).to("cuda")
    f2 = PeftModel.from_pretrained(base, ACT8_ADAPTER).eval()
    for r in payload["rows"]:
        ims = imgs[r["item"]]
        raw = run(f2, C.make_clean_messages(ims, C.mc_question(r["question"], r["options"]), r["pose_text"], C.POST_PROMPT), ims)
        out["f2"][r["key"]] = {"raw": raw, "pred": C.parse_answer_letter(raw)[0]}
    out["seconds"] = time.monotonic() - t
    return out


@app.local_entrypoint()
def main(payload: str = "", tag: str = "", limit: int = 0):
    import hashlib
    import json
    p = HERE / payload
    pl = pickle.loads(p.read_bytes())
    if limit:
        pl["rows"] = pl["rows"][:limit]
        keep = {r["item"] for r in pl["rows"]}
        pl["images"] = {k: v for k, v in pl["images"].items() if k in keep}
    d = HERE / "results" / f"{tag}_{'smoke' if limit else 'full'}_{time.strftime('%Y%m%d_%H%M%S')}"
    d.mkdir(parents=True, exist_ok=True)
    with modal.enable_output():
        res = answer.remote(pl)
    res["meta"] = {"payload_sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n_rows": len(pl["rows"])}
    (d / "vlm.json").write_text(json.dumps(res, indent=1))
    print("saved", d, f"{res['seconds']:.0f}s")
