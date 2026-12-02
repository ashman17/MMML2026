"""Router-only Modal job (text-only frozen Qwen3-VL-8B). Used for router v2 development and the G1-v2 test.

  modal run idea8_two_obj_routing/modal_router.py --version v2 --qset dev    # v1 questions (dev data)
  modal run idea8_two_obj_routing/modal_router.py --version v2 --qset test   # fresh blind set (once, after lock)
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
QWEN_REPO = "Qwen/Qwen3-VL-8B-Instruct"
QWEN_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", "transformers==4.57.3", "accelerate==1.10.1",
                 "safetensors>=0.4.5", "huggingface_hub>=0.28.0", "pillow==11.3.0", "numpy>=1.26.0,<2.3.0")
    .env({"HF_HOME": "/vol/hf_cache", "PYTHONPATH": "/root/pkg"})
    .add_local_file(str(HERE / "router.py"), "/root/pkg/router.py")
    .add_local_file(str(HERE / "router_v2.py"), "/root/pkg/router_v2.py")
)
app = modal.App("mmml-idea8-router")
i6_vol = modal.Volume.from_name("mmml-idea6-geoground-vggt").read_only()
out_vol = modal.Volume.from_name("mmml-idea8-two-obj", create_if_missing=True)


@app.function(image=image, gpu="L40S", cpu=4, memory=32768, volumes={"/i6": i6_vol, "/vol": out_vol},
              timeout=1800, max_containers=1, retries=0)
def route(questions: list[dict], version: str) -> dict:
    import importlib

    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    R = importlib.import_module({"v1": "router", "v2": "router_v2"}[version])
    snap = Path(f"/i6/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/{QWEN_REV}")
    path, kw = (str(snap), {}) if (snap / "config.json").exists() else (QWEN_REPO, {"revision": QWEN_REV})
    proc = AutoProcessor.from_pretrained(path, **kw)
    model = Qwen3VLForConditionalGeneration.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", **kw).eval().to("cuda")
    tok = proc.tokenizer
    out = {}
    t = time.monotonic()
    for q in questions:
        msgs = [{"role": "user", "content": [{"type": "text", "text": R.build_prompt(q["question"])}]}]
        ptxt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[ptxt], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            g = model.generate(**inp, max_new_tokens=128, do_sample=False)
        raw = tok.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        out[q["key"]] = {"raw": raw, "parsed": R.parse_reply(raw)}
    return {"router": out, "seconds": time.monotonic() - t}


@app.local_entrypoint()
def main(version: str = "v2", qset: str = "dev"):
    lock = json.loads((HERE / "lock.json").read_text())
    if qset == "test":
        assert version == "v2" and "router_v2_py_sha256" in lock, "freeze router_v2 first"
        assert hashlib.sha256((HERE / "router_v2.py").read_bytes()).hexdigest() == lock["router_v2_py_sha256"], "router_v2 changed after lock"
        src = HERE / "router_eval_v2/paraphrases.jsonl"
    else:
        src = HERE / "router_eval/paraphrases.jsonl"
    paras = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    qs = [{"key": f"{p['item']}#{p['k']}", "question": p["question"]} for p in paras]
    res = route.remote(qs, version)
    tag = f"router_{version}_{qset}_{time.strftime('%Y%m%d_%H%M%S')}"
    d = HERE / "results" / tag
    d.mkdir(parents=True, exist_ok=True)
    (d / "router.json").write_text(json.dumps(res, indent=1))
    print("saved", d, f"{res['seconds']:.0f}s")
