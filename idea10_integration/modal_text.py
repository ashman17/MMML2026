"""idea10 P6 text/crop jobs on Modal (frozen Qwen3-VL-8B-Instruct, pinned revision; greedy; batch size 1 everywhere).

  route : router v3 (P1 prompt, frozen model, max_new_tokens 200 = P1) and router L8 (P2 SCHEMA_PROMPT + LoRA
          lora8_s42 from P2's volume, read-only; max_new_tokens 128 = P2), one container, question text only.
  verify: P1 frame-fit verifier P(yes) (single forward pass, Yes/No logits; = P1 modal_text.verify).
  orient: P1 8-way facing letter for an object crop (= P1 modal_text.orient).
Code differences from P1/P2: batch size 1 (P1/P2 used 16 with left padding) so every item is computed alone;
app/volume names; results saved under idea10_integration/results/<tag>/.

  conda run -n 11777-project modal run idea10_integration/modal_text.py --job route --qfile payloads/dev_route.jsonl --tag dev_route [--limit 5]
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
MMML = HERE.parent
P1 = MMML / "idea10_convention_router"
P2 = MMML / "idea10_learned_router"
QWEN_REPO = "Qwen/Qwen3-VL-8B-Instruct"
QWEN_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", "transformers==4.57.3", "accelerate==1.10.1",
                 "peft==0.17.1", "safetensors>=0.4.5", "huggingface_hub>=0.28.0", "pillow==11.3.0",
                 "numpy>=1.26.0,<2.3.0")
    .env({"HF_HOME": "/own/hf_cache", "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONPATH": "/root/pkg",
          "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(str(P1 / "router_v3.py"), "/root/pkg/router_v3.py")
    .add_local_file(str(P1 / "frames_v3.py"), "/root/pkg/frames_v3.py")
    .add_local_file(str(P1 / "orientation.py"), "/root/pkg/orientation.py")
    .add_local_file(str(P2 / "prompts.py"), "/root/pkg/p2_prompts.py")
)
app = modal.App("mmml-idea10-p6-text")
i6_vol = modal.Volume.from_name("mmml-idea6-geoground-vggt").read_only()
p2_vol = modal.Volume.from_name("mmml-idea10-learned-router").read_only()
own_vol = modal.Volume.from_name("mmml-idea10-integration", create_if_missing=True)
VOLS = {"/i6": i6_vol, "/p2": p2_vol, "/own": own_vol}


def _load():
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    snap = Path(f"/i6/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/{QWEN_REV}")
    assert (snap / "config.json").exists(), "pinned Qwen snapshot missing from idea6 volume"
    proc = AutoProcessor.from_pretrained(str(snap))
    model = Qwen3VLForConditionalGeneration.from_pretrained(str(snap), torch_dtype=torch.bfloat16,
                                                            attn_implementation="sdpa").eval().to("cuda")
    return proc, model


def _chat(proc, text):
    return proc.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": text}]}], tokenize=False,
                                    add_generation_prompt=True)


def _gen(proc, model, text, max_new):
    import torch
    tok = proc.tokenizer
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    inp = proc(text=[_chat(proc, text)], return_tensors="pt").to("cuda")
    with torch.inference_mode():
        g = model.generate(**inp, max_new_tokens=max_new, do_sample=False, pad_token_id=pad)
    return tok.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()


@app.function(image=image, gpu="L40S", cpu=4, memory=32768, volumes=VOLS, timeout=3 * 3600, max_containers=1, retries=0)
def route(questions: list[dict], routers: list[str]) -> dict:
    import router_v3 as R3
    import p2_prompts as PP
    proc, model = _load()
    out, t = {r: {} for r in routers}, time.monotonic()
    if "v3" in routers:  # frozen model first (before any LoRA is injected)
        for q in questions:
            raw = _gen(proc, model, R3.build_prompt(q["question"]), 200)
            out["v3"][q["key"]] = {"raw": raw}
    if "l8" in routers:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, "/p2/runs/lora8_s42/adapter").eval()
        for q in questions:
            out["l8"][q["key"]] = {"raw": _gen(proc, model, PP.build("L", q["question"]), 128)}
    return {"router": out, "seconds": time.monotonic() - t}


@app.function(image=image, gpu="L40S", cpu=4, memory=32768, volumes=VOLS, timeout=3600, max_containers=1, retries=0)
def verify(pairs: list[dict]) -> dict:
    import torch
    proc, model = _load()
    tok = proc.tokenizer
    yes = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes", " Yes")})
    no = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("No", "no", " No")})
    out, t = {}, time.monotonic()
    for p in pairs:
        inp = proc(text=[_chat(proc, p["prompt"])], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            lp = torch.log_softmax(model(**inp).logits[0, -1, :].float(), -1)
        ly, ln = torch.logsumexp(lp[yes], 0), torch.logsumexp(lp[no], 0)
        out[p["key"]] = {"p_yes": float(torch.sigmoid(ly - ln)), "mass": float(torch.exp(torch.logaddexp(ly, ln)))}
    return {"verify": out, "seconds": time.monotonic() - t}


@app.function(image=image, gpu="L40S", cpu=4, memory=32768, volumes=VOLS, timeout=3600, max_containers=1, retries=0)
def orient(rows: list[dict]) -> dict:
    import base64
    import io

    import torch
    from PIL import Image

    import orientation as O
    proc, model = _load()
    tok = proc.tokenizer
    letters = list("ABCDEFGH")
    ids = [tok.encode(L, add_special_tokens=False)[0] for L in letters]
    out, t = {}, time.monotonic()
    for r in rows:
        im = Image.open(io.BytesIO(base64.b64decode(r["png_b64"]))).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": O.FACING_PROMPT.format(obj=r["obj"])}]}]
        txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[txt], images=[im], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            lg = model(**inp).logits[0, -1, :].float()
        p = torch.softmax(lg[ids], 0).tolist()
        out[r["key"]] = {"probs": dict(zip(letters, p)), "letter": letters[int(max(range(8), key=lambda i: p[i]))]}
    return {"orient": out, "seconds": time.monotonic() - t}


@app.local_entrypoint()
def main(job: str = "route", qfile: str = "", tag: str = "", limit: int = 0, routers: str = "v3,l8"):
    src = HERE / qfile
    rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    if limit:
        rows = rows[:limit]
    d = HERE / "results" / f"{tag}_{'smoke' if limit else 'full'}_{time.strftime('%Y%m%d_%H%M%S')}"
    d.mkdir(parents=True, exist_ok=True)
    meta = {"job": job, "qfile": qfile, "qfile_sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "n": len(rows),
            "router_v3_sha256": hashlib.sha256((P1 / "router_v3.py").read_bytes()).hexdigest(),
            "p2_prompts_sha256": hashlib.sha256((P2 / "prompts.py").read_bytes()).hexdigest()}
    with modal.enable_output():
        res = {"route": lambda: route.remote(rows, routers.split(",")), "verify": lambda: verify.remote(rows),
               "orient": lambda: orient.remote(rows)}[job]()
    res["meta"] = meta
    (d / f"{job}.json").write_text(json.dumps(res, indent=1))
    print("saved", d, f"{res['seconds']:.0f}s")
