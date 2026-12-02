"""Text-only Modal jobs for idea10 P1 (frozen Qwen3-VL-8B-Instruct, same revision as idea8/idea9; greedy).

  route : router v2 (idea8, locked, imported unchanged) and/or router v3 on a list of questions
  verify: frame-fit verifier P(yes) for (question, canonical rendering) pairs (single forward pass, Yes/No logits)

Only question text is sent: no images, no options, no gold. Results are written locally under results/<tag>/.

  conda run -n 11777-project modal run idea10_convention_router/modal_text.py --job route  --qfile dev/questions.jsonl --tag dev_route --limit 5
  conda run -n 11777-project modal run idea10_convention_router/modal_text.py --job verify --qfile dev/verify_pairs.jsonl --tag dev_verify --limit 5
qfile rows: route {"key", "question"}; verify {"key", "prompt"} (prompt built locally by framefit.verify_prompt).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
I8 = HERE.parent / "idea8_two_obj_routing"
QWEN_REPO = "Qwen/Qwen3-VL-8B-Instruct"
QWEN_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", "transformers==4.57.3", "accelerate==1.10.1",
                 "safetensors>=0.4.5", "huggingface_hub>=0.28.0", "pillow==11.3.0", "numpy>=1.26.0,<2.3.0")
    .env({"HF_HOME": "/vol/hf_cache", "PYTHONPATH": "/root/pkg"})
    .add_local_file(str(I8 / "router.py"), "/root/pkg/router.py")
    .add_local_file(str(I8 / "router_v2.py"), "/root/pkg/router_v2.py")
    .add_local_file(str(HERE / "router_v3.py"), "/root/pkg/router_v3.py")
    .add_local_file(str(HERE / "frames_v3.py"), "/root/pkg/frames_v3.py")
    .add_local_file(str(HERE / "orientation.py"), "/root/pkg/orientation.py")
)
app = modal.App("mmml-idea10-p1-text")
i6_vol = modal.Volume.from_name("mmml-idea6-geoground-vggt").read_only()
out_vol = modal.Volume.from_name("mmml-idea10-p1", create_if_missing=True)
BATCH = 16


def _load():
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    snap = Path(f"/i6/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/{QWEN_REV}")
    path, kw = (str(snap), {}) if (snap / "config.json").exists() else (QWEN_REPO, {"revision": QWEN_REV})
    proc = AutoProcessor.from_pretrained(path, **kw)
    proc.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                                            **kw).eval().to("cuda")
    return proc, model


def _texts(proc, prompts):
    return [proc.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": p}]}], tokenize=False,
                                     add_generation_prompt=True) for p in prompts]


@app.function(image=image, gpu="L40S", cpu=4, memory=32768, volumes={"/i6": i6_vol, "/vol": out_vol},
              timeout=3600, max_containers=1, retries=0)
def route(questions: list[dict], versions: list[str]) -> dict:
    import importlib

    import torch
    proc, model = _load()
    tok = proc.tokenizer
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    out, t = {v: {} for v in versions}, time.monotonic()
    for v in versions:
        R = importlib.import_module({"v2": "router_v2", "v3": "router_v3"}[v])
        max_new = 128 if v == "v2" else 200
        for i in range(0, len(questions), BATCH):
            chunk = questions[i:i + BATCH]
            inp = proc(text=_texts(proc, [R.build_prompt(q["question"]) for q in chunk]), return_tensors="pt",
                       padding=True).to("cuda")
            with torch.inference_mode():
                g = model.generate(**inp, max_new_tokens=max_new, do_sample=False, pad_token_id=pad)
            for q, row in zip(chunk, g):
                raw = tok.decode(row[inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                out[v][q["key"]] = {"raw": raw, "parsed": R.parse_reply(raw)}
    return {"router": out, "seconds": time.monotonic() - t}


@app.function(image=image, gpu="L40S", cpu=4, memory=32768, volumes={"/i6": i6_vol, "/vol": out_vol},
              timeout=3600, max_containers=1, retries=0)
def verify(pairs: list[dict]) -> dict:
    import torch
    proc, model = _load()
    tok = proc.tokenizer
    yes = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes", " Yes")})
    no = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("No", "no", " No")})
    out, t = {}, time.monotonic()
    for i in range(0, len(pairs), BATCH):
        chunk = pairs[i:i + BATCH]
        inp = proc(text=_texts(proc, [p["prompt"] for p in chunk]), return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            logits = model(**inp).logits[:, -1, :].float()
        lp = torch.log_softmax(logits, -1)
        for p, row in zip(chunk, lp):
            ly, ln = torch.logsumexp(row[yes], 0), torch.logsumexp(row[no], 0)
            out[p["key"]] = {"p_yes": float(torch.sigmoid(ly - ln)), "mass": float(torch.exp(torch.logaddexp(ly, ln)))}
    return {"verify": out, "seconds": time.monotonic() - t}


@app.function(image=image, gpu="L40S", cpu=4, memory=32768, volumes={"/i6": i6_vol, "/vol": out_vol},
              timeout=3600, max_containers=1, retries=0)
def orient(rows: list[dict]) -> dict:
    """rows: {"key", "png_b64", "obj"} -> 8-way facing letter distribution (next-token logits over A..H)."""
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
def main(job: str = "route", qfile: str = "", tag: str = "", limit: int = 0, versions: str = "v2,v3"):
    src = HERE / qfile
    rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    if limit:
        rows = rows[:limit]
    stamp = time.strftime("%Y%m%d_%H%M%S")
    d = HERE / "results" / f"{tag}_{'smoke' if limit else 'full'}_{stamp}"
    d.mkdir(parents=True, exist_ok=True)
    meta = {"job": job, "qfile": qfile, "qfile_sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "n": len(rows),
            "router_v3_sha256": hashlib.sha256((HERE / "router_v3.py").read_bytes()).hexdigest(),
            "router_v2_sha256": hashlib.sha256((I8 / "router_v2.py").read_bytes()).hexdigest()}
    with modal.enable_output():
        res = {"route": lambda: route.remote(rows, versions.split(",")), "verify": lambda: verify.remote(rows),
               "orient": lambda: orient.remote(rows)}[job]()
    res["meta"] = meta
    (d / f"{job}.json").write_text(json.dumps(res, indent=1))
    print("saved", d, f"{res['seconds']:.0f}s")
