"""ROUND 2 copy of modal_router.py (round-1 file stays locked): adds arm L8v2, fit(data=...), v2_test lock.

Text-only router training + inference on Modal (Qwen3-VL-8B, plus the Qwen3-VL-2B variant).

Recipe = idea9_learned_frame_reader/reader/modal_reader.py (the reader recipe; text condition):
LoRA r=16, alpha=32, dropout 0.05, all attn+MLP projections, AdamW lr 5e-5 wd 0.01, grad-accum 8, cosine to lr/10,
batch 1, 2 epochs, loss on the answer (JSON) tokens only, bf16. Inference: greedy, max_new_tokens 128, batched with
left padding.

Rows are passed as arguments (all text, < 2 MB). Adapters and outputs go to volume `mmml-idea10-learned-router`.
The 8B checkpoint comes from the idea7 HF cache (read-only, pinned revision); the 2B one is downloaded once into
this task's volume and its resolved revision is recorded in every result.

  modal run modal_router.py::smoke                 # <= 5 items per arm (frozen F0/F1 + 8-step LoRA)
  (training / eval are driven by run_eval.py)
"""
from __future__ import annotations

from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
MODELS = {
    "8b": ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"),  # idea7 pin
    "2b": ("Qwen/Qwen3-VL-2B-Instruct", None),  # resolved at first download, recorded in outputs
}
app = modal.App("mmml-idea10-learned-router")
cache_vol = modal.Volume.from_name("mmml-idea6-geoground-vggt").read_only()
vol = modal.Volume.from_name("mmml-idea10-learned-router", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", "transformers==4.57.3", "accelerate==1.10.1",
                 "peft==0.17.1", "safetensors>=0.4.5", "huggingface_hub>=0.28.0", "pillow==11.3.0",
                 "numpy>=1.26.0,<2.3.0")
    .env({"HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false", "HF_HOME": "/vol/hf_cache"})
)


def _load(size: str):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    repo, rev = MODELS[size]
    if size == "8b":
        snap = Path(f"/cache/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/{rev}")
        path = str(snap) if (snap / "config.json").exists() else snapshot_download(repo, revision=rev)
    else:
        path = snapshot_download(repo, revision=rev)
        vol.commit()
    resolved = Path(path).name
    proc = AutoProcessor.from_pretrained(path)
    proc.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    return proc, model, f"{repo}@{resolved}"


def _msgs(text):
    return [{"role": "user", "content": [{"type": "text", "text": text}]}]


@app.function(image=image, gpu=["L40S", "A100-80GB"], cpu=4, memory=49152, timeout=4 * 3600,
              volumes={"/cache": cache_vol, "/vol": vol}, max_containers=1, retries=0)
def train(rows: list[dict], run: str, size: str = "8b", epochs: float = 2.0, lr: float = 5e-5, seed: int = 42,
          max_steps: int | None = None) -> dict:
    import json, math, random, time
    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    rng = random.Random(seed)
    order = []
    for ep in range(math.ceil(epochs)):
        e = rows[:]
        rng.shuffle(e)
        order += e[: round(len(rows) * min(1.0, epochs - ep))]
    if max_steps:
        order = order[:max_steps]
    proc, model, model_id = _load(size)
    for p in model.parameters():
        p.requires_grad = False
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    accum = 8
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, math.ceil(len(order) / accum)), eta_min=lr / 10)
    model.train()
    t0, losses = time.time(), []
    for i, it in enumerate(order, 1):
        user = _msgs(it["text"])
        full = user + [{"role": "assistant", "content": [{"type": "text", "text": it["answer"]}]}]
        ptxt = proc.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
        ftxt = proc.apply_chat_template(full, tokenize=False, add_generation_prompt=False)
        plen = proc.tokenizer(ptxt, return_tensors="pt")["input_ids"].shape[1]
        finp = {k: v.to("cuda") for k, v in proc.tokenizer(ftxt, return_tensors="pt").items()}
        labels = finp["input_ids"].clone()
        labels[:, :plen] = -100
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**finp, labels=labels).loss
        (loss / accum).backward()
        losses.append(float(loss))
        if i % accum == 0 or i == len(order):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if i % 200 == 0 or i == len(order):
            print(f"[{run}] {i}/{len(order)} loss(avg200)={sum(losses[-200:]) / len(losses[-200:]):.4f} "
                  f"{i / (time.time() - t0):.2f} it/s", flush=True)
    out = Path("/vol/runs") / run
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out / "adapter")
    stats = dict(run=run, model=model_id, size=size, epochs=epochs, lr=lr, seed=seed, n_rows=len(rows), n_steps=len(order),
                 train_seconds=round(time.time() - t0, 1), final_loss_avg200=sum(losses[-200:]) / max(1, len(losses[-200:])),
                 loss_curve=[round(sum(losses[j:j + 200]) / len(losses[j:j + 200]), 4) for j in range(0, len(losses), 200)])
    (out / "train_stats.json").write_text(json.dumps(stats, indent=1))
    vol.commit()
    return stats


@app.function(image=image, gpu=["L40S", "A100-80GB"], cpu=4, memory=32768, timeout=2 * 3600,
              volumes={"/cache": cache_vol, "/vol": vol}, max_containers=1, retries=0)
def infer(jobs: list[dict], size: str = "8b", adapter_run: str = "", max_new_tokens: int = 128, batch: int = 16) -> dict:
    """jobs: [{key, text}]. Empty adapter_run = frozen model. Returns {model, adapter, rows:[{key, raw}], seconds}."""
    import time
    import torch
    vol.reload()
    proc, model, model_id = _load(size)
    if adapter_run:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, f"/vol/runs/{adapter_run}/adapter")
    model.eval()
    out, t0 = [], time.time()
    for s in range(0, len(jobs), batch):
        chunk = jobs[s:s + batch]
        texts = [proc.apply_chat_template(_msgs(j["text"]), tokenize=False, add_generation_prompt=True) for j in chunk]
        inp = proc.tokenizer(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            g = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        for j, row in zip(chunk, g):
            out.append(dict(key=j["key"], raw=proc.tokenizer.decode(row[inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()))
    return dict(model=model_id, adapter=adapter_run, rows=out, seconds=round(time.time() - t0, 1))


ARM_CFG = {"F0": ("8b", ""), "F1": ("8b", ""), "L8": ("8b", "lora8_s42"), "L2": ("2b", "lora2_s42"), "L8v2": ("8b", "lora8v2_s42")}


def _jobs(arm, rows):
    import sys
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent / "idea8_two_obj_routing"))
    import prompts as P
    import router_v2 as RV2
    if arm == "F0":
        return [dict(key=r["id"], text=RV2.build_prompt(r["question"])) for r in rows]
    return [dict(key=r["id"], text=P.build({"F1": "F1"}.get(arm, "L"), r["question"])) for r in rows]


@app.local_entrypoint()
def fit(size: str = "8b", run: str = "lora8v2_s42", epochs: float = 2.0, seed: int = 42, data: str = "train_v2"):
    import json
    rows = [json.loads(l) for l in (HERE / f"data/{data}.jsonl").read_text().splitlines() if l]
    rows = [dict(text=r["text"], answer=r["answer"]) for r in rows]
    stats = train.remote(rows, run, size, epochs=epochs, seed=seed)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / f"results/train_{run}.json").write_text(json.dumps(stats, indent=1))
    print({k: v for k, v in stats.items() if k != "loss_curve"})


@app.local_entrypoint()
def evaluate(split: str = "dev", arms: str = "F0,F1,L8,L2"):
    """Runs each arm once on data/<split>.jsonl. split=test requires lock.json and re-verifies every locked hash."""
    import hashlib, json, time
    if split in ("test", "legacy_r", "v2_test"):
        lock = json.loads((HERE / ("lock_v2.json" if split == "v2_test" else "lock.json")).read_text())
        for rel, h in lock["files"].items():
            assert hashlib.sha256((HERE.parent / rel).read_bytes()).hexdigest() == h, f"{rel} changed after lock"
        for arm in arms.split(","):
            assert not (HERE / f"results/{split}_{arm}.json").exists(), f"{split}_{arm} already run (held-out set runs once)"
    rows = [json.loads(l) for l in (HERE / f"data/{split}.jsonl").read_text().splitlines() if l]
    for arm in arms.split(","):
        size, adapter = ARM_CFG[arm]
        res = infer.remote(_jobs(arm, rows), size, adapter)
        res |= dict(arm=arm, split=split, time=time.strftime("%Y-%m-%d %H:%M:%S"))
        if adapter:
            res["adapter_train_stats"] = json.loads((HERE / f"results/train_{adapter}.json").read_text())
        (HERE / f"results/{split}_{arm}.json").write_text(json.dumps(res, indent=1))
        print(arm, res["model"], res["seconds"], "s", len(res["rows"]))


@app.local_entrypoint()
def smoke():
    """<= 5 items: frozen F0/F1 on 8b, schema prompt on 2b, and an 8-step LoRA train + infer (8b)."""
    import json, sys
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent / "idea8_two_obj_routing"))
    import prompts as P
    import router_v2 as RV2
    import schema as S
    dev = [json.loads(l) for l in (HERE / "data/dev.jsonl").read_text().splitlines() if l][:5]
    train_rows = [json.loads(l) for l in (HERE / "data/train.jsonl").read_text().splitlines() if l][:8]
    res = {}
    res["F0"] = infer.remote([dict(key=d["id"], text=RV2.build_prompt(d["question"])) for d in dev], "8b")
    res["F1"] = infer.remote([dict(key=d["id"], text=P.build("F1", d["question"])) for d in dev], "8b")
    res["train"] = train.remote(train_rows, "smoke_8b", "8b", epochs=1.0)
    res["L"] = infer.remote([dict(key=d["id"], text=P.build("L", d["question"])) for d in dev], "8b", "smoke_8b")
    res["train2b"] = train.remote(train_rows, "smoke_2b", "2b", epochs=1.0)
    res["L2"] = infer.remote([dict(key=d["id"], text=P.build("L2", d["question"])) for d in dev], "2b", "smoke_2b")
    for arm in ("F0", "F1", "L", "L2"):
        for r, d in zip(res[arm]["rows"], dev):
            p = S.from_router_v2(RV2.parse_reply(r["raw"])) if arm == "F0" else S.parse_json_reply(r["raw"])[0]
            print(arm, d["id"], "|", r["raw"][:160].replace("\n", " "), "->", p["frame"])
        print(arm, res[arm]["model"], res[arm]["seconds"], "s")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/smoke.json").write_text(json.dumps(res, indent=1))
