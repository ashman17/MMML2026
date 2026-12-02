"""LoRA training + inference for the learned frame reader (and frozen arms), on Modal.

Data lives on volume `mmml-idea9-lfr` under /data/<dataset>/{items.jsonl,images/}. Adapters go to
/data/runs/<run>/. Qwen3-VL-8B at the idea7-pinned revision, read from the idea7 HF cache volume.
Recipe follows idea6 Act 8: LoRA r=16, alpha=32, dropout 0.05, all attn+MLP projections, AdamW,
grad-accum 8, cosine schedule, loss on answer tokens only. Images resized to 384x384 (idea7 reader size).
condition="mm": images when the item has them; condition="text": images always dropped (arm e).
"""
from __future__ import annotations

import sys
from pathlib import Path

import modal

QWEN3_REPO = "Qwen/Qwen3-VL-8B-Instruct"
QWEN3_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"  # idea7 pin
cache_vol = modal.Volume.from_name("mmml-idea6-geoground-vggt").read_only()  # idea7 HF cache (read-only)
if modal.is_local():  # inside containers the module sits at /root/<file>; check the pins only locally
    _root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(_root))
    import idea7_ref_frame_grounder.modal_movi_grounder as _g7
    assert (_g7.QWEN3_REPO, _g7.QWEN3_REV, _g7.CACHE_VOL_NAME) == (QWEN3_REPO, QWEN3_REV, "mmml-idea6-geoground-vggt")

app = modal.App("mmml-idea9-lfr-reader")
data_vol = modal.Volume.from_name("mmml-idea9-lfr", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", "transformers==4.57.3", "accelerate==1.10.1",
                 "peft==0.17.1", "safetensors>=0.4.5", "huggingface_hub>=0.28.0", "pillow==11.3.0",
                 "numpy>=1.26.0,<2.3.0", "pyarrow>=18.0.0")
    .env({"HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"})
)
SIZE = 384


def _load(processor_only=False):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    snap = Path(f"/cache/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/{QWEN3_REV}")
    ckpt = str(snap) if (snap / "config.json").exists() else QWEN3_REPO
    proc = AutoProcessor.from_pretrained(ckpt, revision=QWEN3_REV)
    if processor_only:
        return proc, None
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        ckpt, revision=QWEN3_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    return proc, model


def _messages(n_img, text):
    parts = []
    for k in range(n_img):
        parts += [{"type": "text", "text": f"Image {k + 1}:"}, {"type": "image"}]
    parts.append({"type": "text", "text": ("\n" if n_img else "") + text})
    return [{"role": "user", "content": parts}]


def _images(ds_dir, paths, img_max=None):
    """MOVi (no img_max): 384x384 square, as the idea7 reader. Hypersim/ARKit: keep aspect, max side img_max."""
    from PIL import Image
    out = []
    for p in paths:
        im = Image.open(ds_dir / p).convert("RGB")
        if img_max:
            im.thumbnail((img_max, img_max), Image.Resampling.BICUBIC)
        else:
            im = im.resize((SIZE, SIZE), Image.Resampling.BICUBIC)
        out.append(im)
    return out


@app.function(image=image, gpu=["L40S", "A100-80GB"], cpu=4, memory=49152, timeout=4 * 3600,
              volumes={"/cache": cache_vol, "/data": data_vol}, max_containers=1, retries=0)
def train(datasets: list[str], run: str, condition: str = "mm", epochs: float = 2.0, lr: float = 5e-5,
          seed: int = 42, max_steps: int | None = None) -> dict:
    import json, math, random, time
    import torch
    from peft import LoraConfig, get_peft_model

    assert condition in ("mm", "text")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    items = []
    for ds in datasets:
        d = Path("/data") / ds
        items += [dict(json.loads(l), _ds=str(d)) for l in (d / "items.jsonl").read_text().splitlines() if l]
    order = []
    for ep in range(math.ceil(epochs)):
        ep_items = items[:]
        rng.shuffle(ep_items)
        order += ep_items[: round(len(items) * min(1.0, epochs - ep))]
    if max_steps:
        order = order[:max_steps]
    proc, model = _load()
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
        paths = it["images"] if condition == "mm" else []
        ims = _images(Path(it["_ds"]), paths, it.get("img_max"))
        user = _messages(len(ims), it["text"])
        full = user + [{"role": "assistant", "content": [{"type": "text", "text": it["answer"]}]}]
        ptxt = proc.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
        ftxt = proc.apply_chat_template(full, tokenize=False, add_generation_prompt=False)
        kw = dict(images=ims) if ims else {}
        plen = proc(text=[ptxt], return_tensors="pt", **kw)["input_ids"].shape[1]
        finp = {k: v.to("cuda") for k, v in proc(text=[ftxt], return_tensors="pt", **kw).items()}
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
    out = Path("/data/runs") / run
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out / "adapter")
    stats = dict(run=run, datasets=datasets, condition=condition, epochs=epochs, lr=lr, seed=seed,
                 n_items=len(items), n_steps=len(order), train_seconds=round(time.time() - t0, 1),
                 final_loss_avg200=sum(losses[-200:]) / max(1, len(losses[-200:])))
    (out / "train_stats.json").write_text(json.dumps(stats, indent=1))
    data_vol.commit()
    return stats


@app.function(image=image, gpu=["L40S", "A100-80GB"], cpu=4, memory=32768, timeout=3 * 3600,
              volumes={"/cache": cache_vol, "/data": data_vol}, max_containers=1, retries=0)
def infer(jobs: list[dict], adapter_run: str = "", max_new_tokens: int = 6) -> list[dict]:
    """jobs: {key, ds, images:[relpaths], text}. Empty adapter_run = frozen Qwen3-VL-8B."""
    import time
    import torch
    data_vol.reload()  # a warm container may hold a stale view (adapter written by train())
    proc, model = _load()
    if adapter_run:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, f"/data/runs/{adapter_run}/adapter")
    model.eval()
    out, t0 = [], time.time()
    for i, j in enumerate(jobs, 1):
        ims = _images(Path("/data") / j["ds"], j["images"], j.get("img_max"))
        ptxt = proc.apply_chat_template(_messages(len(ims), j["text"]), tokenize=False, add_generation_prompt=True)
        inp = proc(text=[ptxt], return_tensors="pt", **(dict(images=ims) if ims else {})).to("cuda")
        with torch.inference_mode():
            g = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        out.append(dict(key=j["key"], raw=proc.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)))
        if i % 200 == 0:
            print(f"[infer {adapter_run or 'frozen'}] {i}/{len(jobs)} {i / (time.time() - t0):.2f} it/s", flush=True)
    return out


def sat_rows(records, rng, img_dir, prefix, img_max=448):
    """SAT two-image QA -> reader rows (multiple choice, letter answer, no evidence). Shared by train/test builders."""
    import io
    from PIL import Image
    rows = []
    for k, r in records:
        opts = list(r["answers"])
        rng.shuffle(opts)
        letters = "ABCD"[:len(opts)]
        paths = []
        for j, b in enumerate(r["image_bytes"][:2], 1):
            im = Image.open(io.BytesIO(b)).convert("RGB")
            im.thumbnail((img_max, img_max), Image.Resampling.BICUBIC)
            name = f"{prefix}-{k}-{j}.jpg"
            im.save(img_dir / name, quality=92)
            paths.append(f"images/{name}")
        text = (r["question"].strip() + "\nOptions:\n" + "\n".join(f"{L}. {o}" for L, o in zip(letters, opts))
                + "\nAnswer with the option letter only.")
        rows.append(dict(id=f"{prefix}-{k}", images=paths, img_max=img_max, text=text,
                         answer=letters[opts.index(r["correct_answer"])],
                         meta=dict(kind="sat", question_type=r["question_type"], modality="no_evidence")))
    return rows


@app.function(image=image, cpu=4, memory=16384, timeout=3600, volumes={"/cache": cache_vol, "/data": data_vol})
def sat_train_sample(n: int = 500, seed: int = 20261201, ds: str = "sat_reg") -> dict:
    """Sample n two-image ego/obj-movement QA from SAT_train (read-only idea6 volume) into /data/<ds>."""
    import json, random
    import pyarrow.parquet as pq
    pf = pq.ParquetFile("/cache/sat_parquet/SAT_train.parquet")
    meta = pf.read(columns=["question_type", "answers"]).to_pylist()
    pool = [i for i, m in enumerate(meta) if m["question_type"] in ("ego_movement", "obj_movement") and 2 <= len(m["answers"]) <= 4]
    rng = random.Random(seed)
    pick = set(rng.sample(pool, min(n, len(pool))))
    recs, row = [], 0
    for b in pf.iter_batches(batch_size=256):
        for i, r in enumerate(b.to_pylist()):
            if row + i in pick and len(r["image_bytes"]) >= 2:
                recs.append((row + i, r))
        row += b.num_rows
        if len(recs) == len(pick):
            break
    out = __import__("pathlib").Path("/data") / ds
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = sat_rows(sorted(recs, key=lambda x: x[0]), rng, out / "images", "sattrain")
    (out / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    data_vol.commit()
    from collections import Counter
    return dict(pool=len(pool), n=len(rows), types=dict(Counter(r["meta"]["question_type"] for r in rows)))
