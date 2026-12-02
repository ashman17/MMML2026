"""P3 step 3 (Modal): train the multi-view adapter arms and evaluate every arm with per-item rows.

Arms (PLAN.md):
  raw      frozen Qwen3-VL-8B, images + question                      (idea6 act7a "raw")
  heur     frozen Qwen3-VL-8B + N-view pose text                       (idea6 "vggt_heuristic", N-view)
  a        idea6 boot_lora_pose_text seed 42 (reused, unchanged) + N-view pose text
  a_nopose (a) with the act7a convention: pose text only on 2-image items
  b        mixed: 1,800 two-view (stratified half of the Act 6 mixture) + 1,800 multi-view
  c        multi-view only: 3,600 multi-view
  gate     derived offline: 2 images -> a, >= 3 images -> raw

Everything else is the Act 6 recipe: rank-16 LoRA (alpha 32, dropout 0.05, attn+MLP), lr 5e-5 cosine
to 5e-6, grad-accum 8, 1 epoch, 34 learned constant prefix tokens (`no_vggt` projector, lr 2e-4),
answer-token CE, 448-px training images, 25% blanked images on SAT camera items.

  modal run modal_train.py::export_blink_main
  modal run modal_train.py::train_main --cond b --seed 42 [--limit 16]
  modal run modal_train.py::eval_main --arm b --seed 42 --sets sat_test,blink,mvdev [--limit 5]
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

VOL, VOL6 = "/vol", "/vol6"
QWEN3_REPO, QWEN3_REV = "Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
HERE = Path(__file__).resolve().parent
IDEA6 = HERE.parent / "idea6_geoground_vggt"

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", "transformers>=4.57.0,<5.0.0", "accelerate>=1.3.0",
                 "peft>=0.14.0", "huggingface_hub>=0.26.0", "safetensors>=0.4.5", "pyarrow>=18.0.0",
                 "pillow>=10.0.0", "numpy>=1.26.0,<2.3.0", "datasets>=3.0.0", "qwen-vl-utils>=0.0.10",
                 "sentencepiece>=0.2.0", "protobuf>=4.25.0")
    .env({"HF_HOME": f"{VOL6}/hf_cache", "HF_HUB_OFFLINE": "1", "PYTHONPATH": "/root",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(str(IDEA6), remote_path="/root/idea6_geoground_vggt", ignore=["outputs", "figures", "**/*mmsi*", "__pycache__"])
    .add_local_file(str(HERE / "mv_common.py"), remote_path="/root/mv_common.py")
)
app = modal.App("mmml-idea10-p3-train")
vol = modal.Volume.from_name("mmml-idea10-multiview-adapter", create_if_missing=True)
vol6 = modal.Volume.from_name("mmml-idea6-geoground-vggt").read_only()

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
CARDINAL_RING = ["northeast", "southeast", "southwest", "northwest"]


# ------------------------------------------------------------------ data helpers
def _resize(im, max_side):
    from PIL import Image, ImageOps
    if not isinstance(im, Image.Image):
        im = Image.open(io.BytesIO(im["bytes"] if isinstance(im, dict) else bytes(im)))
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.BICUBIC)
    return im


def _mv_images(it, max_side):
    from PIL import Image
    return [_resize(Image.open(f"{VOL}/frames/{it['scene']}/{t}.png"), max_side) for t in it["ts"]]


def _read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def act6_two_view_items(seed: int) -> tuple[list[dict], Any]:
    """Replicates idea6 modal_act6_train.train_and_eval_act6 item selection exactly (same rng calls)."""
    import torch
    rng = random.Random(seed)
    cache = torch.load(f"{VOL6}/feature_cache/sat_train.pt", map_location="cpu", weights_only=False)
    meta = cache["meta"]
    cam = [i for i, m in enumerate(meta) if m["task_group"] == "cam_motion"]
    obj = [i for i, m in enumerate(meta) if m["task_group"] == "obj_motion"]
    rng.shuffle(cam)
    rng.shuffle(obj)
    boot = Path(f"{VOL6}/act6_bootstrap")
    co = _read_jsonl(boot / "cam_obj_bootstrapped.jsonl")
    oo = _read_jsonl(boot / "obj_obj_bootstrapped.jsonl")
    rng.shuffle(co)
    rng.shuffle(oo)
    fl = [r for r in co if r["quadrant"] == "front left"]
    fr = [r for r in co if r["quadrant"] == "front right"]
    sel_co = [(r, False) for r in fl[:225]] + [(r, False) for r in fr[:225]] + [(r, True) for r in fl[225:450]] + [(r, True) for r in fr[225:450]]
    by = collections.defaultdict(list)
    for r in oo:
        by[r["cardinal"]].append(r)
    sel_oo = [r for c in CARDINAL_RING for r in by[c][:225]]
    items = [{"kind": "sat_cam", "cache_pos": p, "gidx": int(meta[p]["sample_id"].split("_")[-1])} for p in cam[:1000]]
    items += [{"kind": "sat_obj", "cache_pos": p, "gidx": int(meta[p]["sample_id"].split("_")[-1])} for p in obj[:800]]
    items += [{"kind": "boot_cam_obj", "cache_pos": r["cache_pos"], "gidx": r["gidx"], "rec": r, "rev": v} for r, v in sel_co]
    items += [{"kind": "boot_obj_obj", "cache_pos": r["cache_pos"], "gidx": r["gidx"], "rec": r} for r in sel_oo]
    return items, cache


def half_two_view(items: list[dict]) -> list[dict]:
    """Stratified half: 500 SAT cam, 400 SAT obj, 450 cam-obj (225 normal / 225 reversed), 450 obj-obj
    (every 2nd item of each kind / reversal flag, which keeps the quadrant & cardinal balance)."""
    out, seen = [], collections.Counter()
    for it in items:
        key = (it["kind"], it.get("rev", False), it.get("rec", {}).get("quadrant") or it.get("rec", {}).get("cardinal"))
        if seen[key] % 2 == 0:
            out.append(it)
        seen[key] += 1
    return out


# ------------------------------------------------------------------ model helpers
def _load_model(arm: str, seed: int, train: bool = False):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from idea6_geoground_vggt.vggt_projector import NUM_GEO_TOKENS, ContinuousVGGTProjector

    proc = AutoProcessor.from_pretrained(QWEN3_REPO, revision=QWEN3_REV)
    base = Qwen3VLForConditionalGeneration.from_pretrained(QWEN3_REPO, revision=QWEN3_REV, torch_dtype=torch.bfloat16,
                                                           attn_implementation="sdpa").to("cuda")
    for p in base.parameters():
        p.requires_grad = False
    if arm in ("raw", "heur"):
        return proc, base, None
    hid = int(base.get_input_embeddings().weight.shape[1])
    proj = ContinuousVGGTProjector(llm_hidden_dim=hid, vggt_dim=2048, d_mid=512, in_grid=8, out_grid=4, mode="no_vggt").to("cuda", torch.float32)
    if train:
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
        model = get_peft_model(base, cfg)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        return proc, model, proj
    ck = (Path(f"{VOL6}/act6_models/boot_lora_pose_text_seed{seed}") if arm in ("a", "a_nopose")
          else Path(f"{VOL}/models/{arm}_seed{seed}"))
    model = PeftModel.from_pretrained(base, ck / "lora_adapter").eval()
    sd = torch.load(ck / "projector.pt", map_location="cuda", weights_only=False)
    assert sd["proj_mode"] == "no_vggt"
    proj.load_state_dict(sd["state_dict"])
    proj.eval()
    return proc, model, proj


def _geo_tokens(proj):
    return proj.base_prefix  # no_vggt mode returns exactly this learned constant prefix


# ------------------------------------------------------------------ training
@app.function(image=train_image, gpu="A100-80GB", volumes={VOL: vol, VOL6: vol6}, cpu=4, memory=65536, timeout=4 * 3600)
def train(cond: str, seed: int = 42, limit: int = 0) -> dict:
    import torch
    from PIL import Image
    import mv_common as M
    from idea6_geoground_vggt.modal_act6_train import _make_cam_obj_qa, _make_obj_obj_qa
    from idea6_geoground_vggt.modal_pivot_c_continuous import (_load_sat_images_by_global_idx, _make_4opt_sat_question,
                                                               _slice_vggt, _swap_single_vggt_se3)
    from idea6_geoground_vggt.vggt_projector import NUM_GEO_TOKENS, inject_geo_tokens_hook

    assert cond in ("b", "c")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    two, cache = act6_two_view_items(seed)
    mv_all = _read_jsonl(f"{VOL}/mv_items_train.jsonl")
    rng = random.Random(seed + 7)
    rng.shuffle(mv_all)
    if cond == "b":
        items = half_two_view(two) + [{"kind": "mv", **r} for r in mv_all[:1800]]
    else:
        items = [{"kind": "mv", **r} for r in mv_all[:3600]]
    rng.shuffle(items)
    if limit:
        items = items[:limit]
    counts = collections.Counter(it["kind"] for it in items)
    print(cond, seed, len(items), dict(counts), flush=True)

    proc, model, proj = _load_model(cond, seed, train=True)
    tok = proc.tokenizer
    emb = model.get_input_embeddings()
    ph_id = tok.convert_tokens_to_ids("<|box_start|>")
    ph = "<|box_start|>" * NUM_GEO_TOKENS
    sat_imgs = _load_sat_images_by_global_idx(Path(f"{VOL6}/sat_parquet/SAT_train.parquet"),
                                              {it["gidx"] for it in items if it["kind"] != "mv"}, max_side=448)
    opt = torch.optim.AdamW([{"params": proj.parameters(), "lr": 2e-4, "weight_decay": 1e-2},
                             {"params": [p for p in model.parameters() if p.requires_grad], "lr": 5e-5, "weight_decay": 1e-2}])
    accum = 8
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=math.ceil(len(items) / accum), eta_min=5e-6)
    blank = Image.new("RGB", (224, 224), (128, 128, 128))
    model.train()
    proj.train()
    opt.zero_grad(set_to_none=True)
    t0, hist, run = time.time(), [], []
    for step, it in enumerate(items, start=1):
        if it["kind"] == "mv":
            imgs = _mv_images(it, 448)
            q, gold = it["q"], it["gold"]
            pose = M.format_pose_text(__import__("numpy").asarray(it["R"]), __import__("numpy").asarray(it["t"]))
        else:
            im1, im2 = sat_imgs[it["gidx"]]
            vf = _slice_vggt(cache, it["cache_pos"], "cpu")
            if it["kind"] in ("sat_cam", "sat_obj"):
                sw = rng.random() < 0.5
                if sw:
                    im1, im2 = im2, im1
                    vf = _swap_single_vggt_se3(vf)
                q, gold = _make_4opt_sat_question(cache["meta"][it["cache_pos"]], swapped=sw, rng=rng)
                if it["kind"] == "sat_cam" and rng.random() < 0.25:
                    im1, im2 = blank, blank
            elif it["kind"] == "boot_cam_obj":
                q, gold = _make_cam_obj_qa(it["rec"], reverse_facing=it["rev"], rng=rng)
            else:
                q, gold = _make_obj_obj_qa(it["rec"], rng=rng)
            imgs = [im1, im2]
            import numpy as np
            pose = M.format_pose_text([np.eye(3), vf["R2"][0].numpy()], [np.zeros(3), vf["t2"][0].numpy()])
        um = M.make_messages(imgs, q, ph, pose)
        fm = um + [{"role": "assistant", "content": [{"type": "text", "text": f"``{gold}``"}]}]
        pt = proc.apply_chat_template(um, tokenize=False, add_generation_prompt=True)
        ft = proc.apply_chat_template(fm, tokenize=False, add_generation_prompt=False)
        plen = int(proc(text=[pt], images=imgs, return_tensors="pt")["input_ids"].shape[1])
        fin = {k: v.to("cuda") for k, v in proc(text=[ft], images=imgs, return_tensors="pt").items()}
        lab = fin["input_ids"].clone()
        lab[:, :plen] = -100
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            with inject_geo_tokens_hook(emb, ph_id, _geo_tokens(proj)):
                out = model(**fin, labels=lab)
            loss = out.loss / accum
        loss.backward()
        run.append(float(out.loss.item()))
        if step % accum == 0 or step == len(items):
            torch.nn.utils.clip_grad_norm_(list(proj.parameters()) + [p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        if step % 400 == 0 or step == len(items):
            hist.append({"step": step, "loss_mean_last": round(sum(run) / len(run), 4)})
            print(f"[{cond} s{seed}] {step}/{len(items)} loss={hist[-1]['loss_mean_last']} ({step / (time.time() - t0):.2f} ex/s)", flush=True)
            run = []
    name = f"{cond}_seed{seed}" + (f"_smoke{limit}" if limit else "")
    sd = Path(f"{VOL}/models/{name}")
    sd.mkdir(parents=True, exist_ok=True)
    torch.save({"condition": cond, "proj_mode": "no_vggt", "state_dict": proj.state_dict()}, sd / "projector.pt")
    model.save_pretrained(sd / "lora_adapter")
    summ = {"cond": cond, "seed": seed, "n_train": len(items), "kinds": dict(counts), "train_seconds": round(time.time() - t0, 1), "loss": hist}
    (sd / "train_summary.json").write_text(json.dumps(summ, indent=1))
    vol.commit()
    return summ


# ------------------------------------------------------------------ evaluation
@app.function(image=train_image, cpu=2, memory=8192, volumes={VOL: vol}, timeout=1800, secrets=[])
def export_blink() -> dict:
    import os
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ["HF_HOME"] = "/tmp/hf"
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import load_dataset
    ds = load_dataset("BLINK-Benchmark/BLINK", "Multi-view_Reasoning", split="val")
    rows = {"idx": [], "image_1": [], "image_2": [], "answer": []}
    for i, r in enumerate(ds):
        for k in ("image_1", "image_2"):
            b = io.BytesIO()
            r[k].convert("RGB").save(b, format="PNG")
            rows[k].append(b.getvalue())
        rows["idx"].append(i)
        rows["answer"].append(str(r["answer"]))
    pq.write_table(pa.table(rows), f"{VOL}/blink_mv.parquet")
    vol.commit()
    return {"n": len(rows["idx"])}


def _eval_sets(names: list[str], limit: int):
    """Yields (set, item_id, images(list PIL @512), question, gold, pose_R, pose_t, meta)."""
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from idea6_geoground_vggt.modal_pivot_c_continuous import _load_sat_images_by_global_idx, _make_4opt_sat_question
    for name in names:
        if name == "sat_test":
            c = torch.load(f"{VOL6}/feature_cache/sat_test.pt", map_location="cpu", weights_only=False)
            meta = c["meta"][:limit or None]
            ims = _load_sat_images_by_global_idx(Path(f"{VOL6}/sat_parquet/SAT_test.parquet"),
                                                 {int(m["sample_id"].split("_")[-1]) for m in meta}, max_side=512)
            erng = random.Random(999)  # = idea6 act6 eval
            for i, m in enumerate(meta):
                q, g = _make_4opt_sat_question(m, swapped=False, rng=erng)
                yield name, m["sample_id"], list(ims[int(m["sample_id"].split("_")[-1])]), q, g, \
                    [np.eye(3), c["R2"][i].numpy()], [np.zeros(3), c["t2"][i].numpy()], {"group": m["task_group"]}
        elif name == "blink":
            c = torch.load(f"{VOL6}/feature_cache/blink_mv.pt", map_location="cpu", weights_only=False)
            t = pq.read_table(f"{VOL}/blink_mv.parquet")
            q = ("The images are frames from a video of a static scene. "
                 "Is the camera moving left or right from Image 1 to Image 2?\nOptions: A: left, B: right")  # = idea6 act6
            n = len(c["meta"]) if not limit else limit
            for i in range(n):
                ims = [_resize(t["image_1"][i].as_py(), 512), _resize(t["image_2"][i].as_py(), 512)]
                yield name, f"blink_{i}", ims, q, str(t["answer"][i].as_py()).strip().upper().strip("()"), \
                    [np.eye(3), c["R2"][i].numpy()], [np.zeros(3), c["t2"][i].numpy()], {}
        elif name == "mvdev":
            rows = _read_jsonl(f"{VOL}/mv_items_dev.jsonl")[:limit or None]
            for r in rows:
                yield name, r["item_id"], _mv_images(r, 512), r["q"], r["gold"], np.asarray(r["R"]), np.asarray(r["t"]), \
                    {"family": r["family"], "n_views": r["n_views"], "scene": r["scene"]}
        else:  # external eval bundle written by eval_bundle.py: /vol/eval/<name>.jsonl + images
            rows = _read_jsonl(f"{VOL}/eval/{name}.jsonl")[:limit or None]
            from PIL import Image
            for r in rows:
                side = 768 if len(r["images"]) == 2 else 512  # P0 PLAN image rule
                ims = [_resize(Image.open(f"{VOL}/eval/{p}"), side) for p in r["images"]]
                yield name, r["item_id"], ims, r["q"], r.get("gold"), np.asarray(r["R"]), np.asarray(r["t"]), r.get("meta", {})


@app.function(image=train_image, gpu="A100-80GB", volumes={VOL: vol, VOL6: vol6}, cpu=4, memory=65536, timeout=3 * 3600)
def evaluate(arm: str, seed: int = 42, sets: str = "sat_test,blink,mvdev", limit: int = 0) -> dict:
    import torch
    import mv_common as M
    from mv_common import parse_answer_letter
    from idea6_geoground_vggt.vggt_projector import NUM_GEO_TOKENS, inject_geo_tokens_hook

    proc, model, proj = _load_model(arm, seed)
    tok = proc.tokenizer
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ph = "<|box_start|>" * NUM_GEO_TOKENS if proj is not None else None
    ph_id = tok.convert_tokens_to_ids("<|box_start|>")
    rows, t0 = [], time.time()
    for set_name, iid, ims, q, gold, R, t, meta in _eval_sets(sets.split(","), limit):
        n = len(ims)
        use_pose = arm in ("heur", "a", "b", "c") or (arm == "a_nopose" and n == 2)
        pose = M.format_pose_text(R, t) if use_pose else None
        msgs = M.make_messages(ims, q, ph, pose)
        pt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = {k: v.to("cuda") for k, v in proc(text=[pt], images=ims, return_tensors="pt").items()}
        plen = int(inp["input_ids"].shape[1])
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if proj is not None:
                with inject_geo_tokens_hook(model.get_input_embeddings(), ph_id, _geo_tokens(proj)):
                    g = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=pad)
            else:
                g = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=pad)
        resp = tok.decode(g[0, plen:], skip_special_tokens=True).strip()
        pred, _ = parse_answer_letter(resp)
        rows.append({"arm": arm, "seed": seed, "set": set_name, "item_id": iid, "n_images": n, "gold": gold,
                     "pred": pred, "correct": (pred == gold) if gold is not None else None, "response": resp, **meta})
    out = Path(f"{VOL}/results/{arm}_seed{seed}_{sets.replace(',', '+')}" + (f"_lim{limit}" if limit else "") + ".jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    vol.commit()
    return {"rows": rows, "seconds": round(time.time() - t0, 1)}


@app.local_entrypoint()
def export_blink_main():
    print(export_blink.remote())


@app.local_entrypoint()
def train_main(cond: str, seed: int = 42, limit: int = 0):
    s = train.remote(cond=cond, seed=seed, limit=limit)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / (f"train_{cond}_seed{seed}" + (f"_smoke{limit}" if limit else "") + ".json")).write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


@app.local_entrypoint()
def eval_main(arm: str, seed: int = 42, sets: str = "sat_test,blink,mvdev", limit: int = 0):
    res = evaluate.remote(arm=arm, seed=seed, sets=sets, limit=limit)
    out = HERE / "results" / (f"eval_{arm}_seed{seed}_{sets.replace(',', '+')}" + (f"_lim{limit}" if limit else "") + ".jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in res["rows"]))
    acc = collections.defaultdict(lambda: [0, 0])
    for r in res["rows"]:
        if r["correct"] is not None:
            acc[r["set"]][0] += int(r["correct"])
            acc[r["set"]][1] += 1
    print(arm, seed, {k: f"{a}/{n}" for k, (a, n) in acc.items()}, res["seconds"], "s")
