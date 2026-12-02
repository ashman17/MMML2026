"""P4 step 4: regenerate the pose hint with the locked rule and evaluate raw Qwen3-VL-8B and the existing Idea 6 adapter
(no retraining) on external camera-motion QA. PLAN.md §7 + Amendment 1. Runs only after the test gates are read and
Zhengfei approves.

  conda run -n 11777-project python -B idea10_vggt_input_hygiene/src/modal_downstream.py items        # CPU: build items
  conda run -n 11777-project python -B idea10_vggt_input_hygiene/src/modal_downstream.py hints [--smoke]
  conda run -n 11777-project python -B idea10_vggt_input_hygiene/src/modal_downstream.py vlm [--smoke]

Gold answers stay on local disk: the inference functions receive only images, question text and options.
The Idea 6 volume is mounted read-only. Prompting, adapter loading and parsing are copied from
idea6_geoground_vggt/modal_act7a_full1000.py (eval_rest577_condition) and modal_act6_train.py (BLINK prompt).
"""
from __future__ import annotations

import hashlib
import io
import json
import random
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
P4 = HERE.parent
ROOT = P4.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from idea6_geoground_vggt.modal_act7a_full1000 import train_image  # read-only import (Qwen3-VL + peft image)
from idea7_ref_frame_grounder.modal_movi_grounder import image as vggt_image_base  # read-only import (VGGT image)

QWEN3_REPO = "Qwen/Qwen3-VL-8B-Instruct"
QWEN3_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
VGGT_REV = "860abec7937da0a4c03c41d3c269c366e82abdf9"
ADAPTER = "boot_lora_pose_text_seed42"
idea6_vol = modal.Volume.from_name("mmml-idea6-geoground-vggt").read_only()
# Each base image ships only its own idea folder, and this module imports both at top level, so each container
# also gets the other package's .py files (add_local_python_source copies .py only).
vggt_image = (vggt_image_base.add_local_file(str(HERE / "p4common.py"), "/root/p4common.py")
              .add_local_python_source("idea6_geoground_vggt"))
qwen_image = train_image.add_local_python_source("idea7_ref_frame_grounder")
cpu_image = qwen_image
app = modal.App("mmml-idea10-p4-downstream")
DD = P4 / "data" / "downstream"
BLINK_Q = ("The images are frames from a video of a static scene. "
           "Is the camera moving left or right from Image 1 to Image 2?\nOptions: A: left, B: right")


def _png(im, max_side):
    from PIL import ImageOps
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        s = max_side / float(max(w, h))
        from PIL import Image
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


@app.function(image=cpu_image, cpu=4, memory=16384, timeout=1800, volumes={"/vol": idea6_vol})
def build_items():
    """SAT test 2-image ego/obj movement items + BLINK Multi-view_Reasoning val. Returns native and VLM-sized images."""
    import os
    os.environ["HF_HOME"] = "/tmp/hf"          # the Idea 6 volume is read-only: BLINK is fetched into the container
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf/datasets"
    import pyarrow.parquet as pq
    from datasets import load_dataset
    from PIL import Image

    out = []
    rows = pq.ParquetFile("/vol/sat_parquet/SAT_test.parquet").read().to_pylist()
    for i, r in enumerate(rows):
        if r["question_type"] not in ("ego_movement", "obj_movement") or len(r["image_bytes"]) != 2:
            continue
        ims = [Image.open(io.BytesIO(b if isinstance(b, (bytes, bytearray)) else b["bytes"])) for b in r["image_bytes"]]
        opts = list(r["answers"])
        random.Random(f"p4-sat-{i}").shuffle(opts)
        letters = "ABCD"[:len(opts)]
        q = f"{r['question'].strip()}\nOptions: " + ", ".join(f"{l}: {o}" for l, o in zip(letters, opts))
        out.append(dict(id=f"sat-{i}", source="sat", qtype=r["question_type"], cam_motion=r["question_type"] == "ego_movement",
                        question=q, gold=letters[opts.index(r["correct_answer"])],
                        native=[_png(im, 10**6) for im in ims], vlm=[_png(im, 512) for im in ims]))
    ds = load_dataset("BLINK-Benchmark/BLINK", "Multi-view_Reasoning", split="val")
    for i in range(len(ds)):
        row = ds[i]
        out.append(dict(id=f"blink-{i}", source="blink", qtype="camera_lr", cam_motion=True, question=BLINK_Q,
                        gold=str(row["answer"]).strip().upper().strip("()"),
                        native=[_png(row["image_1"], 10**6), _png(row["image_2"], 10**6)],
                        vlm=[_png(row["image_1"], 512), _png(row["image_2"], 512)]))
    return out


@app.function(image=vggt_image, gpu="L40S", cpu=4, memory=32768, timeout=3600, retries=0, max_containers=1,
              volumes={"/cache": modal.Volume.from_name("mmml-idea6-geoground-vggt").read_only()})
def hints(items, rules):
    """VGGT relative pose (R2, t2: X2 = R2 X1 + t2) per item and rule, from the native images."""
    import numpy as np
    import torch
    from PIL import Image
    from safetensors.torch import load_file
    sys.path.insert(0, "/root")
    import p4common as P
    sys.path.insert(0, "/opt/vggt")
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    vggt = VGGT().eval()
    vggt.load_state_dict(load_file(f"/cache/hf_cache/hub/models--facebook--VGGT-1B/snapshots/{VGGT_REV}/model.safetensors"))
    vggt.point_head = vggt.track_head = vggt.depth_head = None
    vggt.to("cuda")
    t0 = time.monotonic()
    out = {}
    for it in items:
        srcs = [Image.open(io.BytesIO(b)).convert("RGB") for b in it["native"]]
        if srcs[0].size != srcs[1].size:   # different sizes: bring view 2 to view 1's size (aspect kept by both rules)
            srcs[1] = srcs[1].resize(srcs[0].size, Image.Resampling.BICUBIC)
        w, h = srcs[0].size
        out[it["id"]] = {}
        for name, (g, L) in rules.items():
            tf = P.transform(g, L, w, h)
            arr = np.stack([np.asarray(P.apply_image(s, tf)) for s in srcs])
            x = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).cuda().float() / 255
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                o = vggt(x)
            ext, _ = pose_encoding_to_extri_intri(o["pose_enc"].float(), x.shape[-2:])
            R, t = P.rel_from_ext(ext[0].float().cpu().numpy(), 0, 1)
            out[it["id"]][name] = dict(R2=R.tolist(), t2=t.tolist())
    return dict(poses=out, seconds=time.monotonic() - t0)


@app.function(image=qwen_image, gpu="L40S", cpu=4, memory=49152, timeout=3600, retries=0,
              volumes={"/vol": idea6_vol})
def vlm(items, condition, hint_key):
    """condition: raw | adapter. hint_key: None | old | new. Copied from Act 7a eval_rest577_condition."""
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"          # read Qwen3-VL from the read-only Idea 6 cache; never write to it
    import numpy as np
    import torch
    from peft import PeftModel
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from idea6_geoground_vggt.labels import format_vggt_heuristic_hint
    from idea6_geoground_vggt.mmsi_eval_utils import POST_PROMPT, parse_answer_letter
    from idea6_geoground_vggt.vggt_projector import NUM_GEO_TOKENS, ContinuousVGGTProjector, inject_geo_tokens_hook

    device = "cuda"
    processor = AutoProcessor.from_pretrained(QWEN3_REPO, revision=QWEN3_REV)
    tok = processor.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    base = Qwen3VLForConditionalGeneration.from_pretrained(QWEN3_REPO, revision=QWEN3_REV, torch_dtype=torch.bfloat16,
                                                           attn_implementation="sdpa").to(device).eval()
    geo_str, placeholder_id, projector, dummy_vf, embed = None, -1, None, None, None
    if condition == "adapter":
        ck = Path("/vol/act6_models") / ADAPTER
        model = PeftModel.from_pretrained(base, ck / "lora_adapter").eval()
        embed = model.get_input_embeddings()
        placeholder_id = tok.convert_tokens_to_ids("<|box_start|>")
        geo_str = "<|box_start|>" * NUM_GEO_TOKENS
        ckpt = torch.load(ck / "projector.pt", map_location=device, weights_only=False)
        projector = ContinuousVGGTProjector(llm_hidden_dim=int(embed.weight.shape[1]), vggt_dim=2048, d_mid=512, in_grid=8,
                                            out_grid=4, mode=ckpt["proj_mode"]).to(device=device, dtype=torch.float32)
        projector.load_state_dict(ckpt["state_dict"])
        projector.eval()
        dummy_vf = {"vggt_patch": torch.zeros((1, 2, 64, 2048), device=device), "vggt_cam": torch.zeros((1, 2, 2048), device=device),
                    "pts_cam1": torch.zeros((1, 2, 64, 3), device=device), "pts_cam2": torch.zeros((1, 2, 64, 3), device=device),
                    "pts_conf": torch.zeros((1, 2, 64, 1), device=device), "R2": torch.eye(3, device=device).unsqueeze(0),
                    "t2": torch.zeros((1, 3), device=device)}
    else:
        model = base

    preds = []
    t0 = time.monotonic()
    for it in items:
        ims = [Image.open(io.BytesIO(b)).convert("RGB") for b in it["vlm"]]
        pose_txt = None
        if hint_key is not None:
            p = it["poses"][hint_key]
            pose_txt = format_vggt_heuristic_hint(np.asarray(p["R2"]), np.asarray(p["t2"]))
        parts = []
        for k, im in enumerate(ims, start=1):
            parts += [{"type": "text", "text": f"Image {k}:"}, {"type": "image", "image": im}]
        if pose_txt is not None:
            parts.append({"type": "text", "text": f"\n{pose_txt}"})
        if geo_str is not None:
            parts.append({"type": "text", "text": f"\n3D scene geometry tokens: {geo_str}\n{it['question']}{POST_PROMPT}"})
        else:
            parts.append({"type": "text", "text": f"\n{it['question']}{POST_PROMPT}"})
        msgs = [{"role": "user", "content": parts}]
        ptxt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = {k: v.to(device) for k, v in processor(text=[ptxt], images=ims, return_tensors="pt").items()}
        plen = int(inp["input_ids"].shape[1])
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if projector is not None:
                gtok = projector(**dummy_vf)
                with inject_geo_tokens_hook(embed, placeholder_id, gtok):
                    gids = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=pad_id)
            else:
                gids = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=pad_id)
        resp = tok.decode(gids[0, plen:], skip_special_tokens=True).strip()
        pred, _ = parse_answer_letter(resp)
        preds.append(dict(id=it["id"], response=resp, pred=pred, pose_text=pose_txt))
    return dict(preds=preds, seconds=time.monotonic() - t0)


ARMS = {"R0": ("raw", None), "R-old": ("raw", "old"), "R-new": ("raw", "new"), "A-old": ("adapter", "old"), "A-new": ("adapter", "new")}


def main():
    cmd = sys.argv[1]
    smoke = "--smoke" in sys.argv
    DD.mkdir(parents=True, exist_ok=True)
    if cmd == "items":
        with modal.enable_output(), app.run():
            items = build_items.remote()
            aid = app.app_id
        gold = {it["id"]: it.pop("gold") for it in items}
        (DD / "gold.json").write_text(json.dumps(gold))
        (DD / "items.json").write_text(json.dumps([{k: v for k, v in it.items() if k not in ("native", "vlm")} for it in items], indent=1))
        import pickle
        (DD / "items_images.pkl").write_bytes(pickle.dumps({it["id"]: dict(native=it["native"], vlm=it["vlm"]) for it in items}))
        print(len(items), "items", {s: sum(it["source"] == s for it in items) for s in ("sat", "blink")}, aid)
        return
    import pickle
    meta = json.loads((DD / "items.json").read_text())
    imgs = pickle.loads((DD / "items_images.pkl").read_bytes())
    items = [dict(m, **imgs[m["id"]]) for m in meta]
    if smoke:
        items = [it for it in items if it["source"] == "sat"][:2] + [it for it in items if it["source"] == "blink"][:3]
    tag = "smoke" if smoke else "full"
    if cmd == "hints":
        lock = json.loads((P4 / "lock.json").read_text())
        g, L = lock["locked_rule"].split("|")[0].split("@")
        rules = {"old": ("pad", 518), "new": (g, int(L))}
        with modal.enable_output(), app.run():
            out = hints.remote([dict(id=it["id"], native=it["native"]) for it in items], rules)
            out["app_id"] = app.app_id
        out["rules"] = rules
        (P4 / "results" / f"downstream_poses_{tag}.json").write_text(json.dumps(out))
        print(len(out["poses"]), "items", f"{out['seconds']:.0f}s", out["app_id"])
        return
    if cmd == "vlm":
        poses = json.loads((P4 / "results" / f"downstream_poses_{tag}.json").read_text())["poses"]
        payload = [dict(id=it["id"], question=it["question"], vlm=it["vlm"], poses=poses[it["id"]]) for it in items]
        res = {}
        with modal.enable_output(), app.run():
            calls = {a: vlm.spawn(payload, *ARMS[a]) for a in ARMS}
            for a, c in calls.items():
                res[a] = c.get()
                print(a, f"{res[a]['seconds']:.0f}s", flush=True)
            res["app_id"] = app.app_id
        res["plan_sha256"] = hashlib.sha256((P4 / "PLAN.md").read_bytes()).hexdigest()
        (P4 / "results" / f"downstream_preds_{tag}.json").write_text(json.dumps(res))
        return


if __name__ == "__main__":
    main()
