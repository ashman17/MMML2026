"""P3 step 2 (Modal): N-view VGGT geometry + Qwen3-VL object boxes for every ARKitScenes view set.

  modal run modal_labelgen.py::vggt_main --limit 5      # smoke
  modal run modal_labelgen.py::detect_main --limit 5
  (no --limit = all view sets)

Inputs on volume mmml-idea10-multiview-adapter (uploaded with `modal volume put`):
  /vol/frames/<scene>/<ts>.png, /vol/viewsets.jsonl
Outputs: /vol/vggt/<set_id>.npz, /vol/detections.jsonl

Preprocessing is IDENTICAL to idea6 (the adapter being extended): every frame is black-padded to a
square and resized to 518 px for VGGT; Qwen detection sees the 512-px square-padded frame with the
Act 6 DETECT_PROMPT. Poses are re-expressed relative to view 1 exactly as idea6 act7a does
(R_k <- R_k R_1^T, t_k <- t_k - R_k t_1); points are mapped into view-1 camera coordinates.
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path

import modal

VOL = "/vol"
VOL6 = "/vol6"
VGGT_REPO, VGGT_REV = "facebook/VGGT-1B", "860abec7937da0a4c03c41d3c269c366e82abdf9"
QWEN3_REPO, QWEN3_REV = "Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
GRID = 16
HERE = Path(__file__).resolve().parent

vggt_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", "huggingface_hub>=0.26.0", "safetensors>=0.4.5",
                 "pillow>=10.0.0", "numpy>=1.26.0,<2.3.0", "einops>=0.8.0", "timm>=1.0.0")
    .run_commands("git clone --depth 1 https://github.com/facebookresearch/vggt.git /opt/vggt")
    .env({"HF_HOME": f"{VOL6}/hf_cache", "HF_HUB_OFFLINE": "1"})
)
vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm>=0.11.0", "pillow>=10.0.0", "numpy>=1.26.0", "qwen-vl-utils>=0.0.10")
    .env({"HF_HOME": f"{VOL6}/hf_cache", "HF_HUB_OFFLINE": "1", "VLLM_USE_V1": "1"})
)

app = modal.App("mmml-idea10-p3-labelgen")
vol = modal.Volume.from_name("mmml-idea10-multiview-adapter", create_if_missing=True)
vol6 = modal.Volume.from_name("mmml-idea6-geoground-vggt").read_only()

DETECT_PROMPT = (  # = idea6 modal_act6_bootstrap.DETECT_PROMPT
    "Identify 2 to 3 prominent, visually distinct objects in this indoor image (such as chair, "
    "table, sofa, lamp, bed, tv, plant, sink, toilet, fridge, cabinet, pillow, door, microwave). "
    "Output ONLY a valid JSON array with exact keys \"label\" (short 1-4 word name) and "
    "\"bbox_2d\" ([x1, y1, x2, y2] integer coordinates in 0..1000). No explanation."
)


def pad_square(im, fill=(0, 0, 0)):
    from PIL import Image
    w, h = im.size
    s = max(w, h)
    c = Image.new("RGB", (s, s), fill)
    c.paste(im, ((s - w) // 2, (s - h) // 2))
    return c


def load_sets(limit: int):
    rows = [json.loads(l) for l in Path(f"{VOL}/viewsets.jsonl").read_text().splitlines() if l.strip()]
    return rows[:limit] if limit > 0 else rows


@app.function(image=vggt_image, gpu="L40S", volumes={VOL: vol, VOL6: vol6}, cpu=4, memory=32768, timeout=3600)
def run_vggt(limit: int = 0) -> dict:
    import sys
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from safetensors.torch import load_file
    sys.path.insert(0, "/opt/vggt")
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    model = VGGT()
    model.load_state_dict(load_file(hf_hub_download(VGGT_REPO, "model.safetensors", revision=VGGT_REV)), strict=True)
    model = model.to("cuda").eval()
    out_dir = Path(f"{VOL}/vggt")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_sets(limit)
    t0, done, stats = time.time(), 0, []
    for r in rows:
        out = out_dir / f"{r['set_id']}.npz"
        if out.exists():
            continue
        ims = [pad_square(Image.open(f"{VOL}/frames/{r['scene']}/{t}.png").convert("RGB")).resize((518, 518), Image.Resampling.BICUBIC)
               for t in r["ts"]]
        x = torch.from_numpy(np.stack([np.asarray(im, np.float32) / 255.0 for im in ims])).permute(0, 3, 1, 2)[None].cuda()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            agg, ps_idx = model.aggregator(x)
            pose_enc = model.camera_head(agg)[-1]
            wp, wc = model.point_head(agg, x, ps_idx)
        ext, intr = pose_encoding_to_extri_intri(pose_enc.float(), x.shape[-2:])
        ext = ext[0].cpu().numpy().astype(np.float64)              # (N,3,4) world->cam
        R1, t1 = ext[0, :, :3], ext[0, :, 3]
        Rk = np.stack([e[:, :3] @ R1.T for e in ext])               # cam1 -> camk
        tk = np.stack([e[:, 3] - (e[:, :3] @ R1.T) @ t1 for e in ext])
        P = wp[0].float().cpu().numpy()                             # (N,518,518,3) world
        C = wc[0].float().cpu().numpy()                             # (N,518,518)
        P1 = P @ R1.T + t1                                          # -> cam1 coordinates
        n = P1.shape[0]
        # pool to GRID x GRID cells (518 = 16*32 + 6 -> crop 3 px borders)
        Pc = P1[:, 3:515, 3:515].reshape(n, GRID, 32, GRID, 32, 3)
        Cc = C[:, 3:515, 3:515].reshape(n, GRID, 32, GRID, 32)
        w = np.clip(Cc, 1e-4, 50.0)
        pts = (Pc * w[..., None]).sum((2, 4)) / w.sum((2, 4))[..., None]
        conf = Cc.mean((2, 4))
        np.savez_compressed(out, R=Rk.astype(np.float32), t=tk.astype(np.float32), K=intr[0].cpu().numpy().astype(np.float32),
                            pts=pts.astype(np.float32), conf=conf.astype(np.float32))
        stats.append({"set_id": r["set_id"], "n": n, "conf_med": float(np.median(conf))})
        done += 1
        if done % 50 == 0:
            print(f"{done}/{len(rows)} sets ({time.time()-t0:.0f}s)", flush=True)
            vol.commit()
    vol.commit()
    return {"done": done, "seconds": round(time.time() - t0, 1), "sample": stats[:5]}


@app.function(image=vllm_image, gpu="L40S", volumes={VOL: vol, VOL6: vol6}, cpu=4, memory=32768, timeout=3600)
def run_detect(limit: int = 0) -> dict:
    import base64
    from PIL import Image
    from vllm import LLM, SamplingParams

    rows = load_sets(limit)
    jobs = []
    for r in rows:
        for v, t in enumerate(r["ts"]):
            im = pad_square(Image.open(f"{VOL}/frames/{r['scene']}/{t}.png").convert("RGB")).resize((512, 512), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            jobs.append((r["set_id"], v, "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()))
    llm = LLM(model=QWEN3_REPO, revision=QWEN3_REV, dtype="bfloat16", max_model_len=4096,
              limit_mm_per_prompt={"image": 1}, gpu_memory_utilization=0.90, seed=0)
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=200, seed=0)
    convs = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": b}}, {"type": "text", "text": DETECT_PROMPT}]}]
             for _, _, b in jobs]
    t0 = time.time()
    outs = llm.chat(messages=convs, sampling_params=sp)
    recs = [{"set_id": s, "view": v, "text": o.outputs[0].text if o.outputs else ""} for (s, v, _), o in zip(jobs, outs)]
    name = "detections.jsonl" if limit <= 0 else f"detections_smoke{limit}.jsonl"
    Path(f"{VOL}/{name}").write_text("".join(json.dumps(r) + "\n" for r in recs))
    vol.commit()
    return {"n_images": len(jobs), "seconds": round(time.time() - t0, 1), "records": recs}


@app.local_entrypoint()
def vggt_main(limit: int = 0):
    print(json.dumps(run_vggt.remote(limit=limit), indent=1))


@app.local_entrypoint()
def detect_main(limit: int = 0):
    res = run_detect.remote(limit=limit)
    out = HERE / "data" / ("detections.jsonl" if limit <= 0 else f"detections_smoke{limit}.jsonl")
    out.write_text("".join(json.dumps(r) + "\n" for r in res["records"]))
    print(res["n_images"], "images", res["seconds"], "s")


@app.function(image=vggt_image, gpu="L40S", volumes={VOL: vol, VOL6: vol6}, cpu=4, memory=32768, timeout=3600)
def vggt_eval_bundle(name: str, limit: int = 0) -> dict:
    """Adds N-view VGGT poses (R, t relative to Image 1; same preprocessing as training) to
    /vol/eval/<name>_noposes.jsonl rows {item_id, images: [paths under /vol/eval], ...} -> /vol/eval/<name>.jsonl."""
    import sys
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from safetensors.torch import load_file
    sys.path.insert(0, "/opt/vggt")
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    model = VGGT()
    model.load_state_dict(load_file(hf_hub_download(VGGT_REPO, "model.safetensors", revision=VGGT_REV)), strict=True)
    model = model.to("cuda").eval()
    rows = [json.loads(l) for l in Path(f"{VOL}/eval/{name}_noposes.jsonl").read_text().splitlines() if l.strip()]
    rows = rows[:limit] if limit else rows
    for r in rows:
        ims = [pad_square(Image.open(f"{VOL}/eval/{p}").convert("RGB")).resize((518, 518), Image.Resampling.BICUBIC) for p in r["images"]]
        x = torch.from_numpy(np.stack([np.asarray(im, np.float32) / 255.0 for im in ims])).permute(0, 3, 1, 2)[None].cuda()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            agg, _ = model.aggregator(x)
            pose_enc = model.camera_head(agg)[-1]
        ext, _ = pose_encoding_to_extri_intri(pose_enc.float(), x.shape[-2:])
        ext = ext[0].cpu().numpy().astype(np.float64)
        R1, t1 = ext[0, :, :3], ext[0, :, 3]
        r["R"] = [(e[:, :3] @ R1.T).tolist() for e in ext]
        r["t"] = [(e[:, 3] - (e[:, :3] @ R1.T) @ t1).tolist() for e in ext]
    out = f"{VOL}/eval/{name}.jsonl" if not limit else f"{VOL}/eval/{name}_lim{limit}.jsonl"
    Path(out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    vol.commit()
    return {"n": len(rows), "out": out}


@app.local_entrypoint()
def eval_bundle_main(name: str, limit: int = 0):
    print(vggt_eval_bundle.remote(name=name, limit=limit))
