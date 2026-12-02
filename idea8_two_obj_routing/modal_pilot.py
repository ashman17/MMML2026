"""Idea 8 GPU evidence extraction (single L40S container). All decisions/readout happen locally afterwards.

Stages (one call):
  1. Router  : frozen Qwen3-VL-8B text-only on every free-form question (router.py, hash-locked).
  2. F1      : raw frozen Qwen3-VL-8B, 2 images + MC question (Idea 6 message format).   [fallback 1]
     F1p     : same + VGGT pose text (Idea 6 `vggt_heuristic`).                          [exploratory]
  3. Grounding: for each routed object phrase x each view: Qwen multi-candidate boxes -> SAM2 mask ->
               Qwen zoom-crop yes/no log-odds.  VGGT-1B on both views; every candidate mask is lifted
               into camera-1 coordinates with two variants (dp: depth head + camera head pose;
               ph: point head).  Oracle-mask arm lifts GT masks the same way.
  4. F2      : Idea 6 Act 8 `re10k_wb_lora_pose_text` (base Qwen3-VL-8B + LoRA, read-only volume).  [fallback 2]

Blinding: the container receives images, the k=1 question text, the 4 options, and (for the oracle arm
only) GT masks. It never receives gold answers, specs, or GT geometry. MMSI-Bench is never touched.

Run:  conda run -n 11777-project modal run idea8_two_obj_routing/modal_pilot.py --mode smoke
      conda run -n 11777-project modal run idea8_two_obj_routing/modal_pilot.py --mode full
"""
from __future__ import annotations

import io
import json
import math
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Any

import modal

HERE = Path(__file__).resolve().parent
MMML = HERE.parent

QWEN_REPO = "Qwen/Qwen3-VL-8B-Instruct"
QWEN_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
VGGT_REPO = "facebook/VGGT-1B"
VGGT_REV = "860abec7937da0a4c03c41d3c269c366e82abdf9"
SAM2_REPO = "facebook/sam2.1-hiera-large"
GDINO_REPO = "IDEA-Research/grounding-dino-base"
ACT8_ADAPTER = "/i6/act8_models/re10k_wb_lora_pose_text_seed42/lora_adapter"
VGGT_SIZE = 518

MULTI_CAND_LOC_PROMPT = (  # identical to idea7 v2
    'Find the object matching "{target}" in this image. '
    "If there are up to 2 plausible candidate objects in the scene, list the best match first and "
    "second-best match second. Return ONLY valid JSON:\n"
    '{{"candidates": [[x1, y1, x2, y2]]}} with integer coordinates in 0..1000.'
)
LOC_PROMPT_2D = (  # idea8: explicit 2D; Qwen3-VL sometimes answered idea7's prompt with 9-number 3D boxes
    'Find the object matching "{target}" in this image. If there are up to 2 plausible candidates, list the '
    "best match first. Output 2D image bounding boxes only (not 3D boxes) as JSON: "
    '[{{"bbox_2d": [x1, y1, x2, y2], "label": "{target}"}}] with integer coordinates in 0..1000.'
)
SINGLE_LOC_PROMPT = (  # idea7 single-box prompt, used as retry
    'Locate the single object matching "{target}" in this image. '
    "Focus carefully on color, shape, and object category to distinguish it from all other objects. "
    'Return ONLY valid JSON: {{"bbox_2d": [x1, y1, x2, y2]}} with integer coordinates in 0..1000.'
)
CROP_VERIFY_PROMPT = (  # identical to idea7 v2
    "Look closely at the object outlined in bright red in this zoomed crop (and shown in context in the "
    'full scene). Is this specific highlighted object the "{target}"? '
    "Answer with a single word only: yes or no."
)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.6.0", "torchvision==0.21.0", "transformers==4.57.3", "accelerate==1.10.1",
        "peft>=0.14.0,<0.18.0", "safetensors>=0.4.5", "huggingface_hub>=0.28.0", "pillow==11.3.0",
        "numpy>=1.26.0,<2.3.0", "scipy>=1.13.0", "einops>=0.8.0", "timm>=1.0.0", "qwen-vl-utils>=0.0.10",
    )
    .run_commands(
        "git clone https://github.com/facebookresearch/vggt.git /opt/vggt",
        "python -c 'import sys; sys.path.insert(0, \"/opt/vggt\"); from vggt.models.vggt import VGGT; print(\"VGGT ok\")'",
    )
    .env({"HF_HOME": "/vol/hf_cache", "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONPATH": "/root/pkg"})
    .add_local_file(str(HERE / "router.py"), "/root/pkg/router.py")
    .add_local_file(str(HERE / "router_v2.py"), "/root/pkg/router_v2.py")
    .add_local_file(str(HERE / "idea6_compat.py"), "/root/pkg/idea6_compat.py")
    .add_local_file(str(MMML / "idea7_ref_frame_grounder" / "geometry_utils.py"), "/root/pkg/geometry_utils.py")
)
app = modal.App("mmml-idea8-two-obj")
i6_vol = modal.Volume.from_name("mmml-idea6-geoground-vggt").read_only()
out_vol = modal.Volume.from_name("mmml-idea8-two-obj", create_if_missing=True)


def _parse_single_bbox_norm(box) -> list[float] | None:  # idea7 logic
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in box]
    except Exception:
        return None
    scale = 1.0 if max(x1, y1, x2, y2) <= 1.05 else 1000.0
    u0, v0, u1, v1 = x1 / scale, y1 / scale, x2 / scale, y2 / scale
    u0, u1 = max(0.0, min(u0, u1)), min(1.0, max(u0, u1))
    v0, v1 = max(0.0, min(v0, v1)), min(1.0, max(v0, v1))
    if (u1 - u0) >= 0.015 and (v1 - v0) >= 0.015 and (u1 - u0) * (v1 - v0) <= 0.85:
        return [u0, v0, u1, v1]
    return None


def _parse_candidate_boxes_norm(text: str) -> list[list[float]]:  # idea7 logic
    boxes: list[list[float]] = []
    for tup in re.findall(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]", text):
        b = _parse_single_bbox_norm([float(v) for v in tup])
        if b is not None and all(
            math.hypot(0.5 * (b[0] + b[2] - e[0] - e[2]), 0.5 * (b[1] + b[3] - e[1] - e[3])) > 0.06 for e in boxes
        ):
            boxes.append(b)
        if len(boxes) >= 2:
            break
    return boxes


@app.function(image=image, gpu="L40S", cpu=4, memory=49152, volumes={"/i6": i6_vol, "/vol": out_vol},
              timeout=5400, max_containers=1, retries=0)
def extract(payload: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as TF
    from PIL import Image, ImageDraw, ImageOps
    from safetensors.torch import load_file
    from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor, Qwen3VLForConditionalGeneration,
                              Sam2Model, Sam2Processor)
    import inspect

    sys.path.insert(0, "/opt/vggt")
    sys.path.insert(0, "/root/pkg")
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    import geometry_utils as G
    import idea6_compat as C
    import importlib
    RT = importlib.import_module({"v1": "router", "v2": "router_v2"}[payload.get("router_version", "v1")])

    dev = "cuda"
    T0 = time.monotonic()
    timings: dict[str, float] = {}
    items = payload["items"]
    rq = payload["router_questions"]
    out: dict[str, Any] = {"router": {}, "f1": {}, "f1p": {}, "f2": {}, "ground": {}, "meta": {}}

    def pad_square(b: bytes):
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(b))).convert("RGB")
        w, h = im.size
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), (0, 0, 0))
        canvas.paste(im, ((side - w) // 2, (side - h) // 2))
        return im, canvas.resize((VGGT_SIZE, VGGT_SIZE), Image.Resampling.BICUBIC), G.compute_content_rect(w, h, VGGT_SIZE)

    def mask_to_grid(png: bytes) -> np.ndarray:
        m = Image.open(io.BytesIO(png)).convert("L")
        w, h = m.size
        side = max(w, h)
        canvas = Image.new("L", (side, side), 0)
        canvas.paste(m, ((side - w) // 2, (side - h) // 2))
        return np.asarray(canvas.resize((VGGT_SIZE, VGGT_SIZE), Image.Resampling.NEAREST)) > 127

    prep = {}
    for it in items:
        o1, s1, r1 = pad_square(it["img1"])
        o2, s2, r2 = pad_square(it["img2"])
        prep[it["id"]] = {"orig": (o1, o2), "sq": (s1, s2), "rect": (r1, r2)}

    # ------------------------------------------------------------------ VGGT
    t = time.monotonic()
    snap = Path(f"/i6/hf_cache/hub/models--facebook--VGGT-1B/snapshots/{VGGT_REV}/model.safetensors")
    if not snap.exists():
        from huggingface_hub import hf_hub_download
        snap = Path(hf_hub_download(VGGT_REPO, "model.safetensors", revision=VGGT_REV))
    vggt = VGGT().eval()
    vggt.load_state_dict(load_file(str(snap)))
    vggt.to(dev)
    vg = {}
    for it in items:
        s1, s2 = prep[it["id"]]["sq"]
        arr = np.stack([np.asarray(s1), np.asarray(s2)], 0)
        inp = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).to(dev).float() / 255.0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            o = vggt(inp)
        ext, intr = pose_encoding_to_extri_intri(o["pose_enc"].float(), (VGGT_SIZE, VGGT_SIZE))
        ext = ext[0].float().cpu().numpy()
        intr = intr[0].float().cpu().numpy()
        depth = o["depth"][0, ..., 0].float().cpu().numpy()
        dconf = o["depth_conf"][0].float().cpu().numpy()
        wpts = o["world_points"][0].float().cpu().numpy()
        wconf = o["world_points_conf"][0].float().cpu().numpy()
        R21, t21 = G.relative_pose_from_vggt(ext)
        xyz = np.stack([G.unproject_depth_map(depth[k], intr[k]) for k in range(2)], 0)
        _, _, pose_diag = G.refine_pose_on_static_background(
            xyz[0], xyz[1], depth[1], intr[1], dconf[0], dconf[1], R21, t21)
        vg[it["id"]] = dict(ext=ext, intr=intr, depth=depth, dconf=dconf, wpts=wpts, wconf=wconf, R21=R21, t21=t21,
                            xyz=xyz, pose_diag=pose_diag)
    del vggt
    torch.cuda.empty_cache()
    timings["vggt"] = time.monotonic() - t
    geo_save = {iid: {"intr": v["intr"], "depth": v["depth"].astype(np.float16), "rect": [np.asarray(r) for r in prep[iid]["rect"]],
                      "R21": v["R21"], "t21": v["t21"]} for iid, v in vg.items()}
    if payload.get("vggt_only"):
        return {"vggt": geo_save, "meta": {"timings_s": timings, "n_items": len(items), "tag": payload["tag"]}}

    def lift(iid: str, view: int, mask: np.ndarray, rng) -> dict[str, Any] | None:
        """Lift a 518-grid mask in `view` (1|2) into camera-1 coords. dp and ph share the pixel selection."""
        v = vg[iid]
        k = view - 1
        rect = prep[iid]["rect"][k]
        H = W = VGGT_SIZE
        yy, xx = np.ogrid[:H, :W]
        inc = (xx >= rect[0]) & (xx < rect[2]) & (yy >= rect[1]) & (yy < rect[3])
        loc = v["xyz"][k]
        valid = inc & np.isfinite(loc).all(-1) & (loc[..., 2] > 1e-4) & (v["dconf"][k] > 0)
        m = mask & valid
        n_raw = int(m.sum())
        if n_raw < 8:
            return None
        z = loc[m][:, 2]
        q25, q75 = np.percentile(z, [25, 75])
        iqr_rel = float((q75 - q25) / max(float(np.median(z)), 1e-6))
        er = G.erode_binary_mask(m, radius_px=2, min_keep_pixels=8) & valid
        if int(er.sum()) < 8:
            er = m
        ys, xs = np.nonzero(er)
        cf = v["dconf"][k][ys, xs]
        keep = cf >= np.median(cf)
        if keep.sum() >= 4:
            ys, xs, cf = ys[keep], xs[keep], cf[keep]
        zz = loc[ys, xs, 2]
        near = zz <= np.median(zz) * 1.12
        if near.sum() >= 8:
            ys, xs, cf = ys[near], xs[near], cf[near]
        p_loc = loc[ys, xs]
        p_dp = p_loc if view == 1 else (p_loc - v["t21"]) @ v["R21"]   # R21^T (p - t21)
        p_ph = v["wpts"][k][ys, xs]
        sel = rng.choice(len(p_dp), size=min(600, len(p_dp)), replace=False)
        return {
            "view": view, "n_raw": n_raw, "n_sel": int(len(p_dp)), "iqr_rel": round(iqr_rel, 5),
            "mean_conf": float(np.mean(cf)), "rep_dp": np.median(p_dp, 0), "rep_ph": np.median(p_ph, 0),
            "pts_dp": p_dp[sel].astype(np.float32), "pts_ph": p_ph[sel].astype(np.float32),
            "uv": G.mask_centroid_uv(mask, rect), "area_frac": float(mask.sum()) / float((rect[2] - rect[0]) * (rect[3] - rect[1])),
        }

    # ------------------------------------------------------------------ Qwen
    t = time.monotonic()
    qsnap = Path(f"/i6/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/{QWEN_REV}")
    qpath = str(qsnap) if (qsnap / "config.json").exists() else QWEN_REPO
    qkw = {} if qpath != QWEN_REPO else {"revision": QWEN_REV}
    proc = AutoProcessor.from_pretrained(qpath, **qkw)
    tok = proc.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    qwen = Qwen3VLForConditionalGeneration.from_pretrained(qpath, torch_dtype=torch.bfloat16, attn_implementation="sdpa", **qkw).eval().to(dev)
    timings["qwen_load"] = time.monotonic() - t

    def gen_msgs(msgs, imgs, max_tok):
        ptxt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[ptxt], images=imgs if imgs else None, return_tensors="pt").to(dev)
        with torch.inference_mode():
            g = qwen.generate(**inp, max_new_tokens=max_tok, do_sample=False, pad_token_id=pad_id)
        return tok.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def ask(pils, txt, max_tok=80):
        content = [{"type": "image"} for _ in pils] + [{"type": "text", "text": txt}]
        return gen_msgs([{"role": "user", "content": content}], pils, max_tok)

    # 1. Router
    t = time.monotonic()
    for q in rq:
        raw = ask([], RT.build_prompt(q["question"]), 128)
        out["router"][q["key"]] = {"raw": raw, "parsed": RT.parse_reply(raw)}
    timings["router"] = time.monotonic() - t

    # 2. F1 / F1p
    t = time.monotonic()
    for it in items:
        o1, o2 = prep[it["id"]]["orig"]
        imgs = [C.resize_pil(o1), C.resize_pil(o2)]
        qtxt = C.mc_question(it["question"], it["options"])
        for key, pose in (("f1", None), ("f1p", C.format_vggt_heuristic_hint(vg[it["id"]]["R21"], vg[it["id"]]["t21"]))):
            r = gen_msgs(C.make_clean_messages(imgs, qtxt, pose, C.POST_PROMPT), imgs, 16)
            out[key][it["id"]] = {"raw": r, "pred": C.parse_answer_letter(r)[0]}
    timings["f1"] = time.monotonic() - t

    # 3. Grounding
    t = time.monotonic()
    sam_proc = Sam2Processor.from_pretrained(SAM2_REPO)
    sam = Sam2Model.from_pretrained(SAM2_REPO, torch_dtype=torch.bfloat16).eval().to(dev)
    yes_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")]
    no_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")]

    def mask_box(mask, rect):
        ys, xs = np.nonzero(mask)
        if len(xs) < 8:
            return None
        a = G.grid_xy_to_uv(float(xs.min()), float(ys.min()), rect)
        b = G.grid_xy_to_uv(float(xs.max()) + 1, float(ys.max()) + 1, rect)
        return None if (b[0] - a[0]) < 0.01 or (b[1] - a[1]) < 0.01 else [a[0], a[1], b[0], b[1]]

    def verify(full_pil, mask, rect, phrase) -> float:
        bn = mask_box(mask, rect)
        if bn is None:
            return -10.0
        full = full_pil.resize((VGGT_SIZE, VGGT_SIZE), Image.Resampling.BICUBIC)
        # full_pil is unpadded; draw on padded grid version for consistent coordinates
        side = max(full_pil.size)
        cv = Image.new("RGB", (side, side), (0, 0, 0))
        cv.paste(full_pil, ((side - full_pil.size[0]) // 2, (side - full_pil.size[1]) // 2))
        full = cv.resize((VGGT_SIZE, VGGT_SIZE), Image.Resampling.BICUBIC)
        d = ImageDraw.Draw(full)
        gx0, gy0 = G.uv_to_grid_xy([bn[0], bn[1]], rect)
        gx1, gy1 = G.uv_to_grid_xy([bn[2], bn[3]], rect)
        d.rectangle([gx0, gy0, gx1, gy1], outline=(255, 30, 30), width=4)
        cx, cy = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
        half = max(48.0, 0.85 * max(gx1 - gx0, gy1 - gy0))
        crop = full.crop((max(0, int(cx - half)), max(0, int(cy - half)), min(VGGT_SIZE, int(cx + half)), min(VGGT_SIZE, int(cy + half))))
        crop = crop.resize((256, 256), Image.Resampling.BICUBIC)
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": CROP_VERIFY_PROMPT.format(target=phrase)}]}]
        ptxt = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[ptxt], images=[crop, full.resize((384, 384), Image.Resampling.BICUBIC)], return_tensors="pt").to(dev)
        with torch.inference_mode():
            lp = TF.log_softmax(qwen(**inp).logits[0, -1].float(), dim=-1)
        py = torch.logsumexp(lp[yes_ids], 0)
        pn = torch.logsumexp(lp[no_ids], 0)
        return float(py - pn)

    def sam_mask(sq_pil, box, rect):
        gx0, gy0 = G.uv_to_grid_xy([box[0], box[1]], rect)
        gx1, gy1 = G.uv_to_grid_xy([box[2], box[3]], rect)
        inp = sam_proc(images=sq_pil, input_boxes=[[[float(gx0), float(gy0), float(gx1), float(gy1)]]], return_tensors="pt").to(dev)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            o = sam(**inp, multimask_output=True)
        pm = sam_proc.post_process_masks(o.pred_masks.float().cpu(), inp["original_sizes"])[0]
        masks = (pm[0] if pm.ndim == 4 else pm).float().numpy()
        iou = o.iou_scores.float().cpu()
        scores = (iou[0, 0] if iou.ndim == 3 else iou[0]).numpy()
        area = max(1.0, (gx1 - gx0) * (gy1 - gy0))
        best, bs = None, -1e9
        for mc, sc in zip(masks, scores):
            mb = np.asarray(mc) > 0.0
            if 0.12 <= float(mb.sum()) / area <= 1.05 and float(sc) > bs:
                best, bs = mb, float(sc)
        if best is None:
            best = np.asarray(masks[int(np.argmax(scores))]) > 0.0
        if int(best.sum()) < 16:
            best = G.box_norm_to_mask(box, rect, VGGT_SIZE, 0.65)
        return best

    gd_proc = AutoProcessor.from_pretrained(GDINO_REPO)
    gd = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_REPO).eval().to(dev)
    _gd_sig = inspect.signature(gd_proc.post_process_grounded_object_detection).parameters

    def gdino_boxes(pil, phrase):  # idea7 v2 settings
        im = pil.resize((512, 512), Image.Resampling.BICUBIC)
        inp = gd_proc(images=[im], text=[f"{phrase.strip().rstrip('.')}."], return_tensors="pt").to(dev)
        with torch.inference_mode():
            o = gd(**inp)
        kw = {"text_threshold": 0.12, "target_sizes": [(512, 512)]}
        kw["threshold" if "threshold" in _gd_sig else "box_threshold"] = 0.12
        rd = gd_proc.post_process_grounded_object_detection(o, inp.input_ids, **kw)[0]
        keep = []
        for b, sc in sorted(zip(rd["boxes"].cpu().numpy() / 512.0, rd["scores"].cpu().numpy()), key=lambda x: -float(x[1])):
            u0, v0, u1, v1 = [float(np.clip(c, 0, 1)) for c in b]
            if 0.005 <= (u1 - u0) * (v1 - v0) <= 0.75:
                keep.append(([u0, v0, u1, v1], float(sc)))
            if len(keep) >= 2:
                break
        return keep

    rng = np.random.default_rng(8)
    for it in items:
        iid = it["id"]
        P = prep[iid]
        routed = out["router"][it["route_key"]]["parsed"]
        g: dict[str, Any] = {"phrases": {"B": routed.get("target"), "A": routed.get("anchor"), "C": routed.get("premise")},
                             "cands": {}, "oracle": {}, "loc_raw": {}}
        for role, phrase in g["phrases"].items():
            if not phrase:
                continue
            cl = []
            for view in (1, 2):
                pil = P["orig"][view - 1]
                raw = ask([pil], LOC_PROMPT_2D.format(target=phrase), 120)
                boxes = [(b, "qwen") for b in _parse_candidate_boxes_norm(raw)]
                if not boxes:  # Qwen3-VL emitted 3D boxes on some Hypersim renders: retry on a 640-px resize
                    small = pil.resize((640, round(640 * pil.size[1] / pil.size[0])), Image.Resampling.BICUBIC)
                    r2 = ask([small], LOC_PROMPT_2D.format(target=phrase), 120)
                    raw = raw + "\n||RETRY640||\n" + r2
                    boxes = [(b, "qwen640") for b in _parse_candidate_boxes_norm(r2)]
                for b, sc in gdino_boxes(pil, phrase):
                    if all(math.hypot(0.5 * (b[0] + b[2] - e[0] - e[2]), 0.5 * (b[1] + b[3] - e[1] - e[3])) > 0.06 for e, _ in boxes):
                        boxes.append((b, f"gdino:{sc:.2f}"))
                g["loc_raw"][f"{role}{view}"] = raw
                for rank, (box, src) in enumerate(boxes):
                    m = sam_mask(P["sq"][view - 1], box, P["rect"][view - 1])
                    lo = verify(P["orig"][view - 1], m, P["rect"][view - 1], phrase)
                    lf = lift(iid, view, m, rng)
                    cl.append({"view": view, "rank": rank, "src": src, "box": box, "logodds": lo, "lift": lf,
                               "mask_bits": np.packbits(m), "raw": raw})
            g["cands"][role] = cl
        for role, (view, png) in it.get("oracle_masks", {}).items():
            g["oracle"][role] = lift(iid, view, mask_to_grid(png), rng)
        v = vg[iid]
        # scene clouds for floor/up fitting (camera-1 coordinates)
        clouds = {}
        for k in (0, 1):
            loc = v["xyz"][k][::4, ::4].reshape(-1, 3)
            cf = v["dconf"][k][::4, ::4].reshape(-1)
            ok = np.isfinite(loc).all(-1) & (loc[:, 2] > 1e-4) & (cf > np.median(cf))
            p = loc[ok]
            p = p if k == 0 else (p - v["t21"]) @ v["R21"]
            ph = v["wpts"][k][::4, ::4].reshape(-1, 3)[ok]
            s = rng.choice(len(p), size=min(8000, len(p)), replace=False)
            clouds[k + 1] = {"dp": p[s].astype(np.float32), "ph": ph[s].astype(np.float32)}
        g["clouds"] = clouds
        g["vggt"] = geo_save[iid]
        g["pose"] = {"R21": v["R21"], "t21": v["t21"], "pose_diag": v["pose_diag"],
                     "med_depth1": float(np.median(v["depth"][0][v["depth"][0] > 1e-4]))}
        out["ground"][iid] = g
    timings["grounding"] = time.monotonic() - t

    # 4. F2 (Act 8 LoRA)
    t = time.monotonic()
    del qwen
    torch.cuda.empty_cache()
    from peft import PeftModel
    base = Qwen3VLForConditionalGeneration.from_pretrained(qpath, torch_dtype=torch.bfloat16, attn_implementation="sdpa", **qkw).to(dev)
    qwen = PeftModel.from_pretrained(base, ACT8_ADAPTER).eval()
    for it in items:
        o1, o2 = prep[it["id"]]["orig"]
        imgs = [C.resize_pil(o1), C.resize_pil(o2)]
        pose = C.format_vggt_heuristic_hint(vg[it["id"]]["R21"], vg[it["id"]]["t21"])
        msgs = C.make_clean_messages(imgs, C.mc_question(it["question"], it["options"]), pose, C.POST_PROMPT)
        ptxt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = {k: x.to(dev) for k, x in proc(text=[ptxt], images=imgs, return_tensors="pt").items()}
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gi = qwen.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=pad_id)
        r = tok.decode(gi[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        out["f2"][it["id"]] = {"raw": r, "pred": C.parse_answer_letter(r)[0]}
    timings["f2"] = time.monotonic() - t

    timings["total"] = time.monotonic() - T0
    out["meta"] = {"timings_s": timings, "n_items": len(items), "n_router": len(rq), "tag": payload["tag"]}
    d = Path("/vol") / payload["tag"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "evidence.pkl").write_bytes(pickle.dumps(out))
    out_vol.commit()
    return out


@app.local_entrypoint()
def main(mode: str = "smoke", cohort: str = "cohort", router: str = "v1", qdir: str = "router_eval"):
    import hashlib

    if mode == "vggt_only":  # recompute intrinsics/depth for spent dev cohorts (comma-separated cohort dirs)
        blinded = []
        for cdir in cohort.split(","):
            for it in [json.loads(l) for l in (HERE / cdir / "items.jsonl").read_text().splitlines()]:
                blinded.append({"id": it["id"], "img1": (HERE / cdir / it["views"][0]["image"]).read_bytes(),
                                "img2": (HERE / cdir / it["views"][1]["image"]).read_bytes()})
        tag = f"run_vggt_only_{time.strftime('%Y%m%d_%H%M%S')}"
        res = extract.remote({"items": blinded, "router_questions": [], "tag": tag, "vggt_only": True})
        dst = HERE / "results" / tag
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "evidence.pkl").write_bytes(pickle.dumps(res))
        print("saved", dst)
        return

    lock = json.loads((HERE / "lock.json").read_text())
    rfile, rkey = {"v1": ("router.py", "router_py_sha256"), "v2": ("router_v2.py", "router_v2_py_sha256")}[router]
    assert hashlib.sha256((HERE / rfile).read_bytes()).hexdigest() == lock[rkey], f"{rfile} changed after lock"
    fz = json.loads((HERE / cohort / "freeze.json").read_text())
    assert hashlib.sha256((HERE / cohort / "items.jsonl").read_bytes()).hexdigest() == fz["items_jsonl_sha256"], "cohort changed after freeze"
    items = [json.loads(l) for l in (HERE / cohort / "items.jsonl").read_text().splitlines()]
    paras = [json.loads(l) for l in (HERE / qdir / "paraphrases.jsonl").read_text().splitlines() if l.strip()]
    rq = [{"key": f"{p['item']}#{p['k']}", "question": p["question"]} for p in paras]
    q1 = {p["item"]: p["question"] for p in paras if p["k"] == 1}
    if mode == "smoke":
        items = [it for it in items if it["split"] == "calib"][:2]
        keep = {it["id"] for it in items}
        rq = [q for q in rq if q["key"].split("#")[0] in keep] + [q for q in rq if q["key"].startswith("under-")][:2]
    blinded = []
    for it in items:
        b = {"id": it["id"], "img1": (HERE / cohort / it["views"][0]["image"]).read_bytes(),
             "img2": (HERE / cohort / it["views"][1]["image"]).read_bytes(),
             "question": q1[it["id"]], "options": it["options"], "route_key": f"{it['id']}#1",
             "oracle_masks": {role: (v, (HERE / cohort / f"images/{it['id']}/mask_{role}.png").read_bytes())
                              for role, v in it["gt_evidence"]["object_view"].items()}}
        blinded.append(b)
    tag = f"run_{mode}_{cohort}_{router}_{time.strftime('%Y%m%d_%H%M%S')}"
    res = extract.remote({"items": blinded, "router_questions": rq, "tag": tag, "router_version": router})
    dst = HERE / "results" / tag
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "evidence.pkl").write_bytes(pickle.dumps(res))
    print(json.dumps(res["meta"], indent=1))
    print("saved", dst)
