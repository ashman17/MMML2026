"""Idea 8 round 4 (PLAN_recall.md): candidate-generation recall on the SPENT dev cohorts only.

One GPU call per cohort: VGGT -> router v2 (k=1 questions) -> per phrase x view, boxes from every source
(qwen, qwen640, gdino2 = current extractor; gdino8, owl5, qtile, qall = new) -> box dedup (IoU>0.8, source
sets unioned) -> SAM2, all 3 multimask outputs kept (dedup mask IoU>0.85; `sam_pick` flags the mask the
current rule would choose) -> verify log-odds -> lift.  Oracle-mask lifts, clouds and pose as in modal_pilot.py.
F1/F2 are not recomputed (images/questions are identical to the stored runs).

The helpers below are verbatim copies of modal_pilot.py (lift, verify, sam scoring, prompts, parsers);
only candidate generation differs.

Run:  conda run -n 11777-project modal run idea8_two_obj_routing/modal_recall.py --mode smoke
      conda run -n 11777-project modal run idea8_two_obj_routing/modal_recall.py --mode dev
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
sys.path.insert(0, str(HERE))
from modal_pilot import (CROP_VERIFY_PROMPT, GDINO_REPO, LOC_PROMPT_2D, QWEN_REPO, QWEN_REV, SAM2_REPO,  # noqa: E402
                         VGGT_REPO, VGGT_REV, VGGT_SIZE, _parse_candidate_boxes_norm, _parse_single_bbox_norm)

OWL_REPO = "google/owlv2-large-patch14-ensemble"
ALL_LOC_PROMPT = (
    'Find every object matching "{target}" in this image (up to 4 instances). Output 2D image bounding boxes '
    'only (not 3D boxes) as JSON: [{{"bbox_2d": [x1, y1, x2, y2], "label": "{target}"}}, ...] with integer '
    "coordinates in 0..1000."
)
TILES = [(0.0, 0.0), (0.4, 0.0), (0.0, 0.4), (0.4, 0.4)]  # top-left corners; each tile 0.6 x 0.6
TILE = 0.6

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.6.0", "torchvision==0.21.0", "transformers==4.57.3", "accelerate==1.10.1",
        "safetensors>=0.4.5", "huggingface_hub>=0.28.0", "pillow==11.3.0",
        "numpy>=1.26.0,<2.3.0", "scipy>=1.13.0", "einops>=0.8.0", "timm>=1.0.0", "qwen-vl-utils>=0.0.10",
    )
    .run_commands(
        "git clone https://github.com/facebookresearch/vggt.git /opt/vggt",
        "python -c 'import sys; sys.path.insert(0, \"/opt/vggt\"); from vggt.models.vggt import VGGT; print(\"VGGT ok\")'",
    )
    .env({"HF_HOME": "/vol/hf_cache", "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONPATH": "/root/pkg"})
    .add_local_file(str(HERE / "router_v2.py"), "/root/pkg/router_v2.py")
    .add_local_file(str(HERE / "router.py"), "/root/pkg/router.py")
    .add_local_file(str(HERE / "idea6_compat.py"), "/root/pkg/idea6_compat.py")
    .add_local_file(str(HERE / "modal_pilot.py"), "/root/pkg/modal_pilot.py")
    .add_local_file(str(MMML / "idea7_ref_frame_grounder" / "geometry_utils.py"), "/root/pkg/geometry_utils.py")
)
app = modal.App("mmml-idea8-recall")
i6_vol = modal.Volume.from_name("mmml-idea6-geoground-vggt").read_only()
out_vol = modal.Volume.from_name("mmml-idea8-two-obj", create_if_missing=True)


def _parse_boxes_cap(text: str, cap: int) -> list[list[float]]:
    boxes: list[list[float]] = []
    for tup in re.findall(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]", text):
        b = _parse_single_bbox_norm([float(v) for v in tup])
        if b is not None and all(
            math.hypot(0.5 * (b[0] + b[2] - e[0] - e[2]), 0.5 * (b[1] + b[3] - e[1] - e[3])) > 0.06 for e in boxes
        ):
            boxes.append(b)
        if len(boxes) >= cap:
            break
    return boxes


def _box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / max(u, 1e-9)


@app.function(image=image, gpu="L40S", cpu=4, memory=49152, volumes={"/i6": i6_vol, "/vol": out_vol},
              timeout=7200, max_containers=1, retries=0)
def extract_recall(payload: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as TF
    from PIL import Image, ImageDraw, ImageOps
    from safetensors.torch import load_file
    from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor, Owlv2ForObjectDetection,
                              Owlv2Processor, Qwen3VLForConditionalGeneration, Sam2Model, Sam2Processor)
    import inspect

    sys.path.insert(0, "/opt/vggt")
    sys.path.insert(0, "/root/pkg")
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    import geometry_utils as G
    import router_v2 as RT

    dev = "cuda"
    T0 = time.monotonic()
    timings: dict[str, float] = {}
    items = payload["items"]
    out: dict[str, Any] = {"router": {}, "ground": {}, "meta": {}}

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

    # ------------------------------------------------------------------ VGGT (as modal_pilot)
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

    def lift(iid: str, view: int, mask: np.ndarray, rng) -> dict[str, Any] | None:  # verbatim modal_pilot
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
        p_dp = p_loc if view == 1 else (p_loc - v["t21"]) @ v["R21"]
        p_ph = v["wpts"][k][ys, xs]
        sel = rng.choice(len(p_dp), size=min(600, len(p_dp)), replace=False)
        return {
            "view": view, "n_raw": n_raw, "n_sel": int(len(p_dp)), "iqr_rel": round(iqr_rel, 5),
            "mean_conf": float(np.mean(cf)), "rep_dp": np.median(p_dp, 0), "rep_ph": np.median(p_ph, 0),
            "pts_dp": p_dp[sel].astype(np.float32), "pts_ph": p_ph[sel].astype(np.float32),
            "uv": G.mask_centroid_uv(mask, rect), "area_frac": float(mask.sum()) / float((rect[2] - rect[0]) * (rect[3] - rect[1])),
        }

    # ------------------------------------------------------------------ Qwen + router v2
    t = time.monotonic()
    qsnap = Path(f"/i6/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/{QWEN_REV}")
    qpath = str(qsnap) if (qsnap / "config.json").exists() else QWEN_REPO
    qkw = {} if qpath != QWEN_REPO else {"revision": QWEN_REV}
    proc = AutoProcessor.from_pretrained(qpath, **qkw)
    tok = proc.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    qwen = Qwen3VLForConditionalGeneration.from_pretrained(qpath, torch_dtype=torch.bfloat16, attn_implementation="sdpa", **qkw).eval().to(dev)

    def gen_msgs(msgs, imgs, max_tok):
        ptxt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[ptxt], images=imgs if imgs else None, return_tensors="pt").to(dev)
        with torch.inference_mode():
            g = qwen.generate(**inp, max_new_tokens=max_tok, do_sample=False, pad_token_id=pad_id)
        return tok.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def ask(pils, txt, max_tok=80):
        content = [{"type": "image"} for _ in pils] + [{"type": "text", "text": txt}]
        return gen_msgs([{"role": "user", "content": content}], pils, max_tok)

    for it in items:
        raw = ask([], RT.build_prompt(it["question"]), 128)
        out["router"][it["route_key"]] = {"raw": raw, "parsed": RT.parse_reply(raw)}
    timings["router"] = time.monotonic() - t

    # ------------------------------------------------------------------ detectors / SAM
    sam_proc = Sam2Processor.from_pretrained(SAM2_REPO)
    sam = Sam2Model.from_pretrained(SAM2_REPO, torch_dtype=torch.bfloat16).eval().to(dev)
    gd_proc = AutoProcessor.from_pretrained(GDINO_REPO)
    gd = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_REPO).eval().to(dev)
    _gd_sig = inspect.signature(gd_proc.post_process_grounded_object_detection).parameters
    owl_proc = Owlv2Processor.from_pretrained(OWL_REPO)
    owl = Owlv2ForObjectDetection.from_pretrained(OWL_REPO).eval().to(dev)
    yes_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")]
    no_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")]

    def mask_box(mask, rect):
        ys, xs = np.nonzero(mask)
        if len(xs) < 8:
            return None
        a = G.grid_xy_to_uv(float(xs.min()), float(ys.min()), rect)
        b = G.grid_xy_to_uv(float(xs.max()) + 1, float(ys.max()) + 1, rect)
        return None if (b[0] - a[0]) < 0.01 or (b[1] - a[1]) < 0.01 else [a[0], a[1], b[0], b[1]]

    def verify(full_pil, mask, rect, phrase) -> float:  # verbatim modal_pilot
        bn = mask_box(mask, rect)
        if bn is None:
            return -10.0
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
        return float(torch.logsumexp(lp[yes_ids], 0) - torch.logsumexp(lp[no_ids], 0))

    def sam_masks(sq_pil, box, rect):
        """All 3 multimask outputs + index of the one modal_pilot.sam_mask would pick."""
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
        mbs = [np.asarray(mc) > 0.0 for mc in masks]
        pick, bs = None, -1e9
        for i, (mb, sc) in enumerate(zip(mbs, scores)):
            if 0.12 <= float(mb.sum()) / area <= 1.05 and float(sc) > bs:
                pick, bs = i, float(sc)
        if pick is None:
            pick = int(np.argmax(scores))
        res = []
        for i, mb in enumerate(mbs):
            if int(mb.sum()) < 16:
                if i == pick:
                    mb = G.box_norm_to_mask(box, rect, VGGT_SIZE, 0.65)
                else:
                    continue
            res.append((mb, i == pick, float(scores[i])))
        return res

    def gdino(pil, phrase, native: bool, thr: float, topk: int):
        im = pil if native else pil.resize((512, 512), Image.Resampling.BICUBIC)
        W, Hh = im.size
        inp = gd_proc(images=[im], text=[f"{phrase.strip().rstrip('.')}."], return_tensors="pt").to(dev)
        with torch.inference_mode():
            o = gd(**inp)
        kw = {"text_threshold": thr, "target_sizes": [(Hh, W)]}
        kw["threshold" if "threshold" in _gd_sig else "box_threshold"] = thr
        rd = gd_proc.post_process_grounded_object_detection(o, inp.input_ids, **kw)[0]
        keep = []
        for b, sc in sorted(zip(rd["boxes"].cpu().numpy(), rd["scores"].cpu().numpy()), key=lambda x: -float(x[1])):
            u0, v0, u1, v1 = float(np.clip(b[0] / W, 0, 1)), float(np.clip(b[1] / Hh, 0, 1)), float(np.clip(b[2] / W, 0, 1)), float(np.clip(b[3] / Hh, 0, 1))
            if 0.005 <= (u1 - u0) * (v1 - v0) <= 0.75:
                keep.append(([u0, v0, u1, v1], float(sc)))
            if len(keep) >= topk:
                break
        return keep

    def owl5(pil, phrase):
        W, Hh = pil.size
        side = max(W, Hh)
        inp = owl_proc(text=[[f"a photo of a {phrase.strip()}"]], images=pil, return_tensors="pt").to(dev)
        with torch.inference_mode():
            o = owl(**inp)
        rd = owl_proc.post_process_object_detection(o, threshold=0.05, target_sizes=torch.tensor([[side, side]], device=dev))[0]
        keep = []
        for b, sc in sorted(zip(rd["boxes"].float().cpu().numpy(), rd["scores"].float().cpu().numpy()), key=lambda x: -float(x[1])):
            u0, v0, u1, v1 = float(np.clip(b[0] / W, 0, 1)), float(np.clip(b[1] / Hh, 0, 1)), float(np.clip(b[2] / W, 0, 1)), float(np.clip(b[3] / Hh, 0, 1))
            if 0.005 <= (u1 - u0) * (v1 - v0) <= 0.75:
                if all(_box_iou([u0, v0, u1, v1], e) < 0.7 for e, _ in keep):
                    keep.append(([u0, v0, u1, v1], float(sc)))
            if len(keep) >= 5:
                break
        return keep

    def boxes_for(pil, phrase):
        """List of (box, src, raw/score) from every source, in fixed order."""
        res, raws = [], {}
        raw = ask([pil], LOC_PROMPT_2D.format(target=phrase), 120)
        raws["qwen"] = raw
        bq = _parse_candidate_boxes_norm(raw)
        res += [(b, "qwen") for b in bq]
        if not bq:
            small = pil.resize((640, round(640 * pil.size[1] / pil.size[0])), Image.Resampling.BICUBIC)
            r2 = ask([small], LOC_PROMPT_2D.format(target=phrase), 120)
            raws["qwen640"] = r2
            res += [(b, "qwen640") for b in _parse_candidate_boxes_norm(r2)]
        res += [(b, "gdino2") for b, _ in gdino(pil, phrase, native=False, thr=0.12, topk=2)]
        res += [(b, "gdino8") for b, _ in gdino(pil, phrase, native=True, thr=0.08, topk=8)]
        res += [(b, "owl5") for b, _ in owl5(pil, phrase)]
        W, Hh = pil.size
        for (tx, ty) in TILES:
            tile = pil.crop((int(tx * W), int(ty * Hh), int((tx + TILE) * W), int((ty + TILE) * Hh)))
            r = ask([tile], LOC_PROMPT_2D.format(target=phrase), 120)
            raws[f"qtile{tx}{ty}"] = r
            for b in _parse_candidate_boxes_norm(r):
                res.append(([tx + TILE * b[0], ty + TILE * b[1], tx + TILE * b[2], ty + TILE * b[3]], "qtile"))
        r = ask([pil], ALL_LOC_PROMPT.format(target=phrase), 200)
        raws["qall"] = r
        res += [(b, "qall") for b in _parse_boxes_cap(r, 4)]
        merged: list[dict] = []
        for b, src in res:
            for m in merged:
                if _box_iou(b, m["box"]) > 0.8:
                    m["srcs"].add(src)
                    break
            else:
                merged.append({"box": b, "srcs": {src}, "first_src": src})
        return merged, raws

    t = time.monotonic()
    rng = np.random.default_rng(8)
    n_verify = 0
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
                merged, raws = boxes_for(pil, phrase)
                g["loc_raw"][f"{role}{view}"] = raws
                for bi, mb in enumerate(merged):
                    kept = []
                    for mask, is_pick, sc in sam_masks(P["sq"][view - 1], mb["box"], P["rect"][view - 1]):
                        dup = next((k for k in kept if (k["m"] & mask).sum() / max(1, (k["m"] | mask).sum()) > 0.85), None)
                        if dup is not None:
                            dup["pick"] = dup["pick"] or is_pick
                            continue
                        kept.append({"m": mask, "pick": is_pick, "sc": sc})
                    for k in kept:
                        lo = verify(P["orig"][view - 1], k["m"], P["rect"][view - 1], phrase)
                        n_verify += 1
                        lf = lift(iid, view, k["m"], rng)
                        cl.append({"view": view, "rank": bi, "src": mb["first_src"], "srcs": sorted(mb["srcs"]),
                                   "box": mb["box"], "sam_pick": k["pick"], "sam_score": k["sc"], "logodds": lo,
                                   "lift": lf, "mask_bits": np.packbits(k["m"])})
            g["cands"][role] = cl
        for role, (view, png) in it.get("oracle_masks", {}).items():
            g["oracle"][role] = lift(iid, view, mask_to_grid(png), rng)
        v = vg[iid]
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
        print(f"{iid} done  {time.monotonic() - T0:.0f}s  verify={n_verify}", flush=True)
    timings["grounding"] = time.monotonic() - t
    timings["total"] = time.monotonic() - T0
    out["meta"] = {"timings_s": timings, "n_items": len(items), "n_verify": n_verify, "tag": payload["tag"]}
    d = Path("/vol") / payload["tag"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "evidence.pkl").write_bytes(pickle.dumps(out))
    out_vol.commit()
    return out


DEV = [("cohort", "router_eval", ("calib", "test")), ("cohort_v2", "router_eval_r", ("test",))]


@app.local_entrypoint()
def main(mode: str = "smoke"):
    import hashlib

    lock = json.loads((HERE / "lock.json").read_text())
    assert hashlib.sha256((HERE / "router_v2.py").read_bytes()).hexdigest() == lock["router_v2_py_sha256"], "router_v2 changed"
    assert "recall" not in lock, "recall config already locked"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for cohort, qdir, splits in DEV:
        fz = json.loads((HERE / cohort / "freeze.json").read_text())
        assert hashlib.sha256((HERE / cohort / "items.jsonl").read_bytes()).hexdigest() == fz["items_jsonl_sha256"]
        items = [json.loads(l) for l in (HERE / cohort / "items.jsonl").read_text().splitlines()]
        items = [it for it in items if it["split"] in splits]
        q1 = {json.loads(l)["item"]: json.loads(l)["question"] for l in (HERE / qdir / "paraphrases.jsonl").read_text().splitlines()
              if l.strip() and json.loads(l)["k"] == 1}
        if mode == "smoke":
            items = items[:1]
        blinded = [{"id": it["id"], "img1": (HERE / cohort / it["views"][0]["image"]).read_bytes(),
                    "img2": (HERE / cohort / it["views"][1]["image"]).read_bytes(),
                    "question": q1[it["id"]], "route_key": f"{it['id']}#1",
                    "oracle_masks": {role: (v, (HERE / cohort / f"images/{it['id']}/mask_{role}.png").read_bytes())
                                     for role, v in it["gt_evidence"]["object_view"].items()}} for it in items]
        tag = f"recall_{mode}_{cohort}_{stamp}"
        res = extract_recall.remote({"items": blinded, "tag": tag})
        dst = HERE / "results" / tag
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "evidence.pkl").write_bytes(pickle.dumps(res))
        print(json.dumps(res["meta"], indent=1))
        print("saved", dst)
