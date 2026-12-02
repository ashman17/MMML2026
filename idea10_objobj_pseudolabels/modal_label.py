"""P5 labeler: one pass per view pair -> evidence for BOTH labelers (one-pass O and grounder G).

Per pair (container never sees GT; it receives two images only):
  1. VGGT-1B on the black-padded square pair at 518 px (= SAT feature cache protocol and = idea8 grounder):
     relative pose (R2, t2) for pose text, depth-head camera-1 points (grounder lift, 'dp'), and the 8x8
     confidence-pooled point-head grid in camera-1 coordinates (= idea6 cache `pts_cam1`, one-pass lift).
  2. Names: Qwen3-VL-8B + idea6 DETECT_PROMPT on each view (padded 512 px), greedy.
  3. O: idea6 lift_box_to_3d of each detection on the 8x8 grid of its own view.
  4. G: every unique name (max 4 per pair) grounded in both views with the LOCKED idea8 recall configuration
     (sources qwen [+qwen640 fallback], gdino2, qtile; SAM all3; crop-verify log-odds; lift 'dp') and the
     locked identity selector (d_rel 0.15, occ_tol 0.1, tau_lo -2). Candidate generation, SAM, verify and lift
     are verbatim copies of idea8_two_obj_routing/modal_recall.py (sources not in the locked config skipped).
All readouts, gating and GT checks happen locally (labels.py).

  conda run -n 11777-project modal run idea10_objobj_pseudolabels/modal_label.py --pairs data/batch_smoke.jsonl --tag smoke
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
I8 = MMML / "idea8_two_obj_routing"
sys.path.insert(0, str(I8))
from modal_pilot import (CROP_VERIFY_PROMPT, GDINO_REPO, LOC_PROMPT_2D, QWEN_REPO, QWEN_REV, SAM2_REPO,  # noqa: E402
                         VGGT_REPO, VGGT_REV, VGGT_SIZE, _parse_candidate_boxes_norm)

TILES = [(0.0, 0.0), (0.4, 0.0), (0.0, 0.4), (0.4, 0.4)]
TILE = 0.6
MAX_NAMES = 4
D_REL, OCC_TOL = 0.15, 0.1  # idea8 lock.json["recall"]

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
    .add_local_file(str(I8 / "router_v2.py"), "/root/pkg/router_v2.py")
    .add_local_file(str(I8 / "router.py"), "/root/pkg/router.py")
    .add_local_file(str(I8 / "idea6_compat.py"), "/root/pkg/idea6_compat.py")
    .add_local_file(str(I8 / "modal_pilot.py"), "/root/pkg/modal_pilot.py")
    .add_local_file(str(I8 / "identity.py"), "/root/pkg/identity.py")
    .add_local_file(str(MMML / "idea7_ref_frame_grounder" / "geometry_utils.py"), "/root/pkg/geometry_utils.py")
    .add_local_file(str(HERE / "idea6_copy.py"), "/root/pkg/idea6_copy.py")
)
app = modal.App("mmml-idea10-p5-label")
i6_vol = modal.Volume.from_name("mmml-idea6-geoground-vggt").read_only()
p5_vol = modal.Volume.from_name("mmml-idea10-p5", create_if_missing=True)


def _box_iou(a, b):  # verbatim modal_recall
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / max(u, 1e-9)


@app.function(image=image, gpu="L40S", cpu=4, memory=49152, volumes={"/i6": i6_vol, "/vol": p5_vol},
              timeout=6 * 3600, max_containers=6, retries=0)
def label_batch(payload: dict[str, Any]) -> dict[str, Any]:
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
    import identity as IDN
    import idea6_copy as I6

    dev = "cuda"
    T0 = time.monotonic()
    pairs = payload["pairs"]
    out: dict[str, Any] = {}
    selector = IDN.make_selector(D_REL, OCC_TOL)

    def pad_square(b: bytes):
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(b))).convert("RGB")
        w, h = im.size
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), (0, 0, 0))
        canvas.paste(im, ((side - w) // 2, (side - h) // 2))
        return im, canvas.resize((VGGT_SIZE, VGGT_SIZE), Image.Resampling.BICUBIC), G.compute_content_rect(w, h, VGGT_SIZE)

    prep = {}
    for p in pairs:
        o1, s1, r1 = pad_square(p["img1"])
        o2, s2, r2 = pad_square(p["img2"])
        prep[p["pair_id"]] = {"orig": (o1, o2), "sq": (s1, s2), "rect": (r1, r2), "raw": (p["img1"], p["img2"])}

    # ------------------------------------------------------------------ VGGT
    snap = Path(f"/i6/hf_cache/hub/models--facebook--VGGT-1B/snapshots/{VGGT_REV}/model.safetensors")
    if not snap.exists():
        from huggingface_hub import hf_hub_download
        snap = Path(hf_hub_download(VGGT_REPO, "model.safetensors", revision=VGGT_REV))
    vggt = VGGT().eval()
    vggt.load_state_dict(load_file(str(snap)))
    vggt.to(dev)
    vg = {}
    for pid, P in prep.items():
        arr = np.stack([np.asarray(P["sq"][0]), np.asarray(P["sq"][1])], 0)
        inp = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).to(dev).float() / 255.0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            o = vggt(inp)
        extT, intrT = pose_encoding_to_extri_intri(o["pose_enc"].float(), (VGGT_SIZE, VGGT_SIZE))
        ext = extT[0].float().cpu().numpy()
        intr = intrT[0].float().cpu().numpy()
        depth = o["depth"][0, ..., 0].float().cpu().numpy()
        dconf = o["depth_conf"][0].float().cpu().numpy()
        wpts = o["world_points"][0].float().cpu().numpy()
        wconf = o["world_points_conf"][0].float().cpu().numpy()
        R21, t21 = G.relative_pose_from_vggt(ext)
        xyz = np.stack([G.unproject_depth_map(depth[k], intr[k]) for k in range(2)], 0)
        # idea6 cache protocol: point-head world points -> camera 1 (R1 X + t1), conf-weighted 8x8 pooling
        R1, t1 = ext[0, :, :3], ext[0, :, 3]
        R2c = ext[1, :, :3] @ R1.T
        t2c = ext[1, :, 3] - R2c @ t1
        wp = torch.from_numpy(wpts.reshape(-1, 3) @ R1.T + t1).float().reshape(2, VGGT_SIZE, VGGT_SIZE, 3).permute(0, 3, 1, 2)
        wc = torch.from_numpy(wconf).float().clamp(min=1e-4).reshape(2, 1, VGGT_SIZE, VGGT_SIZE)
        num = TF.adaptive_avg_pool2d(wp * wc, (8, 8))
        den = TF.adaptive_avg_pool2d(wc, (8, 8)).clamp(min=1e-4)
        pts_cam1 = (num / den).permute(0, 2, 3, 1).reshape(2, 64, 3).numpy()
        pts_conf = den.permute(0, 2, 3, 1).reshape(2, 64, 1).numpy()
        pts_cam2 = pts_cam1 @ R2c.T + t2c
        vg[pid] = dict(ext=ext, intr=intr, depth=depth, dconf=dconf, wpts=wpts, R21=R21, t21=t21, xyz=xyz,
                       pts_cam1=pts_cam1, pts_cam2=pts_cam2, pts_conf=pts_conf, R2c=R2c, t2c=t2c)
    del vggt
    torch.cuda.empty_cache()

    def lift(pid: str, view: int, mask: np.ndarray, rng) -> dict[str, Any] | None:  # verbatim modal_recall
        v = vg[pid]
        k = view - 1
        rect = prep[pid]["rect"][k]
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

    # ------------------------------------------------------------------ Qwen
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

    sam_proc = Sam2Processor.from_pretrained(SAM2_REPO)
    sam = Sam2Model.from_pretrained(SAM2_REPO, torch_dtype=torch.bfloat16).eval().to(dev)
    gd_proc = AutoProcessor.from_pretrained(GDINO_REPO)
    gd = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_REPO).eval().to(dev)
    _gd_sig = inspect.signature(gd_proc.post_process_grounded_object_detection).parameters
    yes_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")]
    no_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")]
    t_models = time.monotonic() - T0

    def mask_box(mask, rect):  # verbatim
        ys, xs = np.nonzero(mask)
        if len(xs) < 8:
            return None
        a = G.grid_xy_to_uv(float(xs.min()), float(ys.min()), rect)
        b = G.grid_xy_to_uv(float(xs.max()) + 1, float(ys.max()) + 1, rect)
        return None if (b[0] - a[0]) < 0.01 or (b[1] - a[1]) < 0.01 else [a[0], a[1], b[0], b[1]]

    def verify(full_pil, mask, rect, phrase) -> float:  # verbatim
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

    def sam_masks(sq_pil, box, rect):  # verbatim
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

    def gdino(pil, phrase, native: bool, thr: float, topk: int):  # verbatim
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

    def boxes_for(pil, phrase):
        """modal_recall.boxes_for restricted to the locked sources: qwen (+qwen640 fallback), gdino2, qtile."""
        res = []
        raw = ask([pil], LOC_PROMPT_2D.format(target=phrase), 120)
        bq = _parse_candidate_boxes_norm(raw)
        res += [(b, "qwen") for b in bq]
        if not bq:
            small = pil.resize((640, round(640 * pil.size[1] / pil.size[0])), Image.Resampling.BICUBIC)
            r2 = ask([small], LOC_PROMPT_2D.format(target=phrase), 120)
            res += [(b, "qwen640") for b in _parse_candidate_boxes_norm(r2)]
        res += [(b, "gdino2") for b, _ in gdino(pil, phrase, native=False, thr=0.12, topk=2)]
        W, Hh = pil.size
        for (tx, ty) in TILES:
            tile = pil.crop((int(tx * W), int(ty * Hh), int((tx + TILE) * W), int((ty + TILE) * Hh)))
            r = ask([tile], LOC_PROMPT_2D.format(target=phrase), 120)
            for b in _parse_candidate_boxes_norm(r):
                res.append(([tx + TILE * b[0], ty + TILE * b[1], tx + TILE * b[2], ty + TILE * b[3]], "qtile"))
        merged: list[dict] = []
        for b, src in res:
            for m in merged:
                if _box_iou(b, m["box"]) > 0.8:
                    m["srcs"].add(src)
                    break
            else:
                merged.append({"box": b, "srcs": {src}, "first_src": src})
        return merged

    rng = np.random.default_rng(10)
    timings = []
    for pid, P in prep.items():
        tp = time.monotonic()
        v = vg[pid]
        rec: dict[str, Any] = {"pair_id": pid, "detect_raw": {}, "dets": {}, "onepass": {}, "names": [], "ground": {}}
        # 2. names
        for view in (1, 2):
            sq512 = I6.pad_square_pil(P["raw"][view - 1], 512)
            raw = ask([sq512], I6.DETECT_PROMPT, 200)
            rec["detect_raw"][view] = raw
            dets = I6.parse_detections(raw)
            rec["dets"][view] = dets
            # 3. one-pass lift (box coords live on the padded square, like the 8x8 grid)
            for d in dets:
                r = I6.lift_box_to_3d(d["bbox_2d"], v["pts_cam1"][view - 1], v["pts_cam2"][view - 1], v["pts_conf"][view - 1])
                if r is not None:
                    rec["onepass"].setdefault(d["label"], []).append(
                        {"view": view, "box": d["bbox_2d"], "X1": r[0], "X2": r[1], "conf": r[2], "rc": r[3]})
        names = []
        for view in (1, 2):
            for d in rec["dets"][view]:
                n = d["label"]
                if n not in names and n.rstrip("s") not in [m.rstrip("s") for m in names]:
                    names.append(n)
        rec["names"] = names[:MAX_NAMES]
        # 4. grounder
        geo = {"intr": v["intr"], "depth": v["depth"].astype(np.float16), "rect": [np.asarray(r) for r in P["rect"]],
               "R21": v["R21"], "t21": v["t21"]}
        g_stub = {"vggt": geo}
        for name in rec["names"]:
            cl = []
            for view in (1, 2):
                for bi, mb in enumerate(boxes_for(P["orig"][view - 1], name)):
                    kept = []
                    for mask, is_pick, sc in sam_masks(P["sq"][view - 1], mb["box"], P["rect"][view - 1]):
                        dup = next((k for k in kept if (k["m"] & mask).sum() / max(1, (k["m"] | mask).sum()) > 0.85), None)
                        if dup is not None:
                            dup["pick"] = dup["pick"] or is_pick
                            continue
                        kept.append({"m": mask, "pick": is_pick, "sc": sc})
                    for k in kept:
                        lo = verify(P["orig"][view - 1], k["m"], P["rect"][view - 1], name)
                        lf = lift(pid, view, k["m"], rng)
                        cl.append({"view": view, "rank": bi, "src": mb["first_src"], "srcs": sorted(mb["srcs"]),
                                   "box": mb["box"], "sam_pick": k["pick"], "logodds": lo, "lift": lf, "_m": k["m"]})
            pos, info = selector(cl, "dp", g_stub)
            chosen = []
            if pos is not None:
                # identify the chosen candidate(s) by their lift reps (identity returns pts of the used candidates)
                for c in cl:
                    if c["lift"] is not None and any(c["lift"]["pts_dp"].shape == pts.shape and np.allclose(c["lift"]["pts_dp"], pts) for pts in info["pts"]):
                        chosen.append(c)
            rec["ground"][name] = {
                "pos": None if pos is None else np.asarray(pos, float), "info": {k: v_ for k, v_ in info.items() if k != "pts"},
                "pts": [np.asarray(p, np.float32) for p in info.get("pts", [])],
                "chosen": [{"view": c["view"], "logodds": c["logodds"], "src": c["src"], "box": c["box"],
                            "mask_bits": np.packbits(c["_m"]), "uv": c["lift"]["uv"]} for c in chosen],
                "cands": [{"view": c["view"], "logodds": round(c["logodds"], 3), "src": c["src"],
                           "rep_dp": None if c["lift"] is None else np.asarray(c["lift"]["rep_dp"], np.float32)} for c in cl],
            }
        # clouds for fit_up (as modal_recall)
        clouds = {}
        for k in (0, 1):
            loc = v["xyz"][k][::4, ::4].reshape(-1, 3)
            cf = v["dconf"][k][::4, ::4].reshape(-1)
            ok = np.isfinite(loc).all(-1) & (loc[:, 2] > 1e-4) & (cf > np.median(cf))
            p = loc[ok]
            p = p if k == 0 else (p - v["t21"]) @ v["R21"]
            s = rng.choice(len(p), size=min(8000, len(p)), replace=False)
            clouds[k + 1] = p[s].astype(np.float32)
        rec["clouds"] = clouds
        rec["pose"] = {"R21": v["R21"], "t21": v["t21"], "R2c": v["R2c"], "t2c": v["t2c"], "intr": v["intr"],
                       "rect": [list(map(float, r)) for r in P["rect"]],
                       "med_depth1": float(np.median(v["depth"][0][v["depth"][0] > 1e-4]))}
        out[pid] = rec
        timings.append(time.monotonic() - tp)
        print(f"{pid} names={rec['names']} {timings[-1]:.0f}s total={time.monotonic() - T0:.0f}s", flush=True)
    meta = {"n_pairs": len(pairs), "t_models_s": t_models, "t_pairs_s": timings, "t_total_s": time.monotonic() - T0}
    d = Path("/vol") / "label_runs" / payload["tag"]
    d.mkdir(parents=True, exist_ok=True)
    (d / f"batch_{payload['batch']:03d}.pkl").write_bytes(pickle.dumps({"pairs": out, "meta": meta}))
    p5_vol.commit()
    return {"pairs": out, "meta": meta}


@app.function(image=image, gpu="L40S", cpu=4, memory=32768, volumes={"/i6": i6_vol}, timeout=3600)
def vggt_pose(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Pose text input for 2-image eval items: VGGT-1B on the black-padded square pair at 518 px (SAT cache / Act 7a
    protocol). Returns R2, t2 = camera 2 <- camera 1 (R2 = R2raw R1^T, t2 = t2raw - R2 t1)."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from safetensors.torch import load_file

    sys.path.insert(0, "/opt/vggt")
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    snap = Path(f"/i6/hf_cache/hub/models--facebook--VGGT-1B/snapshots/{VGGT_REV}/model.safetensors")
    m = VGGT().eval()
    m.load_state_dict(load_file(str(snap)))
    m.to("cuda")

    def sq(b):
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(b))).convert("RGB")
        w, h = im.size
        s = max(w, h)
        c = Image.new("RGB", (s, s), (0, 0, 0))
        c.paste(im, ((s - w) // 2, (s - h) // 2))
        return np.asarray(c.resize((VGGT_SIZE, VGGT_SIZE), Image.Resampling.BICUBIC))

    out = {}
    for it in items:
        arr = np.stack([sq(it["img1"]), sq(it["img2"])], 0)
        inp = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).cuda().float() / 255.0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(inp)
        ext, _ = pose_encoding_to_extri_intri(o["pose_enc"].float(), (VGGT_SIZE, VGGT_SIZE))
        ext = ext[0].float().cpu().numpy()
        R1, t1 = ext[0, :, :3], ext[0, :, 3]
        R2 = ext[1, :, :3] @ R1.T
        t2 = ext[1, :, 3] - R2 @ t1
        out[it["id"]] = {"R2": R2.tolist(), "t2": t2.tolist()}
    return out


@app.local_entrypoint()
def poses(items: str, out: str):
    """items: jsonl with id + image_paths (2-image items get a pose); writes {id: {R2, t2}} json."""
    rows = [json.loads(l) for l in (HERE / items).read_text().splitlines() if l.strip()]
    rows = [r for r in rows if len(r["image_paths"]) == 2]
    payload = [{"id": r["id"], "img1": (HERE / r["image_paths"][0]).read_bytes(), "img2": (HERE / r["image_paths"][1]).read_bytes()} for r in rows]
    res = vggt_pose.remote(payload)
    (HERE / out).write_text(json.dumps(res))
    print("poses", len(res))


@app.local_entrypoint()
def main(pairs: str, tag: str, batch_size: int = 12):
    """pairs: jsonl of {pair_id, img1_path, img2_path} relative to this folder."""
    rows = [json.loads(l) for l in (HERE / pairs).read_text().splitlines() if l.strip()]
    batches = [rows[i:i + batch_size] for i in range(0, len(rows), batch_size)]
    payloads = [{"tag": tag, "batch": bi, "pairs": [{"pair_id": r["pair_id"], "img1": (HERE / r["img1_path"]).read_bytes(),
                                                     "img2": (HERE / r["img2_path"]).read_bytes()} for r in b]}
                for bi, b in enumerate(batches)]
    dst = HERE / "results" / "label_runs" / tag
    dst.mkdir(parents=True, exist_ok=True)
    done = {int(p.stem.split("_")[1]) for p in dst.glob("batch_*.pkl")}
    todo = [p for p in payloads if p["batch"] not in done]
    print(f"{len(rows)} pairs, {len(batches)} batches, {len(todo)} to run")
    for res, p in zip(label_batch.map(todo, return_exceptions=True), todo):
        if isinstance(res, Exception):
            print("batch", p["batch"], "FAILED", repr(res))
            continue
        (dst / f"batch_{p['batch']:03d}.pkl").write_bytes(pickle.dumps(res))
        print("batch", p["batch"], "saved", json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in res["meta"].items() if k != "t_pairs_s"}))
