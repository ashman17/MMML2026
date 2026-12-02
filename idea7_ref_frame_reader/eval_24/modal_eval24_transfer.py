"""End-to-end Verified-to-Predicted transfer evaluation on `eval_24`.

1. Runs unmodified zero-label `Grounder v2` (`idea7_ref_frame_grounder`) on blinded `eval_24` pairs
   (`(id, target, img1_bytes, img2_bytes)` only — zero `gold`, `object`, `camera`, or `frame` leakage).
2. Runs an explicit blinded `Qwen3-VL-8B` language router mapping each question string -> `{'image', 'scene'}`.
3. Evaluates the frozen **Routed + Deadband-Clamped Reader (`cond4_routed_clamped`)** (plus `images_only` and
   `Conditions 1-3`) on both **Verified** and **Predicted** evidence to measure the exact verified-to-predicted drop.
"""
from __future__ import annotations

import hashlib
import inspect
import io
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import modal

EVAL_READER_DIR = Path(__file__).resolve().parent
MMML_ROOT = EVAL_READER_DIR.parent.parent
if str(EVAL_READER_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_READER_DIR))
if str(MMML_ROOT) not in sys.path:
    sys.path.insert(0, str(MMML_ROOT))

from idea7_ref_frame_grounder.modal_movi_grounder import (
    GDINO_REPO,
    QWEN3_REPO,
    QWEN3_REV,
    SAM2_REPO,
    SINGLE_LOC_PROMPT,
    VGGT_REPO,
    VGGT_REV,
    VGGT_SIZE,
    cache_vol,
    image,
    out_vol,
)

app = modal.App("mmml-idea7-eval24-transfer")


@app.function(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=32768,
    volumes={"/cache": cache_vol, "/vol": out_vol},
    timeout=3600,
    max_containers=1,
    retries=0,
)
def run_eval24_grounder_v2(
    blinded_items: list[dict[str, Any]],
    router_prompts: list[str],
) -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from PIL import Image, ImageDraw
    from safetensors.torch import load_file
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
    from transformers import (
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
        Qwen3VLForConditionalGeneration,
        Sam2Model,
        Sam2Processor,
        Sam2VideoModel,
        Sam2VideoProcessor,
    )

    sys.path.insert(0, "/opt/vggt")
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    from idea7_ref_frame_grounder.geometry_utils import (
        align_pose_and_scale_on_bg_correspondences,
        box_norm_to_mask,
        check_static_camera_from_rgb_and_bg,
        erode_binary_mask,
        lift_region_3d,
        mask_centroid_uv,
        relative_pose_from_vggt,
        scale_evidence,
        unproject_depth_map,
        uv_to_grid_xy,
    )
    from idea7_ref_frame_grounder.modal_grounder_v2 import (
        CROP_VERIFY_PROMPT,
        MULTI_CAND_LOC_PROMPT,
        _mask_to_box_norm,
        _parse_candidate_boxes_norm,
    )
    from idea7_ref_frame_grounder.modal_movi_grounder import (
        _pad_square_pil,
        _parse_single_bbox_norm,
        _render_audit_sheet,
    )

    t_start = time.monotonic()
    device = "cuda"
    N = len(blinded_items)

    orig_pil = []
    sq518_pil = []
    rects_518 = []
    for it in blinded_items:
        im1 = Image.open(io.BytesIO(it["img1_bytes"])).convert("RGB")
        im2 = Image.open(io.BytesIO(it["img2_bytes"])).convert("RGB")
        orig_pil.append((im1, im2))
        s1, r1 = _pad_square_pil(it["img1_bytes"], VGGT_SIZE)
        s2, r2 = _pad_square_pil(it["img2_bytes"], VGGT_SIZE)
        sq518_pil.append((s1, s2))
        rects_518.append((np.asarray(r1, dtype=np.float64), np.asarray(r2, dtype=np.float64)))

    # 1. VGGT-1B Dense 518x518 Extraction
    t0 = time.monotonic()
    vggt_snap = Path(f"/cache/hf_cache/hub/models--facebook--VGGT-1B/snapshots/{VGGT_REV}/model.safetensors")
    vggt_weight = str(vggt_snap) if vggt_snap.exists() else hf_hub_download(VGGT_REPO, "model.safetensors", revision=VGGT_REV)
    vggt = VGGT().eval()
    vggt.load_state_dict(load_file(vggt_weight))
    vggt.to(device)

    vggt_list = []
    for idx in range(N):
        s1, s2 = sq518_pil[idx]
        arr = np.stack([np.asarray(s1), np.asarray(s2)], axis=0)
        inp = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).to(device).float() / 255.0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = vggt(inp)
        ext, intr = pose_encoding_to_extri_intri(out["pose_enc"].float(), (VGGT_SIZE, VGGT_SIZE))
        ext_np = ext[0].detach().float().cpu().numpy()
        intr_np = intr[0].detach().float().cpu().numpy()
        depth_np = out["depth"][0, ..., 0].detach().float().cpu().numpy()
        dconf_np = out["depth_conf"][0].detach().float().cpu().numpy()
        R_21_raw, t_21_raw = relative_pose_from_vggt(ext_np)
        xyz1 = unproject_depth_map(depth_np[0], intr_np[0])
        xyz2 = unproject_depth_map(depth_np[1], intr_np[1])
        r1_rect = rects_518[idx][0]
        yy, xx = np.ogrid[:VGGT_SIZE, :VGGT_SIZE]
        in_c1 = (xx >= r1_rect[0]) & (xx < r1_rect[2]) & (yy >= r1_rect[1]) & (yy < r1_rect[3])
        med_z = float(np.median(depth_np[0][in_c1 & (depth_np[0] > 1e-4)]))
        vggt_list.append(
            {
                "depth": depth_np,
                "dconf": dconf_np,
                "xyz": np.stack([xyz1, xyz2], axis=0),
                "R_21_raw": R_21_raw,
                "t_21_raw": t_21_raw,
                "med_z": med_z,
            }
        )
    del vggt
    torch.cuda.empty_cache()
    print(f"[eval24 Stage 1] VGGT-1B done in {time.monotonic()-t0:.1f}s", flush=True)

    # 2. RAFT-Large Forward-Backward Correspondence Fields
    t0 = time.monotonic()
    raft_w = Raft_Large_Weights.DEFAULT
    raft_tf = raft_w.transforms()
    raft_model = raft_large(weights=raft_w, progress=False).eval().to(device)

    flow_data = []
    for idx in range(N):
        s1_512 = sq518_pil[idx][0].resize((512, 512), Image.Resampling.BICUBIC)
        s2_512 = sq518_pil[idx][1].resize((512, 512), Image.Resampling.BICUBIC)
        t1_u8 = torch.from_numpy(np.asarray(s1_512)).permute(2, 0, 1).unsqueeze(0)
        t2_u8 = torch.from_numpy(np.asarray(s2_512)).permute(2, 0, 1).unsqueeze(0)
        in1, in2 = raft_tf(t1_u8, t2_u8)
        in1, in2 = in1.to(device), in2.to(device)
        with torch.inference_mode():
            f12_512 = raft_model(in1, in2)[-1]
            f21_512 = raft_model(in2, in1)[-1]
        scale_f = float(VGGT_SIZE) / 512.0
        f12 = F.interpolate(f12_512.float(), size=(VGGT_SIZE, VGGT_SIZE), mode="bilinear", align_corners=False)[0] * scale_f
        f21 = F.interpolate(f21_512.float(), size=(VGGT_SIZE, VGGT_SIZE), mode="bilinear", align_corners=False)[0] * scale_f

        yy, xx = torch.meshgrid(
            torch.arange(VGGT_SIZE, device=device, dtype=torch.float32),
            torch.arange(VGGT_SIZE, device=device, dtype=torch.float32),
            indexing="ij",
        )
        x2 = xx + f12[0]
        y2 = yy + f12[1]
        gx_norm = (x2 / (VGGT_SIZE - 1)) * 2.0 - 1.0
        gy_norm = (y2 / (VGGT_SIZE - 1)) * 2.0 - 1.0
        grid = torch.stack([gx_norm, gy_norm], dim=-1).unsqueeze(0)
        f21_warped = F.grid_sample(f21.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=True)[0]
        fb_err = torch.hypot(f12[0] + f21_warped[0], f12[1] + f21_warped[1]).cpu().numpy()
        in_bounds = ((x2 >= 1.0) & (x2 <= VGGT_SIZE - 2.0) & (y2 >= 1.0) & (y2 <= VGGT_SIZE - 2.0)).cpu().numpy()
        flow_data.append({"f12": f12.cpu().numpy(), "fb_err": fb_err, "in_bounds": in_bounds})
    del raft_model
    torch.cuda.empty_cache()
    print(f"[eval24 Stage 2] RAFT-Large done in {time.monotonic()-t0:.1f}s", flush=True)

    # 3. GroundingDINO + Qwen3-VL + Bidirectional SAM2-Video Tracking + Zoom-Crop Verification
    t0 = time.monotonic()
    gdino_proc = AutoProcessor.from_pretrained(GDINO_REPO)
    gdino_model = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_REPO).eval().to(device)
    _gd_sig = inspect.signature(gdino_proc.post_process_grounded_object_detection).parameters

    gdino_top_boxes: list[tuple[list[list[float]], list[list[float]]]] = []
    for idx, it in enumerate(blinded_items):
        up1 = orig_pil[idx][0].resize((512, 512), Image.Resampling.BICUBIC)
        up2 = orig_pil[idx][1].resize((512, 512), Image.Resampling.BICUBIC)
        tq = f"{it['target'].strip().rstrip('.')}."
        inp = gdino_proc(images=[up1, up2], text=[tq, tq], return_tensors="pt").to(device)
        with torch.inference_mode():
            out = gdino_model(**inp)
        kw: dict[str, Any] = {"text_threshold": 0.12, "target_sizes": [(512, 512), (512, 512)]}
        kw["threshold" if "threshold" in _gd_sig else "box_threshold"] = 0.12
        res = gdino_proc.post_process_grounded_object_detection(out, inp.input_ids, **kw)
        pair_c = []
        for rd in res:
            bxs = rd["boxes"].detach().cpu().numpy() / 512.0
            scs = rd["scores"].detach().cpu().numpy()
            keep = []
            for b, sc in sorted(zip(bxs, scs), key=lambda x: -float(x[1])):
                u0, v0, u1, v1 = [float(np.clip(c, 0.0, 1.0)) for c in b]
                if 0.005 <= (u1 - u0) * (v1 - v0) <= 0.75:
                    keep.append([u0, v0, u1, v1])
                if len(keep) >= 2:
                    break
            pair_c.append(keep)
        gdino_top_boxes.append((pair_c[0], pair_c[1]))
    del gdino_model, gdino_proc
    torch.cuda.empty_cache()

    qwen_snap = Path(f"/cache/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/{QWEN3_REV}")
    qwen_ckpt = str(qwen_snap) if (qwen_snap / "config.json").exists() else QWEN3_REPO
    qwen_proc = AutoProcessor.from_pretrained(qwen_ckpt, revision=QWEN3_REV)
    qwen_model = Qwen3VLForConditionalGeneration.from_pretrained(
        qwen_ckpt, revision=QWEN3_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval().to(device)

    sam2_img_proc = Sam2Processor.from_pretrained(SAM2_REPO)
    sam2_img_model = Sam2Model.from_pretrained(SAM2_REPO, torch_dtype=torch.bfloat16).eval().to(device)
    sam2_vid_proc = Sam2VideoProcessor.from_pretrained(SAM2_REPO)
    sam2_vid_model = Sam2VideoModel.from_pretrained(SAM2_REPO, torch_dtype=torch.bfloat16).eval().to(device)
    _init_sig = inspect.signature(sam2_vid_proc.init_video_session).parameters

    def _ask_qwen(pil_ims: list[Any], txt: str, max_tok: int = 80) -> str:
        content = [{"type": "image"} for _ in pil_ims] + [{"type": "text", "text": txt}]
        chat = qwen_proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        if pil_ims:
            inp = qwen_proc(text=[chat], images=pil_ims, return_tensors="pt").to(device)
        else:
            inp = qwen_proc(text=[chat], return_tensors="pt").to(device)
        with torch.inference_mode():
            out = qwen_model.generate(**inp, max_new_tokens=max_tok, do_sample=False)
        return qwen_proc.decode(out[0, inp.input_ids.shape[1] :], skip_special_tokens=True).strip()

    yes_id = qwen_proc.tokenizer.encode("yes", add_special_tokens=False)[0]
    no_id = qwen_proc.tokenizer.encode("no", add_special_tokens=False)[0]
    yes_cap_id = qwen_proc.tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_cap_id = qwen_proc.tokenizer.encode("No", add_special_tokens=False)[0]

    def _score_crop_match_logodds(full_pil: Any, mask_518: np.ndarray, rect_518: np.ndarray, target: str) -> float:
        b_norm = _mask_to_box_norm(mask_518, rect_518)
        if b_norm is None:
            return -10.0
        full_518 = full_pil.resize((VGGT_SIZE, VGGT_SIZE), Image.Resampling.BICUBIC)
        vis_full = full_518.copy()
        draw_f = ImageDraw.Draw(vis_full)
        gx0, gy0 = uv_to_grid_xy([b_norm[0], b_norm[1]], rect_518)
        gx1, gy1 = uv_to_grid_xy([b_norm[2], b_norm[3]], rect_518)
        draw_f.rectangle([gx0, gy0, gx1, gy1], outline=(255, 30, 30), width=4)
        cx, cy = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
        half = max(48.0, 0.85 * max(gx1 - gx0, gy1 - gy0))
        cx0, cy0 = max(0, int(cx - half)), max(0, int(cy - half))
        cx1, cy1 = min(VGGT_SIZE, int(cx + half)), min(VGGT_SIZE, int(cy + half))
        crop = vis_full.crop((cx0, cy0, cx1, cy1)).resize((256, 256), Image.Resampling.BICUBIC)
        prompt_txt = CROP_VERIFY_PROMPT.format(target=target)
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt_txt}]}]
        chat = qwen_proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        inp = qwen_proc(text=[chat], images=[crop, vis_full.resize((384, 384), Image.Resampling.BICUBIC)], return_tensors="pt").to(device)
        with torch.inference_mode():
            logits = qwen_model(**inp).logits[0, -1].float()
        log_probs = F.log_softmax(logits, dim=-1)
        p_yes = torch.logaddexp(log_probs[yes_id], log_probs[yes_cap_id])
        p_no = torch.logaddexp(log_probs[no_id], log_probs[no_cap_id])
        return float((p_yes - p_no).item())

    def _sam2_single_mask(sq_pil: Any, box_norm: list[float], rect_518: np.ndarray) -> np.ndarray:
        gx0, gy0 = uv_to_grid_xy([box_norm[0], box_norm[1]], rect_518)
        gx1, gy1 = uv_to_grid_xy([box_norm[2], box_norm[3]], rect_518)
        inp = sam2_img_proc(images=sq_pil, input_boxes=[[[float(gx0), float(gy0), float(gx1), float(gy1)]]], return_tensors="pt").to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = sam2_img_model(**inp, multimask_output=True)
        raw_pm = sam2_img_proc.post_process_masks(out.pred_masks.float().cpu(), inp["original_sizes"])[0]
        masks = (raw_pm[0] if raw_pm.ndim == 4 else raw_pm).float().numpy()
        iou_t = out.iou_scores.float().cpu()
        scores = (iou_t[0, 0] if iou_t.ndim == 3 else iou_t[0]).numpy()
        box_area = max(1.0, (gx1 - gx0) * (gy1 - gy0))
        best_m, best_s = None, -1e9
        for mc, sc in zip(masks, scores):
            mb = np.asarray(mc) > 0.0
            frac = float(mb.sum()) / box_area
            if 0.12 <= frac <= 1.05 and float(sc) > best_s:
                best_s, best_m = float(sc), mb
        if best_m is None:
            best_m = np.asarray(masks[int(np.argmax(scores))]) > 0.0
        if int(best_m.sum()) < 16:
            best_m = box_norm_to_mask(box_norm, rect_518, VGGT_SIZE, 0.65)
        return best_m

    def _sam2_video_propagate_2frames(frame0_pil: Any, frame1_pil: Any, box0_norm: list[float], rect0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gx0, gy0 = uv_to_grid_xy([box0_norm[0], box0_norm[1]], rect0)
        gx1, gy1 = uv_to_grid_xy([box0_norm[2], box0_norm[3]], rect0)
        try:
            sess_kw: dict[str, Any] = {"video": [frame0_pil, frame1_pil], "inference_device": device}
            if "dtype" in _init_sig:
                sess_kw["dtype"] = torch.bfloat16
            elif "torch_dtype" in _init_sig:
                sess_kw["torch_dtype"] = torch.bfloat16
            session = sam2_vid_proc.init_video_session(**sess_kw)
            sam2_vid_proc.add_inputs_to_inference_session(
                inference_session=session,
                frame_idx=0,
                obj_ids=1,
                input_boxes=[[[float(gx0), float(gy0), float(gx1), float(gy1)]]],
            )
            seg_masks: dict[int, np.ndarray] = {}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                sam2_vid_model(inference_session=session, frame_idx=0)
                for v_out in sam2_vid_model.propagate_in_video_iterator(session):
                    pm = sam2_vid_proc.post_process_masks(
                        [v_out.pred_masks.float().cpu()],
                        original_sizes=[[VGGT_SIZE, VGGT_SIZE]],
                        binarize=False,
                    )[0]
                    seg_masks[int(v_out.frame_idx)] = pm.squeeze().numpy() > 0.0
            if 0 in seg_masks and 1 in seg_masks and int(seg_masks[0].sum()) >= 16 and int(seg_masks[1].sum()) >= 16:
                return seg_masks[0], seg_masks[1]
        except Exception as e:
            print(f"[SAM2Video fallback] {e}", flush=True)
        m0 = _sam2_single_mask(frame0_pil, box0_norm, rect0)
        return m0, m0

    v2_masks: list[tuple[np.ndarray, np.ndarray]] = []
    v2_boxes: list[tuple[list[float], list[float]]] = []
    v2_track_meta: list[dict[str, Any]] = []

    for idx, it in enumerate(blinded_items):
        s1, s2 = sq518_pil[idx]
        r1, r2 = rects_518[idx]
        up1 = orig_pil[idx][0].resize((512, 512), Image.Resampling.BICUBIC)
        up2 = orig_pil[idx][1].resize((512, 512), Image.Resampling.BICUBIC)
        tgt = it["target"]

        b1_p = _parse_single_bbox_norm(_ask_qwen([up1], SINGLE_LOC_PROMPT.format(target=tgt), 64))
        b2_p = _parse_single_bbox_norm(_ask_qwen([up2], SINGLE_LOC_PROMPT.format(target=tgt), 64))
        cands1 = _parse_candidate_boxes_norm(_ask_qwen([up1], MULTI_CAND_LOC_PROMPT.format(target=tgt), 96))
        cands2 = _parse_candidate_boxes_norm(_ask_qwen([up2], MULTI_CAND_LOC_PROMPT.format(target=tgt), 96))

        pool1 = ([b1_p] if b1_p else []) + cands1 + gdino_top_boxes[idx][0]
        pool2 = ([b2_p] if b2_p else []) + cands2 + gdino_top_boxes[idx][1]
        if not pool1:
            pool1 = [[0.25, 0.25, 0.75, 0.75]]
        if not pool2:
            pool2 = [[0.25, 0.25, 0.75, 0.75]]

        mf_1, mf_2 = _sam2_video_propagate_2frames(s1, s2, pool1[0], r1)
        mb_2, mb_1 = _sam2_video_propagate_2frames(s2, s1, pool2[0], r2)

        iou_1 = float((mf_1 & mb_1).sum() / max((mf_1 | mb_1).sum(), 1))
        iou_2 = float((mf_2 & mb_2).sum() / max((mf_2 | mb_2).sum(), 1))

        if iou_1 >= 0.30 and iou_2 >= 0.30:
            m1_single = _sam2_single_mask(s1, pool1[0], r1)
            m2_single = _sam2_single_mask(s2, pool2[0], r2)
            chosen_m1 = m1_single if float((m1_single & mf_1).sum() / max((m1_single | mf_1).sum(), 1)) >= 0.4 else mf_1
            chosen_m2 = m2_single if float((m2_single & mb_2).sum() / max((m2_single | mb_2).sum(), 1)) >= 0.4 else mb_2
            track_source = "bidirectional_consensus"
            best_score = 99.0
        else:
            cand_tracks: list[tuple[np.ndarray, np.ndarray, str]] = [
                (mf_1, mf_2, "fwd_v1_top1"),
                (mb_1, mb_2, "bwd_v2_top1"),
            ]
            for extra_b1 in pool1[1:3]:
                em1, em2 = _sam2_video_propagate_2frames(s1, s2, extra_b1, r1)
                if all(float((em1 & prev1).sum() / max((em1 | prev1).sum(), 1)) < 0.50 for prev1, _, _ in cand_tracks):
                    cand_tracks.append((em1, em2, "fwd_v1_alt"))
            for extra_b2 in pool2[1:3]:
                em2, em1 = _sam2_video_propagate_2frames(s2, s1, extra_b2, r2)
                if all(float((em2 & prev2).sum() / max((em2 | prev2).sum(), 1)) < 0.50 for _, prev2, _ in cand_tracks):
                    cand_tracks.append((em1, em2, "bwd_v2_alt"))

            best_score = -1e9
            chosen_m1, chosen_m2, track_source = mf_1, mf_2, "fwd_fallback"
            for cm1, cm2, tag in cand_tracks:
                if int(cm1.sum()) < 16 or int(cm2.sum()) < 16:
                    continue
                s_v1 = _score_crop_match_logodds(orig_pil[idx][0], cm1, r1, tgt)
                s_v2 = _score_crop_match_logodds(orig_pil[idx][1], cm2, r2, tgt)
                tot_s = s_v1 + s_v2
                if tot_s > best_score:
                    best_score = tot_s
                    chosen_m1, chosen_m2, track_source = cm1, cm2, f"verified_{tag}"

        bx1 = _mask_to_box_norm(chosen_m1, r1) or pool1[0]
        bx2 = _mask_to_box_norm(chosen_m2, r2) or pool2[0]
        v2_masks.append((chosen_m1, chosen_m2))
        v2_boxes.append((bx1, bx2))
        v2_track_meta.append(
            {
                "source": track_source,
                "iou_fwd_bwd_v1": round(iou_1, 3),
                "iou_fwd_bwd_v2": round(iou_2, 3),
                "verify_logodds": round(float(best_score), 3),
            }
        )

    del sam2_img_model, sam2_img_proc, sam2_vid_model, sam2_vid_proc
    torch.cuda.empty_cache()
    print(f"[eval24 Stage 3-4] Bidirectional SAM2 video tracking + verification done in {time.monotonic()-t0:.1f}s", flush=True)

    # Run blinded Qwen3-VL text router while Qwen3-VL is already loaded!
    t_rt = time.monotonic()
    router_raw_replies = [_ask_qwen([], rp, max_tok=8) for rp in router_prompts]
    print(f"[eval24 Router] {len(router_raw_replies)} blinded question routes done in {time.monotonic()-t_rt:.1f}s", flush=True)

    del qwen_model, qwen_proc
    torch.cuda.empty_cache()

    # 5. Assemble frozen Grounder v2 predicted evidence variants
    def _assemble_predictions(
        use_bg_ransac_pose: bool = True,
        use_flow_matched_surface: bool = True,
        require_flow_mask_consistency: bool = False,
        canonical_z: float = 5.0,
    ) -> dict[str, dict[str, Any]]:
        preds: dict[str, dict[str, Any]] = {}
        yy_grid, xx_grid = np.meshgrid(np.arange(VGGT_SIZE), np.arange(VGGT_SIZE), indexing="ij")

        for idx, it in enumerate(blinded_items):
            rid = it["id"]
            r1_rect, r2_rect = rects_518[idx]
            vg = vggt_list[idx]
            fl = flow_data[idx]
            m1, m2 = v2_masks[idx]

            uv1 = mask_centroid_uv(m1, r1_rect) or [0.5, 0.5]
            uv2 = mask_centroid_uv(m2, r2_rect) or [0.5, 0.5]

            m1_orig = np.asarray(
                Image.fromarray(m1.astype(np.uint8) * 255).resize(orig_pil[idx][0].size, Image.Resampling.NEAREST)
            ) > 127
            m2_orig = np.asarray(
                Image.fromarray(m2.astype(np.uint8) * 255).resize(orig_pil[idx][1].size, Image.Resampling.NEAREST)
            ) > 127
            is_static_cam, bg_rgb_q = check_static_camera_from_rgb_and_bg(
                np.asarray(orig_pil[idx][0]), np.asarray(orig_pil[idx][1]), m1_orig, m2_orig
            )

            in_c1 = (
                (xx_grid >= r1_rect[0])
                & (xx_grid < r1_rect[2])
                & (yy_grid >= r1_rect[1])
                & (yy_grid < r1_rect[3])
            )
            x2_map = np.rint(xx_grid + fl["f12"][0]).astype(int)
            y2_map = np.rint(yy_grid + fl["f12"][1]).astype(int)
            x2_cl = np.clip(x2_map, 0, VGGT_SIZE - 1)
            y2_cl = np.clip(y2_map, 0, VGGT_SIZE - 1)

            valid_flow_bg = (
                in_c1
                & (~m1)
                & (~m2[y2_cl, x2_cl])
                & fl["in_bounds"]
                & (fl["fb_err"] <= 1.5)
                & (vg["depth"][0] > 1e-4)
                & (vg["depth"][1, y2_cl, x2_cl] > 1e-4)
                & (vg["dconf"][0] >= np.quantile(vg["dconf"][0][in_c1], 0.35))
            )

            alpha_21 = 1.0
            align_meta: dict[str, Any] = {}
            if is_static_cam:
                R_21 = np.eye(3, dtype=np.float64)
                t_21 = np.zeros(3, dtype=np.float64)
                bg_static = in_c1 & (~m1) & (~m2) & (vg["depth"][0] > 1e-4) & (vg["depth"][1] > 1e-4)
                if int(bg_static.sum()) >= 64:
                    alpha_21 = float(np.clip(np.median(vg["depth"][1][bg_static] / vg["depth"][0][bg_static]), 0.85, 1.18))
                align_meta = {"source": "static_camera_exact", "bg_rgb_q65": bg_rgb_q, "alpha_21": round(alpha_21, 5)}
            elif use_bg_ransac_pose:
                by, bx = np.nonzero(valid_flow_bg)
                P1_bg = vg["xyz"][0, by, bx]
                P2_bg = vg["xyz"][1, y2_cl[by, bx], x2_cl[by, bx]]
                R_21, t_21, alpha_21, align_meta = align_pose_and_scale_on_bg_correspondences(
                    P1_bg, P2_bg, vg["R_21_raw"], vg["t_21_raw"]
                )
            else:
                R_21, t_21 = vg["R_21_raw"], vg["t_21_raw"]
                align_meta = {"source": "vggt_raw"}

            m1_core = erode_binary_mask(m1, radius_px=3, min_keep_pixels=16)
            m2_core = erode_binary_mask(m2, radius_px=3, min_keep_pixels=16)
            valid_obj_flow = (
                m1_core
                & fl["in_bounds"]
                & (fl["fb_err"] <= 1.8)
                & m2_core[y2_cl, x2_cl]
                & (vg["depth"][0] > 1e-4)
                & (vg["depth"][1, y2_cl, x2_cl] > 1e-4)
            )

            n_flow_obj = int(valid_obj_flow.sum())
            allow_flow = use_flow_matched_surface and (n_flow_obj >= 20)
            if allow_flow and require_flow_mask_consistency:
                oy_c, ox_c = np.nonzero(valid_obj_flow)
                w_span = max(float(r1_rect[2] - r1_rect[0]), 1.0)
                du_flow = float(np.median(fl["f12"][0, oy_c, ox_c])) / w_span
                du_mask = uv2[0] - uv1[0]
                if not (abs(du_flow - du_mask) <= 0.05 or (du_flow * du_mask > 0 and abs(du_flow) >= 0.4 * abs(du_mask))):
                    allow_flow = False

            if allow_flow:
                oy, ox = np.nonzero(valid_obj_flow)
                pts1 = vg["xyz"][0, oy, ox]
                pts2 = vg["xyz"][1, y2_cl[oy, ox], x2_cl[oy, ox]] / alpha_21
                cf_joint = np.minimum(vg["dconf"][0, oy, ox], vg["dconf"][1, y2_cl[oy, ox], x2_cl[oy, ox]])
                keep = cf_joint >= np.median(cf_joint)
                if int(keep.sum()) >= 10:
                    pts1, pts2 = pts1[keep], pts2[keep]
                p1 = np.median(pts1, axis=0)
                p2 = np.median(pts2, axis=0)
                lift_src = f"flow_matched_surface(n={len(pts1)})"
            else:
                p1_raw, _ = lift_region_3d(vg["xyz"][0], vg["dconf"][0], m1, r1_rect, reducer="upper_conf_median", erode_px=4)
                p2_raw, _ = lift_region_3d(vg["xyz"][1], vg["dconf"][1], m2, r2_rect, reducer="upper_conf_median", erode_px=4)
                p1 = p1_raw if p1_raw is not None else np.array([0.0, 0.0, vg["med_z"]])
                p2 = (p2_raw / alpha_21) if p2_raw is not None else np.array([0.0, 0.0, vg["med_z"]])
                lift_src = "silhouette_median_fallback"

            s_fac = canonical_z / max(vg["med_z"], 1e-4)
            scaled_obj, scaled_cam = scale_evidence(
                {"uv": [uv1, uv2], "xyz_camera": [p1.tolist(), p2.tolist()]},
                {"R_21": R_21.tolist(), "t_21": t_21.tolist()},
                s_fac,
            )
            preds[rid] = {
                "id": rid,
                "object": scaled_obj,
                "camera": scaled_cam,
                "diagnostics": {
                    "track": v2_track_meta[idx],
                    "align": align_meta,
                    "lift_source": lift_src,
                    "scale_factor": round(float(s_fac), 5),
                },
            }
        return preds

    v2_variants = {
        "v2_full_sam2vid_raft_ransac": _assemble_predictions(True, True, False, canonical_z=5.0),
        "v2b_flow_consistent_sam2vid_ransac": _assemble_predictions(True, True, True, canonical_z=5.0),
        "v2_no_flow_surface_only_ransac": _assemble_predictions(True, False, False, canonical_z=5.0),
        "v2_no_ransac_vggt_pose_raw": _assemble_predictions(False, True, False, canonical_z=5.0),
    }

    audit_png = _render_audit_sheet(orig_pil, blinded_items, v2_boxes, v2_masks, rects_518)
    return {
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "v2_variants": v2_variants,
        "router_raw_replies": router_raw_replies,
        "audit_v2_png": audit_png,
    }


@app.function(
    image=image,
    gpu="L40S",
    cpu=2,
    memory=16384,
    volumes={"/cache": cache_vol},
    timeout=2700,
    max_containers=1,
    retries=0,
)
def run_eval24_reader_batch(pairs: list[list[bytes]], queries: list[tuple[int, str]]) -> list[str]:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    snapshot = Path(f"/cache/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/{QWEN3_REV}")
    checkpoint = str(snapshot) if (snapshot / "config.json").exists() else QWEN3_REPO
    processor = AutoProcessor.from_pretrained(checkpoint, revision=QWEN3_REV)
    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            checkpoint, revision=QWEN3_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .to("cuda")
    )
    images = [
        [Image.open(io.BytesIO(data)).convert("RGB").resize((384, 384), Image.Resampling.BICUBIC) for data in pair]
        for pair in pairs
    ]
    start = time.monotonic()
    answers: list[str] = []
    for i, (index, question) in enumerate(queries):
        message = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": question}],
            }
        ]
        chat = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[chat], images=images[index], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=8, do_sample=False)
        ans = processor.decode(output[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
        answers.append(ans)
        if (i + 1) % 48 == 0:
            print(f"[Reader] {i+1}/{len(queries)} in {time.monotonic()-start:.1f}s", flush=True)
    return answers


@app.local_entrypoint()
def main():
    import config
    import eval24_reader
    from idea7_ref_frame_grounder.prompts_and_scoring import make_blinded_inputs, summarize_evidence_vs_verified

    recs = eval24_reader.load_and_verify_eval24()
    manifest_sha = hashlib.sha256((config.EVAL24_DIR / "pairs.jsonl").read_bytes()).hexdigest()
    blinded = make_blinded_inputs(recs, config.EVAL24_DIR)

    # 1. Build 48 blinded question-routing queries (zero gold/coordinate info)
    router_keys: list[tuple[str, str]] = []
    router_prompts: list[str] = []
    for r in recs:
        for f in config.FRAMES:
            router_keys.append((r["id"], f))
            router_prompts.append(eval24_reader.build_router_prompt(eval24_reader.build_question_line(f)))

    # 2. Run zero-label Grounder v2 + blinded Qwen language router on GPU
    g_out = run_eval24_grounder_v2.remote(blinded, router_prompts)

    res_dir = config.RESULTS_DIR
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "eval24_localization_audit_v2.png").write_bytes(g_out["audit_v2_png"])

    # Score router predictions
    routed_map: dict[tuple[str, str], str] = {}
    router_rows: list[dict[str, Any]] = []
    router_correct = 0
    for (rid, true_f), raw_r in zip(router_keys, g_out["router_raw_replies"]):
        norm_r = eval24_reader.normalize_answer(raw_r)
        pred_f = norm_r if norm_r in ("image", "scene") else "image"
        ok = pred_f == true_f
        router_correct += int(ok)
        routed_map[(rid, true_f)] = pred_f
        router_rows.append({"id": rid, "true_frame": true_f, "raw_reply": raw_r, "routed_frame": pred_f, "correct": ok})
    eval24_reader.save_json("router_predictions.json", router_rows)
    print(f"\n[Language Router] Blinded Qwen3-VL routing accuracy: {router_correct}/{len(router_keys)} ({100.0*router_correct/len(router_keys):.1f}%)")

    # Save Grounder v2 predicted JSONL files & compute deterministic 3-axis geometric audits
    v2_variants = g_out["v2_variants"]
    grounder_audits: dict[str, Any] = {}
    for vname, preds_by_id in v2_variants.items():
        lines = [
            json.dumps(
                {
                    "id": r["id"],
                    "version": "1.0",
                    "scene_frame": "fixed_view1_opencv",
                    "object": preds_by_id[r["id"]]["object"],
                    "camera": preds_by_id[r["id"]]["camera"],
                }
            )
            for r in recs
        ]
        (res_dir / f"eval24_{vname}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        grounder_audits[vname] = summarize_evidence_vs_verified(recs, preds_by_id)

    # Also score deterministic readout through eval24_reader.score_eval24 for exact 4-type + still breakdowns!
    det_pred_rows = []
    for vname, preds_by_id in v2_variants.items():
        for r in recs:
            det = eval24_reader.read_geometry(preds_by_id[r["id"]]["object"], preds_by_id[r["id"]]["camera"])
            for f in config.FRAMES:
                det_pred_rows.append({"id": r["id"], "arm": f"det__{vname}", "frame": f, "answer": det[f]})
    det_pred_scored = eval24_reader.score_eval24(recs, det_pred_rows, [f"det__{v}" for v in v2_variants])

    # 3. Build blinded Qwen3-VL reader queries across Verified (Cond 4 + Images-Only) & Predicted (Cond 1-4)
    v2_primary = v2_variants["v2_full_sam2vid_raft_ransac"]
    v2b_cons = v2_variants["v2b_flow_consistent_sam2vid_ransac"]

    reader_specs = [
        ("ver__images_only", None, config.IMAGES_ONLY_COND, False),
        ("ver__cond4_routed_clamped", "verified", config.FROZEN_ROUTED_CLAMPED_COND, True),
        ("pred_v2__cond1_both_pos", v2_primary, "cond1_both_pos", False),
        ("pred_v2__cond2_frame_pos", v2_primary, "cond2_frame_pos", True),
        ("pred_v2__cond3_frame_delta", v2_primary, "cond3_frame_delta", True),
        ("pred_v2__cond4_routed_clamped", v2_primary, config.FROZEN_ROUTED_CLAMPED_COND, True),
        ("pred_v2b__cond4_routed_clamped", v2b_cons, config.FROZEN_ROUTED_CLAMPED_COND, True),
    ]

    jobs: list[tuple[str, str, str, str]] = []
    for r in recs:
        rid = r["id"]
        for arm_tag, src_map, base_cond, use_routed in reader_specs:
            for f in config.FRAMES:
                rf = routed_map[(rid, f)] if use_routed else f
                if src_map is None:
                    p_txt = eval24_reader.build_prompt_from_evidence(r["target"], None, None, base_cond, f)
                elif src_map == "verified":
                    p_txt = eval24_reader.build_prompt_from_evidence(
                        r["target"], r["object"], r["camera"], base_cond, f, routed_frame=rf
                    )
                else:
                    pr = src_map[rid]
                    p_txt = eval24_reader.build_prompt_from_evidence(
                        r["target"], pr["object"], pr["camera"], base_cond, f, routed_frame=rf
                    )
                jobs.append((rid, arm_tag, f, p_txt))

    random.Random(config.SHUFFLE_SEED).shuffle(jobs)
    indices = {r["id"]: i for i, r in enumerate(recs)}
    images_bytes = [[(config.EVAL24_DIR / v["image"]).read_bytes() for v in r["views"]] for r in recs]
    queries = [(indices[rid], txt) for rid, _, _, txt in jobs]

    raw_answers = run_eval24_reader_batch.remote(images_bytes, queries)
    reader_rows = [
        {"id": rid, "arm": arm_tag, "frame": f, "prompt": txt, "answer": ans}
        for (rid, arm_tag, f, txt), ans in zip(jobs, raw_answers)
    ]
    eval24_reader.save_json("transfer_reader_predictions.json", reader_rows)

    arm_names = [spec[0] for spec in reader_specs]
    transfer_reader_scored = eval24_reader.score_eval24(recs, reader_rows, arm_names)

    # Load earlier Verified Conditions 1-3 + NoImg so transfer_summary.json holds the complete side-by-side record
    prev_comb = json.loads((res_dir / "combined_summary.json").read_text(encoding="utf-8"))
    assert prev_comb["manifest_sha256"] == manifest_sha

    full_report = {
        "model": QWEN3_REPO,
        "revision": QWEN3_REV,
        "manifest_sha256": manifest_sha,
        "image_eps": config.IMAGE_EPS,
        "scene_eps": config.SCENE_EPS,
        "grounder_elapsed_seconds": g_out["elapsed_seconds"],
        "router_accuracy": {
            "correct": router_correct,
            "total": len(router_keys),
            "accuracy": round(router_correct / len(router_keys), 6),
        },
        "verified_conditions_1_to_3": prev_comb["results"]["by_condition"],
        "transfer_qwen_arms": transfer_reader_scored,
        "deterministic_on_predicted": det_pred_scored["by_condition"],
        "grounder_3axis_audits": grounder_audits,
    }
    eval24_reader.save_json("transfer_summary.json", full_report)

    print("\n================ EVAL_24 VERIFIED -> PREDICTED TRANSFER SUMMARY ================")
    ver_c4 = transfer_reader_scored["by_condition"]["ver__cond4_routed_clamped"]["groups"]["all"]
    pred_c4 = transfer_reader_scored["by_condition"]["pred_v2__cond4_routed_clamped"]["groups"]["all"]
    pred_v2b_c4 = transfer_reader_scored["by_condition"]["pred_v2b__cond4_routed_clamped"]["groups"]["all"]
    det_v2 = det_pred_scored["by_condition"]["det__v2_full_sam2vid_raft_ransac"]["groups"]["all"]
    print(f"  Verified Cond 4 (Routed + Clamped Qwen):   {ver_c4['paired']}/24 ({100*ver_c4['paired_accuracy']:.1f}%)")
    print(f"  Predicted v2 Cond 4 (Routed + Clamped):    {pred_c4['paired']}/24 ({100*pred_c4['paired_accuracy']:.1f}%)")
    print(f"  Predicted v2b Cond 4 (Flow-Mask Gate):     {pred_v2b_c4['paired']}/24 ({100*pred_v2b_c4['paired_accuracy']:.1f}%)")
    print(f"  Predicted v2 Deterministic Readout:        {det_v2['paired']}/24 ({100*det_v2['paired_accuracy']:.1f}%)")
