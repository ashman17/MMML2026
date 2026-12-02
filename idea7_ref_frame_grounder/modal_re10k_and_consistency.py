"""Complete RealEstate10K camera-only real-photo cohort (N=20) + Flow-Mask Consistency Check on MOVi Pilot."""

from __future__ import annotations

import inspect
import io
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import modal

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from idea7_ref_frame_grounder.modal_real_validation import (
    CACHE_VOL_NAME,
    LOCAL_DIR,
    OUT_VOL_NAME,
    QWEN3_REPO,
    QWEN3_REV,
    SAM2_REPO,
    VGGT_REPO,
    VGGT_REV,
    VGGT_SIZE,
    cache_vol,
    image,
    out_vol,
)

app = modal.App("mmml-idea7-re10k-and-flowcheck")


@app.function(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=32768,
    volumes={"/cache": cache_vol, "/vol": out_vol},
    timeout=1800,
    max_containers=1,
    retries=0,
)
def run_re10k_and_movi_flowcheck(movi_blinded: list[dict[str, Any]], movi_v2_preds: dict[str, Any]) -> dict[str, Any]:
    import sys as _sys
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from safetensors.torch import load_file
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
    from transformers import (
        AutoProcessor,
        Qwen3VLForConditionalGeneration,
        Sam2Model,
        Sam2Processor,
        Sam2VideoModel,
        Sam2VideoProcessor,
    )

    _sys.path.insert(0, "/opt/vggt")
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    from idea7_ref_frame_grounder.geometry_utils import (
        align_pose_and_scale_on_bg_correspondences,
        box_norm_to_mask,
        check_static_camera_from_rgb_and_bg,
        erode_binary_mask,
        fixed_xyz,
        lift_region_3d,
        mask_centroid_uv,
        read_geometry,
        relative_pose_from_vggt,
        rotation_angle_deg,
        scale_evidence,
        unproject_depth_map,
        uv_to_grid_xy,
        world_points_to_local_cams,
    )
    from idea7_ref_frame_grounder.modal_grounder_v2 import _parse_cot_final_word
    from idea7_ref_frame_grounder.modal_movi_grounder import (
        SINGLE_LOC_PROMPT,
        _pad_square_pil,
        _parse_single_bbox_norm,
    )
    from idea7_ref_frame_grounder.prompts_and_scoring import build_prompt

    t0 = time.monotonic()
    device = "cuda"

    # 1. Load VGGT-1B & RAFT-Large
    vggt_snap = Path(f"/cache/hf_cache/hub/models--facebook--VGGT-1B/snapshots/{VGGT_REV}/model.safetensors")
    vggt_weight = str(vggt_snap) if vggt_snap.exists() else hf_hub_download(VGGT_REPO, "model.safetensors", revision=VGGT_REV)
    vggt = VGGT().eval()
    vggt.load_state_dict(load_file(vggt_weight))
    vggt.to(device)

    raft_w = Raft_Large_Weights.DEFAULT
    raft_tf = raft_w.transforms()
    raft_model = raft_large(weights=raft_w, progress=False).eval().to(device)

    def _extract_vggt_and_flow(b1: bytes, b2: bytes) -> dict[str, Any]:
        s1, r1 = _pad_square_pil(b1, VGGT_SIZE)
        s2, r2 = _pad_square_pil(b2, VGGT_SIZE)
        r1_np, r2_np = np.asarray(r1, dtype=np.float64), np.asarray(r2, dtype=np.float64)
        arr = np.stack([np.asarray(s1), np.asarray(s2)], axis=0)
        inp = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).to(device).float() / 255.0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = vggt(inp)
        ext, intr = pose_encoding_to_extri_intri(out["pose_enc"].float(), (VGGT_SIZE, VGGT_SIZE))
        ext_np, intr_np = ext[0].detach().float().cpu().numpy(), intr[0].detach().float().cpu().numpy()
        depth_np = out["depth"][0, ..., 0].detach().float().cpu().numpy()
        dconf_np = out["depth_conf"][0].detach().float().cpu().numpy()
        wpts_np = out["world_points"][0].detach().float().cpu().numpy()
        wconf_np = out["world_points_conf"][0].detach().float().cpu().numpy()
        R_21, t_21 = relative_pose_from_vggt(ext_np)
        xyz_d = np.stack([unproject_depth_map(depth_np[0], intr_np[0]), unproject_depth_map(depth_np[1], intr_np[1])], axis=0)
        xyz_pts = world_points_to_local_cams(wpts_np, ext_np)

        s1_512 = s1.resize((512, 512), Image.Resampling.BICUBIC)
        s2_512 = s2.resize((512, 512), Image.Resampling.BICUBIC)
        t1_u8 = torch.from_numpy(np.array(s1_512, copy=True)).permute(2, 0, 1).unsqueeze(0)
        t2_u8 = torch.from_numpy(np.array(s2_512, copy=True)).permute(2, 0, 1).unsqueeze(0)
        in1, in2 = raft_tf(t1_u8, t2_u8)
        with torch.inference_mode():
            f12_512 = raft_model(in1.to(device), in2.to(device))[-1]
            f21_512 = raft_model(in2.to(device), in1.to(device))[-1]
        sf = float(VGGT_SIZE) / 512.0
        f12 = F.interpolate(f12_512.float(), size=(VGGT_SIZE, VGGT_SIZE), mode="bilinear", align_corners=False)[0] * sf
        f21 = F.interpolate(f21_512.float(), size=(VGGT_SIZE, VGGT_SIZE), mode="bilinear", align_corners=False)[0] * sf
        yy, xx = torch.meshgrid(torch.arange(VGGT_SIZE, device=device, dtype=torch.float32), torch.arange(VGGT_SIZE, device=device, dtype=torch.float32), indexing="ij")
        x2, y2 = xx + f12[0], yy + f12[1]
        grid = torch.stack([(x2 / (VGGT_SIZE - 1)) * 2 - 1, (y2 / (VGGT_SIZE - 1)) * 2 - 1], dim=-1).unsqueeze(0)
        f21_w = F.grid_sample(f21.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=True)[0]
        fb_err = torch.hypot(f12[0] + f21_w[0], f12[1] + f21_w[1]).cpu().numpy()
        in_b = ((x2 >= 1) & (x2 <= VGGT_SIZE - 2) & (y2 >= 1) & (y2 <= VGGT_SIZE - 2)).cpu().numpy()

        yy_g, xx_g = np.ogrid[:VGGT_SIZE, :VGGT_SIZE]
        in_c1 = (xx_g >= r1_np[0]) & (xx_g < r1_np[2]) & (yy_g >= r1_np[1]) & (yy_g < r1_np[3])
        med_z = float(np.median(depth_np[0][in_c1 & (depth_np[0] > 1e-4)]))
        return {
            "s1": s1,
            "s2": s2,
            "r1": r1_np,
            "r2": r2_np,
            "depth": depth_np,
            "dconf": dconf_np,
            "xyz_depth": xyz_d,
            "xyz_pts": xyz_pts,
            "wconf": wconf_np,
            "R_21": R_21,
            "t_21": t_21,
            "med_z": med_z,
            "f12": f12.cpu().numpy(),
            "fb_err": fb_err,
            "in_b": in_b,
        }

    # Mine RealEstate10K pairs with moderate camera rotation (10..38 deg, NO bogus trans_norm filter!)
    re_tbl = pq.read_table("/cache/act8_re10k/re10k_pairs.parquet")
    re_cands = []
    for i in range(re_tbl.num_rows):
        rot_c = float(re_tbl["rot_deg_colmap"][i].as_py())
        if 10.0 <= rot_c <= 36.0:
            re_cands.append(
                {
                    "id": f"re10k_{re_tbl['scene_key'][i].as_py()}",
                    "b1": bytes(re_tbl["image_1_jpg"][i].as_py()),
                    "b2": bytes(re_tbl["image_2_jpg"][i].as_py()),
                    "rot_deg_colmap": rot_c,
                    "R_colmap": json.loads(re_tbl["R_colmap_json"][i].as_py()),
                }
            )
        if len(re_cands) >= 48:
            break

    print(f"[RE10K] Found {len(re_cands)} moderate-pan RE10K candidate pairs", flush=True)
    re_good, re_vg_list = [], []
    for rc in re_cands:
        vg = _extract_vggt_and_flow(rc["b1"], rc["b2"])
        r_err = rotation_angle_deg(vg["R_21"], np.asarray(rc["R_colmap"], dtype=np.float64))
        if r_err <= 10.0:
            rc["vggt_colmap_rot_err_deg"] = round(r_err, 3)
            re_good.append(rc)
            re_vg_list.append(vg)
        if len(re_good) >= 32:
            break

    movi_vg_list = [_extract_vggt_and_flow(it["img1_bytes"], it["img2_bytes"]) for it in movi_blinded]

    del vggt, raft_model
    torch.cuda.empty_cache()

    # Load SAM2 + Qwen3-VL
    sam2_proc = Sam2Processor.from_pretrained(SAM2_REPO)
    sam2_model = Sam2Model.from_pretrained(SAM2_REPO, torch_dtype=torch.bfloat16).eval().to(device)
    sam2_vid_proc = Sam2VideoProcessor.from_pretrained(SAM2_REPO)
    sam2_vid_model = Sam2VideoModel.from_pretrained(SAM2_REPO, torch_dtype=torch.bfloat16).eval().to(device)
    _init_sig = inspect.signature(sam2_vid_proc.init_video_session).parameters

    qwen_snap = Path(f"/cache/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/{QWEN3_REV}")
    qwen_ckpt = str(qwen_snap) if (qwen_snap / "config.json").exists() else QWEN3_REPO
    qwen_proc = AutoProcessor.from_pretrained(qwen_ckpt, revision=QWEN3_REV)
    qwen_model = Qwen3VLForConditionalGeneration.from_pretrained(
        qwen_ckpt, revision=QWEN3_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval().to(device)

    def _ask_qwen(pil_ims: list[Any], txt: str, max_tok: int = 80) -> str:
        content = [{"type": "image"} for _ in pil_ims] + [{"type": "text", "text": txt}]
        chat = qwen_proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        inp = qwen_proc(text=[chat], images=pil_ims, return_tensors="pt").to(device)
        with torch.inference_mode():
            out = qwen_model.generate(**inp, max_new_tokens=max_tok, do_sample=False)
        return qwen_proc.decode(out[0, inp.input_ids.shape[1] :], skip_special_tokens=True).strip()

    def _sam2_mask(sq_pil: Any, box_norm: list[float], rect_518: np.ndarray) -> np.ndarray:
        gx0, gy0 = uv_to_grid_xy([box_norm[0], box_norm[1]], rect_518)
        gx1, gy1 = uv_to_grid_xy([box_norm[2], box_norm[3]], rect_518)
        inp = sam2_proc(images=sq_pil, input_boxes=[[[float(gx0), float(gy0), float(gx1), float(gy1)]]], return_tensors="pt").to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = sam2_model(**inp, multimask_output=True)
        raw_pm = sam2_proc.post_process_masks(out.pred_masks.float().cpu(), inp["original_sizes"])[0]
        masks = (raw_pm[0] if raw_pm.ndim == 4 else raw_pm).float().numpy()
        iou_t = out.iou_scores.float().cpu()
        scores = (iou_t[0, 0] if iou_t.ndim == 3 else iou_t[0]).numpy()
        box_area = max(1.0, (gx1 - gx0) * (gy1 - gy0))
        best_m, best_s = None, -1e9
        for mc, sc in zip(masks, scores):
            mb = np.asarray(mc) > 0.0
            frac = float(mb.sum()) / box_area
            if 0.10 <= frac <= 1.05 and float(sc) > best_s:
                best_s, best_m = float(sc), mb
        if best_m is None:
            best_m = np.asarray(masks[int(np.argmax(scores))]) > 0.0
        if int(best_m.sum()) < 16:
            best_m = box_norm_to_mask(box_norm, rect_518, VGGT_SIZE, 0.65)
        return best_m

    def _consistent_lift(vg: dict[str, Any], m1: np.ndarray, m2: np.ndarray, orig1: Any = None, orig2: Any = None) -> tuple[list[float], list[float], np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
        uv1 = mask_centroid_uv(m1, vg["r1"]) or [0.5, 0.5]
        uv2 = mask_centroid_uv(m2, vg["r2"]) or [0.5, 0.5]
        yy_g, xx_g = np.meshgrid(np.arange(VGGT_SIZE), np.arange(VGGT_SIZE), indexing="ij")
        r1_rect = vg["r1"]
        in_c1 = (xx_g >= r1_rect[0]) & (xx_g < r1_rect[2]) & (yy_g >= r1_rect[1]) & (yy_g < r1_rect[3])
        x2_c = np.clip(np.rint(xx_g + vg["f12"][0]).astype(int), 0, VGGT_SIZE - 1)
        y2_c = np.clip(np.rint(yy_g + vg["f12"][1]).astype(int), 0, VGGT_SIZE - 1)

        is_static = False
        if orig1 is not None and orig2 is not None:
            m1_o = np.asarray(Image.fromarray(m1.astype(np.uint8) * 255).resize(orig1.size, Image.Resampling.NEAREST)) > 127
            m2_o = np.asarray(Image.fromarray(m2.astype(np.uint8) * 255).resize(orig2.size, Image.Resampling.NEAREST)) > 127
            is_static, _ = check_static_camera_from_rgb_and_bg(np.asarray(orig1), np.asarray(orig2), m1_o, m2_o)

        alpha_21 = 1.0
        if is_static:
            R_21, t_21 = np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
            bg_st = in_c1 & (~m1) & (~m2) & (vg["depth"][0] > 1e-4) & (vg["depth"][1] > 1e-4)
            if int(bg_st.sum()) >= 64:
                alpha_21 = float(np.clip(np.median(vg["depth"][1][bg_st] / vg["depth"][0][bg_st]), 0.85, 1.18))
        else:
            valid_bg = in_c1 & (~m1) & (~m2[y2_c, x2_c]) & vg["in_b"] & (vg["fb_err"] <= 1.8) & (vg["depth"][0] > 1e-4) & (vg["depth"][1, y2_c, x2_c] > 1e-4)
            by, bx = np.nonzero(valid_bg)
            if len(bx) >= 32:
                R_21, t_21, alpha_21, _ = align_pose_and_scale_on_bg_correspondences(
                    vg["xyz_depth"][0, by, bx], vg["xyz_depth"][1, y2_c[by, bx], x2_c[by, bx]], vg["R_21"], vg["t_21"]
                )
            else:
                R_21, t_21 = vg["R_21"], vg["t_21"]

        m1_e = erode_binary_mask(m1, radius_px=3, min_keep_pixels=16)
        m2_e = erode_binary_mask(m2, radius_px=3, min_keep_pixels=16)
        valid_obj = m1_e & vg["in_b"] & (vg["fb_err"] <= 1.8) & m2_e[y2_c, x2_c] & (vg["depth"][0] > 1e-4) & (vg["depth"][1, y2_c, x2_c] > 1e-4)

        # Flow-vs-Mask Consistency Gate: reject stationary slot/shadow bleed-through when object jumped!
        use_flow = False
        if int(valid_obj.sum()) >= 20:
            oy, ox = np.nonzero(valid_obj)
            w_span = max(float(r1_rect[2] - r1_rect[0]), 1.0)
            du_flow = float(np.median(vg["f12"][0, oy, ox])) / w_span
            du_mask = uv2[0] - uv1[0]
            # Agree in direction or within 0.045 widths (allows partial border clip on camera_only while catching slot bleed!)
            if abs(du_flow - du_mask) <= 0.05 or (du_flow * du_mask > 0 and abs(du_flow) >= 0.4 * abs(du_mask)):
                use_flow = True

        if use_flow:
            oy, ox = np.nonzero(valid_obj)
            pts1 = vg["xyz_depth"][0, oy, ox]
            pts2 = vg["xyz_depth"][1, y2_c[oy, ox], x2_c[oy, ox]] / alpha_21
            cf_j = np.minimum(vg["dconf"][0, oy, ox], vg["dconf"][1, y2_c[oy, ox], x2_c[oy, ox]])
            kp = cf_j >= np.median(cf_j)
            if int(kp.sum()) >= 10:
                pts1, pts2 = pts1[kp], pts2[kp]
            p1, p2 = np.median(pts1, axis=0), np.median(pts2, axis=0)
            mode_tag = "flow_consistent_surface"
        else:
            p1_r, _ = lift_region_3d(vg["xyz_depth"][0], vg["dconf"][0], m1, vg["r1"], reducer="upper_conf_median", erode_px=4)
            p2_r, _ = lift_region_3d(vg["xyz_depth"][1], vg["dconf"][1], m2, vg["r2"], reducer="upper_conf_median", erode_px=4)
            p1 = p1_r if p1_r is not None else np.array([0.0, 0.0, vg["med_z"]])
            p2 = (p2_r / alpha_21) if p2_r is not None else np.array([0.0, 0.0, vg["med_z"]])
            mode_tag = "foreground_silhouette_median"

        return uv1, uv2, p1, p2, R_21, t_21, mode_tag

    # Part A: MOVi 24-pair Flow-Mask Consistency Upgrade (reusing exact v2_preds `uv`/boxes to rebuild masks!)
    movi_v2_consistent_preds = {}
    for idx, it in enumerate(movi_blinded):
        rid = it["id"]
        vg = movi_vg_list[idx]
        orig1 = Image.open(io.BytesIO(it["img1_bytes"])).convert("RGB")
        orig2 = Image.open(io.BytesIO(it["img2_bytes"])).convert("RGB")
        # Recover v2 masks from v2 boxes/uvs on s1, s2
        uv_prev = movi_v2_preds[rid]["object"]["uv"]
        # Build tight box around v2 SAM2 centroids / re-segment via point+box prompt
        b1_est = [max(0.0, uv_prev[0][0] - 0.16), max(0.0, uv_prev[0][1] - 0.16), min(1.0, uv_prev[0][0] + 0.16), min(1.0, uv_prev[0][1] + 0.16)]
        b2_est = [max(0.0, uv_prev[1][0] - 0.16), max(0.0, uv_prev[1][1] - 0.16), min(1.0, uv_prev[1][0] + 0.16), min(1.0, uv_prev[1][1] + 0.16)]
        m1 = _sam2_mask(vg["s1"], b1_est, vg["r1"])
        m2 = _sam2_mask(vg["s2"], b2_est, vg["r2"])
        _, _, p1, p2, R_21, t_21, tag = _consistent_lift(vg, m1, m2, orig1, orig2)
        # Preserve exact v2 `uv` from `movi_v2_preds`
        s_fac = 5.0 / max(vg["med_z"], 1e-4)
        so, sc = scale_evidence({"uv": uv_prev, "xyz_camera": [p1.tolist(), p2.tolist()]}, {"R_21": R_21.tolist(), "t_21": t_21.tolist()}, s_fac)
        movi_v2_consistent_preds[rid] = {"id": rid, "object": so, "camera": sc, "lift_mode": tag}

    # Part B: RealEstate10K Real Indoor Stationary-Object Camera Pans (N = 20)
    re_name_prompt = (
        "Image 1 and Image 2 show two views of the SAME static indoor room as the camera pans. "
        "Name ONE prominent piece of stationary furniture clearly visible in BOTH images "
        "(such as 'sofa', 'coffee table', 'armchair', 'bed', 'lamp', 'tv', 'dining table', 'cabinet'). "
        'Reply with ONLY the short 1-3 word object name (e.g., armchair).'
    )
    re_det_items = []
    re_qwen_arms = {a: {"paired": 0, "image": 0, "scene": 0, "n": 0} for a in ("images", "both", "structured", "structured_cot")}

    for rc, vg in zip(re_good, re_vg_list):
        im1_orig = Image.open(io.BytesIO(rc["b1"])).convert("RGB")
        im2_orig = Image.open(io.BytesIO(rc["b2"])).convert("RGB")
        im1 = im1_orig.resize((512, 512), Image.Resampling.BICUBIC)
        im2 = im2_orig.resize((512, 512), Image.Resampling.BICUBIC)
        raw_name = _ask_qwen([im1, im2], re_name_prompt, 16).strip().strip('."\'').lower()
        raw_name = re.sub(r"^json\s*", "", raw_name).strip()
        if not raw_name or len(raw_name) > 35 or "none" in raw_name:
            continue

        q_b1 = _parse_single_bbox_norm(_ask_qwen([im1], SINGLE_LOC_PROMPT.format(target=raw_name), 64))
        q_b2 = _parse_single_bbox_norm(_ask_qwen([im2], SINGLE_LOC_PROMPT.format(target=raw_name), 64))
        if q_b1 is None or q_b2 is None:
            continue

        m1 = _sam2_mask(vg["s1"], q_b1, vg["r1"])
        m2 = _sam2_mask(vg["s2"], q_b2, vg["r2"])
        uv1, uv2, p1_c, p2_c, R_21_c, t_21_c, ltag = _consistent_lift(vg, m1, m2)
        du = uv2[0] - uv1[0]
        if abs(du) < 0.06:
            continue

        gold_img = "right" if du > 0 else "left"
        s_indoor = 2.0 / max(vg["med_z"], 1e-4)  # 2.5% depth deadband for real room furniture
        s_tight = 5.0 / max(vg["med_z"], 1e-4)   # 1.0% tight deadband
        raw_o = {"uv": [uv1, uv2], "xyz_camera": [p1_c.tolist(), p2_c.tolist()]}
        raw_c = {"R_21": R_21_c.tolist(), "t_21": t_21_c.tolist()}
        o_in, c_in = scale_evidence(raw_o, raw_c, s_indoor)
        o_ti, c_ti = scale_evidence(raw_o, raw_c, s_tight)
        ans_in = read_geometry(o_in, c_in)
        ans_ti = read_geometry(o_ti, c_ti)
        X1_r, X2_r = fixed_xyz(raw_o, raw_c)
        rel_dx = float((X2_r[0] - X1_r[0]) / max(vg["med_z"], 1e-4))

        rb1 = box_norm_to_mask(q_b1, vg["r1"], VGGT_SIZE, 1.0)
        rb2 = box_norm_to_mask(q_b2, vg["r2"], VGGT_SIZE, 1.0)
        p1_bm, _ = lift_region_3d(vg["xyz_pts"][0], vg["wconf"][0], rb1, vg["r1"], reducer="mean", erode_px=0)
        p2_bm, _ = lift_region_3d(vg["xyz_pts"][1], vg["wconf"][1], rb2, vg["r2"], reducer="mean", erode_px=0)
        o_bm, c_bm = scale_evidence({"uv": [uv1, uv2], "xyz_camera": [p1_bm.tolist(), p2_bm.tolist()]}, {"R_21": vg["R_21"].tolist(), "t_21": vg["t_21"].tolist()}, s_indoor)
        ans_bm = read_geometry(o_bm, c_bm)

        re_det_items.append(
            {
                "id": rc["id"],
                "target": raw_name,
                "rot_deg_colmap": rc["rot_deg_colmap"],
                "vggt_colmap_rot_err_deg": rc["vggt_colmap_rot_err_deg"],
                "gold": {"image": gold_img, "scene": "still"},
                "rel_scene_dx_over_z": round(rel_dx, 5),
                "lift_mode": ltag,
                "det_indoor_2.5pct": ans_in,
                "det_tight_1.0pct": ans_ti,
                "det_naive_box_mean_2.5pct": ans_bm,
            }
        )

        im1_384 = im1_orig.resize((384, 384), Image.Resampling.BICUBIC)
        im2_384 = im2_orig.resize((384, 384), Image.Resampling.BICUBIC)
        for arm in ("images", "both", "structured"):
            ai = _ask_qwen([im1_384, im2_384], build_prompt(raw_name, o_in, c_in, arm, "image"), 8).strip().lower().rstrip(".")
            as_ = _ask_qwen([im1_384, im2_384], build_prompt(raw_name, o_in, c_in, arm, "scene"), 8).strip().lower().rstrip(".")
            re_qwen_arms[arm]["n"] += 1
            re_qwen_arms[arm]["image"] += int(ai == gold_img)
            re_qwen_arms[arm]["scene"] += int(as_ == "still")
            re_qwen_arms[arm]["paired"] += int(ai == gold_img and as_ == "still")

        cot_qi = build_prompt(raw_name, o_in, c_in, "structured", "image").replace(
            "Answer with exactly one word: left, right, or still.",
            "First compute view2 minus view1 and compare its magnitude to the still threshold in one short sentence, then end with 'FINAL: left', 'FINAL: right', or 'FINAL: still'.",
        )
        cot_qs = build_prompt(raw_name, o_in, c_in, "structured", "scene").replace(
            "Answer with exactly one word: left, right, or still.",
            "First compute view2 minus view1 and compare its magnitude to the still threshold in one short sentence, then end with 'FINAL: left', 'FINAL: right', or 'FINAL: still'.",
        )
        ci = _parse_cot_final_word(_ask_qwen([im1_384, im2_384], cot_qi, 96))
        cs = _parse_cot_final_word(_ask_qwen([im1_384, im2_384], cot_qs, 96))
        re_qwen_arms["structured_cot"]["n"] += 1
        re_qwen_arms["structured_cot"]["image"] += int(ci == gold_img)
        re_qwen_arms["structured_cot"]["scene"] += int(cs == "still")
        re_qwen_arms["structured_cot"]["paired"] += int(ci == gold_img and cs == "still")

        if len(re_det_items) >= 20:
            break

    return {
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "movi_v2_consistent_preds": movi_v2_consistent_preds,
        "realestate10k_camera_only": {
            "n_pairs": len(re_det_items),
            "det_paired_indoor_2.5pct": sum(x["det_indoor_2.5pct"] == x["gold"] for x in re_det_items),
            "det_paired_tight_1.0pct": sum(x["det_tight_1.0pct"] == x["gold"] for x in re_det_items),
            "det_paired_naive_box_mean_2.5pct": sum(x["det_naive_box_mean_2.5pct"] == x["gold"] for x in re_det_items),
            "vggt_colmap_rot_err_median_deg": round(float(np.median([x["vggt_colmap_rot_err_deg"] for x in re_det_items])), 3) if re_det_items else 0.0,
            "qwen3_reader_arms": re_qwen_arms,
            "items": re_det_items,
        },
    }


@app.local_entrypoint()
def main():
    from idea7_ref_frame_grounder.prompts_and_scoring import (
        PILOT_DIR,
        load_pilot_records,
        make_blinded_inputs,
        summarize_evidence_vs_verified,
    )

    records = load_pilot_records(PILOT_DIR)
    blinded = make_blinded_inputs(records, PILOT_DIR)
    v2_lines = (LOCAL_DIR / "predictions" / "v2_full_sam2vid_raft_ransac.jsonl").read_text(encoding="utf-8").splitlines()
    v2_preds = {json.loads(line)["id"]: json.loads(line) for line in v2_lines if line.strip()}

    out = run_re10k_and_movi_flowcheck.remote(blinded, v2_preds)

    # Save consistent MOVi v2b predictions & summary
    v2b_preds = out["movi_v2_consistent_preds"]
    v2b_summary = summarize_evidence_vs_verified(records, v2b_preds)
    clean_lines = [
        json.dumps(
            {
                "id": r["id"],
                "version": "1.0",
                "scene_frame": "fixed_view1_opencv",
                "object": v2b_preds[r["id"]]["object"],
                "camera": v2b_preds[r["id"]]["camera"],
            }
        )
        for r in records
    ]
    (LOCAL_DIR / "predictions" / "v2b_flow_consistent_sam2vid_ransac.jsonl").write_text(
        "\n".join(clean_lines) + "\n", encoding="utf-8"
    )

    # Update `movi_pilot_v2_report.json` with `v2b_flow_consistent_sam2vid_ransac`
    v2_rep_path = LOCAL_DIR / "results" / "movi_pilot_v2_report.json"
    v2_rep = json.loads(v2_rep_path.read_text(encoding="utf-8"))
    v2_rep["v2_variant_summaries"]["v2b_flow_consistent_sam2vid_ransac"] = v2b_summary
    v2_rep_path.write_text(json.dumps(v2_rep, indent=2), encoding="utf-8")

    # Merge completed RealEstate10K results into `real_external_validation.json`
    real_path = LOCAL_DIR / "results" / "real_external_validation.json"
    real_rep = json.loads(real_path.read_text(encoding="utf-8"))
    real_rep["realestate10k_camera_only"] = out["realestate10k_camera_only"]
    real_rep["re10k_followup_seconds"] = out["elapsed_seconds"]
    real_path.write_text(json.dumps(real_rep, indent=2), encoding="utf-8")

    det = v2b_summary["deterministic_readout"]
    print("\n=== MOVi v2b Flow-Consistent Summary ===")
    print(
        f"  Det Paired: all={det['all']['paired']}/24 ({det['all']['paired_accuracy']*100:.1f}%) | "
        f"dis={det['disagreement']['paired']}/12 | cam_only={det['camera_only']['paired']}/8 | "
        f"obj_only={det['object_only']['paired']}/8 | both={det['both']['paired']}/8 (both_dis={det['both/disagreement']['paired']}/4)"
    )
    print("\n=== RealEstate10K Camera-Only Disagreement Summary ===")
    re_s = out["realestate10k_camera_only"]
    print(json.dumps({k: v for k, v in re_s.items() if k != "items"}, indent=2))
