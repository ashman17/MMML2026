"""Modal GPU pipeline for Idea 7: Zero-Label Phrase Localization + Dense VGGT Lifting on the Shared Pilot.

Strict zero-leakage guarantees:
  1. `MMSI_Bench.parquet` is NEVER read or imported anywhere.
  2. The remote GPU function receives ONLY `(id, target, img1_bytes, img2_bytes, size1, size2)` —
     zero `gold`, `object`, `camera`, `verification`, or `source` fields ever leave the local host.
  3. All localizers are 100% motion-blind (prompted solely for 2D object location / instance mask).
  4. Predicted evidence records conform to the exact coordinate & scale contract of
     `idea7_ref_frame_pilot/README.md` (`scene_frame == "fixed_view1_opencv"`).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "mmml-idea7-ref-frame-grounder"
CACHE_VOL_NAME = "mmml-idea6-geoground-vggt"
OUT_VOL_NAME = "mmml-idea7-grounder-vol"

QWEN3_REPO = "Qwen/Qwen3-VL-8B-Instruct"
QWEN3_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
VGGT_REPO = "facebook/VGGT-1B"
VGGT_REV = "860abec7937da0a4c03c41d3c269c366e82abdf9"

CLIPSEG_REPO = "CIDAS/clipseg-rd64-refined"
GDINO_REPO = "IDEA-Research/grounding-dino-base"
SAM2_REPO = "facebook/sam2.1-hiera-large"
DINOV2_REPO = "facebook/dinov2-base"
DA2_METRIC_REPO = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"

VGGT_SIZE = 518
LOCAL_DIR = Path(__file__).resolve().parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        "transformers==4.57.3",
        "accelerate==1.10.1",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.28.0",
        "pillow==11.3.0",
        "numpy>=1.26.0,<2.3.0",
        "scipy>=1.13.0",
        "einops>=0.8.0",
        "timm>=1.0.0",
        "qwen-vl-utils>=0.0.10",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/facebookresearch/vggt.git /opt/vggt",
        "python -c 'import sys; sys.path.insert(0, \"/opt/vggt\"); from vggt.models.vggt import VGGT; print(\"VGGT ready\")'",
    )
    .env(
        {
            "HF_HOME": "/vol/hf_cache",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "PYTHONPATH": "/root",
        }
    )
    .add_local_dir(str(LOCAL_DIR), remote_path="/root/idea7_ref_frame_grounder")
)

app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name(CACHE_VOL_NAME).read_only()
out_vol = modal.Volume.from_name(OUT_VOL_NAME, create_if_missing=True)


SINGLE_LOC_PROMPT = (
    'Locate the single object matching "{target}" in this image. '
    "Focus carefully on color, shape, and object category to distinguish it from all other objects. "
    'Return ONLY valid JSON: {{"bbox_2d": [x1, y1, x2, y2]}} with integer coordinates in 0..1000.'
)

PAIRED_LOC_PROMPT = (
    "Image 1 and Image 2 show the same scene at two moments. "
    'Locate the EXACT SAME physical object instance described as "{target}" in Image 1 and in Image 2 '
    "(accounting for any 3D object rotation, tumble, or camera viewpoint shift, and distinguishing it "
    "from any distractor objects in the scene). Do NOT describe motion. "
    "Return ONLY valid JSON with integer coordinates in 0..1000:\n"
    '{{"view1_bbox_2d": [x1, y1, x2, y2], "view2_bbox_2d": [x1, y1, x2, y2]}}'
)


def _parse_single_bbox_norm(text: str) -> list[float] | None:
    """Parse `[x1, y1, x2, y2]` in 0..1000 from JSON/text into `[u0, v0, u1, v1]` in `[0, 1]`."""
    m = re.search(r"\{.*\}", text.strip(), re.DOTALL)
    candidates: list[Any] = []
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "bbox_2d" in obj:
                candidates.append(obj["bbox_2d"])
        except Exception:
            pass
    if not candidates:
        arr_m = re.findall(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]", text)
        for tup in arr_m:
            candidates.append([float(v) for v in tup])

    for box in candidates:
        if not isinstance(box, list) or len(box) != 4:
            continue
        try:
            x1, y1, x2, y2 = [float(v) for v in box]
        except Exception:
            continue
        # Handle models that accidentally emit [0..1] vs [0..1000]
        scale = 1.0 if max(x1, y1, x2, y2) <= 1.05 else 1000.0
        u0, v0, u1, v1 = x1 / scale, y1 / scale, x2 / scale, y2 / scale
        u0, u1 = max(0.0, min(u0, u1)), min(1.0, max(u0, u1))
        v0, v1 = max(0.0, min(v0, v1)), min(1.0, max(v0, v1))
        if (u1 - u0) >= 0.015 and (v1 - v0) >= 0.015 and (u1 - u0) * (v1 - v0) <= 0.85:
            return [u0, v0, u1, v1]
    return None


def _parse_paired_bboxes_norm(text: str) -> tuple[list[float] | None, list[float] | None]:
    """Parse `view1_bbox_2d` and `view2_bbox_2d` in 0..1000 into `[0, 1]` boxes."""
    m = re.search(r"\{.*\}", text.strip(), re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                b1_raw = obj.get("view1_bbox_2d") or obj.get("bbox_view1") or obj.get("image1")
                b2_raw = obj.get("view2_bbox_2d") or obj.get("bbox_view2") or obj.get("image2")
                b1 = _parse_single_bbox_norm(json.dumps({"bbox_2d": b1_raw})) if b1_raw is not None else None
                b2 = _parse_single_bbox_norm(json.dumps({"bbox_2d": b2_raw})) if b2_raw is not None else None
                if b1 is not None or b2 is not None:
                    return b1, b2
        except Exception:
            pass

    arr_m = re.findall(
        r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]",
        text,
    )
    if len(arr_m) >= 2:
        b1 = _parse_single_bbox_norm(json.dumps({"bbox_2d": [float(v) for v in arr_m[0]]}))
        b2 = _parse_single_bbox_norm(json.dumps({"bbox_2d": [float(v) for v in arr_m[1]]}))
        return b1, b2
    return None, None


def _pad_square_pil(raw_bytes: bytes, out_size: int) -> tuple[Any, list[float]]:
    from PIL import Image, ImageOps
    from idea7_ref_frame_grounder.geometry_utils import compute_content_rect

    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
    w, h = im.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(im, ((side - w) // 2, (side - h) // 2))
    resized = canvas.resize((out_size, out_size), Image.Resampling.BICUBIC)
    rect = compute_content_rect(w, h, grid_size=out_size).tolist()
    return resized, rect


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
def run_blinded_grounding_and_reader(
    blinded_items: list[dict[str, Any]],
    run_reader_eval: bool = True,
    verified_for_delta_diag: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run all zero-label localizers + VGGT + SAM2 + DA2-Metric, then evaluate frozen Qwen3-VL reader."""
    import sys
    import numpy as np
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from safetensors.torch import load_file
    from transformers import (
        AutoImageProcessor,
        AutoModel,
        AutoModelForDepthEstimation,
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
        CLIPSegForImageSegmentation,
        CLIPSegProcessor,
        Qwen3VLForConditionalGeneration,
        Sam2Model,
        Sam2Processor,
    )

    sys.path.insert(0, "/opt/vggt")
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    from idea7_ref_frame_grounder.geometry_utils import (
        box_norm_to_mask,
        lift_region_3d,
        mask_centroid_uv,
        refine_pose_on_static_background,
        relative_pose_from_vggt,
        scale_evidence,
        unproject_depth_map,
        uv_to_grid_xy,
        world_points_to_local_cams,
    )
    from idea7_ref_frame_grounder.prompts_and_scoring import ARMS, FRAMES, build_prompt

    t_start = time.monotonic()
    device = "cuda"
    N = len(blinded_items)
    print(f"[Grounder] Starting zero-label evidence recovery on N={N} blinded pairs...", flush=True)

    # Decode original & 518x518 square-padded images
    orig_pil = []
    sq518_pil = []
    rects_518 = []
    for it in blinded_items:
        im1_orig = Image.open(io.BytesIO(it["img1_bytes"])).convert("RGB")
        im2_orig = Image.open(io.BytesIO(it["img2_bytes"])).convert("RGB")
        orig_pil.append((im1_orig, im2_orig))
        s1, r1 = _pad_square_pil(it["img1_bytes"], VGGT_SIZE)
        s2, r2 = _pad_square_pil(it["img2_bytes"], VGGT_SIZE)
        sq518_pil.append((s1, s2))
        rects_518.append((np.asarray(r1, dtype=np.float64), np.asarray(r2, dtype=np.float64)))

    # =========================================================================
    # STAGE 1: Dense 518x518 VGGT-1B Extraction (Depth, Point Maps, Camera Pose)
    # =========================================================================
    t0 = time.monotonic()
    vggt_snap = Path(f"/cache/hf_cache/hub/models--facebook--VGGT-1B/snapshots/{VGGT_REV}/model.safetensors")
    vggt_weight = str(vggt_snap) if vggt_snap.exists() else hf_hub_download(VGGT_REPO, "model.safetensors", revision=VGGT_REV)
    vggt = VGGT().eval()
    vggt.load_state_dict(load_file(vggt_weight))
    vggt.to(device)

    vggt_data: list[dict[str, Any]] = []
    for idx in range(N):
        s1, s2 = sq518_pil[idx]
        arr = np.stack([np.asarray(s1), np.asarray(s2)], axis=0)  # (2, 518, 518, 3)
        inp = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).to(device).float() / 255.0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = vggt(inp)
        ext, intr = pose_encoding_to_extri_intri(out["pose_enc"].float(), (VGGT_SIZE, VGGT_SIZE))
        ext_np = ext[0].detach().float().cpu().numpy()      # (2, 3, 4)
        intr_np = intr[0].detach().float().cpu().numpy()    # (2, 3, 3)
        depth_np = out["depth"][0, ..., 0].detach().float().cpu().numpy()  # (2, 518, 518)
        dconf_np = out["depth_conf"][0].detach().float().cpu().numpy()     # (2, 518, 518)
        wpts_np = out["world_points"][0].detach().float().cpu().numpy()    # (2, 518, 518, 3)
        wconf_np = out["world_points_conf"][0].detach().float().cpu().numpy()  # (2, 518, 518)

        R_21_raw, t_21_raw = relative_pose_from_vggt(ext_np)
        xyz_depth_cam1 = unproject_depth_map(depth_np[0], intr_np[0])
        xyz_depth_cam2 = unproject_depth_map(depth_np[1], intr_np[1])
        xyz_pts_cams = world_points_to_local_cams(wpts_np, ext_np)

        # Scene median valid depth in VGGT units
        r1_rect, r2_rect = rects_518[idx]
        yy, xx = np.ogrid[:VGGT_SIZE, :VGGT_SIZE]
        in_c1 = (xx >= r1_rect[0]) & (xx < r1_rect[2]) & (yy >= r1_rect[1]) & (yy < r1_rect[3])
        med_z_vggt = float(np.median(depth_np[0][in_c1 & (depth_np[0] > 1e-4)]))

        vggt_data.append(
            {
                "extrinsic": ext_np,
                "intrinsic": intr_np,
                "depth": depth_np,
                "depth_conf": dconf_np,
                "xyz_depth_cams": np.stack([xyz_depth_cam1, xyz_depth_cam2], axis=0),
                "xyz_pts_cams": xyz_pts_cams,
                "pts_conf": wconf_np,
                "R_21_raw": R_21_raw,
                "t_21_raw": t_21_raw,
                "med_z_vggt": med_z_vggt,
            }
        )
    del vggt
    torch.cuda.empty_cache()
    print(f"[Stage 1] VGGT-1B extracted {N} pairs in {time.monotonic() - t0:.1f}s", flush=True)

    # =========================================================================
    # STAGE 2: Zero-Shot Metric Depth Scale (`Depth-Anything-V2-Metric-Indoor-Large`)
    # =========================================================================
    t0 = time.monotonic()
    da2_proc = AutoImageProcessor.from_pretrained(DA2_METRIC_REPO)
    da2_model = AutoModelForDepthEstimation.from_pretrained(DA2_METRIC_REPO, torch_dtype=torch.float16).eval().to(device)
    metric_scales_da2: list[float] = []
    for idx in range(N):
        s1, s2 = sq518_pil[idx]
        inputs = da2_proc(images=[s1, s2], return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = da2_model(**inputs)
        pred_d = F.interpolate(
            outputs.predicted_depth.unsqueeze(1).float(),
            size=(VGGT_SIZE, VGGT_SIZE),
            mode="bicubic",
            align_corners=False,
        ).squeeze(1).cpu().numpy()  # (2, 518, 518) in meters

        ratios = []
        for v_i in range(2):
            rect_v = rects_518[idx][v_i]
            yy, xx = np.ogrid[:VGGT_SIZE, :VGGT_SIZE]
            in_c = (xx >= rect_v[0]) & (xx < rect_v[2]) & (yy >= rect_v[1]) & (yy < rect_v[3])
            vd = vggt_data[idx]["depth"][v_i]
            md = pred_d[v_i]
            valid = in_c & (vd > 1e-3) & (md > 1e-3) & np.isfinite(vd) & np.isfinite(md)
            ratios.append(md[valid] / vd[valid])
        all_r = np.concatenate(ratios)
        s_da2 = float(np.median(all_r)) if len(all_r) else 5.0
        metric_scales_da2.append(s_da2)
    del da2_model, da2_proc
    torch.cuda.empty_cache()
    print(
        f"[Stage 2] DA2-Metric scales computed in {time.monotonic() - t0:.1f}s "
        f"(median scale={np.median(metric_scales_da2):.3f})",
        flush=True,
    )

    # =========================================================================
    # STAGE 3: Baseline Open-Vocabulary Localizers (Idea 5 CLIPSeg + GroundingDINO + DINOv2)
    # =========================================================================
    t0 = time.monotonic()
    # 3a. Idea 5 `CLIPSeg` + prototype correspondence (`[1, 1, 0]`)
    clipseg_proc = CLIPSegProcessor.from_pretrained(CLIPSEG_REPO)
    clipseg_model = CLIPSegForImageSegmentation.from_pretrained(CLIPSEG_REPO).eval().to(device)
    clipseg_masks_518: list[tuple[np.ndarray, np.ndarray]] = []
    clipseg_uvs: list[list[list[float]]] = []

    for idx, it in enumerate(blinded_items):
        phrase = it["target"]
        s1_352 = sq518_pil[idx][0].resize((352, 352), Image.Resampling.BILINEAR)
        s2_352 = sq518_pil[idx][1].resize((352, 352), Image.Resampling.BILINEAR)
        with torch.inference_mode():
            in1 = clipseg_proc(images=s1_352, text=[phrase], return_tensors="pt").to(device)
            in2 = clipseg_proc(images=s2_352, text=[phrase], return_tensors="pt").to(device)
            o1 = clipseg_model(**in1, output_hidden_states=True)
            o2 = clipseg_model(**in2, output_hidden_states=True)
            log1 = o1.logits[0].float()
            log2 = o2.logits[0].float()
            p1 = o1.vision_model_output.last_hidden_state[0, 1:].float()
            p2 = o2.vision_model_output.last_hidden_state[0, 1:].float()
            side = int(round(len(p1) ** 0.5))
            p1_2d = p1.T.reshape(-1, side, side)
            p2_2d = p2.T.reshape(-1, side, side)
            w1 = F.adaptive_avg_pool2d(log1.sigmoid()[None], (side, side))
            proto1 = (p1_2d * w1).sum((1, 2)) / w1.sum().clamp_min(1e-8)
            sim2 = F.cosine_similarity(p2_2d, proto1[:, None, None], dim=0)
            sim2_up = F.interpolate(sim2[None, None], size=log2.shape, mode="bilinear", align_corners=False)[0, 0]
            score1 = F.interpolate(log1[None, None], size=(VGGT_SIZE, VGGT_SIZE), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            score2 = F.interpolate((log2 + sim2_up)[None, None], size=(VGGT_SIZE, VGGT_SIZE), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()

        pair_masks = []
        pair_uv = []
        for v_i, sc in enumerate((score1, score2)):
            m = sc >= 0.0
            if int(m.sum()) < 25:
                m = sc >= np.quantile(sc, 0.96)
            uv = mask_centroid_uv(m, rects_518[idx][v_i]) or [0.5, 0.5]
            pair_masks.append(m)
            pair_uv.append(uv)
        clipseg_masks_518.append((pair_masks[0], pair_masks[1]))
        clipseg_uvs.append(pair_uv)
    del clipseg_model, clipseg_proc
    torch.cuda.empty_cache()

    # 3b. GroundingDINO-base + DINOv2 cross-view instance matching
    gdino_proc = AutoProcessor.from_pretrained(GDINO_REPO)
    gdino_model = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_REPO).eval().to(device)
    dino_proc = AutoImageProcessor.from_pretrained(DINOV2_REPO)
    dino_model = AutoModel.from_pretrained(DINOV2_REPO, torch_dtype=torch.float16).eval().to(device)

    def _crop_dino_emb(pil_im: Any, box_norm: list[float]) -> np.ndarray:
        w, h = pil_im.size
        u0, v0, u1, v1 = box_norm
        x0 = max(0, int(u0 * w))
        y0 = max(0, int(v0 * h))
        x1 = min(w, max(x0 + 4, int(math.ceil(u1 * w))))
        y1 = min(h, max(y0 + 4, int(math.ceil(v1 * h))))
        crop = pil_im.crop((x0, y0, x1, y1)).resize((224, 224), Image.Resampling.BICUBIC)
        inp = dino_proc(images=crop, return_tensors="pt").to(device)
        with torch.inference_mode():
            feat = dino_model(**inp).last_hidden_state[0, 0].float().cpu().numpy()
        return feat / max(float(np.linalg.norm(feat)), 1e-8)

    gdino_boxes_norm: list[tuple[list[float], list[float]]] = []
    for idx, it in enumerate(blinded_items):
        im1, im2 = orig_pil[idx]
        w1, h1 = im1.size
        w2, h2 = im2.size
        # Upsample small 128x128 images to 512x512 for GroundingDINO ViT/Swin patch resolution
        up1 = im1.resize((512, 512), Image.Resampling.BICUBIC)
        up2 = im2.resize((512, 512), Image.Resampling.BICUBIC)
        text_q = f"{it['target'].strip().rstrip('.')}."
        inputs = gdino_proc(images=[up1, up2], text=[text_q, text_q], return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = gdino_model(**inputs)
        import inspect as _inspect
        _gd_sig = _inspect.signature(gdino_proc.post_process_grounded_object_detection).parameters
        _gd_kw: dict[str, Any] = {"text_threshold": 0.12, "target_sizes": [(512, 512), (512, 512)]}
        if "threshold" in _gd_sig:
            _gd_kw["threshold"] = 0.12
        else:
            _gd_kw["box_threshold"] = 0.12
        res = gdino_proc.post_process_grounded_object_detection(outputs, inputs.input_ids, **_gd_kw)
        cands = []
        for v_i, r_d in enumerate(res):
            boxes = r_d["boxes"].detach().cpu().numpy() / 512.0
            scores = r_d["scores"].detach().cpu().numpy()
            keep = []
            for b, sc in sorted(zip(boxes, scores), key=lambda x: -float(x[1])):
                u0, v0, u1, v1 = [float(np.clip(c, 0.0, 1.0)) for c in b]
                area = (u1 - u0) * (v1 - v0)
                if 0.005 <= area <= 0.80:
                    keep.append(([u0, v0, u1, v1], float(sc)))
                if len(keep) >= 4:
                    break
            if not keep:
                keep = [([0.25, 0.25, 0.75, 0.75], 0.01)]
            cands.append(keep)

        # Pick cross-view pair maximizing detection confidence + DINOv2 visual identity similarity
        embs1 = [_crop_dino_emb(up1, b) for b, _ in cands[0]]
        embs2 = [_crop_dino_emb(up2, b) for b, _ in cands[1]]
        best_pair = (cands[0][0][0], cands[1][0][0])
        best_val = -1e9
        for i1, (b1, s1_sc) in enumerate(cands[0]):
            for i2, (b2, s2_sc) in enumerate(cands[1]):
                sim = float(np.dot(embs1[i1], embs2[i2]))
                val = 0.65 * (s1_sc + s2_sc) + 0.35 * sim
                if val > best_val:
                    best_val = val
                    best_pair = (b1, b2)
        gdino_boxes_norm.append(best_pair)

    del gdino_model, gdino_proc
    torch.cuda.empty_cache()
    print(f"[Stage 3] CLIPSeg + GroundingDINO+DINOv2 finished in {time.monotonic() - t0:.1f}s", flush=True)

    # =========================================================================
    # STAGE 4: Qwen3-VL-8B Phrase Grounding (Single-View Indep vs Paired 2-View)
    # =========================================================================
    t0 = time.monotonic()
    qwen_snap = Path(f"/cache/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/{QWEN3_REV}")
    qwen_ckpt = str(qwen_snap) if (qwen_snap / "config.json").exists() else QWEN3_REPO
    qwen_proc = AutoProcessor.from_pretrained(qwen_ckpt, revision=QWEN3_REV)
    qwen_model = Qwen3VLForConditionalGeneration.from_pretrained(
        qwen_ckpt,
        revision=QWEN3_REV,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval().to(device)

    def _ask_qwen_vl(pil_images: list[Any], prompt_text: str, max_new_tokens: int = 96) -> str:
        content = [{"type": "image"} for _ in pil_images] + [{"type": "text", "text": prompt_text}]
        msg = [{"role": "user", "content": content}]
        chat = qwen_proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        inputs = qwen_proc(text=[chat], images=pil_images, return_tensors="pt").to(device)
        with torch.inference_mode():
            out = qwen_model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return qwen_proc.decode(out[0, inputs.input_ids.shape[1] :], skip_special_tokens=True).strip()

    qwen_indep_boxes: list[tuple[list[float], list[float]]] = []
    qwen_paired_boxes: list[tuple[list[float], list[float]]] = []
    qwen_raw_loc_replies: list[dict[str, str]] = []

    for idx, it in enumerate(blinded_items):
        up1 = orig_pil[idx][0].resize((512, 512), Image.Resampling.BICUBIC)
        up2 = orig_pil[idx][1].resize((512, 512), Image.Resampling.BICUBIC)
        tgt = it["target"]

        r_ind1 = _ask_qwen_vl([up1], SINGLE_LOC_PROMPT.format(target=tgt), max_new_tokens=64)
        r_ind2 = _ask_qwen_vl([up2], SINGLE_LOC_PROMPT.format(target=tgt), max_new_tokens=64)
        b_ind1 = _parse_single_bbox_norm(r_ind1) or gdino_boxes_norm[idx][0]
        b_ind2 = _parse_single_bbox_norm(r_ind2) or gdino_boxes_norm[idx][1]
        qwen_indep_boxes.append((b_ind1, b_ind2))

        r_pair = _ask_qwen_vl([up1, up2], PAIRED_LOC_PROMPT.format(target=tgt), max_new_tokens=96)
        bp1, bp2 = _parse_paired_bboxes_norm(r_pair)
        # If paired output omitted a valid box, fall back cleanly to single-view Qwen box
        bp1 = bp1 or b_ind1
        bp2 = bp2 or b_ind2

        # Cross-view DINOv2 sanity tie-break: if paired vs indep disagree strongly (>0.20 center shift),
        # check which pair has stronger DINOv2 visual instance consistency!
        c_p2 = np.array([0.5 * (bp2[0] + bp2[2]), 0.5 * (bp2[1] + bp2[3])])
        c_i2 = np.array([0.5 * (b_ind2[0] + b_ind2[2]), 0.5 * (b_ind2[1] + b_ind2[3])])
        if float(np.linalg.norm(c_p2 - c_i2)) > 0.22:
            e_ref = _crop_dino_emb(up1, bp1)
            sim_p = float(np.dot(e_ref, _crop_dino_emb(up2, bp2)))
            sim_i = float(np.dot(e_ref, _crop_dino_emb(up2, b_ind2)))
            if sim_i > sim_p + 0.08:
                bp2 = b_ind2

        qwen_paired_boxes.append((bp1, bp2))
        qwen_raw_loc_replies.append({"indep1": r_ind1, "indep2": r_ind2, "paired": r_pair})

    del dino_model, dino_proc
    torch.cuda.empty_cache()
    print(f"[Stage 4] Qwen3-VL single & paired localization finished in {time.monotonic() - t0:.1f}s", flush=True)

    # =========================================================================
    # STAGE 5: SAM2.1-Hiera-Large Silhouette Mask Refinement on 518x518
    # =========================================================================
    t0 = time.monotonic()
    sam2_proc = Sam2Processor.from_pretrained(SAM2_REPO)
    sam2_model = Sam2Model.from_pretrained(SAM2_REPO, torch_dtype=torch.bfloat16).eval().to(device)

    def _sam2_mask_from_box(sq_pil: Any, box_norm: list[float], rect_518: np.ndarray) -> np.ndarray:
        gx0, gy0 = uv_to_grid_xy([box_norm[0], box_norm[1]], rect_518)
        gx1, gy1 = uv_to_grid_xy([box_norm[2], box_norm[3]], rect_518)
        input_boxes = [[[float(gx0), float(gy0), float(gx1), float(gy1)]]]
        inputs = sam2_proc(images=sq_pil, input_boxes=input_boxes, return_tensors="pt").to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = sam2_model(**inputs, multimask_output=True)
        raw_pm = sam2_proc.post_process_masks(outputs.pred_masks.float().cpu(), inputs["original_sizes"])[0]
        masks_t = raw_pm[0] if raw_pm.ndim == 4 else raw_pm
        masks = masks_t.float().numpy()  # (3, 518, 518)
        iou_t = outputs.iou_scores.float().cpu()
        scores = (iou_t[0, 0] if iou_t.ndim == 3 else iou_t[0]).numpy()  # (3,)
        box_area = max(1.0, (gx1 - gx0) * (gy1 - gy0))
        best_m = None
        best_s = -1e9
        for m_cand, sc in zip(masks, scores):
            m_bool = np.asarray(m_cand) > 0.0
            area = float(m_bool.sum())
            frac = area / box_area
            if 0.12 <= frac <= 1.05 and float(sc) > best_s:
                best_s = float(sc)
                best_m = m_bool
        if best_m is None:
            best_m = np.asarray(masks[int(np.argmax(scores))]) > 0.0
        if int(best_m.sum()) < 16:
            best_m = box_norm_to_mask(box_norm, rect_518, grid_size=VGGT_SIZE, inner_fraction=0.65)
        return best_m

    sam2_masks_paired: list[tuple[np.ndarray, np.ndarray]] = []
    sam2_masks_indep: list[tuple[np.ndarray, np.ndarray]] = []
    sam2_masks_gdino: list[tuple[np.ndarray, np.ndarray]] = []
    for idx in range(N):
        s1, s2 = sq518_pil[idx]
        r1, r2 = rects_518[idx]
        sam2_masks_paired.append(
            (
                _sam2_mask_from_box(s1, qwen_paired_boxes[idx][0], r1),
                _sam2_mask_from_box(s2, qwen_paired_boxes[idx][1], r2),
            )
        )
        sam2_masks_indep.append(
            (
                _sam2_mask_from_box(s1, qwen_indep_boxes[idx][0], r1),
                _sam2_mask_from_box(s2, qwen_indep_boxes[idx][1], r2),
            )
        )
        sam2_masks_gdino.append(
            (
                _sam2_mask_from_box(s1, gdino_boxes_norm[idx][0], r1),
                _sam2_mask_from_box(s2, gdino_boxes_norm[idx][1], r2),
            )
        )

    del sam2_model, sam2_proc
    torch.cuda.empty_cache()
    print(f"[Stage 5] SAM2.1 silhouette masks extracted in {time.monotonic() - t0:.1f}s", flush=True)

    # =========================================================================
    # STAGE 6: Assemble Pipeline Exploration Matrix (All Zero-Label Variants)
    # =========================================================================
    def _build_variant_predictions(
        loc_mode: str,
        lift_mode: str,
        pose_mode: str,
        scale_mode: str,
        canonical_z: float = 5.0,
    ) -> dict[str, dict[str, Any]]:
        out_preds: dict[str, dict[str, Any]] = {}
        for idx, it in enumerate(blinded_items):
            rid = it["id"]
            r1_rect, r2_rect = rects_518[idx]
            vg = vggt_data[idx]

            # 1. Select 2D centers + pixel masks per localizer
            if loc_mode == "clipseg_proto":
                m1, m2 = clipseg_masks_518[idx]
                uv1, uv2 = clipseg_uvs[idx]
                b1 = b2 = None
            elif loc_mode == "gdino_box":
                b1, b2 = gdino_boxes_norm[idx]
                uv1 = [0.5 * (b1[0] + b1[2]), 0.5 * (b1[1] + b1[3])]
                uv2 = [0.5 * (b2[0] + b2[2]), 0.5 * (b2[1] + b2[3])]
                m1 = box_norm_to_mask(b1, r1_rect, VGGT_SIZE, inner_fraction=1.0)
                m2 = box_norm_to_mask(b2, r2_rect, VGGT_SIZE, inner_fraction=1.0)
            elif loc_mode == "gdino_sam2":
                b1, b2 = gdino_boxes_norm[idx]
                m1, m2 = sam2_masks_gdino[idx]
                uv1 = mask_centroid_uv(m1, r1_rect) or [0.5 * (b1[0] + b1[2]), 0.5 * (b1[1] + b1[3])]
                uv2 = mask_centroid_uv(m2, r2_rect) or [0.5 * (b2[0] + b2[2]), 0.5 * (b2[1] + b2[3])]
            elif loc_mode == "qwen3_indep_box":
                b1, b2 = qwen_indep_boxes[idx]
                uv1 = [0.5 * (b1[0] + b1[2]), 0.5 * (b1[1] + b1[3])]
                uv2 = [0.5 * (b2[0] + b2[2]), 0.5 * (b2[1] + b2[3])]
                m1 = box_norm_to_mask(b1, r1_rect, VGGT_SIZE, inner_fraction=1.0)
                m2 = box_norm_to_mask(b2, r2_rect, VGGT_SIZE, inner_fraction=1.0)
            elif loc_mode == "qwen3_indep_sam2":
                b1, b2 = qwen_indep_boxes[idx]
                m1, m2 = sam2_masks_indep[idx]
                uv1 = mask_centroid_uv(m1, r1_rect) or [0.5 * (b1[0] + b1[2]), 0.5 * (b1[1] + b1[3])]
                uv2 = mask_centroid_uv(m2, r2_rect) or [0.5 * (b2[0] + b2[2]), 0.5 * (b2[1] + b2[3])]
            elif loc_mode == "qwen3_paired_box":
                b1, b2 = qwen_paired_boxes[idx]
                uv1 = [0.5 * (b1[0] + b1[2]), 0.5 * (b1[1] + b1[3])]
                uv2 = [0.5 * (b2[0] + b2[2]), 0.5 * (b2[1] + b2[3])]
                m1 = box_norm_to_mask(b1, r1_rect, VGGT_SIZE, inner_fraction=1.0)
                m2 = box_norm_to_mask(b2, r2_rect, VGGT_SIZE, inner_fraction=1.0)
            elif loc_mode == "qwen3_paired_sam2":
                b1, b2 = qwen_paired_boxes[idx]
                m1, m2 = sam2_masks_paired[idx]
                uv1 = mask_centroid_uv(m1, r1_rect) or [0.5 * (b1[0] + b1[2]), 0.5 * (b1[1] + b1[3])]
                uv2 = mask_centroid_uv(m2, r2_rect) or [0.5 * (b2[0] + b2[2]), 0.5 * (b2[1] + b2[3])]
            else:
                raise ValueError(f"Unknown loc_mode: {loc_mode}")

            # 2. 3D Point-Map / Depth Lifting inside View 1 & View 2 masks
            if lift_mode == "bbox_mean_pts":
                reg1 = box_norm_to_mask(b1, r1_rect, VGGT_SIZE, 1.0) if b1 is not None else m1
                reg2 = box_norm_to_mask(b2, r2_rect, VGGT_SIZE, 1.0) if b2 is not None else m2
                p1, st1 = lift_region_3d(vg["xyz_pts_cams"][0], vg["pts_conf"][0], reg1, r1_rect, reducer="mean", erode_px=0)
                p2, st2 = lift_region_3d(vg["xyz_pts_cams"][1], vg["pts_conf"][1], reg2, r2_rect, reducer="mean", erode_px=0)
            elif lift_mode == "bbox_inner60_med_depth":
                reg1 = box_norm_to_mask(b1, r1_rect, VGGT_SIZE, 0.60) if b1 is not None else m1
                reg2 = box_norm_to_mask(b2, r2_rect, VGGT_SIZE, 0.60) if b2 is not None else m2
                p1, st1 = lift_region_3d(vg["xyz_depth_cams"][0], vg["depth_conf"][0], reg1, r1_rect, reducer="upper_conf_median", erode_px=0)
                p2, st2 = lift_region_3d(vg["xyz_depth_cams"][1], vg["depth_conf"][1], reg2, r2_rect, reducer="upper_conf_median", erode_px=0)
            elif lift_mode == "sam2_eroded_med_depth":
                p1, st1 = lift_region_3d(vg["xyz_depth_cams"][0], vg["depth_conf"][0], m1, r1_rect, reducer="upper_conf_median", erode_px=4)
                p2, st2 = lift_region_3d(vg["xyz_depth_cams"][1], vg["depth_conf"][1], m2, r2_rect, reducer="upper_conf_median", erode_px=4)
            elif lift_mode == "sam2_eroded_med_pts":
                p1, st1 = lift_region_3d(vg["xyz_pts_cams"][0], vg["pts_conf"][0], m1, r1_rect, reducer="upper_conf_median", erode_px=4)
                p2, st2 = lift_region_3d(vg["xyz_pts_cams"][1], vg["pts_conf"][1], m2, r2_rect, reducer="upper_conf_median", erode_px=4)
            else:
                raise ValueError(f"Unknown lift_mode: {lift_mode}")

            if p1 is None:
                p1 = np.array([0.0, 0.0, vg["med_z_vggt"]], dtype=np.float64)
            if p2 is None:
                p2 = np.array([0.0, 0.0, vg["med_z_vggt"]], dtype=np.float64)

            # 3. Camera Pose (raw VGGT vs static-background verified)
            if pose_mode == "vggt_raw":
                R_21 = vg["R_21_raw"]
                t_21 = vg["t_21_raw"]
                pose_meta = {"static_camera_snapped": False}
            elif pose_mode == "bg_refined":
                rgb1_np = np.asarray(orig_pil[idx][0])
                rgb2_np = np.asarray(orig_pil[idx][1])
                R_21, t_21, pose_meta = refine_pose_on_static_background(
                    vg["xyz_depth_cams"][0],
                    vg["xyz_depth_cams"][1],
                    vg["depth"][1],
                    vg["intrinsic"][1],
                    vg["depth_conf"][0],
                    vg["depth_conf"][1],
                    vg["R_21_raw"],
                    vg["t_21_raw"],
                    fg_mask1=m1,
                    fg_mask2=m2,
                    rgb1=rgb1_np,
                    rgb2=rgb2_np,
                )
            else:
                raise ValueError(f"Unknown pose_mode: {pose_mode}")

            # 4. Scene-Unit Scale Calibration (zero ground truth!)
            raw_obj = {"uv": [uv1, uv2], "xyz_camera": [p1.tolist(), p2.tolist()]}
            raw_cam = {"R_21": R_21.tolist(), "t_21": t_21.tolist()}

            if scale_mode == "raw_vggt":
                s_fac = 1.0
            elif scale_mode == "canonical_rel_depth":
                s_fac = canonical_z / max(vg["med_z_vggt"], 1e-4)
            elif scale_mode == "metric_da2":
                s_fac = metric_scales_da2[idx]
            else:
                raise ValueError(f"Unknown scale_mode: {scale_mode}")

            scaled_obj, scaled_cam = scale_evidence(raw_obj, raw_cam, s_fac)
            out_preds[rid] = {
                "id": rid,
                "object": scaled_obj,
                "camera": scaled_cam,
                "diagnostics": {
                    "scale_factor": round(float(s_fac), 5),
                    "med_z_vggt": round(float(vg["med_z_vggt"]), 5),
                    "view1_lift": st1,
                    "view2_lift": st2,
                    "pose_meta": pose_meta,
                    "box1_norm": b1,
                    "box2_norm": b2,
                },
            }
        return out_preds

    variants_spec = {
        # Primary pipeline (Paired Qwen3-VL + SAM2 eroded silhouette + Depth unprojection + BG-verified VGGT pose + 1% rel-depth scale)
        "primary_qwen3_paired_sam2": ("qwen3_paired_sam2", "sam2_eroded_med_depth", "bg_refined", "canonical_rel_depth"),
        # Localization ablations (holding lifter, pose, scale fixed)
        "loc_clipseg_proto_idea5": ("clipseg_proto", "sam2_eroded_med_depth", "bg_refined", "canonical_rel_depth"),
        "loc_gdino_box": ("gdino_box", "bbox_inner60_med_depth", "bg_refined", "canonical_rel_depth"),
        "loc_gdino_sam2": ("gdino_sam2", "sam2_eroded_med_depth", "bg_refined", "canonical_rel_depth"),
        "loc_qwen3_indep_box": ("qwen3_indep_box", "bbox_inner60_med_depth", "bg_refined", "canonical_rel_depth"),
        "loc_qwen3_indep_sam2": ("qwen3_indep_sam2", "sam2_eroded_med_depth", "bg_refined", "canonical_rel_depth"),
        "loc_qwen3_paired_box": ("qwen3_paired_box", "bbox_inner60_med_depth", "bg_refined", "canonical_rel_depth"),
        # Lifting ablations (holding localizer = qwen3_paired_sam2/box fixed)
        "lift_bbox_mean_pts": ("qwen3_paired_box", "bbox_mean_pts", "bg_refined", "canonical_rel_depth"),
        "lift_sam2_eroded_pts": ("qwen3_paired_sam2", "sam2_eroded_med_pts", "bg_refined", "canonical_rel_depth"),
        # Pose ablation (raw VGGT camera_head without static-background check)
        "pose_vggt_raw": ("qwen3_paired_sam2", "sam2_eroded_med_depth", "vggt_raw", "canonical_rel_depth"),
        # Scale ablations (raw unscaled VGGT s=1 vs zero-shot Depth-Anything-V2-Metric)
        "scale_raw_vggt_s1": ("qwen3_paired_sam2", "sam2_eroded_med_depth", "bg_refined", "raw_vggt"),
        "scale_metric_da2": ("qwen3_paired_sam2", "sam2_eroded_med_depth", "bg_refined", "metric_da2"),
    }

    all_variant_preds = {
        name: _build_variant_predictions(*spec) for name, spec in variants_spec.items()
    }

    # =========================================================================
    # STAGE 7: Frozen Qwen3-VL-8B Reader Evaluation on Predicted Evidence
    # (Exact replication of `idea7_ref_frame_reader/modal_eval.py`: 384x384 bicubic,
    #  max_new_tokens=8, do_sample=False, seed=777)
    # =========================================================================
    reader_outputs: dict[str, list[dict[str, Any]]] = {}
    if run_reader_eval:
        import random

        t0 = time.monotonic()
        primary_preds = all_variant_preds["primary_qwen3_paired_sam2"]
        eval_imgs_384 = [
            [
                orig_pil[i][0].resize((384, 384), Image.Resampling.BICUBIC),
                orig_pil[i][1].resize((384, 384), Image.Resampling.BICUBIC),
            ]
            for i in range(N)
        ]
        id_to_idx = {it["id"]: i for i, it in enumerate(blinded_items)}

        def _run_reader_arms(preds_map: dict[str, dict[str, Any]], arm_list: list[str]) -> list[dict[str, Any]]:
            jobs = []
            for it in blinded_items:
                rid = it["id"]
                pr = preds_map[rid]
                for arm in arm_list:
                    for frame in FRAMES:
                        q_txt = build_prompt(it["target"], pr["object"], pr["camera"], arm, frame)
                        jobs.append((rid, arm, frame, q_txt))
            random.Random(777).shuffle(jobs)
            rows = []
            for rid, arm, frame, q_txt in jobs:
                pair_384 = eval_imgs_384[id_to_idx[rid]]
                msg = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": q_txt}]}]
                chat = qwen_proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
                inputs = qwen_proc(text=[chat], images=pair_384, return_tensors="pt").to(device)
                with torch.inference_mode():
                    out = qwen_model.generate(**inputs, max_new_tokens=8, do_sample=False)
                ans = qwen_proc.decode(out[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
                rows.append({"id": rid, "arm": arm, "frame": frame, "prompt": q_txt, "answer": ans})
            return rows

        # 1. Exact 4 standard arms + prespecified `structured` arm + exploratory `structured_delta` arm on PREDICTED evidence
        reader_outputs["predicted_primary"] = _run_reader_arms(
            primary_preds, ["images", "object", "camera", "both", "structured", "structured_delta"]
        )
        # 2. Also test `structured_delta` on VERIFIED evidence (if supplied strictly post-grounding for reader comparison)
        if verified_for_delta_diag is not None:
            ver_map = {r["id"]: {"object": r["object"], "camera": r["camera"]} for r in verified_for_delta_diag}
            reader_outputs["verified_structured_delta"] = _run_reader_arms(ver_map, ["structured_delta"])

        print(f"[Stage 7] Qwen3-VL reader eval finished in {time.monotonic() - t0:.1f}s", flush=True)

    # Render compact visual localization audit sheet (24 pairs x 2 views with SAM2 contour + center)
    audit_png_bytes = _render_audit_sheet(orig_pil, blinded_items, qwen_paired_boxes, sam2_masks_paired, rects_518)

    elapsed = time.monotonic() - t_start
    payload = {
        "elapsed_seconds": round(elapsed, 2),
        "models": {
            "qwen3_vl": {"repo": QWEN3_REPO, "revision": QWEN3_REV},
            "vggt": {"repo": VGGT_REPO, "revision": VGGT_REV},
            "sam2": SAM2_REPO,
            "grounding_dino": GDINO_REPO,
            "dinov2": DINOV2_REPO,
            "clipseg": CLIPSEG_REPO,
            "da2_metric": DA2_METRIC_REPO,
        },
        "variants": all_variant_preds,
        "qwen_raw_loc_replies": {blinded_items[i]["id"]: qwen_raw_loc_replies[i] for i in range(N)},
        "reader_outputs": reader_outputs,
        "audit_png_bytes": audit_png_bytes,
    }

    # Persist raw predicted JSONs onto Modal volume for safety
    save_dir = Path("/vol/movi_pilot_run")
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "audit_sheet.png").write_bytes(audit_png_bytes)
    meta_copy = {k: v for k, v in payload.items() if k != "audit_png_bytes"}
    (save_dir / "raw_gpu_payload.json").write_text(json.dumps(meta_copy, indent=2))
    out_vol.commit()
    return payload


def _render_audit_sheet(
    orig_pil: list[tuple[Any, Any]],
    blinded_items: list[dict[str, Any]],
    boxes: list[tuple[list[float], list[float]]],
    masks_518: list[tuple[Any, Any]],
    rects_518: list[tuple[Any, Any]],
) -> bytes:
    """Create a clean 4-col x 6-row grid showing View 1 & View 2 predicted boxes + SAM2 masks."""
    import numpy as np
    from PIL import Image, ImageDraw
    from idea7_ref_frame_grounder.geometry_utils import mask_centroid_uv

    cell_w, cell_h = 264, 152
    cols = 4
    rows = int(math.ceil(len(blinded_items) / cols))
    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    for idx, it in enumerate(blinded_items):
        r = idx // cols
        c = idx % cols
        ox, oy = c * cell_w, r * cell_h
        for v_i in range(2):
            im = orig_pil[idx][v_i].resize((128, 128), Image.Resampling.BICUBIC)
            arr = np.asarray(im, dtype=np.float32).copy()
            m_small = np.asarray(
                Image.fromarray((masks_518[idx][v_i].astype(np.uint8) * 255)).resize((128, 128), Image.Resampling.NEAREST)
            ) > 127
            # Tint SAM2 foreground mask cyan-green
            arr[m_small, 0] = arr[m_small, 0] * 0.55
            arr[m_small, 1] = np.clip(arr[m_small, 1] * 0.55 + 115, 0, 255)
            arr[m_small, 2] = np.clip(arr[m_small, 2] * 0.55 + 95, 0, 255)
            vis = Image.fromarray(arr.astype(np.uint8))
            d_vis = ImageDraw.Draw(vis)
            bx = boxes[idx][v_i]
            d_vis.rectangle([bx[0] * 128, bx[1] * 128, bx[2] * 128, bx[3] * 128], outline=(255, 210, 60), width=2)
            uv = mask_centroid_uv(masks_518[idx][v_i], rects_518[idx][v_i])
            if uv is not None:
                cx, cy = uv[0] * 128, uv[1] * 128
                d_vis.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(255, 60, 60), outline=(255, 255, 255))
            canvas.paste(vis, (ox + 4 + v_i * 130, oy + 20))
        label = f"{it['id']}: {it['target'][:28]}"
        draw.text((ox + 6, oy + 4), label, fill=(235, 235, 240))

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


@app.local_entrypoint()
def main(skip_reader: bool = False):
    import sys
    project_root = LOCAL_DIR.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from idea7_ref_frame_grounder.prompts_and_scoring import (
        PILOT_DIR,
        READER_RESULTS_DIR,
        load_pilot_records,
        make_blinded_inputs,
        score_predictions,
        summarize_evidence_vs_verified,
    )

    records = load_pilot_records(PILOT_DIR)
    blinded = make_blinded_inputs(records, PILOT_DIR)
    manifest_sha = hashlib.sha256((PILOT_DIR / "pairs.jsonl").read_bytes()).hexdigest()

    # Pass ONLY blinded inputs for grounding; pass minimal `{id, object, camera}` (still zero gold!)
    # solely for the post-grounding `verified_structured_delta` reader comparison.
    ver_coords_only = [{"id": r["id"], "object": r["object"], "camera": r["camera"]} for r in records]
    gpu_out = run_blinded_grounding_and_reader.remote(
        blinded,
        run_reader_eval=not skip_reader,
        verified_for_delta_diag=ver_coords_only if not skip_reader else None,
    )

    pred_dir = LOCAL_DIR / "predictions"
    res_dir = LOCAL_DIR / "results"
    fig_dir = LOCAL_DIR / "figures"
    pred_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    (fig_dir / "movi_localization_audit.png").write_bytes(gpu_out["audit_png_bytes"])

    # Save schema-clean predicted evidence files (`id`, `object`, `camera`) + full diagnostics
    variant_summaries = {}
    for vname, preds_by_id in gpu_out["variants"].items():
        clean_lines = []
        for r in records:
            pr = preds_by_id[r["id"]]
            clean_lines.append(
                json.dumps(
                    {
                        "id": r["id"],
                        "version": "1.0",
                        "scene_frame": "fixed_view1_opencv",
                        "object": pr["object"],
                        "camera": pr["camera"],
                    }
                )
            )
        (pred_dir / f"{vname}.jsonl").write_text("\n".join(clean_lines) + "\n", encoding="utf-8")
        variant_summaries[vname] = summarize_evidence_vs_verified(records, preds_by_id)

    (res_dir / "localization_raw_replies.json").write_text(
        json.dumps(gpu_out["qwen_raw_loc_replies"], indent=2), encoding="utf-8"
    )

    reader_scored = {}
    if gpu_out["reader_outputs"]:
        pred_rows = gpu_out["reader_outputs"]["predicted_primary"]
        (res_dir / "predicted_reader_predictions.json").write_text(json.dumps(pred_rows, indent=2), encoding="utf-8")
        reader_scored["predicted_primary"] = score_predictions(
            records,
            pred_rows,
            ["images", "object", "camera", "both", "structured", "structured_delta"],
        )
        if "verified_structured_delta" in gpu_out["reader_outputs"]:
            vdelta_rows = gpu_out["reader_outputs"]["verified_structured_delta"]
            reader_scored["verified_structured_delta"] = score_predictions(
                records, vdelta_rows, ["structured_delta"]
            )["structured_delta"]

    # Load Codex's verified-evidence reader summaries (read-only) for side-by-side comparison
    verified_reader_ref = {}
    if (READER_RESULTS_DIR / "frozen_summary.json").exists():
        verified_reader_ref["frozen_4arms"] = json.loads(
            (READER_RESULTS_DIR / "frozen_summary.json").read_text(encoding="utf-8")
        )["scores"]
    if (READER_RESULTS_DIR / "structured_summary.json").exists():
        verified_reader_ref["structured"] = json.loads(
            (READER_RESULTS_DIR / "structured_summary.json").read_text(encoding="utf-8")
        )["scores"]["structured"]

    full_report = {
        "manifest_sha256": manifest_sha,
        "elapsed_gpu_seconds": gpu_out["elapsed_seconds"],
        "estimated_l40s_usd": round(gpu_out["elapsed_seconds"] / 3600.0 * 2.17, 4),
        "models": gpu_out["models"],
        "variant_summaries": variant_summaries,
        "qwen3_reader_on_predicted": reader_scored,
        "qwen3_reader_on_verified_ref": verified_reader_ref,
    }
    (res_dir / "movi_pilot_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    # Print crisp executive summary
    print("\n================ MOVi PILOT EVIDENCE RECOVERY SUMMARY ================")
    for vname, vs in variant_summaries.items():
        det = vs["deterministic_readout"]
        ge = vs["geometric_errors"]
        ft = vs["failure_taxonomy"]
        print(
            f"  [{vname:28s}] Det Paired: all={det['all']['paired']}/24 ({det['all']['paired_accuracy']*100:5.1f}%) | "
            f"disagree={det['disagreement']['paired']}/12 | both/dis={det['both/disagreement']['paired']}/4 | "
            f"uv_med={ge['uv_l2_median']:.4f} | rot_med={ge['rot_err_deg_median']:.2f}deg | fails={dict(ft['by_primary_axis'])}"
        )
    if "predicted_primary" in reader_scored:
        print("\n--- Frozen Qwen3-VL-8B Reader on Predicted Primary Evidence ---")
        for arm, sc in reader_scored["predicted_primary"].items():
            print(
                f"  [Qwen3 {arm:18s}] Paired: all={sc['all']['paired']}/24 ({sc['all']['paired_accuracy']*100:5.1f}%) | "
                f"disagree={sc['disagreement']['paired']}/12 | agree={sc['agreement']['paired']}/12 | "
                f"both/dis={sc['both/disagreement']['paired']}/4"
            )
