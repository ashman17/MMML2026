"""Name MOVi train/validation target assets with frozen Qwen3-VL-8B (deviation D1 in PLAN.md).

Only ~58 hand-written asset names exist (idea7/idea8 name files, all from test-split cohorts).
Train/validation targets get an automatic short noun phrase instead: Qwen sees the frame with a
red box around the GT mask plus a zoomed crop. The phrase is then the grounder's query, exactly
as a hand-written name was for the held-out cohorts. Uses the idea7 Modal image and HF cache
read-only (same pinned Qwen revision).
"""
from __future__ import annotations

import io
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
    image = _g7.image
else:
    image = None  # unused in the container; the function definition below only needs it at deploy time

app = modal.App("mmml-idea9-lfr-names")

NAME_PROMPT = (
    "The first image shows a scene with one object marked by a red box. The second image is a zoomed crop of "
    "that object. Name the object as a short noun phrase of 3 to 7 words that includes its main color, "
    "e.g. 'white porcelain teapot' or 'black penny loafer'. Reply with the phrase only."
)


@app.function(image=image, gpu=["L40S", "A100-80GB"], cpu=2, memory=16384, volumes={"/cache": cache_vol},
              timeout=1800, max_containers=1, retries=0)
def name_assets(items: list[dict]) -> dict[str, str]:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    snap = Path(f"/cache/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/{QWEN3_REV}")
    ckpt = str(snap) if (snap / "config.json").exists() else QWEN3_REPO
    proc = AutoProcessor.from_pretrained(ckpt, revision=QWEN3_REV)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        ckpt, revision=QWEN3_REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval().to("cuda")
    out = {}
    for it in items:
        ims = [Image.open(io.BytesIO(it[k])).convert("RGB") for k in ("boxed_png", "crop_png")]
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": NAME_PROMPT}]}]
        chat = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[chat], images=ims, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            o = model.generate(**inp, max_new_tokens=16, do_sample=False)
        out[it["asset"]] = proc.decode(o[0, inp.input_ids.shape[1]:], skip_special_tokens=True).strip().strip(".'\"").lower()
    return out
