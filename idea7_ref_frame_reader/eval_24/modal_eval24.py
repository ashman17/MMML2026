"""Run Conditions 1-3 (and conditional images-withheld follow-up) on `eval_24` with frozen Qwen3-VL-8B."""
from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import modal

EVAL_READER_DIR = Path(__file__).resolve().parent
if str(EVAL_READER_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_READER_DIR))

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"

app = modal.App("mmml-idea7-ref-frame-eval24")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        "transformers==4.57.3",
        "accelerate==1.10.1",
        "pillow==11.3.0",
    )
    .env({"HF_HUB_DISABLE_TELEMETRY": "1"})
)
cache = modal.Volume.from_name("mmml-idea6-geoground-vggt").read_only()


@app.function(
    image=image,
    gpu="L40S",
    cpu=2,
    memory=16384,
    volumes={"/cache": cache},
    timeout=2700,
    max_containers=1,
)
def infer(pairs: list[list[bytes]], queries: list[tuple[int, str, bool]]):
    import time
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    snapshot = Path("/cache/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots") / REV
    checkpoint = str(snapshot) if (snapshot / "config.json").exists() else MODEL
    processor = AutoProcessor.from_pretrained(checkpoint, revision=REV)
    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            checkpoint, revision=REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .to("cuda")
    )
    images = [
        [Image.open(io.BytesIO(data)).convert("RGB").resize((384, 384), Image.Resampling.BICUBIC) for data in pair]
        for pair in pairs
    ]
    start = time.monotonic()
    for i, (index, question, use_images) in enumerate(queries):
        if use_images:
            message = [
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": question}],
                }
            ]
            chat = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[chat], images=images[index], return_tensors="pt").to("cuda")
        else:
            message = [{"role": "user", "content": [{"type": "text", "text": question}]}]
            chat = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[chat], return_tensors="pt").to("cuda")

        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=8, do_sample=False)
        answer = processor.decode(output[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
        if (i + 1) % 24 == 0:
            print(f"{i+1}/{len(queries)} in {time.monotonic()-start:.1f}s", flush=True)
        yield answer


@app.local_entrypoint()
def main(no_images_followup: bool = False):
    import config
    import eval24_reader

    recs = eval24_reader.load_and_verify_eval24()
    for r in recs:
        assert eval24_reader.read_geometry(r["object"], r["camera"]) == {
            f: r["gold"][f] for f in config.FRAMES
        }

    manifest_path = config.EVAL24_DIR / "pairs.jsonl"
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    if not no_images_followup:
        conditions = list(config.MAIN_CONDITIONS)
        jobs = eval24_reader.make_jobs(recs, conditions)
        indices = {r["id"]: i for i, r in enumerate(recs)}
        images = [[(config.EVAL24_DIR / v["image"]).read_bytes() for v in r["views"]] for r in recs]
        queries = [(indices[rid], text, True) for rid, _, _, text in jobs]

        rows = []
        for i, answer in enumerate(infer.remote_gen(images, queries)):
            rid, cond, frame, prompt_text = jobs[i]
            rows.append({"id": rid, "arm": cond, "frame": frame, "prompt": prompt_text, "answer": answer})

        scored = eval24_reader.score_eval24(recs, rows, conditions)
        eval24_reader.save_json("main_predictions.json", rows)
        eval24_reader.save_json(
            "main_summary.json",
            {
                "model": MODEL,
                "revision": REV,
                "image_eps": config.IMAGE_EPS,
                "scene_eps": config.SCENE_EPS,
                "manifest_sha256": digest,
                "results": scored,
            },
        )
        c3_still = scored["by_condition"]["cond3_frame_delta"]["still_breakdown"]
        im_still_ok = c3_still["image_still_all"]["correct"] == c3_still["image_still_all"]["n"]
        sc_still_ok = c3_still["scene_still_all"]["correct"] == c3_still["scene_still_all"]["n"]
        print(json.dumps(scored["by_condition"], indent=2))
        print(
            f"\n[Decision Gate Check] Condition 3 still accuracy: "
            f"image={c3_still['image_still_all']['correct']}/{c3_still['image_still_all']['n']}, "
            f"scene={c3_still['scene_still_all']['correct']}/{c3_still['scene_still_all']['n']} | "
            f"needs_no_images_followup={not (im_still_ok and sc_still_ok)}"
        )
    else:
        main_sum_path = config.RESULTS_DIR / "main_summary.json"
        main_pred_path = config.RESULTS_DIR / "main_predictions.json"
        if not (main_sum_path.exists() and main_pred_path.exists()):
            raise ValueError("Run Conditions 1-3 first before running --no-images-followup.")
        main_sum = json.loads(main_sum_path.read_text(encoding="utf-8"))
        if main_sum["manifest_sha256"] != digest:
            raise ValueError("Manifest hash changed since Conditions 1-3 run!")
        c3_still = main_sum["results"]["by_condition"]["cond3_frame_delta"]["still_breakdown"]
        if (
            c3_still["image_still_all"]["correct"] == c3_still["image_still_all"]["n"]
            and c3_still["scene_still_all"]["correct"] == c3_still["scene_still_all"]["n"]
        ):
            raise ValueError("Condition 3 achieved 100% on still; images-withheld follow-up is not triggered.")

        conds_fu = [config.FOLLOWUP_NO_IMAGES_COND]
        jobs = eval24_reader.make_jobs(recs, conds_fu)
        queries = [(0, text, False) for _, _, _, text in jobs]
        fu_rows = []
        for i, answer in enumerate(infer.remote_gen([], queries)):
            rid, cond, frame, prompt_text = jobs[i]
            fu_rows.append({"id": rid, "arm": cond, "frame": frame, "prompt": prompt_text, "answer": answer})

        eval24_reader.save_json("followup_no_images_predictions.json", fu_rows)
        all_rows = json.loads(main_pred_path.read_text(encoding="utf-8")) + fu_rows
        all_conds = list(config.MAIN_CONDITIONS) + conds_fu
        combined_scored = eval24_reader.score_eval24(recs, all_rows, all_conds)
        eval24_reader.save_json(
            "combined_summary.json",
            {
                "model": MODEL,
                "revision": REV,
                "image_eps": config.IMAGE_EPS,
                "scene_eps": config.SCENE_EPS,
                "manifest_sha256": digest,
                "results": combined_scored,
            },
        )
        print(json.dumps(combined_scored["by_condition"][config.FOLLOWUP_NO_IMAGES_COND], indent=2))
