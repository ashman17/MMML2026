"""Run the four frozen arms, or the conditional prespecified interface."""
import hashlib
import io
import json
from pathlib import Path

import modal

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
app = modal.App("mmml-idea7-ref-frame-reader")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.6.0", "torchvision==0.21.0", "transformers==4.57.3",
                      "accelerate==1.10.1", "pillow==11.3.0")
         .env({"HF_HUB_DISABLE_TELEMETRY": "1"}))
cache = modal.Volume.from_name("mmml-idea6-geoground-vggt").read_only()


@app.function(image=image, gpu="L40S", cpu=2, memory=16384, volumes={"/cache": cache},
              timeout=2700, max_containers=1)
def infer(pairs, queries):
    import time
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    snapshot = Path("/cache/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots") / REV
    checkpoint = str(snapshot) if (snapshot / "config.json").exists() else MODEL
    processor = AutoProcessor.from_pretrained(checkpoint, revision=REV)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        checkpoint, revision=REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval().to("cuda")
    images = [[Image.open(io.BytesIO(data)).convert("RGB").resize(
        (384, 384), Image.Resampling.BICUBIC) for data in pair] for pair in pairs]
    start = time.monotonic()
    for i, (index, question) in enumerate(queries):
        message = [{"role": "user", "content": [{"type": "image"}, {"type": "image"},
                                                {"type": "text", "text": question}]}]
        chat = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[chat], images=images[index], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=8, do_sample=False)
        answer = processor.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        if (i+1) % 24 == 0:
            print(f"{i+1}/{len(queries)} in {time.monotonic()-start:.1f}s", flush=True)
        yield answer


@app.local_entrypoint()
def main(structured: bool = False):
    import reader
    recs = reader.load_verified()
    for r in recs:
        assert reader.read_geometry(r["object"], r["camera"]) == {
            frame: r["gold"][frame] for frame in reader.FRAMES}
    label = "structured" if structured else "frozen"
    arms = ["structured"] if structured else reader.ARMS
    digest = hashlib.sha256((reader.PILOT / "pairs.jsonl").read_bytes()).hexdigest()
    if structured:
        baseline = json.loads((reader.RESULTS / "frozen_summary.json").read_text())
        if baseline["manifest_sha256"] != digest or reader.passes(baseline["scores"]["both"]):
            raise ValueError("Conditional interface requires this pilot's failed frozen both-evidence gate.")
    jobs = reader.make_jobs(recs, arms)
    indices = {r["id"]: i for i, r in enumerate(recs)}
    images = [[(reader.PILOT / v["image"]).read_bytes() for v in r["views"]] for r in recs]
    queries = [(indices[rid], text) for rid, _, _, text in jobs]
    rows = []
    for i, answer in enumerate(infer.remote_gen(images, queries)):
        rid, arm, frame, prompt = jobs[i]
        rows.append({"id": rid, "arm": arm, "frame": frame, "prompt": prompt, "answer": answer})
    scores = reader.score(recs, rows, arms)
    reader.save(label + "_predictions.json", rows)
    reader.save(label + "_summary.json", {"model": MODEL, "revision": REV, "manifest_sha256": digest,
                                          "scores": scores})
    print(json.dumps(scores, indent=2))
