#!/usr/bin/env python3
"""Grounded reasoning harness (Idea 2 poster pipeline).

Stages, each resumable and run by its own subcommand:
  objects  Qwen lists the objects in each image, including those named in the question (GPU: vLLM).
  ground   Grounding DINO boxes each object; VGGT depth + cameras lift every box to 3D in Image 1's camera frame
           (GPU: torch, no vLLM).
  reason   Qwen answers with the images plus the stitched grounding: free chain of thought (g_cot), a structured
           premise/inference argument with fallback (g_struct), or g_struct with wrong geometry (control).
  verify   Qwen extracts the trace's camera and object-relation claims (without seeing the geometry); code checks
           them against the 3D grounding; an option whose trace is contradicted is eliminated and Qwen re-answers.
  report   Ablation ladder, McNemar tests, elimination statistics and confidence calibration.
  progress Running accuracy and early-warning flags while jobs are still writing (read-only).

Stitching (merging detections across views and computing relations) is deterministic code, run on the fly.
Coordinates: world = Image 1's camera, OpenCV axes (x right, y down, z forward), VGGT's arbitrary scale.
"""

import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import workflow as wf

# v2 (after the first Orchard run): letter instruction instead of the "X" placeholder, a format example and a
# camera-section pointer in the reasoning prompts; objects capped at MAX_LABELS with a repetition penalty;
# "quote" first in the extractor's fields, with an example. v1 outputs stay in their files and directories.
GROUNDED_VERSION = "grounded-v2"
OBJECTS_VERSION = "objects-v2"
GROUND_VERSION = "ground-v2"
EXTRACT_VERSION = "verify-extract-v2"
MAX_LABELS = 20
REPETITION_PENALTY = 1.15   # Qwen2.5-VL's own default (1.05) did not stop the label loops seen with objects-v1
DINO_MODEL = "IDEA-Research/grounding-dino-tiny"
REASON_CONDITIONS = ("g_cot", "g_struct", "g_struct_wronggeo")
LETTERS = "ABCD"
DIRECTIONS = ("left", "right", "above", "below", "front", "behind")
DEFAULTS = {"merge_frac": 0.15, "rel_frac": 0.3, "min_sep_frac": 0.05, "rot_deg": 5.0, "trans_frac": 0.3,
            "min_baseline": 0.05}


def gdir():
    return wf.DATA / "grounded"


def ground_dir():
    """One directory per grounding version (v1 used data/grounded/ground), so older grounding is never overwritten."""
    return gdir() / ("ground" if GROUND_VERSION == "ground-v1" else GROUND_VERSION)


# ----------------------------------------------------------------------------------------------- shared helpers

class Endpoint:
    """OpenAI-compatible chat endpoint (vLLM in the job, or the CMU LiteLLM gateway)."""

    def __init__(self, args):
        self.provider, self.model = args.provider, args.model
        self.base_url = args.base_url or (wf.local_secret("MMML_LITELLM_BASE_URL") or wf.CMU_GATEWAY_URL
                                          if args.provider == "litellm" else "")
        if not self.base_url.startswith(("http://", "https://")):
            raise SystemExit("--base-url must be an HTTP(S) URL")
        self.key = wf.local_secret("MMML_LITELLM_API_KEY" if args.provider == "litellm" else "MMML_API_KEY")
        if args.provider == "litellm" and not self.key:
            raise SystemExit("Set MMML_LITELLM_API_KEY in .env.local first")
        self.timeout, self.retries = args.timeout, args.retries

    def chat(self, content, max_tokens, repetition_penalty=None):
        payload = {"model": self.model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens}
        if self.provider == "compatible":
            payload["temperature"] = 0
            if repetition_penalty:            # vLLM sampling extension; not sent to the LiteLLM gateway
                payload["repetition_penalty"] = repetition_penalty
        headers = {"Content-Type": "application/json", **({"Authorization": "Bearer " + self.key} if self.key else {})}
        try:
            body = wf.post_json(self.base_url.rstrip("/") + "/chat/completions", payload, headers, self.timeout, self.retries)
            raw = body["choices"][0]["message"].get("content", "")
        except (wf.urllib.error.URLError, ValueError, KeyError, TimeoutError) as exc:
            message = str(exc)
            raise RuntimeError(message.replace(self.key, "[REDACTED]") if self.key else message) from exc
        if isinstance(raw, list):
            raw = "\n".join(p.get("text", "") for p in raw if isinstance(p, dict))
        return raw


def image_content(item, text):
    content = [{"type": "text", "text": text}]
    for n, rel in enumerate(item["images"], 1):
        path = wf.DATA / rel
        mime = "image/png" if path.suffix == ".png" else "image/jpeg"
        encoded = wf.base64.b64encode(path.read_bytes()).decode("ascii")
        content += [{"type": "text", "text": f"Image {n}:"},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}]
    return content


def json_array(raw):
    text = re.sub(r"```(?:json)?", "", str(raw or ""))
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, list) else None


def split_options(question):
    """(stem, {letter: text}) from an MMSI question string."""
    parts = re.split(r"\s*Options:\s*", question, maxsplit=1)
    if len(parts) != 2:
        return question, {}
    pieces = re.split(r"(?:^|(?<=[\s,.;]))([A-D])[:：]\s*", parts[1])
    labels, texts = pieces[1::2], [t.strip().rstrip(",;.").strip() for t in pieces[2::2]]
    return parts[0].strip(), dict(zip(labels, texts)) if tuple(labels) == tuple(LETTERS) else {}


def canon(label):
    words = re.sub(r"[^a-z0-9 ]", " ", str(label).lower()).split()
    while words and words[0] in ("a", "an", "the"):
        words = words[1:]
    if words and len(words[-1]) > 3 and words[-1].endswith("s") and not words[-1].endswith("ss"):
        words[-1] = words[-1][:-1]
    return " ".join(words)


def mentioned(label, question):
    """Is this object named in the question or options? (whole-word match of the label or its head noun)"""
    q = " " + re.sub(r"[^a-z0-9 ]", " ", question.lower()) + " "
    c = canon(label)
    return bool(c) and (f" {c} " in q or f" {c}s " in q or f" {c.split()[-1]} " in q or f" {c.split()[-1]}s " in q)


def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def latest(path, version_key, version):
    """Last error-free record per id with the given version."""
    out = {}
    for r in wf.read_jsonl(path):
        if r.get("error") is None and r.get(version_key) == version:
            out[r["id"]] = r
    return out


def load_items():
    return {x["id"]: x for x in wf.read_jsonl(wf.DATA / "items.jsonl")}


def load_keys():
    return {x["id"]: str(x["answer"]).strip().upper() for x in wf.read_jsonl(wf.DATA / "keys.jsonl")}


def wilson(k, n, z=1.96):
    """95% Wilson interval for k successes out of n."""
    if n == 0:
        return None, None
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


class Running:
    """Running accuracy for the job logs: an unparsed answer counts as wrong."""

    def __init__(self, keys):
        self.keys, self.n, self.k = keys, 0, 0

    def add(self, item_id, answer):
        ok = answer is not None and answer == self.keys.get(item_id)
        self.n, self.k = self.n + 1, self.k + ok
        return f"[{'right' if ok else 'wrong'}; running {self.k}/{self.n} = {self.k / self.n:.0%}]"


# -------------------------------------------------------------------------------------------- stage 1: objects

OBJECTS_PROMPT = (
    "List the physical objects visible in each image, for a detector that will draw a box around each one.\n"
    "- Include every object named in the question or the answer options if it is visible, using the same words.\n"
    "- Add other clearly visible objects that help locate things (furniture, doors, windows, large items), up to "
    "{per_image} objects per image.\n"
    "- List at most {max_labels} entries in total, and each object at most once per image.\n"
    "- Labels are short noun phrases with a color or type only when needed to tell objects apart "
    "(\"black chair\", \"door\").\n"
    "Answer with only a JSON array of {{\"image\": <image number>, \"label\": \"...\"}} entries.\n\n"
    "Question (do not answer it):\n{question}")


def parse_objects(raw, n_images, question="", max_labels=None):
    """Valid (image, label) entries; repeats of the same label in the same image count once (as in v1).
    With max_labels, keep at most that many, objects named in the question first."""
    entries = json_array(raw)
    if entries is None:
        return None
    seen, out = set(), []
    for e in entries:
        try:
            image, label = int(e["image"]), str(e["label"]).strip()
        except (KeyError, TypeError, ValueError):
            continue
        key = (image, canon(label))
        if 1 <= image <= n_images and key[1] and key not in seen:
            seen.add(key)
            out.append({"image": image, "label": label})
    if max_labels is not None and len(out) > max_labels:
        named = [o for o in out if mentioned(o["label"], question)]
        keep = {id(o) for o in (named + [o for o in out if o not in named])[:max_labels]}
        out = [o for o in out if id(o) in keep]
    return out


def objects(args):
    items, endpoint = load_items(), Endpoint(args)
    path = gdir() / "objects.jsonl"
    done = latest(path, "objects_version", OBJECTS_VERSION)
    ids = wf.select_ids(args.ids, list(items.values()))
    for pos, item_id in enumerate(ids[:args.limit] if args.limit else ids, 1):
        if item_id in done and not args.force:
            continue
        item = items[item_id]
        record = {"id": item_id, "objects_version": OBJECTS_VERSION, "model": args.model,
                  "max_labels": args.max_labels, "repetition_penalty": args.repetition_penalty}
        try:
            prompt = OBJECTS_PROMPT.format(per_image=args.per_image, max_labels=args.max_labels, question=item["question"])
            raw = endpoint.chat(image_content(item, prompt), args.max_tokens, args.repetition_penalty)
            record.update(raw_output=raw, objects=parse_objects(raw, len(item["images"]), item["question"], args.max_labels),
                          error=None)
        except RuntimeError as exc:
            record["error"] = str(exc)
        append_jsonl(path, record)
        shown = record["error"] or ("unparsed" if record["objects"] is None else f"{len(record['objects'])} objects")
        print(f"{pos} {item_id}: {shown}", flush=True)
        if record["error"]:
            raise SystemExit("Request failed; inspect the last record and resume")


# --------------------------------------------------------------------------------------------- stage 2: ground

def letterbox_geometry(width, height, size=518):
    """Scale and offsets of an image letterboxed (long side = size, centered, white padding) into size x size."""
    scale = size / max(width, height)
    new_w, new_h = round(width * scale), round(height * scale)
    return scale, (size - new_w) // 2, (size - new_h) // 2, new_w, new_h


def box_point(box, geom, depth, conf, intrinsic, extrinsic, inner=0.5):
    """3D point (world = Image 1 camera) for a detection box: median of the depth-unprojected pixels in the box's
    central region, keeping the more confident half. depth/conf are H x W nested lists or arrays."""
    scale, off_x, off_y, _, _ = geom
    x0, y0, x1, y1 = (v * scale + o for v, o in zip(box, (off_x, off_y, off_x, off_y)))
    cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, max(1.5, (x1 - x0) * inner / 2), max(1.5, (y1 - y0) * inner / 2)
    H, W = len(depth), len(depth[0])
    rows = range(max(0, int(cy - hh)), min(H, int(math.ceil(cy + hh))))
    cols = range(max(0, int(cx - hw)), min(W, int(math.ceil(cx + hw))))
    pixels = [(float(conf[v][u]), u, v, float(depth[v][u])) for v in rows for u in cols
              if math.isfinite(float(depth[v][u])) and float(depth[v][u]) > 0]
    if not pixels:
        return None, 0
    threshold = sorted(p[0] for p in pixels)[len(pixels) // 2]
    kept = [p for p in pixels if p[0] >= threshold]
    fx, fy, px, py = intrinsic[0][0], intrinsic[1][1], intrinsic[0][2], intrinsic[1][2]
    R, t = [r[:3] for r in extrinsic], [r[3] for r in extrinsic]
    points = []
    for _, u, v, d in kept:
        cam = [(u - px) / fx * d, (v - py) / fy * d, d]
        diff = [cam[i] - t[i] for i in range(3)]
        points.append([sum(R[k][j] * diff[k] for k in range(3)) for j in range(3)])   # R^T (cam - t)
    median = lambda vals: sorted(vals)[len(vals) // 2]
    return [round(median([p[j] for p in points]), 4) for j in range(3)], len(points)


def pick_detections(labels, detections):
    """Best box per requested label. detections: [(box, score, detected_phrase)]."""
    best = {}
    for box, score, phrase in detections:
        words = set(canon(phrase).split())
        match = max(labels, key=lambda lab: (len(words & set(canon(lab).split())), -abs(len(canon(lab)) - len(canon(phrase)))))
        if not words & set(canon(match).split()):
            continue
        if match not in best or score > best[match][1]:
            best[match] = (box, score)
    return best


def ground_item(item, objects_list, detect, reconstruct, open_image):
    """Pure orchestration (models injected): returns the grounding record for one question."""
    images = [open_image(wf.DATA / rel) for rel in item["images"]]
    recon = reconstruct(images)        # {"extrinsic": [...], "intrinsic": [...], "depth": [HxW], "conf": [HxW], "size"}
    geoms = [letterbox_geometry(*im.size, size=recon["size"]) for im in images]
    detections, missing = [], []
    for k, image in enumerate(images, 1):
        labels = [o["label"] for o in objects_list if o["image"] == k]
        if not labels:
            continue
        chosen = pick_detections(labels, detect(image, labels))
        for label in labels:
            if label not in chosen:
                missing.append({"image": k, "label": label})
                continue
            box, score = chosen[label]
            point, n = box_point(box, geoms[k - 1], recon["depth"][k - 1], recon["conf"][k - 1],
                                 recon["intrinsic"][k - 1], recon["extrinsic"][k - 1])
            if point is None:
                missing.append({"image": k, "label": label})
                continue
            detections.append({"image": k, "label": label, "score": round(float(score), 3),
                               "box": [round(float(v), 1) for v in box], "point": point, "n_points": n})
    d1 = [float(v) for row in recon["depth"][0] for v in row if math.isfinite(float(v)) and float(v) > 0]
    scale = sorted(d1)[len(d1) // 2] if d1 else 1.0
    return {"id": item["id"], "ground_version": GROUND_VERSION, "extrinsic": recon["extrinsic"],
            "intrinsic": recon["intrinsic"], "scene_scale": round(scale, 4), "detections": detections,
            "missing": missing, "error": None}


def load_models(args):   # pragma: no cover - needs a GPU environment
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    vggt = VGGT.from_pretrained(args.vggt_model).to(device).eval()
    processor = AutoProcessor.from_pretrained(args.dino_model)
    dino = AutoModelForZeroShotObjectDetection.from_pretrained(args.dino_model).to(device).eval()

    def open_image(path):
        return Image.open(path).convert("RGB")

    def reconstruct(images, size=518):
        batch = []
        for im in images:
            _, off_x, off_y, new_w, new_h = letterbox_geometry(*im.size, size=size)
            canvas = Image.new("RGB", (size, size), (255, 255, 255))
            canvas.paste(im.resize((new_w, new_h), Image.BICUBIC), (off_x, off_y))
            batch.append(torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).permute(2, 0, 1))
        tensor = torch.stack(batch).to(device)
        with torch.no_grad(), torch.autocast(device_type=device, dtype=dtype, enabled=device == "cuda"):
            pred = vggt(tensor)
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pred["pose_enc"], tensor.shape[-2:])
        return {"extrinsic": extrinsic[0].float().cpu().tolist(), "intrinsic": intrinsic[0].float().cpu().tolist(),
                "depth": pred["depth"][0, ..., 0].float().cpu().numpy(), "conf": pred["depth_conf"][0].float().cpu().numpy(),
                "size": size}

    def detect(image, labels):
        text = ". ".join(canon(lab) or lab.lower() for lab in labels) + "."
        inputs = processor(images=image, text=text, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = dino(**inputs)
        kwargs = {"text_threshold": args.text_threshold, "target_sizes": [image.size[::-1]]}
        try:
            result = processor.post_process_grounded_object_detection(outputs, inputs.input_ids, threshold=args.box_threshold, **kwargs)[0]
        except TypeError:   # older transformers
            result = processor.post_process_grounded_object_detection(outputs, inputs.input_ids, box_threshold=args.box_threshold, **kwargs)[0]
        phrases = result.get("text_labels", result.get("labels"))
        return [(box.tolist(), float(score), str(phrase)) for box, score, phrase in zip(result["boxes"], result["scores"], phrases)]

    return detect, reconstruct, open_image


def ground(args):
    items = load_items()
    found = latest(gdir() / "objects.jsonl", "objects_version", OBJECTS_VERSION)
    out_dir = ground_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = [i for i in wf.select_ids(args.ids, list(items.values())) if i in found and found[i]["objects"] is not None]
    ids = ids[:args.limit] if args.limit else ids
    todo = [i for i in ids if args.force or not (out_dir / f"{i}.json").exists()]
    if not todo:
        print("Nothing to ground")
        return
    detect, reconstruct, open_image = load_models(args)
    for pos, item_id in enumerate(todo, 1):
        record = ground_item(items[item_id], found[item_id]["objects"], detect, reconstruct, open_image)
        (out_dir / f"{item_id}.json").write_text(json.dumps(record), encoding="utf-8")
        print(f"{pos}/{len(todo)} {item_id}: {len(record['detections'])} boxes, {len(record['missing'])} missing", flush=True)


def load_ground(item_id):
    path = ground_dir() / f"{item_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# -------------------------------------------------------------------------------------------- stitching (CPU)

def stitch(ground_record, merge_frac=DEFAULTS["merge_frac"]):
    """Merge detections of the same object across views: same canonical label, 3D centers within
    merge_frac x scene scale. Returns entities [{"eid", "label", "images", "point"}] ordered E1, E2, ..."""
    dets = ground_record["detections"]
    parent = list(range(len(dets)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    limit = merge_frac * ground_record["scene_scale"]
    for i in range(len(dets)):
        for j in range(i + 1, len(dets)):
            a, b = dets[i], dets[j]
            if a["image"] != b["image"] and canon(a["label"]) == canon(b["label"]) and math.dist(a["point"], b["point"]) <= limit:
                parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i, d in enumerate(dets):
        groups[find(i)].append(d)
    entities = []
    for members in groups.values():
        point = [round(sum(m["point"][k] for m in members) / len(members), 4) for k in range(3)]
        entities.append({"label": members[0]["label"], "images": sorted({m["image"] for m in members}), "point": point})
    entities.sort(key=lambda e: (e["images"][0], canon(e["label"])))
    for n, e in enumerate(entities, 1):
        e["eid"] = f"E{n}"
    return entities


def in_camera(point, extrinsic):
    R, t = [r[:3] for r in extrinsic], [r[3] for r in extrinsic]
    return [sum(R[i][k] * point[k] for k in range(3)) + t[i] for i in range(3)]


def relation_signs(a, b, extrinsic, scale, rel_frac, min_sep_frac):
    """Clear directions of entity a relative to entity b as seen from a camera: {'left': +1/-1, ...}, +1 meaning
    the direction holds, -1 its opposite; ambiguous axes are left out. Empty if the two are too close."""
    pa, pb = in_camera(a, extrinsic), in_camera(b, extrinsic)
    d = [pa[i] - pb[i] for i in range(3)]
    dist = math.sqrt(sum(v * v for v in d))
    if dist < min_sep_frac * scale:
        return {}
    out = {}
    for axis, (neg, pos) in enumerate((("left", "right"), ("above", "below"), ("front", "behind"))):
        if abs(d[axis]) >= rel_frac * dist:
            out[pos if d[axis] > 0 else neg] = 1
            out[neg if d[axis] > 0 else pos] = -1
    return out


def check_relation(claim, entities, extrinsics, scale, rel_frac, min_sep_frac):
    by_id = {e["eid"]: e for e in entities}
    if not claim.get("view"):
        return "uncertain"     # not stated from a camera's viewpoint: geometry can't say
    signs = relation_signs(by_id[claim["subject"]]["point"], by_id[claim["object"]]["point"],
                           extrinsics[claim["view"] - 1], scale, rel_frac, min_sep_frac)
    if claim["relation"] not in signs:
        return "uncertain"
    return "supported" if signs[claim["relation"]] > 0 else "contradicted"


PHRASE = {"left": "left of", "right": "right of", "above": "above", "below": "below",
          "front": "in front of (nearer to the camera than)", "behind": "behind (farther from the camera than)"}


def grounding_text(ground_record, entities, item, th, max_relations=40):
    extr, scale = ground_record["extrinsic"], ground_record["scene_scale"]
    lines = ["Grounding from an object detector (Grounding DINO) and a 3D reconstruction model (VGGT); it may be "
             "inaccurate. Positions are in Image 1's camera frame (x right, y down, z forward), in arbitrary units.",
             "Cameras:"] + (wf.camera_hint_lines(extr) or ["- Only one image."]) + ["Objects:"]
    for e in entities:
        x, y, z = e["point"]
        lines.append(f"- {e['eid']} {e['label']}: seen in image{'s' if len(e['images']) > 1 else ''} "
                     f"{', '.join(map(str, e['images']))}; position ({x:.2f}, {y:.2f}, {z:.2f})")
    if not entities:
        lines.append("- none detected")
    asked = [e for e in entities if mentioned(e["label"], item["question"])]
    pairs = [(a, b) for n, a in enumerate(entities) for b in entities[n + 1:]]
    pairs.sort(key=lambda p: -((p[0] in asked) + (p[1] in asked)))
    rel_lines = []
    for a, b in pairs:
        views = range(1, len(extr) + 1) if (a in asked and b in asked) else (1,)
        for k in views:
            signs = relation_signs(a["point"], b["point"], extr[k - 1], scale, th["rel_frac"], th["min_sep_frac"])
            clear = [PHRASE[r] for r in DIRECTIONS if signs.get(r) == 1]
            if clear:
                rel_lines.append(f"- As seen from Image {k}: {a['eid']} {a['label']} is {' and '.join(clear)} "
                                 f"{b['eid']} {b['label']}")
    lines.append("Relations (only clear ones):")
    lines += rel_lines[:max_relations] or ["- none clear"]
    return "\n".join(lines)


def wrong_geometry(ground_record, entities, donor, seed):
    """Control: same objects, wrong geometry. Entity positions are permuted (no entity keeps its own) and the
    cameras come from another question with the same number of images."""
    rng = random.Random(seed)
    points = [e["point"] for e in entities]
    order = list(range(len(points)))
    if len(order) > 1:
        while any(i == j for i, j in zip(order, range(len(order)))):
            rng.shuffle(order)
    swapped = [{**e, "point": points[order[i]]} for i, e in enumerate(entities)]
    record = {**ground_record, "extrinsic": donor["extrinsic"] if donor else ground_record["extrinsic"]}
    return record, swapped


def coverage(item, ground_record, objects_list):
    """Share of question-named objects (from the objects stage) that were boxed in at least one image."""
    named = {canon(o["label"]) for o in objects_list if mentioned(o["label"], item["question"])}
    boxed = {canon(d["label"]) for d in ground_record["detections"]}
    return (len(named & boxed) / len(named)) if named else None


class Grounding:
    """Loads grounding + stitching for a question once, with an optional wrong-geometry variant."""

    def __init__(self, items, ids, th, seed=0):
        self.items, self.th, self.cache = items, th, {}
        self.records = {i: r for i in ids if (r := load_ground(i)) is not None}
        by_count = defaultdict(list)
        for i, r in self.records.items():
            by_count[len(r["extrinsic"])].append(i)
        rng, self.donor = random.Random(seed), {}
        for members in by_count.values():
            if len(members) > 1:
                shuffled = members[:]
                while any(a == b for a, b in zip(members, shuffled)):
                    rng.shuffle(shuffled)
                self.donor.update(dict(zip(members, shuffled)))
        self.seed = seed

    def get(self, item_id, wrong=False):
        key = (item_id, wrong)
        if key not in self.cache:
            record = self.records[item_id]
            entities = stitch(record, self.th["merge_frac"])
            if wrong:
                donor = self.records.get(self.donor.get(item_id))
                record, entities = wrong_geometry(record, entities, donor, self.seed + int(re.sub(r"\D", "", item_id) or 0))
            self.cache[key] = (record, entities, grounding_text(record, entities, self.items[item_id], self.th))
        return self.cache[key]


# --------------------------------------------------------------------------------------------- stage 3: reason

ANSWER_LINE = ("End with a last line 'Final answer: ' followed by the letter of the option you choose (A, B, C or D), "
               "not a placeholder.")
CAMERA_POINTER = ("The 'Cameras' section says how the camera moved and turned between the images: rely on it for "
                  "questions about the camera or viewpoint. Use 'Objects' and 'Relations' for where things are.")
COT_PROMPT = ("Answer this spatial reasoning multiple-choice question using the supplied images and the grounding "
              "below. " + CAMERA_POINTER + " Briefly explain the evidence you used. " + ANSWER_LINE +
              "\n\n{grounding}\n\n{question}")
STRUCT_PROMPT = (
    "Answer this spatial reasoning multiple-choice question using the supplied images and the grounding below. "
    + CAMERA_POINTER + "\n"
    "Write your reasoning as an argument, with these headings and line labels:\n"
    "Premises:\nP1: <one fact> [source: camera, grounding E<n>, or image <k>]\nP2: ...\n"
    "Inferences:\nI1: P1 and P2 imply <conclusion>\nI2: ...\n"
    "Then the final answer line (see the last instruction).\n\n"
    "Example of the format, for a different question:\n"
    "Premises:\n"
    "P1: From Image 1 to Image 2 the camera turned about 40 degrees right. [source: camera]\n"
    "P2: As seen from Image 1, E2 lamp is left of E1 sofa. [source: grounding E1, E2]\n"
    "Inferences:\n"
    "I1: P1 implies objects on the left of Image 1 move further left or out of view in Image 2.\n"
    "I2: P2 and I1 imply the lamp is less likely to be visible in Image 2 than the sofa.\n\n"
    "Refer to objects by their E-number when they are in the grounding. When you state that something is left of, "
    "right of, in front of, behind, above or below something else, say from which image's viewpoint "
    "(\"as seen from Image 1\").\n"
    "If the grounding does not let you build such an argument, write 'STRUCTURED: no' on the first line, then "
    "reason freely, still using the grounding where it helps.\n" + ANSWER_LINE + "\n\n"
    "{grounding}\n\n{question}")


def is_structured(raw):
    text = str(raw or "")
    return (not re.search(r"STRUCTURED:\s*no", text, re.I) and bool(re.search(r"^\s*\**P1\**\s*:", text, re.M | re.I))
            and bool(re.search(r"^\s*\**I1\**\s*:", text, re.M | re.I)))


def question_text(item, remaining=None, feedback=""):
    if remaining is None:
        return item["question"]
    stem, options = split_options(item["question"])
    shown = ", ".join(f"{k}: {options[k]}" for k in LETTERS if k in remaining)
    return f"{feedback}{stem}\nOptions: {shown}"


def reason_prompt(condition, grounding, question):
    return (COT_PROMPT if condition == "g_cot" else STRUCT_PROMPT).format(grounding=grounding, question=question)


def reason(args):
    items, endpoint, keys = load_items(), Endpoint(args), load_keys()
    ids = wf.select_ids(args.ids, list(items.values()))
    th = {k: getattr(args, k) for k in DEFAULTS}
    grounding = Grounding(items, ids, th, args.seed)
    ids = [i for i in ids if i in grounding.records]
    ids = ids[:args.limit] if args.limit else ids
    for condition in args.conditions:
        out = wf.run_path(args.provider, args.model, condition)
        done = latest(out, "prompt_version", f"{GROUNDED_VERSION}+{condition}")
        tally = Running(keys)
        for pos, item_id in enumerate(ids, 1):
            if item_id in done and not args.force:
                tally.add(item_id, done[item_id].get("parsed_answer"))
                continue
            wrong = condition.endswith("_wronggeo")
            if wrong and item_id not in grounding.donor:
                continue
            _, _, text = grounding.get(item_id, wrong)
            prompt = reason_prompt(condition, text, question_text(items[item_id]))
            record = {"id": item_id, "condition": condition, "model": args.model,
                      "prompt_version": f"{GROUNDED_VERSION}+{condition}", "prompt": prompt}
            try:
                raw = endpoint.chat(image_content(items[item_id], prompt), args.max_tokens)
                record.update(raw_output=raw, parsed_answer=wf.parse_answer(raw), structured=is_structured(raw), error=None)
            except RuntimeError as exc:
                record["error"] = str(exc)
            append_jsonl(out, record)
            mark = tally.add(item_id, record.get("parsed_answer")) if not record["error"] else ""
            print(f"{condition} {pos}/{len(ids)} {item_id}: {record.get('parsed_answer') or record['error']} {mark}",
                  flush=True)
            if record["error"]:
                raise SystemExit("Request failed; inspect the last record and resume")


# --------------------------------------------------------------------------------------------- stage 4: verify

EXTRACT_PROMPT = (
    "Below is a model's reasoning about a question with {n} images (Image 1 to Image {n}). The objects it could "
    "refer to are:\n{entities}\n\n"
    "List every explicit spatial claim in the reasoning of these two kinds. Every claim starts with \"quote\": "
    "the exact words of the claim, copied character for character from the reasoning (a short continuous span). "
    "A claim without a quote is discarded.\n"
    "1. Camera claims: how the camera (viewpoint, photographer, \"you\") moved or turned between two images. "
    "Fields, in this order: \"quote\", \"type\": \"camera\", \"from\", \"to\" (image numbers; the camera of \"to\" "
    "relative to that of \"from\"), \"motion\" (\"turn\", \"tilt\" or \"move\"), \"direction\" (turn: left/right; "
    "tilt: up/down; move: left/right/forward/backward/up/down).\n"
    "2. Object relations between two listed objects. Fields, in this order: \"quote\", \"type\": \"relation\", "
    "\"subject\" and \"object\" (E-numbers), \"relation\" (left, right, above, below, front, behind: the subject is "
    "<relation> of the object), \"view\" (the image whose viewpoint the claim uses, or 0 if it uses another "
    "reference such as a person's facing direction or compass directions, or doesn't say).\n"
    "Split combined claims into one claim per direction, each with the same quote. Ignore claims about anything "
    "else. If there are none, answer [].\n"
    "Example of the shape of the answer (for a different reasoning):\n"
    "[{{\"quote\": \"the camera turned right from Image 1 to Image 2\", \"type\": \"camera\", \"from\": 1, \"to\": 2, "
    "\"motion\": \"turn\", \"direction\": \"right\"}}, {{\"quote\": \"E3 is behind E1 as seen from Image 2\", "
    "\"type\": \"relation\", \"subject\": \"E3\", \"object\": \"E1\", \"relation\": \"behind\", \"view\": 2}}]\n"
    "Answer with only a JSON array.\n\nReasoning:\n{trace}")


def parse_grounded_claims(raw, trace, n_images, entity_ids):
    entries = json_array(raw)
    if entries is None:
        return None, 0
    haystack, claims, dropped = wf._norm_text(trace), [], 0
    for c in entries:
        if not isinstance(c, dict) or not wf._norm_text(c.get("quote", "")) or wf._norm_text(c.get("quote", "")) not in haystack:
            dropped += 1
            continue
        kind = str(c.get("type", "")).lower()
        if kind == "camera":
            parsed, n = wf.parse_claims(json.dumps([{k: c.get(k) for k in ("quote", "from", "to", "motion", "direction")}]), trace, n_images)
            if parsed:
                claims.append({"type": "camera", **parsed[0]})
            else:
                dropped += 1
            continue
        try:
            subj, obj, rel = str(c["subject"]).upper(), str(c["object"]).upper(), str(c["relation"]).lower()
            view = int(c.get("view") or 0)
        except (KeyError, TypeError, ValueError):
            dropped += 1
            continue
        if kind != "relation" or subj not in entity_ids or obj not in entity_ids or subj == obj or rel not in DIRECTIONS \
                or not 0 <= view <= n_images:
            dropped += 1
            continue
        claims.append({"type": "relation", "quote": str(c["quote"]), "subject": subj, "object": obj,
                       "relation": rel, "view": view})
    return claims, dropped


def check_all(claims, record, entities, th):
    results = []
    for c in claims:
        if c["type"] == "camera":
            results.append(wf.check_claim(c, record["extrinsic"], th["rot_deg"], th["trans_frac"], th["min_baseline"]))
        else:
            results.append(check_relation(c, entities, record["extrinsic"], record["scene_scale"],
                                          th["rel_frac"], th["min_sep_frac"]))
    for label, verdict in (("contradicted", "inconsistent"), ("supported", "consistent"), ("uncertain", "uncertain")):
        if label in results:
            return results, verdict
    return results, "no_claims"


def describe(claim, record, entities):
    """Plain-language statement of what the geometry says, for the re-answer feedback."""
    if claim["type"] == "camera":
        m = wf.pair_motion(record["extrinsic"], claim["from"], claim["to"])
        return (f"from Image {claim['from']} to Image {claim['to']} the camera turned {abs(m['yaw']):.0f}° "
                f"{'right' if m['yaw'] >= 0 else 'left'} and moved {m['right']:+.2f} right, {m['forward']:+.2f} forward")
    by_id = {e["eid"]: e for e in entities}
    signs = relation_signs(by_id[claim["subject"]]["point"], by_id[claim["object"]]["point"],
                           record["extrinsic"][claim["view"] - 1], record["scene_scale"], 0.0, 0.0)
    clear = [PHRASE[r] for r in DIRECTIONS if signs.get(r) == 1 and r in (claim["relation"], {
        "left": "right", "right": "left", "above": "below", "below": "above", "front": "behind", "behind": "front"}[claim["relation"]])]
    return (f"as seen from Image {claim['view']}, {claim['subject']} {by_id[claim['subject']]['label']} is "
            f"{' and '.join(clear)} {claim['object']} {by_id[claim['object']]['label']}")


def verify(args):
    items, endpoint = load_items(), Endpoint(args)
    ids = wf.select_ids(args.ids, list(items.values()))
    th = {k: getattr(args, k) for k in DEFAULTS}
    grounding = Grounding(items, ids, th, args.seed)
    source = latest(wf.run_path(args.provider, args.model, args.source), "prompt_version", f"{GROUNDED_VERSION}+{args.source}")
    if not source:
        raise SystemExit(f"No {args.source} outputs; run `grounded.py reason` first")
    tag = f"{args.source}_verified" + ("_wronggeo" if args.wrong_geometry else "")
    out = wf.run_path(args.provider, args.model, tag)
    version = f"{GROUNDED_VERSION}+{tag}+{EXTRACT_VERSION}"
    done = latest(out, "prompt_version", version)
    todo = [i for i in ids if i in source and source[i]["parsed_answer"] and i in grounding.records
            and (not args.wrong_geometry or i in grounding.donor)]
    todo = todo[:args.limit] if args.limit else todo
    reasoner_wrong = args.source.endswith("_wronggeo")
    tally = Running(load_keys())
    for pos, item_id in enumerate(todo, 1):
        if item_id in done and not args.force:
            tally.add(item_id, done[item_id]["parsed_answer"])
            continue
        item = items[item_id]
        record, entities, text = grounding.get(item_id, reasoner_wrong)          # what the reasoner saw
        check_record, check_entities, _ = grounding.get(item_id, args.wrong_geometry)   # what the judge checks
        rounds, answer, trace, remaining = [], source[item_id]["parsed_answer"], source[item_id]["raw_output"], set(LETTERS)
        try:
            for round_no in range(args.max_rounds + 1):
                names = "\n".join(f"- {e['eid']} {e['label']}" for e in entities) or "- none"
                raw = endpoint.chat(EXTRACT_PROMPT.format(n=len(item["images"]), entities=names, trace=trace), args.extract_tokens)
                claims, dropped = parse_grounded_claims(raw, trace, len(item["images"]), {e["eid"] for e in entities})
                results, verdict = check_all(claims or [], check_record, check_entities, th) if claims is not None else ([], "unparsed")
                step = {"answer": answer, "structured": is_structured(trace), "claims": claims, "dropped": dropped,
                        "results": results, "verdict": verdict, "extract_raw": raw}
                rounds.append(step)
                if verdict != "inconsistent" or round_no == args.max_rounds or answer not in remaining or len(remaining) <= 2:
                    break
                bad = claims[results.index("contradicted")]
                remaining.discard(answer)
                feedback = (f"Note: a check against the 3D reconstruction contradicted this claim from a previous "
                            f"answer: \"{bad['quote']}\" (the reconstruction says {describe(bad, check_record, check_entities)}). "
                            f"Option {answer} has been eliminated; choose among the remaining options.\n\n")
                prompt = reason_prompt(args.source.replace("_wronggeo", ""), text, question_text(item, remaining, feedback))
                trace = endpoint.chat(image_content(item, prompt), args.max_tokens)
                new = wf.parse_answer(trace)
                step["eliminated"] = answer
                if new not in remaining:          # invalid re-answer: keep the previous answer and stop
                    step["reanswer_invalid"] = new
                    break
                answer = new
            final = rounds[-1]
            checked = [r for r in final["results"] if r != "uncertain"]
            out_record = {"id": item_id, "condition": tag, "model": args.model, "prompt_version": version,
                          "first_answer": source[item_id]["parsed_answer"], "parsed_answer": answer, "rounds": rounds,
                          "confidence": (checked.count("supported") + 1) / (len(checked) + 2),
                          "structured": final["structured"], "error": None}
        except RuntimeError as exc:
            out_record = {"id": item_id, "condition": tag, "prompt_version": version, "error": str(exc)}
        append_jsonl(out, out_record)
        mark = tally.add(item_id, out_record["parsed_answer"]) if not out_record["error"] else ""
        print(f"{tag} {pos}/{len(todo)} {item_id}: {out_record.get('first_answer')} -> {out_record.get('parsed_answer')} "
              f"({len(rounds)} round{'s' if len(rounds) != 1 else ''}){' ' + out_record['error'] if out_record['error'] else ''} "
              f"{mark}", flush=True)
        if out_record["error"]:
            raise SystemExit("Request failed; inspect the last record and resume")


# --------------------------------------------------------------------------------------------- stage 5: report

def mcnemar(a_correct, b_correct):
    """Exact two-sided McNemar p-value on paired booleans."""
    b = sum(x and not y for x, y in zip(a_correct, b_correct))
    c = sum(y and not x for x, y in zip(a_correct, b_correct))
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def auroc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def ladder_conditions():
    """(condition, label, prompt version) for the ablation ladder and for the controls."""
    ladder = [("images", "images (midterm baseline)", wf.PROMPT_VERSION),
              ("images_vggt", "+ camera hints (midterm)", wf.prompt_version("images_vggt")),
              ("g_cot", "+ 3D object grounding, free CoT", f"{GROUNDED_VERSION}+g_cot"),
              ("g_struct", "+ structured argument", f"{GROUNDED_VERSION}+g_struct"),
              ("g_struct_verified", "+ judge elimination", f"{GROUNDED_VERSION}+g_struct_verified+{EXTRACT_VERSION}")]
    controls = [("g_struct_wronggeo", "control: structured, wrong geometry", f"{GROUNDED_VERSION}+g_struct_wronggeo"),
                ("g_struct_verified_wronggeo", "control: elimination, judge on wrong geometry",
                 f"{GROUNDED_VERSION}+g_struct_verified_wronggeo+{EXTRACT_VERSION}")]
    return ladder, controls


def report(args):
    items, keys = load_items(), load_keys()
    ids = wf.select_ids(args.ids, list(items.values()))
    th = {k: getattr(args, k) for k in DEFAULTS}
    found = latest(gdir() / "objects.jsonl", "objects_version", OBJECTS_VERSION)
    ladder, controls = ladder_conditions()
    rows = {}
    for cond, label, version in ladder + controls:
        runs = latest(wf.run_path(args.provider, args.model, cond), "prompt_version", version)
        runs = {i: r for i, r in runs.items() if i in set(ids)}
        if runs:
            rows[cond] = (label, runs)
    if not rows:
        raise SystemExit("No runs found for these ids")
    present = [c for c, _, _ in ladder if c in rows]
    common = sorted(set.intersection(*(set(rows[c][1]) for c in present)), key=lambda i: (len(i), i))
    grounded_ok = [i for i in common if (g := load_ground(i)) and i in found
                   and (cv := coverage(items[i], g, found[i]["objects"] or [])) is not None and cv == 1.0]
    summary = {"model": args.model, "ids": args.ids, "n_common": len(common), "n_grounded_ok": len(grounded_ok),
               "thresholds": th, "rows": {}, "controls": {}}

    def table(name, subset):
        print(f"\n{name}: {len(subset)} questions (same questions in every ladder row)")
        print(f"{'condition':<48} {'acc':>6} {'vs prev p':>10} {'vs base p':>10}")
        prev, base, out = None, None, {}
        for cond in present:
            label, runs = rows[cond]
            correct = [runs[i]["parsed_answer"] == keys[i] for i in subset]
            acc = sum(correct) / len(correct) if correct else None
            p_prev = mcnemar(prev, correct) if prev is not None else None
            p_base = mcnemar(base, correct) if base is not None else None
            fmt = lambda v: "-" if v is None else f"{v:.3f}"
            print(f"{label:<48} {fmt(acc):>6} {fmt(p_prev):>10} {fmt(p_base):>10}")
            out[cond] = {"accuracy": acc, "mcnemar_vs_previous": p_prev, "mcnemar_vs_baseline": p_base}
            prev, base = correct, base if base is not None else correct
        return out

    summary["rows"]["all"] = table("Ladder", common)
    if grounded_ok:
        summary["rows"]["grounded_ok"] = table("Ladder, questions whose named objects were all boxed", grounded_ok)

    for cond, _, _ in controls:
        if cond not in rows:
            continue
        label, runs = rows[cond]
        ref = "g_struct" if cond == "g_struct_wronggeo" else "g_struct_verified"
        if ref not in rows:
            continue
        shared = [i for i in common if i in runs]
        a = [rows[ref][1][i]["parsed_answer"] == keys[i] for i in shared]
        b = [runs[i]["parsed_answer"] == keys[i] for i in shared]
        summary["controls"][cond] = {"n": len(shared), "accuracy": sum(b) / len(b) if b else None,
                                     "reference_accuracy": sum(a) / len(a) if a else None, "mcnemar": mcnemar(a, b)}
        print(f"\n{label}: {sum(b)}/{len(b)} vs {rows[ref][0]} {sum(a)}/{len(a)} on the same questions (p = {mcnemar(a, b):.3f})")

    if "g_struct_verified" in rows:
        runs = rows["g_struct_verified"][1]
        sub = [i for i in common if i in runs]
        first_verdict = Counter(runs[i]["rounds"][0]["verdict"] for i in sub)
        flagged = [i for i in sub if runs[i]["rounds"][0]["verdict"] == "inconsistent"]
        first_wrong = {i: runs[i]["first_answer"] != keys[i] for i in sub}
        changed = [i for i in sub if runs[i]["first_answer"] != runs[i]["parsed_answer"]]
        fix = sum(first_wrong[i] and runs[i]["parsed_answer"] == keys[i] for i in changed)
        broke = sum(not first_wrong[i] and runs[i]["parsed_answer"] != keys[i] for i in changed)
        conf = [runs[i]["confidence"] for i in sub]
        corr = [runs[i]["parsed_answer"] == keys[i] for i in sub]
        ranked = sorted(zip(conf, corr), key=lambda x: -x[0])
        selective = {f"{int(f * 100)}%": (sum(c for _, c in ranked[:max(1, round(f * len(ranked)))]) /
                                          max(1, round(f * len(ranked)))) for f in (0.25, 0.5, 0.75, 1.0)} if ranked else {}
        claims = Counter(r for i in sub for step in runs[i]["rounds"] for r in step["results"])
        summary["elimination"] = {
            "first_round_verdicts": dict(first_verdict),
            "flag_precision": (sum(first_wrong[i] for i in flagged) / len(flagged)) if flagged else None,
            "base_error": sum(first_wrong.values()) / len(sub) if sub else None,
            "answers_changed": len(changed), "wrong_to_right": fix, "right_to_wrong": broke,
            "claim_results": dict(claims),
            "structured_rate": sum(runs[i]["rounds"][0]["structured"] for i in sub) / len(sub) if sub else None,
            "confidence_auroc": auroc(conf, corr), "selective_accuracy": selective}
        e = summary["elimination"]
        print(f"\nJudge on first answers: {dict(first_verdict)}; flag precision {e['flag_precision']} vs base error {e['base_error']}")
        print(f"Elimination changed {len(changed)} answers: {fix} wrong->right, {broke} right->wrong")
        print(f"Claims checked: {dict(claims)}; structured traces {e['structured_rate']}")
        print(f"Confidence (supported share of checked claims): AUROC {e['confidence_auroc']}, "
              f"accuracy when keeping the most confident {selective}")
    wf.REPORTS.mkdir(exist_ok=True)
    path = wf.REPORTS / f"grounded_{re.sub(r'[^A-Za-z0-9_.-]', '_', args.model)}_{wf.ids_tag(args.ids)}.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


FLAG_MIN_N = 10        # don't raise early flags on fewer questions than this
FLAG_MIN_PAIRED = 20   # ...or compare a condition with the camera-hint baseline on fewer shared questions


def progress(args):
    """Running accuracy of every condition on the questions finished so far, safe to run while jobs write.
    Unparsed answers count as wrong. Prints early-warning flags for the failure modes of the first Orchard run."""
    items, keys = load_items(), load_keys()
    ids = wf.select_ids(args.ids, list(items.values()))
    wanted = set(ids)
    flags, summary = [], {"ids": args.ids, "n_ids": len(ids), "stages": {}, "conditions": {}}

    objs = {i: r for i, r in latest(gdir() / "objects.jsonl", "objects_version", OBJECTS_VERSION).items() if i in wanted}
    unparsed = sum(r["objects"] is None for r in objs.values())
    grounded = sum((ground_dir() / f"{i}.json").exists() for i in ids)
    summary["stages"] = {"objects_done": len(objs), "objects_unparsed": unparsed, "grounded": grounded}
    print(f"{args.ids}: {len(ids)} questions | objects {len(objs)} done, {unparsed} unparsed | grounded {grounded}")
    if len(objs) >= FLAG_MIN_N and unparsed / len(objs) > 0.05:
        flags.append(f"objects: {unparsed}/{len(objs)} outputs unparsed (label loops? check raw_output)")

    ladder, controls = ladder_conditions()
    cats = sorted({items[i]["question_type"] for i in ids})
    runs = {}
    print(f"\n{'condition':<28} {'done':>9} {'unparsed':>8} {'accuracy':>9} {'95% CI':>13}")
    for cond, _, version in ladder + controls:
        found = {i: r for i, r in latest(wf.run_path(args.provider, args.model, cond), "prompt_version", version).items()
                 if i in wanted}
        if not found:
            continue
        runs[cond] = found
        n, k = len(found), sum(r.get("parsed_answer") == keys[i] for i, r in found.items())
        miss = sum(not r.get("parsed_answer") for r in found.values())
        lo, hi = wilson(k, n)
        print(f"{cond:<28} {n:>4}/{len(ids):<4} {miss:>8} {k / n:>9.1%} {f'{lo:.0%}-{hi:.0%}':>13}")
        summary["conditions"][cond] = {"n": n, "correct": k, "unparsed": miss, "accuracy": k / n, "ci95": [lo, hi],
                                       "by_category": {}}
        if n >= FLAG_MIN_N and miss / n > 0.05:
            flags.append(f"{cond}: {miss}/{n} answers unparsed")
        for cat in cats:
            sub = [i for i in found if items[i]["question_type"] == cat]
            if sub:
                summary["conditions"][cond]["by_category"][cat] = {
                    "n": len(sub), "accuracy": sum(found[i].get("parsed_answer") == keys[i] for i in sub) / len(sub)}

    if len(cats) > 1 and runs:
        print(f"\n{'category':<42}" + "".join(f" {c[:14]:>14}" for c in runs))
        for cat in cats:
            cells = [summary["conditions"][c]["by_category"].get(cat) for c in runs]
            print(f"{cat:<42}" + "".join(f" {'-':>14}" if v is None else f" {v['accuracy']:>6.0%} (n={v['n']:>3})" for v in cells))

    if "images_vggt" in runs:
        ref = runs["images_vggt"]
        print("\nPaired with images_vggt on the questions both have finished (exploratory, re-check in the final report):")
        for cond, found in runs.items():
            if cond in ("images", "images_vggt"):
                continue
            shared = [i for i in found if i in ref]
            if not shared:
                continue
            a = [ref[i].get("parsed_answer") == keys[i] for i in shared]
            b = [found[i].get("parsed_answer") == keys[i] for i in shared]
            delta = (sum(b) - sum(a)) / len(shared)
            p = mcnemar(a, b)
            print(f"  {cond:<28} n={len(shared):>3}  {sum(b) / len(shared):.1%} vs {sum(a) / len(shared):.1%}  "
                  f"({delta:+.1%}, McNemar p = {p:.3f})")
            summary["conditions"][cond]["vs_images_vggt"] = {"n": len(shared), "delta": delta, "mcnemar": p}
            if len(shared) >= FLAG_MIN_PAIRED and delta <= -0.10:
                flags.append(f"{cond}: {delta:+.0%} behind images_vggt on {len(shared)} shared questions")
            for cat in cats if len(cats) > 1 else []:
                sc = [i for i in shared if items[i]["question_type"] == cat]
                if len(sc) >= FLAG_MIN_PAIRED:
                    d = (sum(found[i].get("parsed_answer") == keys[i] for i in sc)
                         - sum(ref[i].get("parsed_answer") == keys[i] for i in sc)) / len(sc)
                    if d <= -0.10:
                        flags.append(f"{cond}: {d:+.0%} behind images_vggt on {cat} ({len(sc)} shared questions)")

    if "g_struct_verified" in runs:
        ver = runs["g_struct_verified"].values()
        kept = sum(len(r["rounds"][0]["claims"] or []) for r in ver)
        dropped = sum(r["rounds"][0]["dropped"] for r in ver)
        verdicts = Counter(r["rounds"][0]["verdict"] for r in ver)
        structured = sum(r["rounds"][0]["structured"] for r in ver)
        print(f"\nVerify: first-round verdicts {dict(verdicts)}; claims kept {kept}, dropped {dropped}; "
              f"structured traces {structured}/{len(ver)}")
        summary["verify"] = {"verdicts": dict(verdicts), "claims_kept": kept, "claims_dropped": dropped,
                             "structured": structured}
        if len(ver) >= FLAG_MIN_N:
            if kept + dropped and dropped / (kept + dropped) > 0.5:
                flags.append(f"verify: {dropped}/{kept + dropped} extracted claims dropped (missing or non-verbatim quotes?)")
            if verdicts["no_claims"] / len(ver) > 0.7:
                flags.append(f"verify: {verdicts['no_claims']}/{len(ver)} traces with no checkable claims")
            if structured / len(ver) < 0.3:
                flags.append(f"g_struct: only {structured}/{len(ver)} traces follow the structured format")

    summary["flags"] = flags
    print("\nEarly flags:" if flags else "\nEarly flags: none")
    for f in flags:
        print("  ! " + f)
    wf.REPORTS.mkdir(exist_ok=True)
    path = wf.REPORTS / f"progress_{re.sub(r'[^A-Za-z0-9_.-]', '_', args.model)}_{wf.ids_tag(args.ids)}.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def ground_stats(args):
    """Coverage of the grounding stage, without any answers: how much of each question's named objects got boxed."""
    items = load_items()
    found = latest(gdir() / "objects.jsonl", "objects_version", OBJECTS_VERSION)
    ids = [i for i in wf.select_ids(args.ids, list(items.values())) if load_ground(i)]
    by_cat = defaultdict(list)
    for i in ids:
        g = load_ground(i)
        ents = stitch(g, args.merge_frac)
        cv = coverage(items[i], g, (found.get(i) or {}).get("objects") or [])
        by_cat[items[i]["question_type"]].append((cv, len(g["detections"]), len(g["missing"]),
                                                  sum(len(e["images"]) > 1 for e in ents)))
    print(f"{'category':<42} {'n':>4} {'all named boxed':>16} {'boxes':>6} {'missing':>8} {'cross-view':>11}")
    for cat, rows in sorted(by_cat.items()):
        full = sum(r[0] == 1.0 for r in rows) / len(rows)
        mean = lambda k: sum(r[k] for r in rows) / len(rows)
        print(f"{cat:<42} {len(rows):>4} {full:>16.2f} {mean(1):>6.1f} {mean(2):>8.1f} {mean(3):>11.1f}")


# -------------------------------------------------------------------------------------------------------- CLI

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(x, llm=True):
        x.add_argument("--ids", type=wf.ids_arg, default="sample")
        x.add_argument("--limit", type=int)
        x.add_argument("--force", action="store_true")
        x.add_argument("--seed", type=int, default=0)
        for k, v in DEFAULTS.items():
            x.add_argument("--" + k.replace("_", "-"), type=float, default=v)
        if llm:
            x.add_argument("--provider", choices=["compatible", "litellm"], default="compatible")
            x.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
            x.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
            x.add_argument("--timeout", type=int, default=600)
            x.add_argument("--retries", type=int, default=3)

    x = sub.add_parser("objects", help="Qwen lists objects per image")
    common(x); x.add_argument("--per-image", type=int, default=8); x.add_argument("--max-tokens", type=int, default=1024)
    x.add_argument("--max-labels", type=int, default=MAX_LABELS, help="cap on (image, label) entries per question")
    x.add_argument("--repetition-penalty", type=float, default=REPETITION_PENALTY,
                   help="vLLM repetition penalty for the objects call (0 = model default)")
    x.set_defaults(func=objects)
    x = sub.add_parser("ground", help="Grounding DINO boxes + VGGT 3D points (GPU, no vLLM)")
    common(x, llm=False); x.add_argument("--dino-model", default=DINO_MODEL); x.add_argument("--vggt-model", default=wf.VGGT_MODEL)
    x.add_argument("--box-threshold", type=float, default=0.3); x.add_argument("--text-threshold", type=float, default=0.25)
    x.set_defaults(func=ground)
    x = sub.add_parser("ground-stats", help="grounding coverage by category (no answers used)")
    common(x, llm=False); x.set_defaults(func=ground_stats)
    x = sub.add_parser("reason", help="answer with images + stitched grounding")
    common(x); x.add_argument("--conditions", nargs="+", choices=REASON_CONDITIONS, default=list(REASON_CONDITIONS))
    x.add_argument("--max-tokens", type=int, default=2048); x.set_defaults(func=reason)
    x = sub.add_parser("verify", help="judge claims against the grounding; eliminate contradicted answers")
    common(x); x.add_argument("--source", choices=REASON_CONDITIONS, default="g_struct")
    x.add_argument("--wrong-geometry", action="store_true", help="control: the judge checks against wrong geometry")
    x.add_argument("--max-rounds", type=int, default=2); x.add_argument("--max-tokens", type=int, default=2048)
    x.add_argument("--extract-tokens", type=int, default=1536); x.set_defaults(func=verify)
    x = sub.add_parser("report", help="ablation ladder, controls, elimination and confidence")
    common(x); x.set_defaults(func=report)
    x = sub.add_parser("progress", help="running accuracy and early-warning flags while jobs run (CPU, read-only)")
    common(x); x.set_defaults(func=progress)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
