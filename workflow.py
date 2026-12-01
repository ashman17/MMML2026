#!/usr/bin/env python3
"""Reproducible MMSI-Bench preparation, image model runs and blinded review."""

import argparse
import base64
import csv
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RUNS = ROOT / "runs"
REPORTS = ROOT / "reports"
OFFICIAL_URL = "https://huggingface.co/datasets/RunsenXu/MMSI-Bench/resolve/main/MMSI_Bench.parquet"
OFFICIAL_SHA256 = "72a9c94699ca88f3eba79f330ab28965ee537bccd7cbf563265982a6ff8b74b4"
CMU_GATEWAY_URL = "https://ai-gateway.andrew.cmu.edu"
FAILURES = ("grounding", "cross_view", "reference_frame_or_motion", "spatial_logic", "other", "none", "unclear")
PROMPT_VERSION = "images-only-v3"
VGGT_HINT_VERSION = "vggt-cam-v1"
VGGT_MODEL = "facebook/VGGT-1B"
CONDITIONS = ("images", "images_vggt")
# Categories whose answer depends on camera pose, the only geometry the VGGT hints and the judge can check.
CAMERA_CATEGORIES = ("Motion (Cam.)", "Positional Relationship (Cam.–Cam.)",
                     "Positional Relationship (Cam.–Obj.)", "Positional Relationship (Cam.–Reg.)")
TEAM_SPLIT = ROOT / "analyses" / "language" / "splits" / "language_explore_confirm.json"
SUBSETS = ROOT / "protocol" / "subsets"
JUDGE_VERSION = "judge-v1"
JUDGE_PROMPT = (
    "You are checking whether a model's reasoning trace agrees with camera geometry that a 3D reconstruction "
    "model estimated from the same images. You do not see the images or the question.\n\n"
    "An inconsistency is a claim in the trace about how the camera moved or rotated between images, or about "
    "where one image was taken relative to another, that contradicts the geometry (for example, the trace says "
    "the camera turned left while the geometry says it turned right). Claims the geometry does not cover, such "
    "as object appearance or where objects are, are not inconsistencies.\n\n"
    "Geometry:\n{geometry}\n\nReasoning trace:\n{trace}\n\n"
    "Explain in at most two sentences, then end with exactly one line: "
    "'Inconsistent: True' or 'Inconsistent: False'.")
DIFFICULTIES = ("easy", "medium", "hard")


def read_jsonl(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_path(provider, model, condition):
    slug = re.sub(r"[^A-Za-z0-9_.-]", "_", model)
    return RUNS / f"{provider}_{slug}_{condition}.jsonl"


def prompt_version(condition):
    return PROMPT_VERSION if condition == "images" else f"{PROMPT_VERSION}+{VGGT_HINT_VERSION}"


def ids_arg(value):
    """--ids is `sample`, `all`, or `subset:<name>[:dev|test]` (a file in protocol/subsets/)."""
    if value in ("sample", "all") or re.fullmatch(r"subset:[A-Za-z0-9_.-]+(:(dev|test))?", value):
        return value
    raise argparse.ArgumentTypeError("use sample, all, or subset:<name>[:dev|test]")


def ids_tag(which):
    """Filename-safe form of an --ids value."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", which)


def select_ids(which, items):
    if which == "all":
        return [x["id"] for x in items]
    if which.startswith("subset:"):
        _, name, *split = which.split(":")
        data = json.loads((SUBSETS / f"{name}.json").read_text(encoding="utf-8"))
        return data[split[0]] if split else data["dev"] + data["test"]
    return json.loads((DATA / "sample.json").read_text(encoding="utf-8"))["ids"]


def vggt_dir(reverse=False):
    """Forward runs (image 1 first) feed the hints; reversed runs only check pose self-consistency."""
    return DATA / ("vggt_rev" if reverse else "vggt")


def vggt_path(item_id, reverse=False):
    return vggt_dir(reverse) / (re.sub(r"[^A-Za-z0-9_.-]", "_", item_id) + ".json")


def camera_hint_lines(extrinsics):
    """Describe cameras 2..N in camera 1's frame. Extrinsics are 3x4 world-to-camera
    matrices in OpenCV convention (x right, y down, z forward) with world = camera 1."""
    lines = []
    for n, e in enumerate(extrinsics[1:], 2):
        R, t = [row[:3] for row in e], [row[3] for row in e]
        x, y, z = (-sum(R[k][j] * t[k] for k in range(3)) for j in range(3))
        fx, fy, fz = R[2]
        yaw = math.degrees(math.atan2(fx, fz))
        pitch = math.degrees(math.atan2(-fy, math.hypot(fx, fz)))
        lines.append(
            f"- Image {n} camera relative to Image 1 camera: moved "
            f"{abs(x):.2f} {'right' if x >= 0 else 'left'}, "
            f"{abs(z):.2f} {'forward' if z >= 0 else 'backward'}, "
            f"{abs(y):.2f} {'down' if y >= 0 else 'up'}; "
            f"turned {abs(yaw):.0f}° {'right' if yaw >= 0 else 'left'}, "
            f"tilted {abs(pitch):.0f}° {'up' if pitch >= 0 else 'down'}.")
    return lines


def load_vggt(item_id, reverse=False):
    """Per-item file if present, else a downloaded batch bundle from data/vggt[_rev]/batches."""
    path = vggt_path(item_id, reverse)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    for bundle in sorted((vggt_dir(reverse) / "batches").glob("*.jsonl")):
        for record in read_jsonl(bundle):
            if record["id"] == item_id:
                return record
    return None


def vggt_hint_block(item_id):
    record = load_vggt(item_id)
    if record is None:
        raise SystemExit(f"Missing VGGT output for {item_id}; run `workflow.py vggt` first")
    return ("Estimated camera geometry from a 3D reconstruction model (may be inaccurate). "
            "Directions are in Image 1's camera frame (right/up/forward as seen in Image 1); "
            "distances are in arbitrary units, comparable only within this question:\n"
            + "\n".join(camera_hint_lines(record["extrinsic"])))


def local_secret(name):
    if os.environ.get(name):
        return os.environ[name]
    path = ROOT / ".env.local"
    if not path.exists():
        return ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() == name:
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            return value
    return ""


def download(args):
    dest = DATA / "MMSI_Bench.parquet"
    DATA.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if sha256(dest) == OFFICIAL_SHA256:
            print("Official dataset already present and checksum verified")
            return
        raise SystemExit("Dataset file exists but checksum differs; inspect it before retrying")
    part = DATA / "MMSI_Bench.parquet.part"
    req = urllib.request.Request(OFFICIAL_URL, headers={"User-Agent": "MMML-evaluation/1.0"})
    with urllib.request.urlopen(req, timeout=60) as response, part.open("wb") as out:
        while chunk := response.read(1024 * 1024):
            out.write(chunk)
    actual = sha256(part)
    if actual != OFFICIAL_SHA256:
        raise SystemExit(f"Dataset checksum mismatch: {actual}")
    part.rename(dest)
    print(f"Downloaded and verified {dest}")


def prepare(args):
    import pyarrow.parquet as pq

    src = DATA / "MMSI_Bench.parquet"
    if not src.exists():
        raise SystemExit(f"Missing {src}")
    if (DATA / "items.jsonl").exists() and not args.force:
        raise SystemExit("Already prepared; use --force to regenerate")
    pf = pq.ParquetFile(src)
    print("Schema:", pf.schema_arrow.names)
    needed = {"id", "images", "question_type", "question", "answer", "thought"}
    missing = needed - set(pf.schema_arrow.names)
    if missing:
        raise SystemExit(f"Missing required fields: {sorted(missing)}")
    fixed_sample = ROOT / "protocol" / "sample.json"
    if args.sample_only and not fixed_sample.exists():
        raise SystemExit("protocol/sample.json is required for --sample-only")
    selected = set(json.loads(fixed_sample.read_text(encoding="utf-8"))["ids"]) if args.sample_only else None
    items, keys = [], []
    image_dir = DATA / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for batch in pf.iter_batches(batch_size=16):
        for row in batch.to_pylist():
            item_id = str(row["id"])
            safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", item_id)
            image_paths = []
            for n, blob in enumerate(row["images"] or [] if selected is None or item_id in selected else []):
                if isinstance(blob, dict):
                    blob = blob.get("bytes")
                if not isinstance(blob, bytes):
                    raise ValueError(f"Unexpected image format for {item_id}: {type(blob)}")
                suffix = ".png" if blob.startswith(b"\x89PNG") else ".jpg"
                rel = f"images/{safe_id}_{n}{suffix}"
                (DATA / rel).write_bytes(blob)
                image_paths.append(rel)
            items.append({"id": item_id, "question_type": row["question_type"],
                          "question": row["question"], "images": image_paths,
                          "difficulty": row.get("difficulty"),
                          "mean_normed_duration_seconds": row.get("mean_normed_duration_seconds")})
            keys.append({"id": item_id, "answer": row["answer"], "thought": row["thought"]})
    if len({x["id"] for x in items}) != len(items):
        raise ValueError("Duplicate IDs in dataset")
    write_jsonl(DATA / "items.jsonl", items)
    write_jsonl(DATA / "keys.jsonl", keys)
    if args.sample_only:
        (DATA / "sample.json").write_bytes(fixed_sample.read_bytes())
    (DATA / "provenance.json").write_text(json.dumps({"source": "RunsenXu/MMSI-Bench",
        "file": src.name, "sha256": sha256(src), "rows": len(items),
        "categories": dict(Counter(x["question_type"] for x in items))}, indent=2), encoding="utf-8")
    print(f"Prepared {len(items)} questions and {sum(len(x['images']) for x in items)} images")


def sample(args):
    items = read_jsonl(DATA / "items.jsonl")
    if not items:
        raise SystemExit("Run prepare first")
    reviews_db = DATA / "reviews.sqlite3"
    if reviews_db.exists():
        with sqlite3.connect(reviews_db) as conn:
            if conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='answers'").fetchone():
                if conn.execute("SELECT 1 FROM answers LIMIT 1").fetchone():
                    raise SystemExit("Human answers exist; preserve this sample and its assignments")
    if (DATA / "sample.json").exists() and not args.force:
        raise SystemExit("Sample already exists; use --force to replace")
    if len(args.reviewers) != 4 or len(set(args.reviewers)) != 4:
        raise SystemExit("Give four distinct reviewer names")
    rng = random.Random(args.seed)
    groups = defaultdict(list)
    for item in items:
        difficulty = str(item.get("difficulty") or "").lower()
        if difficulty in DIFFICULTIES:
            groups[(item["question_type"], difficulty)].append(item["id"])
    chosen = []
    assignment = {}
    sets = {"A": [], "B": []}
    categories = sorted({item["question_type"] for item in items})
    for cat in categories:
        for difficulty in DIFFICULTIES:
            ids = sorted(groups[(cat, difficulty)])
            if len(ids) < 2:
                raise SystemExit(f"Need two {difficulty} examples in {cat}; found {len(ids)}")
            selected = rng.sample(ids, 2)
            for set_name, item_id in zip(("A", "B"), selected):
                chosen.append(item_id)
                sets[set_name].append(item_id)
                assignment[item_id] = args.reviewers[:2] if set_name == "A" else args.reviewers[2:]
    payload = {"seed": args.seed, "per_category": 6, "per_difficulty": 2,
               "reviewers": args.reviewers, "sets": sets, "ids": chosen, "assignments": assignment}
    serialized = json.dumps(payload, indent=2) + "\n"
    (DATA / "sample.json").write_text(serialized, encoding="utf-8")
    protocol = ROOT / "protocol" / "sample.json"
    protocol.parent.mkdir(parents=True, exist_ok=True)
    protocol.write_text(serialized, encoding="utf-8")
    print(f"Selected {len(chosen)} questions; workloads: {dict(Counter(r for v in assignment.values() for r in v))}")


def parse_answer(raw):
    text = str(raw or "")
    matches = re.findall(r"(?:final\s+answer|answer)\s*[:：]\s*\(?([A-D])\)?\b", text, re.I)
    if matches:
        return matches[-1].upper()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        match = re.fullmatch(r"(?:\*\*)?\(?([A-D])\)?[.)]?(?:\*\*)?", lines[-1], re.I)
        if match:
            return match.group(1).upper()
    return None


def gateway_models(args):
    key = local_secret("MMML_LITELLM_API_KEY")
    if not key:
        raise SystemExit("Set MMML_LITELLM_API_KEY in .env.local first")
    base_url = args.base_url or local_secret("MMML_LITELLM_BASE_URL") or CMU_GATEWAY_URL
    req = urllib.request.Request(base_url.rstrip("/") + "/models",
                                 headers={"Authorization": "Bearer " + key})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.load(resp)
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"Gateway model listing failed: HTTP {exc.code}") from exc
    for item in body.get("data", []):
        if item.get("id"):
            print(item["id"])


def vggt_run(args):
    import torch
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    items = read_jsonl(DATA / "items.jsonl")
    lookup = {x["id"]: x for x in items}
    selected = select_ids(args.ids, items)[:args.limit] if args.limit else select_ids(args.ids, items)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    model = VGGT.from_pretrained(args.model).to(device).eval()
    reverse = getattr(args, "reverse", False)
    batches = vggt_dir(reverse) / "batches"
    batches.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(selected), args.batch_size):
        batch_ids = selected[start:start + args.batch_size]
        number = start // args.batch_size + 1
        bundle = batches / f"{ids_tag(args.ids)}_batch_{number:03d}.jsonl"
        if bundle.exists() and not args.force:
            continue
        started, computed, records = time.time(), 0, []
        for item_id in batch_ids:
            out = vggt_path(item_id, reverse)
            if out.exists() and not args.force:
                records.append(json.loads(out.read_text(encoding="utf-8")))
                continue
            item = lookup[item_id]
            if not item["images"]:
                raise SystemExit(f"Item {item_id} has no images; run `prepare --force` without --sample-only")
            # Reversed runs store poses in reversed order: record["images"] says which image each pose belongs to.
            order = item["images"][::-1] if reverse else item["images"]
            images = load_and_preprocess_images([str(DATA / rel) for rel in order]).to(device)
            with torch.no_grad(), torch.autocast(device_type=device, dtype=dtype, enabled=device == "cuda"):
                pred = model(images)
            extrinsic, intrinsic = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
            conf = pred["depth_conf"][0].float().flatten(1).median(dim=1).values
            record = {"id": item_id, "images": order, "model": args.model,
                      "extrinsic": extrinsic[0].float().cpu().tolist(),
                      "intrinsic": intrinsic[0].float().cpu().tolist(),
                      "depth_conf_median": conf.cpu().tolist()}
            out.write_text(json.dumps(record), encoding="utf-8")
            records.append(record)
            computed += 1
        # Written only once the batch is complete, so any bundle present is safe to download.
        tmp = bundle.parent / (bundle.name + ".tmp")
        write_jsonl(tmp, records)
        os.replace(tmp, bundle)
        print(f"VGGT batch {number}: items {start + 1}-{start + len(batch_ids)} of {len(selected)}, "
              f"{computed} computed in {time.time() - started:.0f}s -> {bundle.relative_to(DATA.parent)}", flush=True)


def _relative_pose(e_i, e_j):
    """Pose of camera j relative to camera i from world-to-camera extrinsics: (R_j R_i^T, t_j - R_ij t_i).
    It does not depend on which camera the run used as the world frame."""
    Ri, ti = [r[:3] for r in e_i], [r[3] for r in e_i]
    Rj, tj = [r[:3] for r in e_j], [r[3] for r in e_j]
    R = [[sum(Rj[a][k] * Ri[b][k] for k in range(3)) for b in range(3)] for a in range(3)]
    t = [tj[a] - sum(R[a][k] * ti[k] for k in range(3)) for a in range(3)]
    return R, t


def _angle_deg(u, v):
    nu, nv = math.sqrt(sum(x * x for x in u)), math.sqrt(sum(x * x for x in v))
    return math.degrees(math.acos(max(-1.0, min(1.0, sum(a * b for a, b in zip(u, v)) / (nu * nv)))))


def pose_consistency(forward, reverse, min_baseline=0.05):
    """Disagreement between VGGT runs on the original and the reversed image order, over every camera pair.

    VGGT should give the same relative poses whatever image comes first. Rotation error is the geodesic angle
    between the two relative rotations. Translation error is the angle between the two translation directions
    (VGGT's scale is arbitrary), checked only when both runs place the cameras at least `min_baseline` apart.
    Returns (max rotation error, max translation error or None if no pair was checked), in degrees."""
    fwd, rev = forward["extrinsic"], reverse["extrinsic"][::-1]   # rev[k] is now original image k
    if [r for r in reverse["images"][::-1]] != forward["images"]:
        raise ValueError(f"Item {forward['id']}: reversed run does not cover the same images")
    rot, trans = 0.0, None
    for i in range(len(fwd)):
        for j in range(i + 1, len(fwd)):
            Rf, tf = _relative_pose(fwd[i], fwd[j])
            Rr, tr = _relative_pose(rev[i], rev[j])
            trace = sum(Rf[a][k] * Rr[a][k] for a in range(3) for k in range(3))   # trace(Rf Rr^T)
            rot = max(rot, math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1) / 2)))))
            if min(math.sqrt(sum(x * x for x in tf)), math.sqrt(sum(x * x for x in tr))) >= min_baseline:
                trans = max(trans or 0.0, _angle_deg(tf, tr))
    return rot, trans


def subset(args):
    """Freeze the evaluation subset: camera-geometry questions that text alone doesn't answer and where VGGT's
    poses are self-consistent. Every filter uses only questions, blind-model outputs and VGGT outputs, never
    the answers of the image-conditioned runs, so the subset can't be tuned on the results it will be judged on."""
    out = SUBSETS / f"{args.name}.json"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} already exists; use --force to replace it (only before any results use it)")
    items = {x["id"]: x for x in read_jsonl(DATA / "items.jsonl")}
    no_vggt_check = getattr(args, "no_vggt_check", False)
    split = json.loads(TEAM_SPLIT.read_text(encoding="utf-8"))
    split_of = {str(i): name for name, key in (("dev", "explore"), ("test", "confirm")) for i in split[key]}
    unknown = set(args.categories) - {x["question_type"] for x in items.values()}
    if unknown:
        raise SystemExit(f"Unknown categories: {sorted(unknown)}")

    blind = None
    if args.blind_csv:
        with open(args.blind_csv, encoding="utf-8", newline="") as f:
            blind = {str(r["id"]): r["all_correct"].strip().lower() == "true" for r in csv.DictReader(f)}
        missing = [i for i in items if i not in blind]
        if missing:
            raise SystemExit(f"{len(missing)} questions missing from {args.blind_csv}, e.g. {missing[:3]}")

    kept, excluded, pose = {"dev": [], "test": []}, {}, {}
    have_reverse = not no_vggt_check and ((vggt_dir(True) / "batches").exists() or any(vggt_dir(True).glob("*.json")))
    for item_id in sorted(items, key=lambda i: (len(i), i)):
        item = items[item_id]
        if item["question_type"] not in args.categories:
            continue
        if blind is not None and blind[item_id]:
            excluded[item_id] = "text_only_correct_all_rotations"
            continue
        if no_vggt_check:
            kept[split_of[item_id]].append(item_id)
            continue
        forward = load_vggt(item_id)
        if forward is None:
            excluded[item_id] = "no_vggt"
            continue
        if have_reverse:
            reverse = load_vggt(item_id, reverse=True)
            if reverse is None:
                raise SystemExit(f"Reversed VGGT output missing for {item_id}; finish `vggt --reverse` first")
            rot, trans = pose_consistency(forward, reverse, args.min_baseline)
            pose[item_id] = {"rotation_deg": round(rot, 2), "translation_deg": None if trans is None else round(trans, 2)}
            if rot > args.max_rotation_deg or (trans is not None and trans > args.max_translation_deg):
                excluded[item_id] = "vggt_pose_inconsistent"
                continue
        kept[split_of[item_id]].append(item_id)

    counts = {}
    for name in ("dev", "test"):
        for item_id in kept[name]:
            row = counts.setdefault(items[item_id]["question_type"], {"dev": 0, "test": 0})
            row[name] += 1
    reasons = Counter(excluded.values())
    record = {
        "name": args.name,
        "rules": {
            "categories": args.categories,
            "split": f"{TEAM_SPLIT.relative_to(ROOT).as_posix()} (explore = dev, confirm = test)",
            "text_filter": (f"drop if the blind model is correct under all 4 option rotations ({Path(args.blind_csv).name})"
                            if blind is not None else "not applied"),
            "pose_filter": (f"drop if reversed-order VGGT disagrees by > {args.max_rotation_deg} deg rotation or "
                            f"> {args.max_translation_deg} deg translation direction (baseline >= {args.min_baseline})"
                            if have_reverse else "not applied"),
            "vggt_required": not no_vggt_check,
        },
        "counts": {"dev": len(kept["dev"]), "test": len(kept["test"]), "by_category": counts,
                   "excluded": dict(reasons)},
        "dev": kept["dev"], "test": kept["test"], "excluded": excluded, "pose_consistency": pose,
    }
    SUBSETS.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{'category':<42} {'dev':>4} {'test':>4}")
    for category in args.categories:
        row = counts.get(category, {"dev": 0, "test": 0})
        print(f"{category:<42} {row['dev']:>4} {row['test']:>4}")
    print(f"{'total':<42} {len(kept['dev']):>4} {len(kept['test']):>4}")
    for reason, n in sorted(reasons.items()):
        print(f"excluded ({reason}): {n}")
    for name, rule in record["rules"].items():
        if rule == "not applied":
            print(f"warning: {name} not applied")
    print(f"Wrote {out.relative_to(ROOT)}; use it with --ids subset:{args.name}:dev (or :test, or both)")


def model_run(args):
    items = {x["id"]: x for x in read_jsonl(DATA / "items.jsonl")}
    if args.provider == "litellm" and not args.model:
        args.model = local_secret("MMML_LITELLM_MODEL")
    if not args.model:
        raise SystemExit("Set --model (or MMML_LITELLM_MODEL for LiteLLM)")
    base_url = args.base_url or (local_secret("MMML_LITELLM_BASE_URL") or CMU_GATEWAY_URL if args.provider == "litellm" else None) or ("https://api.openai.com/v1" if args.provider == "openai" else
                                "https://generativelanguage.googleapis.com/v1beta" if args.provider == "gemini" else "")
    if not base_url.startswith(("http://", "https://")):
        raise SystemExit("--base-url must be an HTTP(S) URL for compatible providers")
    out = run_path(args.provider, args.model, args.condition)
    out.parent.mkdir(parents=True, exist_ok=True)
    version = prompt_version(args.condition)
    done = {x["id"] for x in read_jsonl(out) if x.get("error") is None and x.get("prompt_version") == version}
    key_name = ("MMML_OPENAI_API_KEY" if args.provider == "openai" else
                "MMML_GEMINI_API_KEY" if args.provider == "gemini" else
                "MMML_LITELLM_API_KEY" if args.provider == "litellm" else "MMML_API_KEY")
    key = local_secret(key_name)
    if args.provider in ("openai", "gemini", "litellm") and not key:
        raise SystemExit(f"Set {key_name} in .env.local first")
    endpoint = (base_url.rstrip("/") + ("/responses" if args.provider == "openai" else
                f"/models/{args.model}:generateContent" if args.provider == "gemini" else "/chat/completions"))
    ids = select_ids(args.ids, list(items.values()))
    selected = ids[:args.limit] if args.limit else ids
    for pos, item_id in enumerate(selected, 1):
        if item_id in done and not args.force:
            continue
        item = items[item_id]
        hints = vggt_hint_block(item_id) + "\n\n" if args.condition == "images_vggt" else ""
        prompt = ("Answer this spatial reasoning multiple-choice question using the supplied images. "
                  "Briefly explain the visual evidence you used. Always end with 'Final answer: X', "
                  "where X is A, B, C, or D.\n\n"
                  + hints + str(item["question"]))
        content = [{"type": "text", "text": prompt}]
        gemini_parts = [{"text": prompt}]
        if not item["images"]:
            raise SystemExit(f"Selected item {item_id} has no images")
        for image_number, rel in enumerate(item["images"], 1):
            path = DATA / rel
            mime = "image/png" if path.suffix == ".png" else "image/jpeg"
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            content.append({"type": "text", "text": f"Image {image_number}:"})
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})
            gemini_parts.append({"text": f"Image {image_number}:"})
            gemini_parts.append({"inline_data": {"mime_type": mime, "data": encoded}})
        if args.provider == "openai":
            input_content = [({"type": "input_text", "text": part["text"]} if part["type"] == "text" else
                              {"type": "input_image", "image_url": part["image_url"]["url"]})
                             for part in content]
            payload = {"model": args.model, "input": [{"role": "user", "content": input_content}],
                       "max_output_tokens": args.max_tokens, "store": False}
        elif args.provider == "gemini":
            payload = {"contents": [{"role": "user", "parts": gemini_parts}],
                       "generationConfig": {"maxOutputTokens": args.max_tokens,
                                            "temperature": 0 if args.temperature is None else args.temperature}}
        else:
            payload = {"model": args.model, "messages": [{"role": "user", "content": content}],
                       "max_tokens": args.max_tokens}
            if args.provider == "compatible" or args.temperature is not None:
                payload["temperature"] = 0 if args.temperature is None else args.temperature
        headers = {"Content-Type": "application/json"}
        if args.provider == "gemini":
            headers["x-goog-api-key"] = key
        elif key:
            headers["Authorization"] = "Bearer " + key
        req = urllib.request.Request(endpoint, data=json.dumps(payload).encode(), headers=headers)
        record = {"id": item_id, "condition": args.condition, "model": args.model,
                  "provider": args.provider, "base_url": base_url,
                  "temperature": payload.get("temperature", payload.get("generationConfig", {}).get("temperature")),
                  "max_tokens": args.max_tokens, "prompt": prompt,
                  "prompt_version": version,
                  "dataset_sha256": json.loads((DATA / "provenance.json").read_text())["sha256"]}
        try:
            for attempt in range(args.retries + 1):
                try:
                    with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                        body = json.load(resp)
                    break
                except urllib.error.HTTPError as exc:
                    try:
                        detail = json.loads(exc.read(4096)).get("error", {})
                        code = detail.get("code")
                        reason = str((code if code and not str(code).isdigit() else None)
                                     or detail.get("message") or detail.get("type") or exc.reason)
                    except (ValueError, UnicodeDecodeError):
                        reason = str(exc.reason)
                    reason = reason.replace(key, "[REDACTED]")[:600] if key else reason[:600]
                    if reason in ("insufficient_quota", "billing_hard_limit_reached", "credit_balance_exhausted"):
                        raise ValueError(f"HTTP {exc.code}: {reason}") from exc
                    if exc.code not in (429, 500, 502, 503, 504) or attempt == args.retries:
                        raise ValueError(f"HTTP {exc.code}: {reason}") from exc
                    wait = min(30, 2 ** attempt * 2)
                    print(f"HTTP {exc.code}; retrying in {wait}s", flush=True)
                    time.sleep(wait)
            if args.provider == "openai":
                raw = body.get("output_text") or "\n".join(
                    part.get("text", "") for output in body.get("output", [])
                    for part in output.get("content", []) if part.get("type") == "output_text")
            elif args.provider == "gemini":
                raw = "\n".join(part.get("text", "") for part in
                    body["candidates"][0]["content"].get("parts", []) if "text" in part and not part.get("thought"))
            else:
                raw = body["choices"][0]["message"].get("content", "")
                if isinstance(raw, list):
                    raw = "\n".join(part.get("text", "") for part in raw if isinstance(part, dict))
            record.update(raw_output=raw, parsed_answer=parse_answer(raw),
                          usage=body.get("usage") or body.get("usageMetadata"),
                          response_id=body.get("id") or body.get("responseId"), error=None)
        except (urllib.error.URLError, ValueError, KeyError, TimeoutError) as exc:
            record["error"] = str(exc)
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"{pos}/{len(selected)} {item_id}: {record.get('parsed_answer') or record.get('error')}", flush=True)
        if record["error"]:
            raise SystemExit("Model request failed; inspect the last run record and resume after fixing the endpoint")
        if args.delay:
            time.sleep(args.delay)


def db_connect():
    conn = sqlite3.connect(DATA / "reviews.sqlite3")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE IF NOT EXISTS answers (reviewer TEXT, item_id TEXT, answer TEXT, confidence INTEGER, seconds REAL, evidence_images TEXT, explanation TEXT, created_at REAL, PRIMARY KEY(reviewer,item_id))")
    conn.execute("CREATE TABLE IF NOT EXISTS traces (reviewer TEXT, item_id TEXT, first_bad_claim TEXT, claim_status TEXT, failure_type TEXT, evidence_images TEXT, notes TEXT, created_at REAL, PRIMARY KEY(reviewer,item_id))")
    conn.execute("CREATE TABLE IF NOT EXISTS trace_access (reviewer TEXT PRIMARY KEY, started_at REAL)")
    return conn


def export_review(args):
    sample_data = json.loads((DATA / "sample.json").read_text(encoding="utf-8"))
    if args.reviewer not in sample_data["reviewers"]:
        raise SystemExit("Unknown reviewer profile")
    with db_connect() as conn:
        answers = [dict(zip(("reviewer", "item_id", "answer", "confidence", "seconds", "evidence_images", "explanation", "created_at"), row))
                   for row in conn.execute("SELECT * FROM answers WHERE reviewer=? ORDER BY item_id", (args.reviewer,))]
        traces = [dict(zip(("reviewer", "item_id", "first_bad_claim", "claim_status", "failure_type", "evidence_images", "notes", "created_at"), row))
                  for row in conn.execute("SELECT * FROM traces WHERE reviewer=? ORDER BY item_id", (args.reviewer,))]
    payload = {"format": "mmml-review-v1", "reviewer": args.reviewer,
               "sample_sha256": sha256(DATA / "sample.json"), "answers": answers, "traces": traces}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not args.force:
        raise SystemExit("Export already exists; use --force to replace")
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Exported {len(answers)} answers and {len(traces)} trace reviews to {out}")


def import_review(args):
    sample_path = DATA / "sample.json"
    sample_data = json.loads(sample_path.read_text(encoding="utf-8"))
    payload = json.loads(Path(args.path).read_text(encoding="utf-8"))
    reviewer = payload.get("reviewer")
    if payload.get("format") != "mmml-review-v1" or payload.get("sample_sha256") != sha256(sample_path):
        raise SystemExit("Submission format or sample checksum does not match this workspace")
    if reviewer not in sample_data["reviewers"]:
        raise SystemExit("Unknown reviewer profile")
    schemas = (("answers", ("reviewer", "item_id", "answer", "confidence", "seconds", "evidence_images", "explanation", "created_at")),
               ("traces", ("reviewer", "item_id", "first_bad_claim", "claim_status", "failure_type", "evidence_images", "notes", "created_at")))
    with db_connect() as conn:
        for table, columns in schemas:
            for row in payload.get(table, []):
                item_id = str(row.get("item_id"))
                if row.get("reviewer") != reviewer or reviewer not in sample_data["assignments"].get(item_id, []):
                    raise ValueError(f"Invalid assignment in {table}: {item_id}")
                values = tuple(row[c] for c in columns)
                existing = conn.execute(f"SELECT * FROM {table} WHERE reviewer=? AND item_id=?", (reviewer, item_id)).fetchone()
                if existing and tuple(existing) != values:
                    raise ValueError(f"Conflicting {table} record for {reviewer}, {item_id}")
                if not existing:
                    conn.execute(f"INSERT INTO {table} VALUES ({','.join('?' for _ in columns)})", values)
    print(f"Imported {len(payload.get('answers', []))} answers and {len(payload.get('traces', []))} trace reviews from {reviewer}")


def load_model_outputs(provider, model):
    outputs = {}
    if not provider or not model:
        return outputs
    for row in read_jsonl(run_path(provider, model, "images")):
        if row.get("error") is None and row.get("prompt_version") == PROMPT_VERSION:
            outputs[row["id"]] = row
    return outputs


PAGE = """<!doctype html><html><head><meta charset='utf-8'><title>MMSI human review</title>
<style>body{font:16px system-ui;max-width:1100px;margin:25px auto;padding:0 16px;color:#17202a}button,input,select,textarea{font:inherit}button{padding:8px 14px;cursor:pointer}nav{display:flex;gap:10px;margin-bottom:20px}.images{display:flex;gap:12px;overflow-x:auto}.images figure{margin:0;min-width:240px}.images img{max-height:360px;max-width:440px;object-fit:contain;border:1px solid #ccc}.question{white-space:pre-wrap;background:#f4f6f7;padding:16px;border-radius:8px}.row{margin:12px 0}textarea{width:100%;min-height:75px}label{margin-right:14px}.muted{color:#667}#message{color:#046}</style></head>
<body><h1>MMSI-Bench review</h1><p id='who'></p><nav><button onclick="stage='answer';currentId=null;load()">Independent answer</button><button onclick="stage='trace';currentId=null;load()">Trace review</button><button onclick="load(true)">Previous</button></nav><div id='app'></div><p id='message'></p>
<script>
let reviewer=new URLSearchParams(location.search).get('reviewer')||prompt('Reviewer name');let stage='answer',started=Date.now(),currentId=null;
document.getElementById('who').textContent='Reviewer: '+reviewer;
function esc(s){let d=document.createElement('div');d.textContent=s??'';return d.innerHTML}
async function load(previous=false){let old=document.getElementById('form');if(previous&&old?.dataset.dirty==='yes'&&!confirm('Discard unsaved changes?'))return;document.getElementById('message').textContent='';let url=(previous?'/api/previous?':'/api/next?')+'reviewer='+encodeURIComponent(reviewer)+'&stage='+stage;if(previous&&currentId)url+='&before='+encodeURIComponent(currentId);let r=await fetch(url);let d=await r.json();let a=document.getElementById('app');if(d.error){document.getElementById('message').textContent=d.error;return}if(d.done){currentId=null;a.textContent='All assigned '+stage+' reviews complete ('+d.completed+'/'+d.total+').';return}started=Date.now();let x=d.item;currentId=x.id;
let images=x.images.map((p,i)=>`<figure><img src="/image/${encodeURIComponent(p)}"><figcaption>Image ${i+1}</figcaption></figure>`).join('');
let common=`<p class="muted">${d.completed}/${d.total} completed · Category: ${esc(x.question_type)} · ID: ${esc(x.id)}</p><div class="images">${images}</div><div class="question">${esc(x.question)}</div>`;
if(stage==='answer'){a.innerHTML=common+`<form id="form"><div class="row">Answer: ${['A','B','C','D'].map(v=>`<label><input type="radio" name="answer" value="${v}" required>${v}</label>`).join('')}</div><div class="row">Confidence: <select name="confidence"><option value="1">1 very low</option><option value="2">2 low</option><option value="3" selected>3 medium</option><option value="4">4 high</option><option value="5">5 very high</option></select></div><div class="row">Brief reasoning or ambiguity note:<textarea name="explanation"></textarea></div><button>Save independent answer</button></form>`}
else{a.innerHTML=common+`<p><b>Your independent answer:</b> ${esc(d.human_answer)}<br><b>Benchmark correct answer:</b> ${esc(d.gold_answer)}</p><div class="question"><b>Model answer:</b> ${esc(d.model.parsed_answer)}<br><b>Model trace:</b><br>${esc(d.model.raw_output)}</div><form id="form"><div class="row">First incorrect or unsupported claim (leave blank if correct):<textarea name="first_bad_claim"></textarea></div><div class="row">Claim status: <select name="claim_status"><option value="correct" selected>Correct</option><option value="incorrect">Incorrect</option><option value="unsupported">Unsupported by images</option><option value="unclear">Cannot determine</option></select></div><div class="row">Failure type: <select name="failure_type">${['none','grounding','cross_view','reference_frame_or_motion','spatial_logic','other','unclear'].map(v=>`<option>${v}</option>`).join('')}</select></div><div class="row">Notes:<textarea name="notes"></textarea></div><button>Save trace review</button></form>`}
let form=document.getElementById('form');if(d.saved){for(let [name,value] of Object.entries(d.saved)){let field=form.elements.namedItem(name);if(field)field.value=value??''}form.querySelector('button').textContent='Save revised review'}form.addEventListener('input',()=>form.dataset.dirty='yes');
form.onsubmit=async e=>{e.preventDefault();let f=new FormData(e.target);let body=Object.fromEntries(f.entries());body.item_id=x.id;body.reviewer=reviewer;body.seconds=(Date.now()-started)/1000;let r=await fetch('/api/'+stage,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});let z=await r.json();if(z.error){document.getElementById('message').textContent=z.error}else load()};}
load();
</script></body></html>"""


def serve(args):
    if args.provider == "litellm" and not args.model:
        args.model = local_secret("MMML_LITELLM_MODEL")
    sample_data = json.loads((DATA / "sample.json").read_text(encoding="utf-8"))
    items = {x["id"]: x for x in read_jsonl(DATA / "items.jsonl")}
    keys = {x["id"]: str(x["answer"]).strip().upper() for x in read_jsonl(DATA / "keys.jsonl")}
    assignments = sample_data["assignments"]
    db_connect().close()

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body, mime="application/json"):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def json(self, code, obj):
            self.send(code, json.dumps(obj), "application/json")

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                return self.send(200, PAGE, "text/html; charset=utf-8")
            if url.path.startswith("/image/"):
                from urllib.parse import unquote
                rel = unquote(url.path[len("/image/"):])
                if not re.fullmatch(r"images/[A-Za-z0-9_.-]+\.(jpg|png)", rel):
                    return self.json(404, {"error": "Not found"})
                path = DATA / rel
                if not path.is_file():
                    return self.json(404, {"error": "Not found"})
                return self.send(200, path.read_bytes(), "image/png" if path.suffix == ".png" else "image/jpeg")
            if url.path not in ("/api/next", "/api/previous"):
                return self.json(404, {"error": "Not found"})
            previous = url.path == "/api/previous"
            q = parse_qs(url.query)
            reviewer = q.get("reviewer", [""])[0]
            stage = q.get("stage", ["answer"])[0]
            if reviewer not in sample_data["reviewers"] or stage not in ("answer", "trace"):
                return self.json(400, {"error": "Unknown reviewer or stage"})
            assigned = [i for i in sample_data["ids"] if reviewer in assignments[i]]
            outputs = load_model_outputs(args.provider, args.model) if stage == "trace" else {}
            if stage == "trace" and not outputs:
                return self.json(200, {"error": "No full-image model output yet. Run the model first."})
            with db_connect() as conn:
                table = "answers" if stage == "answer" else "traces"
                completed = {r[0] for r in conn.execute(f"SELECT item_id FROM {table} WHERE reviewer=?", (reviewer,))}
                answered = {r[0]: r[1] for r in conn.execute("SELECT item_id,answer FROM answers WHERE reviewer=?", (reviewer,))}
                if stage == "trace":
                    if not set(assigned) <= set(answered):
                        return self.json(200, {"error": "Trace review unlocks after all of your independent answers are submitted."})
                    conn.execute("INSERT OR IGNORE INTO trace_access VALUES (?,?)", (reviewer, time.time()))
                if previous:
                    if stage == "answer" and (conn.execute("SELECT 1 FROM trace_access WHERE reviewer=?", (reviewer,)).fetchone()
                                              or conn.execute("SELECT 1 FROM traces WHERE reviewer=?", (reviewer,)).fetchone()):
                        return self.json(200, {"error": "Independent answers are locked after Trace review begins."})
                    before = q.get("before", [""])[0]
                    if before and before not in assigned:
                        return self.json(400, {"error": "Unknown current question"})
                    earlier = assigned[:assigned.index(before)] if before else assigned
                    pending = next((i for i in reversed(earlier) if i in completed), None)
                    if pending is None:
                        return self.json(200, {"error": "No earlier saved review."})
                    columns = (("answer", "confidence", "explanation") if stage == "answer" else
                               ("first_bad_claim", "claim_status", "failure_type", "notes"))
                    saved = conn.execute(f"SELECT {','.join(columns)} FROM {table} WHERE reviewer=? AND item_id=?",
                                         (reviewer, pending)).fetchone()
                    result = {"item": items[pending], "completed": len(completed), "total": len(assigned),
                              "saved": dict(zip(columns, saved))}
                    if stage == "trace":
                        result["human_answer"] = answered[pending]
                        result["gold_answer"] = keys[pending]
                        result["model"] = {k: outputs[pending].get(k) for k in ("parsed_answer", "raw_output", "model")}
                    return self.json(200, result)
            eligible = [i for i in assigned if stage == "answer" or (i in answered and i in outputs)]
            pending = next((i for i in eligible if i not in completed), None)
            if pending is None:
                return self.json(200, {"done": True, "completed": len(completed), "total": len(eligible)})
            result = {"item": items[pending], "completed": len(completed), "total": len(eligible)}
            if stage == "trace":
                result["human_answer"] = answered[pending]
                result["gold_answer"] = keys[pending]
                result["model"] = {k: outputs[pending].get(k) for k in ("parsed_answer", "raw_output", "model")}
            return self.json(200, result)

        def do_POST(self):
            stage = self.path.removeprefix("/api/")
            if stage not in ("answer", "trace"):
                return self.json(404, {"error": "Not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > 100000:
                    raise ValueError("Too large")
                payload = json.loads(self.rfile.read(length))
                reviewer, item_id = payload.get("reviewer"), str(payload.get("item_id"))
                if reviewer not in sample_data["reviewers"] or reviewer not in assignments.get(item_id, []):
                    raise ValueError("Reviewer is not assigned this item")
                evidence_images = ",".join(str(n) for n in range(1, len(items[item_id]["images"]) + 1))
                with db_connect() as conn:
                    if stage == "answer":
                        if (conn.execute("SELECT 1 FROM trace_access WHERE reviewer=?", (reviewer,)).fetchone()
                                or conn.execute("SELECT 1 FROM traces WHERE reviewer=?", (reviewer,)).fetchone()):
                            raise ValueError("Independent answers are locked after Trace review begins")
                        answer = str(payload.get("answer", "")).upper()
                        if answer not in "ABCD" or len(answer) != 1:
                            raise ValueError("Select A, B, C, or D")
                        conf = int(payload.get("confidence", 0))
                        if conf not in range(1, 6):
                            raise ValueError("Confidence must be 1–5")
                        conn.execute("INSERT INTO answers VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(reviewer,item_id) DO UPDATE SET "
                                     "answer=excluded.answer, confidence=excluded.confidence, "
                                     "seconds=answers.seconds+excluded.seconds, evidence_images=excluded.evidence_images, "
                                     "explanation=excluded.explanation",
                            (reviewer, item_id, answer, conf, float(payload.get("seconds", 0)),
                             evidence_images, str(payload.get("explanation", "")), time.time()))
                    else:
                        if not conn.execute("SELECT 1 FROM answers WHERE reviewer=? AND item_id=?", (reviewer, item_id)).fetchone():
                            raise ValueError("Independent answer required first")
                        if item_id not in load_model_outputs(args.provider, args.model):
                            raise ValueError("Model output missing")
                        assigned = {i for i, reviewers in assignments.items() if reviewer in reviewers}
                        answered = {i for (i,) in conn.execute("SELECT item_id FROM answers WHERE reviewer=?", (reviewer,))}
                        if not assigned <= answered:
                            raise ValueError("All of your independent answers must be submitted first")
                        status = payload.get("claim_status")
                        failure = payload.get("failure_type")
                        if status not in ("correct", "incorrect", "unsupported", "none", "unclear") or failure not in FAILURES:
                            raise ValueError("Invalid trace label")
                        conn.execute("INSERT OR IGNORE INTO trace_access VALUES (?,?)", (reviewer, time.time()))
                        conn.execute("INSERT INTO traces VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(reviewer,item_id) DO UPDATE SET "
                                     "first_bad_claim=excluded.first_bad_claim, claim_status=excluded.claim_status, "
                                     "failure_type=excluded.failure_type, evidence_images=excluded.evidence_images, "
                                     "notes=excluded.notes",
                            (reviewer, item_id, str(payload.get("first_bad_claim", "")), status, failure,
                             evidence_images, str(payload.get("notes", "")), time.time()))
            except (ValueError, TypeError, sqlite3.IntegrityError) as exc:
                return self.json(400, {"error": str(exc)})
            return self.json(200, {"saved": True})

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Review UI: http://{args.host}:{args.port}/?reviewer={sample_data['reviewers'][0]}")
    server.serve_forever()


def report(args):
    if args.provider == "litellm" and not args.model:
        args.model = local_secret("MMML_LITELLM_MODEL")
    if not args.model:
        raise SystemExit("Set --model (or MMML_LITELLM_MODEL for LiteLLM)")
    sample_data = json.loads((DATA / "sample.json").read_text(encoding="utf-8"))
    ids = sample_data["ids"]
    items = {x["id"]: x for x in read_jsonl(DATA / "items.jsonl")}
    keys = {x["id"]: x for x in read_jsonl(DATA / "keys.jsonl")}
    with db_connect() as conn:
        human = defaultdict(list)
        for reviewer, item_id, answer in conn.execute("SELECT reviewer,item_id,answer FROM answers"):
            human[item_id].append((reviewer, answer))
        traces = defaultdict(list)
        for reviewer, item_id, status, failure in conn.execute("SELECT reviewer,item_id,claim_status,failure_type FROM traces"):
            traces[item_id].append((reviewer, status, failure))
    model = load_model_outputs(args.provider, args.model)
    set_by_id = {item_id: name for name, members in sample_data["sets"].items() for item_id in members}
    rows = []
    for item_id in ids:
        key = str(keys[item_id]["answer"]).strip().upper()
        if key not in "ABCD" or len(key) != 1:
            raise ValueError(f"Unexpected answer key for {item_id}: {key}")
        people = sorted(human[item_id])
        row = {"id": item_id, "set": set_by_id[item_id], "question_type": items[item_id]["question_type"],
               "difficulty": items[item_id]["difficulty"], "gold": key,
               "human_n": len(people), "human_answers": ";".join(f"{r}:{a}" for r, a in people),
               "human_correct_n": sum(a == key for _, a in people),
               "human_agree": len(people) == 2 and people[0][1] == people[1][1],
               "model_images": model.get(item_id, {}).get("parsed_answer"),
               "trace_labels": ";".join(f"{r}:{s}:{f}" for r, s, f in traces[item_id])}
        rows.append(row)
    REPORTS.mkdir(exist_ok=True)
    with (REPORTS / "items.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    disagreements = [r for r in rows if r["human_n"] == 2 and not r["human_agree"]]
    with (REPORTS / "disagreements.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "question_type", "question", "human_answers", "gold", "image_paths"])
        w.writeheader()
        for r in disagreements:
            item = items[r["id"]]
            w.writerow({"id": r["id"], "question_type": r["question_type"],
                        "question": item["question"], "human_answers": r["human_answers"],
                        "gold": r["gold"], "image_paths": ";".join(item["images"])})
    summary = {"sample_n": len(rows), "complete_human_pairs": sum(r["human_n"] == 2 for r in rows),
               "human_agreement_on_pairs": None, "human_disagreements_n": len(disagreements),
               "overall": {}, "categories": {}}
    pairs = [r for r in rows if r["human_n"] == 2]
    if pairs:
        summary["human_agreement_on_pairs"] = sum(r["human_agree"] for r in pairs) / len(pairs)
    all_judgments = [(r, a) for r in rows for _, a in human[r["id"]]]
    summary["overall"]["human_judgments_n"] = len(all_judgments)
    summary["overall"]["human_accuracy"] = (sum(a == r["gold"] for r, a in all_judgments) / len(all_judgments)
                                               if all_judgments else None)
    scored = [r for r in rows if r["model_images"] is not None]
    summary["overall"]["model_images_n"] = len(scored)
    summary["overall"]["model_images_accuracy"] = (
        sum(r["model_images"] == r["gold"] for r in scored) / len(scored) if scored else None)
    summary["overall"]["both_humans_correct_model_wrong_n"] = sum(
        r["human_correct_n"] == 2 and r["model_images"] is not None and r["model_images"] != r["gold"] for r in rows)
    for cat in sorted({r["question_type"] for r in rows}):
        subset = [r for r in rows if r["question_type"] == cat]
        stats = {"n": len(subset)}
        scored = [r for r in subset if r["model_images"] is not None]
        stats["model_images_n"] = len(scored)
        stats["model_images_accuracy"] = sum(r["model_images"] == r["gold"] for r in scored) / len(scored) if scored else None
        judgments = [(r, a) for r in subset for _, a in human[r["id"]]]
        stats["human_judgments_n"] = len(judgments)
        stats["human_accuracy"] = sum(a == r["gold"] for r, a in judgments) / len(judgments) if judgments else None
        stats["human_correct_model_wrong_n"] = sum(
            r["human_correct_n"] == 2 and r["model_images"] is not None and r["model_images"] != r["gold"]
            for r in subset)
        summary["categories"][cat] = stats
    summary["sets"] = {name: {"n": len(members), "completed_human_pairs": sum(
        r["human_n"] == 2 for r in rows if r["set"] == name), "model_images_n": sum(
        r["model_images"] is not None for r in rows if r["set"] == name)}
        for name, members in sample_data["sets"].items()}
    summary["difficulties"] = {difficulty: {"n": sum(r["difficulty"] == difficulty for r in rows),
        "model_images_n": sum(r["difficulty"] == difficulty and r["model_images"] is not None for r in rows)}
        for difficulty in DIFFICULTIES}
    (REPORTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def score(args):
    items = read_jsonl(DATA / "items.jsonl")
    category = {x["id"]: x["question_type"] for x in items}
    keys = {x["id"]: str(x["answer"]).strip().upper() for x in read_jsonl(DATA / "keys.jsonl")}
    ids = select_ids(args.ids, items)
    runs = {}
    for condition in args.conditions:
        version = prompt_version(condition)
        runs[condition] = {x["id"]: x.get("parsed_answer") for x in read_jsonl(run_path(args.provider, args.model, condition))
                           if x.get("error") is None and x.get("prompt_version") == version}
    common = [i for i in ids if all(i in r for r in runs.values())]
    if not common:
        raise SystemExit("No items answered under every condition yet")
    groups = defaultdict(list)
    for item_id in common:
        groups[category[item_id]].append(item_id)
    summary = {"model": args.model, "ids": args.ids, "n_selected": len(ids), "n_common": len(common),
               "missing": {c: sum(i not in r for i in ids) for c, r in runs.items()}, "accuracy": {}}
    for name, members in [("overall", common)] + sorted(groups.items()):
        summary["accuracy"][name] = {"n": len(members), **{c: sum(runs[c][i] == keys[i] for i in members) / len(members)
                                                          for c in args.conditions}}
    width = max(len(name) for name in summary["accuracy"])
    print(f"{'category':<{width}}  {'n':>4}  " + "  ".join(f"{c:>12}" for c in args.conditions))
    for name, stats in summary["accuracy"].items():
        print(f"{name:<{width}}  {stats['n']:>4}  " + "  ".join(f"{stats[c]:>12.3f}" for c in args.conditions))
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / f"score_{re.sub(r'[^A-Za-z0-9_.-]', '_', args.model)}_{ids_tag(args.ids)}.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


def parse_verdict(raw):
    matches = re.findall(r"inconsistent\s*[:：]\s*\**\s*(true|false)\b", str(raw or ""), re.I)
    return matches[-1].lower() == "true" if matches else None


def post_json(endpoint, payload, headers, timeout, retries):
    req = urllib.request.Request(endpoint, data=json.dumps(payload).encode(), headers=headers)
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise ValueError(f"HTTP {exc.code}: {exc.reason}") from exc
            wait = min(30, 2 ** attempt * 2)
            print(f"HTTP {exc.code}; retrying in {wait}s", flush=True)
            time.sleep(wait)


def judge(args):
    """Ask a text-only judge whether a trace contradicts the VGGT geometry; no images, question or options."""
    items = read_jsonl(DATA / "items.jsonl")
    category = {x["id"]: x["question_type"] for x in items}
    keys = {x["id"]: str(x["answer"]).strip().upper() for x in read_jsonl(DATA / "keys.jsonl")}
    source_provider = args.source_provider or args.provider
    source_model = args.source_model or args.model
    version = prompt_version(args.source_condition)
    sources = {x["id"]: x for x in read_jsonl(run_path(source_provider, source_model, args.source_condition))
               if x.get("error") is None and x.get("prompt_version") == version}
    if not sources:
        raise SystemExit(f"No {args.source_condition} outputs for {source_model}; run `workflow.py model` first")
    base_url = args.base_url or (local_secret("MMML_LITELLM_BASE_URL") or CMU_GATEWAY_URL if args.provider == "litellm" else "")
    if not base_url.startswith(("http://", "https://")):
        raise SystemExit("--base-url must be an HTTP(S) URL")
    key = local_secret("MMML_LITELLM_API_KEY" if args.provider == "litellm" else "MMML_API_KEY")
    if args.provider == "litellm" and not key:
        raise SystemExit("Set MMML_LITELLM_API_KEY in .env.local first")
    headers = {"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})}
    endpoint = base_url.rstrip("/") + "/chat/completions"
    out = run_path(args.provider, args.model, f"judge_{args.source_condition}")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {x["id"] for x in read_jsonl(out) if x.get("error") is None and x.get("judge_version") == JUDGE_VERSION}
    ids = [i for i in select_ids(args.ids, items) if i in sources and load_vggt(i) is not None]
    selected = ids[:args.limit] if args.limit else ids
    for pos, item_id in enumerate(selected, 1):
        if item_id in done and not args.force:
            continue
        prompt = JUDGE_PROMPT.format(geometry=vggt_hint_block(item_id), trace=sources[item_id].get("raw_output") or "")
        payload = {"model": args.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": args.max_tokens}
        if args.provider == "compatible":
            payload["temperature"] = 0
        record = {"id": item_id, "provider": args.provider, "model": args.model, "base_url": base_url,
                  "source_provider": source_provider, "source_model": source_model,
                  "source_condition": args.source_condition, "judge_version": JUDGE_VERSION, "prompt": prompt}
        try:
            body = post_json(endpoint, payload, headers, args.timeout, args.retries)
            raw = body["choices"][0]["message"].get("content", "")
            record.update(raw_output=raw, inconsistent=parse_verdict(raw), usage=body.get("usage"), error=None)
        except (urllib.error.URLError, ValueError, KeyError, TimeoutError) as exc:
            record["error"] = str(exc).replace(key, "[REDACTED]") if key else str(exc)
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"{pos}/{len(selected)} {item_id}: {record['error'] or record['inconsistent']}", flush=True)
        if record["error"]:
            raise SystemExit("Judge request failed; inspect the last record and resume after fixing the endpoint")

    verdicts = {x["id"]: x["inconsistent"] for x in read_jsonl(out)
                if x.get("error") is None and x.get("judge_version") == JUDGE_VERSION and x["id"] in set(ids)}
    groups = defaultdict(list)
    for item_id in verdicts:
        groups[category[item_id]].append(item_id)
    summary = {"judge_model": args.model, "source_model": source_model, "source_condition": args.source_condition,
               "ids": args.ids, "n": len(verdicts), "unparsed": sum(v is None for v in verdicts.values()), "by_category": {}}
    print(f"{'category':<40} {'n':>4} {'inconsistent':>13} {'acc|consistent':>15} {'acc|inconsistent':>17}")
    for name, members in [("overall", list(verdicts))] + sorted(groups.items()):
        flagged = [i for i in members if verdicts[i] is True]
        clean = [i for i in members if verdicts[i] is False]
        acc = lambda subset: (sum(sources[i]["parsed_answer"] == keys[i] for i in subset) / len(subset)) if subset else None
        stats = {"n": len(members), "inconsistent_rate": len(flagged) / len(members) if members else None,
                 "accuracy_when_consistent": acc(clean), "accuracy_when_inconsistent": acc(flagged),
                 "confusion": {label: {"correct": sum(verdicts[i] is v and sources[i]["parsed_answer"] == keys[i] for i in members),
                                       "wrong": sum(verdicts[i] is v and sources[i]["parsed_answer"] != keys[i] for i in members)}
                               for label, v in (("inconsistent", True), ("consistent", False), ("unparsed", None))}}
        summary["by_category"][name] = stats
        fmt = lambda v: f"{v:.3f}" if v is not None else "-"
        print(f"{name:<40} {len(members):>4} {fmt(stats['inconsistent_rate']):>13} "
              f"{fmt(stats['accuracy_when_consistent']):>15} {fmt(stats['accuracy_when_inconsistent']):>17}")
    # Read "inconsistent" as a prediction that the source answer is wrong.
    matrix = summary["by_category"]["overall"]["confusion"]
    tp, fp, fn = matrix["inconsistent"]["wrong"], matrix["inconsistent"]["correct"], matrix["consistent"]["wrong"]
    summary["flag_as_error_detector"] = {"precision": tp / (tp + fp) if tp + fp else None,
                                         "recall": tp / (tp + fn) if tp + fn else None}
    print(f"\nConfusion matrix, all categories (rows: judge verdict, columns: source answer)\n{'':<14}{'correct':>9}{'wrong':>9}")
    for label, counts in matrix.items():
        print(f"{label:<14}{counts['correct']:>9}{counts['wrong']:>9}")
    print("Flag as error detector: precision {} (flagged answers that are wrong), recall {} (wrong answers that are flagged)".format(
        *(f"{v:.3f}" if v is not None else "-" for v in summary["flag_as_error_detector"].values())))
    REPORTS.mkdir(exist_ok=True)
    report_path = REPORTS / f"judge_{re.sub(r'[^A-Za-z0-9_.-]', '_', args.model)}_{args.source_condition}_{ids_tag(args.ids)}.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {report_path}")


# ---------------------------------------------------------------------------------------------------------------
# Judge v2: the LLM only extracts the trace's explicit camera claims (it never sees the geometry); code checks each
# claim against VGGT with dead zones. Verdicts are recomputed from the saved claims, so threshold sweeps, the
# wrong-geometry ablation and the pose-jitter test cost no extra LLM calls.

JUDGE2_VERSION = "judge-v2-extract-1"
JUDGE2_PROMPT = (
    "Below is a model's reasoning about a question with {n} images, numbered Image 1 to Image {n}. List every "
    "explicit claim it makes about how the camera (the viewpoint, the photographer, or \"you\") moved or turned "
    "between two images, or about where one image was taken relative to another.\n\n"
    "Rules:\n"
    "- Only claims about the camera or viewpoint. Ignore claims about objects: where they are, how they move, or "
    "what they look like.\n"
    "- \"quote\": the exact words of the claim, copied from the reasoning (a short continuous span).\n"
    "- \"from\" and \"to\": image numbers; the claim describes the camera of image \"to\" relative to the camera of "
    "image \"from\". \"Image 2 was taken to the left of Image 1\" is from 1, to 2, move, left. \"From Image 1 to "
    "Image 2 the camera turned right\" is from 1, to 2, turn, right.\n"
    "- \"motion\": \"turn\" (rotate, pan, look left or right), \"tilt\" (look up or down), or \"move\" (walk, step, "
    "shift, translate).\n"
    "- \"direction\": left or right for turn; up or down for tilt; left, right, forward, backward, up or down for "
    "move. Split combined claims such as \"moved forward to the left\" into one claim per direction, with the same "
    "quote.\n"
    "- If the reasoning makes no explicit claim about the camera, answer [].\n\n"
    "Answer with only a JSON array, for example "
    "[{{\"quote\": \"the camera turned left\", \"from\": 1, \"to\": 2, \"motion\": \"turn\", \"direction\": \"left\"}}]\n\n"
    "Reasoning:\n{trace}")
CLAIM_DIRECTIONS = {"turn": ("left", "right"), "tilt": ("up", "down"),
                    "move": ("left", "right", "forward", "backward", "up", "down")}
JUDGE2_DEFAULTS = {"rot_deg": 5.0, "trans_frac": 0.3, "min_baseline": 0.05}


def _norm_text(text):
    return re.sub(r"\s+", " ", re.sub(r"[\"'`*“”‘’]", "", str(text))).strip().lower()


def parse_claims(raw, trace, n_images):
    """Claims from the extractor's JSON. Returns (claims, dropped) or (None, 0) if the output has no JSON array.
    A claim is dropped if its quote is not in the trace (no invented claims, so an omission can't become a
    contradiction), if its images are out of range, or if motion and direction don't fit together."""
    text = re.sub(r"```(?:json)?", "", str(raw or ""))
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        return None, 0
    try:
        parsed = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None, 0
    if not isinstance(parsed, list):
        return None, 0
    haystack, claims, dropped = _norm_text(trace), [], 0
    for c in parsed:
        try:
            quote, a, b = str(c["quote"]), int(c["from"]), int(c["to"])
            motion, direction = str(c["motion"]).lower().strip(), str(c["direction"]).lower().strip()
        except (KeyError, TypeError, ValueError):
            dropped += 1
            continue
        if (not _norm_text(quote) or _norm_text(quote) not in haystack or not (1 <= a <= n_images and 1 <= b <= n_images)
                or a == b or direction not in CLAIM_DIRECTIONS.get(motion, ())):
            dropped += 1
            continue
        claims.append({"quote": quote, "from": a, "to": b, "motion": motion, "direction": direction})
    return claims, dropped


def pair_motion(extrinsics, a, b):
    """Camera b relative to camera a (1-based), in camera a's axes: the same quantities as the hint text."""
    R, t = _relative_pose(extrinsics[a - 1], extrinsics[b - 1])
    c = [-sum(R[k][j] * t[k] for k in range(3)) for j in range(3)]
    fx, fy, fz = R[2]
    return {"right": c[0], "down": c[1], "forward": c[2], "baseline": math.sqrt(sum(v * v for v in c)),
            "yaw": math.degrees(math.atan2(fx, fz)), "pitch": math.degrees(math.atan2(-fy, math.hypot(fx, fz)))}


def check_claim(claim, extrinsics, rot_deg, trans_frac, min_baseline):
    """'supported', 'contradicted' or 'uncertain' (geometry below the dead zone, or turn/move wording ambiguous)."""
    m = pair_motion(extrinsics, claim["from"], claim["to"])
    sign = 1 if claim["direction"] in ("right", "forward", "up") else -1
    yaw_verdict = ("uncertain" if abs(m["yaw"]) < rot_deg else
                   "supported" if (m["yaw"] > 0) == (sign > 0) else "contradicted")
    if claim["motion"] == "tilt":
        if abs(m["pitch"]) < rot_deg:
            return "uncertain"
        return "supported" if (m["pitch"] > 0) == (sign > 0) else "contradicted"
    axis = {"left": "right", "right": "right", "forward": "forward", "backward": "forward", "up": "down", "down": "down"}[claim["direction"]]
    along = m[axis] * (-1 if axis == "down" else 1) * sign   # signed movement along the claimed direction
    if m["baseline"] < min_baseline or abs(along) < trans_frac * m["baseline"]:
        move_verdict = "uncertain"
    else:
        move_verdict = "supported" if along > 0 else "contradicted"
    if claim["motion"] == "turn":
        verdict, other = yaw_verdict, (move_verdict if axis == "right" else "uncertain")
    else:
        verdict, other = move_verdict, (yaw_verdict if axis == "right" else "uncertain")
    # "The camera moved left" often describes a pan, and vice versa: don't call it a contradiction if the other
    # reading of the same words fits the geometry.
    if verdict == "contradicted" and other == "supported":
        return "uncertain"
    return verdict


def item_verdict(claims, extrinsics, rot_deg, trans_frac, min_baseline):
    if claims is None:
        return "unparsed"
    results = [check_claim(c, extrinsics, rot_deg, trans_frac, min_baseline) for c in claims]
    for label in ("contradicted", "supported", "uncertain"):
        if label in results:
            return {"contradicted": "inconsistent", "supported": "consistent", "uncertain": "uncertain"}[label]
    return "no_claims"


def _jitter(extrinsics, rng, rot_sigma_deg, trans_sigma):
    """Perturb cameras 2..N by a random rotation (normal angle about a random axis) and translation noise."""
    out = [extrinsics[0]]
    for e in extrinsics[1:]:
        axis = [rng.gauss(0, 1) for _ in range(3)]
        norm = math.sqrt(sum(v * v for v in axis)) or 1.0
        x, y, z = (v / norm for v in axis)
        th = math.radians(rng.gauss(0, rot_sigma_deg))
        c, s, C = math.cos(th), math.sin(th), 1 - math.cos(th)
        N = [[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
             [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
             [z * x * C - y * s, z * y * C + x * s, c + z * z * C]]
        R, t = [r[:3] for r in e], [r[3] for r in e]
        R2 = [[sum(N[i][k] * R[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        t2 = [sum(N[i][k] * t[k] for k in range(3)) + rng.gauss(0, trans_sigma) for i in range(3)]
        out.append([R2[i] + [t2[i]] for i in range(3)])
    return out


def _detector_stats(verdicts, correct):
    """Flag = 'inconsistent', read as a prediction that the source answer is wrong."""
    ids = list(verdicts)
    flagged = [i for i in ids if verdicts[i] == "inconsistent"]
    wrong = [i for i in ids if not correct[i]]
    tp = sum(not correct[i] for i in flagged)
    return {"n": len(ids), "flag_rate": len(flagged) / len(ids) if ids else None,
            "precision": tp / len(flagged) if flagged else None, "base_error": len(wrong) / len(ids) if ids else None,
            "recall": tp / len(wrong) if wrong else None,
            "verdicts": dict(Counter(verdicts.values()))}


def judge2(args):
    """Extract camera claims from traces with an LLM, then check them against VGGT geometry in code."""
    items = {x["id"]: x for x in read_jsonl(DATA / "items.jsonl")}
    keys = {x["id"]: str(x["answer"]).strip().upper() for x in read_jsonl(DATA / "keys.jsonl")}
    source_provider = args.source_provider or args.provider
    source_model = args.source_model or args.model
    version = prompt_version(args.source_condition)
    sources = {x["id"]: x for x in read_jsonl(run_path(source_provider, source_model, args.source_condition))
               if x.get("error") is None and x.get("prompt_version") == version}
    if not sources:
        raise SystemExit(f"No {args.source_condition} outputs for {source_model}; run `workflow.py model` first")
    geometry = {}
    for bundle in sorted((DATA / "vggt" / "batches").glob("*.jsonl")):
        geometry.update({r["id"]: r["extrinsic"] for r in read_jsonl(bundle)})
    for path in (DATA / "vggt").glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        geometry[record["id"]] = record["extrinsic"]
    ids = [i for i in select_ids(args.ids, list(items.values())) if i in sources and i in geometry]
    selected = ids[:args.limit] if args.limit else ids
    out = run_path(args.provider, args.model, f"judge2_{args.source_condition}")
    out.parent.mkdir(parents=True, exist_ok=True)

    if not args.report_only:
        base_url = args.base_url or (local_secret("MMML_LITELLM_BASE_URL") or CMU_GATEWAY_URL if args.provider == "litellm" else "")
        if not base_url.startswith(("http://", "https://")):
            raise SystemExit("--base-url must be an HTTP(S) URL")
        key = local_secret("MMML_LITELLM_API_KEY" if args.provider == "litellm" else "MMML_API_KEY")
        if args.provider == "litellm" and not key:
            raise SystemExit("Set MMML_LITELLM_API_KEY in .env.local first")
        headers = {"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})}
        endpoint = base_url.rstrip("/") + "/chat/completions"
        done = {x["id"] for x in read_jsonl(out) if x.get("error") is None and x.get("judge_version") == JUDGE2_VERSION}
        for pos, item_id in enumerate(selected, 1):
            if item_id in done and not args.force:
                continue
            trace = sources[item_id].get("raw_output") or ""
            n = len(items[item_id]["images"]) or len(geometry[item_id])
            prompt = JUDGE2_PROMPT.format(n=n, trace=trace)
            payload = {"model": args.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": args.max_tokens}
            if args.provider == "compatible":
                payload["temperature"] = 0
            record = {"id": item_id, "provider": args.provider, "model": args.model, "source_model": source_model,
                      "source_condition": args.source_condition, "judge_version": JUDGE2_VERSION, "n_images": n}
            try:
                body = post_json(endpoint, payload, headers, args.timeout, args.retries)
                raw = body["choices"][0]["message"].get("content", "")
                claims, dropped = parse_claims(raw, trace, n)
                record.update(raw_output=raw, claims=claims, claims_dropped=dropped, usage=body.get("usage"), error=None)
            except (urllib.error.URLError, ValueError, KeyError, TimeoutError) as exc:
                record["error"] = str(exc).replace(key, "[REDACTED]") if key else str(exc)
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            shown = record["error"] or ("unparsed" if record["claims"] is None else f"{len(record['claims'])} claims")
            print(f"{pos}/{len(selected)} {item_id}: {shown}", flush=True)
            if record["error"]:
                raise SystemExit("Extraction request failed; inspect the last record and resume after fixing the endpoint")

    extracted = {x["id"]: x for x in read_jsonl(out)
                 if x.get("error") is None and x.get("judge_version") == JUDGE2_VERSION and x["id"] in set(selected)}
    if not extracted:
        raise SystemExit(f"No judge v2 extractions in {out}")
    correct = {i: sources[i]["parsed_answer"] == keys[i] for i in extracted}
    th = {"rot_deg": args.rot_deg, "trans_frac": args.trans_frac, "min_baseline": args.min_baseline}
    verdict_at = lambda geom, **kw: {i: item_verdict(extracted[i]["claims"], geom[i], **{**th, **kw}) for i in extracted}
    chosen = verdict_at(geometry)
    summary = {"judge_version": JUDGE2_VERSION, "extractor": args.model, "source_model": source_model,
               "source_condition": args.source_condition, "ids": args.ids, "thresholds": th,
               "claims": {"kept": sum(len(x["claims"] or []) for x in extracted.values()),
                          "dropped": sum(x.get("claims_dropped", 0) for x in extracted.values())},
               "overall": _detector_stats(chosen, correct), "by_category": {}}
    groups = defaultdict(list)
    for i in extracted:
        groups[items[i]["question_type"]].append(i)
    for name, members in sorted(groups.items()):
        summary["by_category"][name] = _detector_stats({i: chosen[i] for i in members}, correct)

    # Midterm judge (v1) on the same traces, for comparison.
    v1 = {x["id"]: x["inconsistent"] for x in read_jsonl(run_path(args.provider, args.model, f"judge_{args.source_condition}"))
          if x.get("error") is None and x.get("judge_version") == JUDGE_VERSION and x["id"] in extracted}
    if v1:
        v1_verdicts = {i: {True: "inconsistent", False: "consistent", None: "unparsed"}[v] for i, v in v1.items()}
        summary["judge_v1_same_ids"] = _detector_stats(v1_verdicts, {i: correct[i] for i in v1})

    # Dead-zone sweep: with both thresholds at 0, every 1-degree wobble counts as a direction.
    summary["sweep"] = [{"rot_deg": r, "trans_frac": f, **_detector_stats(verdict_at(geometry, rot_deg=r, trans_frac=f), correct)}
                        for r in (0.0, 2.0, 5.0, 10.0, 15.0) for f in (0.0, 0.3, 0.5)]

    # Wrong-geometry control: each item is checked against another item's cameras (same image count).
    rng = random.Random(args.seed)
    by_count = defaultdict(list)
    for i in extracted:
        by_count[len(geometry[i])].append(i)
    swapped = {}
    for members in by_count.values():
        if len(members) < 2:
            continue
        shuffled = members[:]
        while any(a == b for a, b in zip(members, shuffled)):
            rng.shuffle(shuffled)
        swapped.update({a: geometry[b] for a, b in zip(members, shuffled)})
    if swapped:
        kept = {i: extracted[i] for i in swapped}
        summary["wrong_geometry"] = _detector_stats(
            {i: item_verdict(kept[i]["claims"], swapped[i], **th) for i in kept}, {i: correct[i] for i in kept})

    # Pose-jitter robustness: how often does a small perturbation of the cameras change the verdict?
    jitter = {}
    for label, kw in (("dead_zone", {}), ("no_dead_zone", {"rot_deg": 0.0, "trans_frac": 0.0})):
        base = verdict_at(geometry, **kw)
        flips = 0
        for draw in range(args.jitter_draws):
            rng = random.Random(args.seed * 1000 + draw)
            noisy = {i: _jitter(geometry[i], rng, args.jitter_deg, args.jitter_trans) for i in extracted}
            now = verdict_at(noisy, **kw)
            flips += sum(now[i] != base[i] for i in extracted)
        jitter[label] = flips / (len(extracted) * args.jitter_draws) if args.jitter_draws else None
    summary["jitter"] = {"rot_sigma_deg": args.jitter_deg, "trans_sigma": args.jitter_trans,
                         "draws": args.jitter_draws, "verdict_flip_rate": jitter}

    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else ("-" if v is None else str(v))
    row = lambda name, s: print(f"{name:<40} {s['n']:>4} {fmt(s['flag_rate']):>6} {fmt(s['precision']):>6} "
                                f"{fmt(s['base_error']):>6} {fmt(s['recall']):>6}  {s['verdicts']}")
    print(f"Claims kept {summary['claims']['kept']}, dropped {summary['claims']['dropped']} (quote not in trace or invalid)")
    print(f"{'':<40} {'n':>4} {'flag':>6} {'prec':>6} {'err':>6} {'recall':>6}  verdicts")
    row("judge v2", summary["overall"])
    if v1:
        row("judge v1 (midterm), same traces", summary["judge_v1_same_ids"])
    if swapped:
        row("judge v2, wrong geometry", summary["wrong_geometry"])
    for name, s in sorted(summary["by_category"].items()):
        row("  " + name, s)
    print("\nDead-zone sweep (rotation degrees x share of baseline):")
    for s in summary["sweep"]:
        row(f"  rot {s['rot_deg']:>4.0f}  trans {s['trans_frac']:.1f}", s)
    print(f"\nVerdict flip rate under pose jitter (rotation sigma {args.jitter_deg} deg, {args.jitter_draws} draws): "
          f"with dead zone {fmt(jitter['dead_zone'])}, without {fmt(jitter['no_dead_zone'])}")
    REPORTS.mkdir(exist_ok=True)
    report_path = REPORTS / f"judge2_{re.sub(r'[^A-Za-z0-9_.-]', '_', args.model)}_{args.source_condition}_{ids_tag(args.ids)}.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {report_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("download"); x.set_defaults(func=download)
    x = sub.add_parser("prepare"); x.add_argument("--force", action="store_true"); x.add_argument("--sample-only", action="store_true"); x.set_defaults(func=prepare)
    x = sub.add_parser("sample"); x.add_argument("--seed", type=int, default=777); x.add_argument("--reviewers", nargs=4, default=["R1", "R2", "R3", "R4"]); x.add_argument("--force", action="store_true"); x.set_defaults(func=sample)
    x = sub.add_parser("gateway-models"); x.add_argument("--base-url"); x.set_defaults(func=gateway_models)
    x = sub.add_parser("model"); x.add_argument("--provider", choices=["openai", "gemini", "litellm", "compatible"], required=True); x.add_argument("--model"); x.add_argument("--base-url"); x.add_argument("--condition", choices=CONDITIONS, default="images"); x.add_argument("--ids", type=ids_arg, default="sample"); x.add_argument("--temperature", type=float); x.add_argument("--max-tokens", type=int, default=4096); x.add_argument("--timeout", type=int, default=180); x.add_argument("--retries", type=int, default=3); x.add_argument("--delay", type=float, default=0); x.add_argument("--limit", type=int); x.add_argument("--force", action="store_true"); x.set_defaults(func=model_run)
    x = sub.add_parser("vggt"); x.add_argument("--ids", type=ids_arg, default="sample"); x.add_argument("--model", default=VGGT_MODEL); x.add_argument("--limit", type=int); x.add_argument("--batch-size", type=int, default=100); x.add_argument("--force", action="store_true"); x.add_argument("--reverse", action="store_true", help="feed images in reverse order (for subset's pose check)"); x.set_defaults(func=vggt_run)
    x = sub.add_parser("judge"); x.add_argument("--provider", choices=["litellm", "compatible"], required=True); x.add_argument("--model", required=True); x.add_argument("--base-url"); x.add_argument("--source-provider"); x.add_argument("--source-model"); x.add_argument("--source-condition", choices=CONDITIONS, default="images"); x.add_argument("--ids", type=ids_arg, default="sample"); x.add_argument("--max-tokens", type=int, default=512); x.add_argument("--timeout", type=int, default=180); x.add_argument("--retries", type=int, default=3); x.add_argument("--limit", type=int); x.add_argument("--force", action="store_true"); x.set_defaults(func=judge)
    x = sub.add_parser("judge2", help="judge v2: LLM extracts camera claims, code checks them against VGGT")
    x.add_argument("--provider", choices=["litellm", "compatible"], required=True); x.add_argument("--model", required=True)
    x.add_argument("--base-url"); x.add_argument("--source-provider"); x.add_argument("--source-model")
    x.add_argument("--source-condition", choices=CONDITIONS, default="images_vggt"); x.add_argument("--ids", type=ids_arg, default="sample")
    x.add_argument("--max-tokens", type=int, default=1024); x.add_argument("--timeout", type=int, default=180)
    x.add_argument("--retries", type=int, default=3); x.add_argument("--limit", type=int); x.add_argument("--force", action="store_true")
    x.add_argument("--report-only", action="store_true", help="recompute verdicts and analyses from saved claims")
    x.add_argument("--rot-deg", type=float, default=JUDGE2_DEFAULTS["rot_deg"], help="rotation dead zone (degrees)")
    x.add_argument("--trans-frac", type=float, default=JUDGE2_DEFAULTS["trans_frac"], help="a move direction counts if it is at least this share of the baseline")
    x.add_argument("--min-baseline", type=float, default=JUDGE2_DEFAULTS["min_baseline"], help="below this camera distance, move claims are uncertain")
    x.add_argument("--jitter-deg", type=float, default=2.0); x.add_argument("--jitter-trans", type=float, default=0.02)
    x.add_argument("--jitter-draws", type=int, default=20); x.add_argument("--seed", type=int, default=0)
    x.set_defaults(func=judge2)
    x = sub.add_parser("score"); x.add_argument("--provider", choices=["openai", "gemini", "litellm", "compatible"], required=True); x.add_argument("--model", required=True); x.add_argument("--ids", type=ids_arg, default="sample"); x.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS)); x.set_defaults(func=score)
    x = sub.add_parser("subset", help="freeze a multimodal evaluation subset into protocol/subsets/<name>.json")
    x.add_argument("--name", default="camgeo-v1"); x.add_argument("--categories", nargs="+", default=list(CAMERA_CATEGORIES))
    x.add_argument("--blind-csv", help="05_circular_questions.csv from analyses/language (blind Qwen2.5-VL-7B, 4 option rotations)")
    x.add_argument("--max-rotation-deg", type=float, default=10.0); x.add_argument("--max-translation-deg", type=float, default=45.0)
    x.add_argument("--min-baseline", type=float, default=0.05, help="skip the translation check below this camera distance (VGGT units)")
    x.add_argument("--no-vggt-check", action="store_true",
                   help="keep every question of the categories, without requiring VGGT outputs (category-only subsets)")
    x.add_argument("--force", action="store_true"); x.set_defaults(func=subset)
    x = sub.add_parser("serve"); x.add_argument("--host", default="127.0.0.1"); x.add_argument("--port", type=int, default=8766); x.add_argument("--provider", choices=["openai", "gemini", "litellm", "compatible"]); x.add_argument("--model"); x.set_defaults(func=serve)
    x = sub.add_parser("export-review"); x.add_argument("--reviewer", required=True); x.add_argument("--out", required=True); x.add_argument("--force", action="store_true"); x.set_defaults(func=export_review)
    x = sub.add_parser("import-review"); x.add_argument("--path", required=True); x.set_defaults(func=import_review)
    x = sub.add_parser("report"); x.add_argument("--provider", choices=["openai", "gemini", "litellm", "compatible"], required=True); x.add_argument("--model"); x.set_defaults(func=report)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
