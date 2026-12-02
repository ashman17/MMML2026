"""Pinned sampling and blinded annotation packets. Gold is read only for scoring."""
from __future__ import annotations

import csv
import hashlib
import html
import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from idea3_consistency.mmsi_consistency import parse_question
from .render import decode_image, normalized_image
from .state import STATE_SCHEMA, digest, empty_state, validate_state

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_DATASET = REPO.parent / "MMSI-Bench/.analysis/MMSI_Bench.parquet"
DEFAULT_SPLIT = REPO / "analyses/language/splits/language_explore_confirm.json"
DEFAULT_PIN = REPO / "analyses/language/outputs/00_manifest.json"
CATEGORIES = ("Cam-Cam", "Cam-Obj", "Cam-Reg")
CATEGORY_MAP = {
    "Positional Relationship (Cam.–Cam.)": "Cam-Cam",
    "Positional Relationship (Cam.–Obj.)": "Cam-Obj",
    "Positional Relationship (Cam.–Reg.)": "Cam-Reg",
    "位置关系 cam-cam": "Cam-Cam", "位置关系 cam-object": "Cam-Obj",
    "位置关系 cam-scene": "Cam-Reg",
    "Pos: Cam-Cam": "Cam-Cam", "Pos: Cam-Obj": "Cam-Obj", "Pos: Cam-Reg": "Cam-Reg",
}
BLOCKS = {
    "vertical_or_axis_rotation": r"\b(?:up|down|upward|downward|above|below|pitch|roll|vertical|axis|axes|coordinate system)\b",
    "metric_or_comparison": r"\b(?:degrees?|meters?|metres?|distance|farthest|closest|nearest|farther|further|larger|smaller|size|length)\b",
    "route_planning": r"\b(?:route|navigate|navigation|reach|walk|walking)\b|what should I do|go forward|turn.*(?:then|go)",
    "dynamic_scene": r"\b(?:driving|traffic|vehicle|running|moving object|moving car)\b",
}


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pixel_hash(raw):
    im = decode_image(raw)
    h = hashlib.sha256(f"RGB:{im.width}:{im.height}:".encode())
    h.update(im.tobytes())
    return h.hexdigest()


def images_of(row):
    result = []
    for image in row["images"]:
        raw = image.get("bytes") if isinstance(image, dict) else image
        if not raw:
            raise ValueError("Dataset must contain embedded image bytes")
        result.append(bytes(raw))
    return result


def stem_of(question):
    parsed = parse_question(question)
    if parsed is None or len(parsed[1]) != 4 or not all(parsed[1]):
        raise ValueError("Expected exactly four nonempty A-D options")
    return parsed[0].strip()


def eligibility(row):
    category = CATEGORY_MAP.get(row["question_type"])
    if category is None:
        return "out_of_category"
    if len(row["images"]) != 2:
        return "not_two_images"
    try:
        stem = stem_of(row["question"])
    except ValueError:
        return "unparseable_options"
    for reason, pattern in BLOCKS.items():
        if re.search(pattern, row["question"], re.I):
            return reason
    if not re.search(r"direction|relative|where|perspective|viewpoint|position|facing|orientation|located", stem, re.I):
        return "not_directional_question"
    return None


def image_groups(records):
    """Connected components through identical decoded images, including transitive links."""
    parent = {r["id"]: r["id"] for r in records}
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owner = {}
    for row in records:
        for h in row["image_hashes"]:
            if h in owner:
                a, b = root(row["id"]), root(owner[h])
                parent[max(a, b)] = min(a, b)
            owner[h] = row["id"]
    return {i: str(root(i)) for i in parent}


def choose(records, split, seed=0, dev_per_category=4, eval_per_category=16):
    groups = image_groups(records)
    rng = random.Random(seed)
    selected, occupied = [], set()
    for part, source, count in (("eval", "confirm", eval_per_category), ("dev", "explore", dev_per_category)):
        allowed = set(split[source])
        for category in CATEGORIES:
            pool = sorted((r for r in records if r["category"] == category and r["id"] in allowed), key=lambda r: r["id"])
            rng.shuffle(pool)
            taken = 0
            for row in pool:
                group = groups[row["id"]]
                if group in occupied:
                    continue
                selected.append(dict(row, partition=part, image_group=group))
                occupied.add(group)
                taken += 1
                if taken == count:
                    break
    return sorted(selected, key=lambda r: (r["partition"], r["category"], r["id"]))


def load_samples(dataset, items):
    wanted = {r["id"]: r for r in items}
    samples = {}
    # Intentionally exclude answer and thought at the Parquet read boundary.
    for batch in pq.ParquetFile(dataset).iter_batches(batch_size=8, columns=["id", "question", "images"]):
        for row in batch.to_pylist():
            if row["id"] not in wanted:
                continue
            meta = wanted[row["id"]]
            if hashlib.sha256(row["question"].encode()).hexdigest() != meta["question_sha256"]:
                raise ValueError("Question changed after selection")
            images = images_of(row)
            if [pixel_hash(raw) for raw in images] != meta["image_hashes"]:
                raise ValueError("Images changed after selection")
            samples[row["id"]] = {**meta, "question": row["question"], "images": images}
    if set(samples) != set(wanted):
        raise ValueError("Selected IDs missing from the dataset")
    return samples


def prepare(dataset, split_path, pin_path, out, seed=0):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Refusing to overwrite an existing packet; choose a new output directory")
    dataset_hash = sha256_file(dataset)
    pin = read_json(pin_path)
    if dataset_hash != pin["parquet"]["sha256"]:
        raise ValueError("Dataset checksum does not match the project's pinned Parquet")
    split = read_json(split_path)
    if set(split["explore"]) & set(split["confirm"]):
        raise ValueError("Source split overlaps")
    records, excluded, counts = [], [], Counter()
    seen = set()
    for batch in pq.ParquetFile(dataset).iter_batches(batch_size=8, columns=["id", "question_type", "question", "images"]):
        for row in batch.to_pylist():
            if row["id"] in seen:
                raise ValueError("Duplicate dataset ID")
            seen.add(row["id"])
            reason = eligibility(row)
            if reason:
                excluded.append({"id": row["id"], "reason": reason})
                continue
            record = {"id": row["id"], "category": CATEGORY_MAP[row["question_type"]],
                      "stem": stem_of(row["question"]),
                      "question_sha256": hashlib.sha256(row["question"].encode()).hexdigest(),
                      "image_hashes": [pixel_hash(raw) for raw in images_of(row)]}
            records.append(record)
            counts[record["category"]] += 1
    if set(split["explore"]) | set(split["confirm"]) != seen:
        raise ValueError("Source split does not cover exactly this dataset")
    items = choose(records, split, seed)
    selected = {r["id"] for r in items}
    excluded += [{"id": r["id"], "reason": "quota_or_shared_image_group"} for r in records if r["id"] not in selected]
    manifest = {"version": 1, "status": "selection_frozen_screening_pending", "seed": seed,
                "dataset_sha256": dataset_hash, "source_split_sha256": sha256_file(split_path),
                "screening_rules": BLOCKS, "candidate_counts": dict(counts),
                "targets": {"dev_per_category": 4, "eval_per_category": 16}, "items": items,
                "exclusions": excluded,
                "limits": "Public exploratory benchmark; exact-image groups are not verified scene IDs."}
    manifest["manifest_sha256"] = digest(manifest)
    write_json(out / "selection.json", manifest)
    write_json(out / "state.schema.json", STATE_SCHEMA)
    with (out / "screening.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "decision", "reviewer", "reason"])
        writer.writeheader()
        writer.writerows({"id": r["id"], "decision": "pending", "reviewer": "", "reason": ""} for r in items)
    samples = load_samples(dataset, items)
    sections = []
    for item in items:
        folder = out / "items" / str(item["id"])
        folder.mkdir(parents=True)
        for i, raw in enumerate(samples[item["id"]]["images"], 1):
            (folder / f"image_{i}.png").write_bytes(normalized_image(raw))
        write_json(folder / "annotation.json", {
            "id": item["id"], "author": "", "reviewer": "", "status": "draft",
            "reviewed_state_sha256": None, "review_notes": "", "state": empty_state()})
        write_json(folder / "question.json", {k: item[k] for k in ("id", "stem", "category", "partition")})
        sections.append(f'<section><h2>{item["id"]} | {html.escape(item["category"])} | {item["partition"]}</h2>'
                        f'<p>{html.escape(item["stem"])}</p><div class="views">'
                        + ''.join(f'<figure><figcaption>Image {i}</figcaption><img src="items/{item["id"]}/image_{i}.png"></figure>' for i in (1, 2))
                        + f'</div><p><a href="items/{item["id"]}/annotation.json">State template</a></p></section>')
    (out / "index.html").write_text('<!doctype html><html><meta charset="utf-8"><title>Blinded visual workspace annotation</title>'
        '<style>body{font:18px system-ui;max-width:1400px;margin:32px auto;padding:20px;background:#f5f7fa}'
        'section{background:white;padding:24px;margin:24px 0}.views{display:flex;gap:20px}figure{width:50%;margin:0}img{width:100%}</style>'
        '<h1>Blinded annotation packet</h1><p>Screen every selected item before inference. Choices, answers and reference rationales are withheld. '
        'Record include/exclude in screening.csv. Read ANNOTATION_RUBRIC.md before constructing states.</p>' + ''.join(sections) + '</html>')
    return manifest


def checked_manifest(path):
    value = read_json(path)
    expected = value.pop("manifest_sha256")
    if digest(value) != expected:
        raise ValueError("Manifest changed after freezing")
    value["manifest_sha256"] = expected
    return value


def subset(packet, out, category):
    """Preserve a parent selection and labels while deferring entire categories."""
    packet, out = Path(packet), Path(out)
    parent = checked_manifest(packet / "selection.json")
    if category not in CATEGORIES:
        raise ValueError("Unknown category")
    if out.exists():
        raise ValueError("Subset destination already exists")
    selected = [r for r in parent["items"] if r["category"] == category]
    if not selected:
        raise ValueError("No candidates in category")
    with (packet / "screening.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(parent["items"]) or {r["id"] for r in rows} != {str(r["id"]) for r in parent["items"]}:
        raise ValueError("Parent screening IDs do not match selection")
    selected_ids = {str(r["id"]) for r in selected}
    value = {**parent, "items": selected,
             "parent_selection_sha256": parent["manifest_sha256"],
             "scope_amendment": {"category": category, "reason": "Reduce human review workload before model inference; no outcome-based selection."},
             "deferred_ids": [r["id"] for r in parent["items"] if str(r["id"]) not in selected_ids]}
    value.pop("manifest_sha256")
    value["manifest_sha256"] = digest(value)
    out.mkdir(parents=True)
    write_json(out / "selection.json", value)
    shutil.copy2(packet / "state.schema.json", out / "state.schema.json")
    with (out / "screening.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "decision", "reviewer", "reason"])
        writer.writeheader()
        writer.writerows(r for r in rows if r["id"] in selected_ids)
    sections = []
    for item in selected:
        shutil.copytree(packet / "items" / str(item["id"]), out / "items" / str(item["id"]))
        sections.append(f'<section><h2>{item["id"]} | {html.escape(item["category"])} | {item["partition"]}</h2>'
                        f'<p>{html.escape(item["stem"])}</p>'
                        + ''.join(f'<figure><figcaption>Image {i}</figcaption><img style="max-width:100%" src="items/{item["id"]}/image_{i}.png"></figure>' for i in (1, 2))
                        + f'<p><a href="items/{item["id"]}/annotation.json">State template</a></p></section>')
    (out / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Blinded subset packet</title><h1>Blinded camera workspace packet</h1>' + ''.join(sections))
    return value


def freeze(packet):
    packet = Path(packet)
    if (packet / "manifest.json").exists():
        raise ValueError("Evaluation manifest already frozen")
    selection = checked_manifest(packet / "selection.json")
    with (packet / "screening.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(selection["items"]) or {int(r["id"]) for r in rows} != {r["id"] for r in selection["items"]}:
        raise ValueError("Screening must cover exactly the selected pool, once per ID")
    for row in rows:
        if row["decision"] not in ("include", "exclude") or not row["reviewer"].strip() or not row["reason"].strip():
            raise ValueError("Each selected item needs a human include/exclude decision, reviewer, and reason")
    included = {int(r["id"]) for r in rows if r["decision"] == "include"}
    if not included:
        raise ValueError("No eligible questions")
    value = {**selection, "status": "eligibility_frozen", "selection_sha256": selection["manifest_sha256"],
             "screening": rows, "items": [r for r in selection["items"] if r["id"] in included]}
    value.pop("manifest_sha256")
    value["manifest_sha256"] = digest(value)
    write_json(packet / "manifest.json", value)
    return value


def reviewed_annotation(path):
    annotation = read_json(path)
    validate_state(annotation["state"])
    if (annotation["status"] != "reviewed" or not annotation["author"].strip()
            or not annotation["reviewer"].strip()
            or annotation["author"].strip().casefold() == annotation["reviewer"].strip().casefold()
            or annotation["reviewed_state_sha256"] != digest(annotation["state"])):
        raise ValueError("Requires distinct author/reviewer and a review hash matching the current state")
    return annotation


def score_answers(dataset):
    """Scoring-only boundary: never called by preparation or inference."""
    rows = pq.read_table(dataset, columns=["id", "answer"]).to_pylist()
    answers = {r["id"]: r["answer"].strip() for r in rows}
    if len(answers) != len(rows) or any(a not in "ABCD" or len(a) != 1 for a in answers.values()):
        raise ValueError("Invalid gold-answer table")
    return answers
