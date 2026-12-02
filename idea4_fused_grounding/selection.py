"""Blinded screening and deterministic selection from the pinned world-state split."""

from contextlib import contextmanager
import fcntl
import hashlib
import html
import json
import random
from collections import Counter

from idea4_visual_reasoning import data
from idea4_visual_reasoning.render import normalized_image
from idea4_world_state import contracts
from idea4_world_state.backend import canonical_json

ROOT = contracts.REPO_ROOT
PREVIOUS = ROOT / "idea4_world_state/artifacts/prepare_v1/selection.json"
VISUAL_PREVIOUS = ROOT / "idea4_visual_reasoning/protocol/camera_camera_manifest.json"
CATEGORIES = ("Cam-Cam", "Cam-Obj")
CAPS = {"dev": 6, "eval": 12}


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def seal(document):
    return {**document, "sha256": digest(document)}


def checked(path):
    document = data.read_json(path)
    if not isinstance(document, dict):
        raise ValueError(f"{path} must contain a JSON object")
    body = {key: value for key, value in document.items() if key != "sha256"}
    if digest(body) != document.get("sha256"):
        raise ValueError(f"Invalid fingerprint for {path}")
    return document


@contextmanager
def exclusive_output(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / f".{path.name}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Another process is writing to {path}") from None
        yield


def new_directory(path):
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"Directory is already populated: {path}")
    path.mkdir(parents=True, exist_ok=True)


def check_dataset(dataset, expected=contracts.DATASET_SHA256):
    if data.sha256_file(dataset) != expected:
        raise ValueError("Dataset does not match the pinned Parquet fingerprint")


def prepare(dataset, out, decisions=None):
    check_dataset(dataset)
    if decisions is None:
        make_screening_packet(dataset, out)
        return
    candidates = checked(out / "candidates.json")
    result = select(candidates, data.read_json(decisions))
    target = out / "selection.json"
    if target.exists():
        if checked(target) == result:
            return
        raise ValueError("Selection already frozen; use a new screening directory")
    data.write_json(target, result)
    print(json.dumps(result["counts"], sort_keys=True))


def make_screening_packet(dataset, out):
    previous = data.read_json(PREVIOUS)
    if previous["dataset_sha256"] != contracts.DATASET_SHA256:
        raise ValueError("World-state selection has a different dataset pin")
    visual = data.read_json(VISUAL_PREVIOUS)
    if visual["dataset_sha256"] != previous["dataset_sha256"]:
        raise ValueError("Visual pilot has a different dataset pin")
    old_eval = set(previous["profiles"]["eval200"]["ids"])
    old_eval.update(row["id"] for row in visual["items"] if row["partition"] == "eval")
    old_dev = set(previous["profiles"]["dev"]["ids"]) | set(previous["profiles"]["timing"]["ids"])
    old_dev.update(row["id"] for row in visual["items"] if row["partition"] == "dev")
    dev_groups = {r["image_group"] for r in previous["items"] if r["id"] in old_dev}
    eval_groups = {r["image_group"] for r in previous["items"] if r["id"] in old_eval}
    candidates = []
    for row in previous["items"]:
        category = data.CATEGORY_MAP.get(row["category"])
        partition = {"explore": "dev", "confirm": "eval"}.get(row["partition"])
        if category not in CATEGORIES or row["n_images"] != 2 or partition is None:
            continue
        if partition == "eval" and row["image_group"] in dev_groups:
            continue
        candidates.append({
            **{key: row[key] for key in ("id", "image_group", "image_hashes", "question_sha256")},
            "category": category,
            "partition": partition,
            "prior_eval_id": row["id"] in old_eval,
            "prior_eval_group": row["image_group"] in eval_groups,
        })

    samples = data.load_samples(dataset, candidates)
    for row in candidates:
        row["stem"] = data.stem_of(samples[row["id"]]["question"])
    new_directory(out)
    image_dir = out / "images"
    image_dir.mkdir()
    sections = []
    for row in candidates:
        item_id = row["id"]
        pictures = []
        for i, raw in enumerate(samples[item_id]["images"], 1):
            name = f"{item_id}_{i}.png"
            (image_dir / name).write_bytes(normalized_image(raw, 480))
            pictures.append(f'<img src="images/{name}" alt="Image {i}" width="320">')
        sections.append(
            f'<section><h2>{item_id} · {row["partition"]} · {row["category"]}</h2>'
            f'<p>{html.escape(row["stem"])}</p>{" ".join(pictures)}</section>'
        )
    (out / "screen.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Blinded pilot eligibility</title>"
        "<h1>Blinded pilot eligibility</h1><p>Include static two-view horizontal position "
        "questions with a named camera frame and, for Cam-Obj, one named object. "
        "Exclude motion, compass, metric, object-frame, and object-identification questions.</p>"
        + "\n".join(sections), encoding="utf-8",
    )
    packet = seal({
        "version": 1, "dataset_sha256": previous["dataset_sha256"],
        "source_selection_sha256": previous["manifest_sha256"],
        "prior_visual_selection_sha256": visual["manifest_sha256"], "items": candidates,
    })
    data.write_json(out / "candidates.json", packet)
    data.write_json(out / "screening.template.json", {
        "candidates_sha256": packet["sha256"], "reviewer": "",
        "items": {str(row["id"]): {"include": None, "reason": ""} for row in candidates},
    })


def select(packet, decisions):
    if decisions.get("candidates_sha256") != packet["sha256"]:
        raise ValueError("Screening decisions belong to a different packet")
    if not isinstance(decisions.get("reviewer"), str) or not decisions["reviewer"].strip():
        raise ValueError("Screening requires a reviewer name")
    rows = packet["items"]
    labels = decisions.get("items", {})
    if set(labels) != {str(row["id"]) for row in rows}:
        raise ValueError("Screening requires exactly one decision per candidate")
    eligible = []
    for row in rows:
        label = labels[str(row["id"])]
        if type(label.get("include")) is not bool or not isinstance(label.get("reason"), str):
            raise ValueError(f"Unfinished screening for {row['id']}")
        if label["include"]:
            eligible.append(row)
        elif not label["reason"].strip():
            raise ValueError(f"Missing exclusion reason for {row['id']}")
    rng = random.Random(0)
    used, selected = set(), []
    counts = {}
    for partition in ("eval", "dev"):
        for category in CATEGORIES:
            pool = sorted(
                (row for row in eligible if (row["partition"], row["category"]) == (partition, category)),
                key=lambda row: row["id"],
            )
            rng.shuffle(pool)
            count = 0
            for row in pool:
                if row["image_group"] in used:
                    continue
                used.add(row["image_group"])
                selected.append(row)
                count += 1
                if count == CAPS[partition]:
                    break
            counts[f"{partition}/{category}"] = {"selected": count, "shortfall": CAPS[partition] - count}
    if any(not value["selected"] for value in counts.values()):
        raise ValueError("The pilot needs at least one screened item in each category and partition")
    return seal({
        "version": 1, "dataset_sha256": packet["dataset_sha256"],
        "candidates_sha256": packet["sha256"], "screening": decisions,
        "counts": counts, "items": selected,
    })


def samples_for(dataset, selection, partition):
    items = [row for row in selection["items"] if row["partition"] == partition]
    return data.load_samples(dataset, items)
