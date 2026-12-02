"""Paired human-state and model-state experiments with persisted call provenance."""
from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

from idea3_consistency.mmsi_consistency import POST_PROMPT, extract
from .data import (HERE, checked_manifest, load_samples, read_json, reviewed_annotation,
                   sha256_file, write_json)
from .render import normalized_image, render
from .state import STATE_SCHEMA, canonical, coverage, digest, empty_state, parse_state

A_CONDITIONS = ("a_blind", "a_raw", "a_text_state", "a_packaging", "a_visual")
B_CONDITIONS = ("b_text_feedback", "b_visual_feedback", "b_visual_withheld")
STATE_INSTRUCTION = """Construct or revise a visual workspace from the original images and question stem.
Return exactly one JSON state, no answer and no prose outside JSON. Do not choose an option.
Keep image_1 and image_2 identities fixed. The workspace is a hypothesis, not a third camera view.
Image points and boxes use [0,1], x right/y down. Schematic positions use [-1,1],
x right/y forward in Image 1's frame. Camera 1 is [0,0], heading 0. Positive heading
turns clockwise. Preserve the requested output frame in query_frame. Schematic
positions are qualitative, never metric estimates. Mark ungrounded geometry null
and status unknown. Cite supporting image IDs for inferred geometry. Keep useful
bridge landmarks. Tentative identity links must be marked tentative. Use at most
8 entities. IDs: e1,e2,... for entities; o1,o2,... for observations. Include exactly
one of point or bbox per observation, setting the other to null. Every same-entity
pair across views needs an explicit correspondence. Do not invent missing evidence.
Schema:
""" + canonical(STATE_SCHEMA)


def image_part(raw):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(raw).decode()}}


def messages(images, stem, question=None, state=None, board=None, construction=False, max_side=768):
    content = []
    for i, raw in enumerate(images, 1):
        content += [{"type": "text", "text": f"Image {i}:"}, image_part(normalized_image(raw, max_side))]
    if state is not None:
        content.append({"type": "text", "text": "Workspace state (qualitative; uncertainty must be respected):\n" + canonical(state)})
    if board is not None:
        content += [{"type": "text", "text": "Workspace canvas (not an additional observed view):"}, image_part(board)]
    if construction:
        if question is not None:
            raise ValueError("Construction must never receive the full question with answer choices")
        content.append({"type": "text", "text": "Question stem:\n" + stem + "\n" + STATE_INSTRUCTION})
    else:
        if question is None:
            raise ValueError("Final solving requires the unchanged question and choices")
        content.append({"type": "text", "text": question + POST_PROMPT})
    return [{"role": "user", "content": content}]


def code_digest():
    paths = sorted(HERE.glob("*.py")) + [HERE.parent / "idea3_consistency/mmsi_consistency.py"]
    return digest({str(p.relative_to(HERE.parent)): sha256_file(p) for p in paths})


class CallLog:
    def __init__(self, out, backend, config):
        self.out, self.backend, self.config = Path(out), backend, config
        self.cache = {}
        path = self.out / "calls.jsonl"
        if path.exists():
            lines = path.read_text().splitlines()
            for index, line in enumerate(lines):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    # Ignore only a trailing partial record from a process interruption.
                    if index != len(lines) - 1:
                        raise ValueError("Corrupt call log")
                    raise ValueError("Trailing partial call log; preserve it and repair before resuming")
                self.cache[record["key"]] = record

    def call(self, prompt, max_tokens, kind):
        key = digest({"config": self.config, "messages": prompt, "max_tokens": max_tokens, "kind": kind})
        if key in self.cache:
            return self.cache[key]
        # Store text verbatim and images by content hash, avoiding repeated base64 megabytes.
        saved = []
        for message in prompt:
            parts = []
            for part in message["content"]:
                if part["type"] == "image_url":
                    raw = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
                    h = hashlib.sha256(raw).hexdigest()
                    path = self.out / "inputs" / f"{h}.png"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if not path.exists():
                        path.write_bytes(raw)
                    parts.append({"type": "image", "path": str(path.relative_to(self.out)), "sha256": h})
                else:
                    parts.append(part)
            saved.append({"role": message["role"], "content": parts})
        write_json(self.out / "requests" / f"{key}.json", saved)
        start = time.monotonic()
        try:
            response = self.backend.generate(prompt, max_tokens, kind)
            record = {**response, "status": "truncated" if response.get("finish_reason") == "length" else "ok"}
        except Exception as exc:
            record = {"text": "", "status": "timeout" if isinstance(exc, TimeoutError) else "backend_error",
                      "error": f"{type(exc).__name__}: {exc}", "input_tokens": None, "output_tokens": None,
                      "finish_reason": None, "latency_seconds": time.monotonic() - start}
        record.update(key=key, kind=kind, max_tokens=max_tokens)
        with (self.out / "calls.jsonl").open("a") as f:
            f.write(canonical(record) + "\n")
            f.flush()
        self.cache[key] = record
        return record


def base_record(sample, condition, calls, status="ok", **extra):
    return {**{k: sample[k] for k in ("id", "category", "partition", "image_group")},
            "condition": condition, "status": status, "pred": None, "calls": [c["key"] for c in calls], **extra}


def answer_record(sample, condition, calls, state=None):
    final = calls[-1]
    pred = extract(final["text"]) if final["status"] == "ok" else None
    status = final["status"] if final["status"] != "ok" else ("ok" if pred else "answer_parse_error")
    return base_record(sample, condition, calls, status, pred=pred,
                       state_sha256=digest(state) if state is not None else None,
                       state_coverage=coverage(state) if state is not None else None)


def state_call(log, sample, state_tokens, max_side, previous=None, visual=False):
    board = render(sample["images"], previous, annotated=visual) if previous is not None else None
    prompt = messages(sample["images"], sample["stem"], state=previous, board=board,
                      construction=True, max_side=max_side)
    call = log.call(prompt, state_tokens, "state")
    if call["status"] != "ok":
        return None, call, call["status"]
    try:
        return parse_state(call["text"]), call, None
    except (ValueError, TypeError) as exc:
        return None, call, f"state_parse_error: {exc}"


def stage_a(log, sample, annotation, answer_tokens, max_side, conditions=A_CONDITIONS):
    state = annotation["state"] if annotation is not None else None
    for condition in conditions:
        try:
            use_state = state if condition in A_CONDITIONS[2:] else None
            board = render(sample["images"], state, annotated=condition == "a_visual") if condition in ("a_packaging", "a_visual") else None
            prompt = messages([] if condition == "a_blind" else sample["images"], sample["stem"],
                              question=sample["question"], state=use_state, board=board, max_side=max_side)
            call = log.call(prompt, answer_tokens, "answer")
            yield answer_record(sample, condition, [call], use_state)
        except Exception as exc:
            yield base_record(sample, condition, [], "render_or_input_error", error=str(exc))


def stage_b(log, sample, state_tokens, answer_tokens, max_side):
    try:
        initial, initial_call, initial_error = state_call(log, sample, state_tokens, max_side)
    except Exception as exc:
        for condition in B_CONDITIONS:
            yield base_record(sample, condition, [], "render_or_input_error", error=str(exc))
        return
    if initial_error:
        for condition in B_CONDITIONS:
            yield base_record(sample, condition, [initial_call], "construction_failed", error=initial_error)
        return
    write_json(log.out / "states" / str(sample["id"]) / "initial.json", initial)
    for branch, visual in (("text", False), ("visual", True)):
        conditions = [f"b_{branch}_feedback"] + (["b_visual_withheld"] if visual else [])
        calls = [initial_call]
        try:
            revised, revision_call, error = state_call(log, sample, state_tokens, max_side, initial, visual)
            calls.append(revision_call)
            if error:
                for condition in conditions:
                    yield base_record(sample, condition, calls, "revision_failed", error=error)
                continue
            write_json(log.out / "states" / str(sample["id"]) / f"{branch}_revised.json", revised)
        except Exception as exc:
            for condition in conditions:
                yield base_record(sample, condition, calls, "render_or_input_error", error=str(exc))
            continue
        for condition in conditions:
            try:
                board = render(sample["images"], revised, annotated=condition == "b_visual_feedback")
                prompt = messages(sample["images"], sample["stem"], question=sample["question"],
                                  state=revised, board=board, max_side=max_side)
                final = log.call(prompt, answer_tokens, "answer")
                yield answer_record(sample, condition, calls + [final], revised)
            except Exception as exc:
                yield base_record(sample, condition, calls, "render_or_input_error", error=str(exc))


def run(packet, dataset, out, backend, stage="b", partition="eval", state_tokens=2048,
        answer_tokens=64, max_side=768):
    if stage not in ("a", "b", "both", "raw", "raw-b"):
        raise ValueError("Unknown experiment stage")
    packet, out = Path(packet), Path(out)
    mock = backend.metadata["backend"] == "mock"
    manifest_path = packet / ("selection.json" if mock and not (packet / "manifest.json").exists() else "manifest.json")
    manifest = checked_manifest(manifest_path)
    if not mock and manifest["status"] != "eligibility_frozen":
        raise ValueError("Human eligibility screening must be frozen before real inference")
    if sha256_file(dataset) != manifest["dataset_sha256"]:
        raise ValueError("Dataset checksum differs from the selection manifest")
    items = [r for r in manifest["items"] if r["partition"] == partition]
    if not items:
        raise ValueError("No selected questions in requested partition")
    annotations = {}
    if stage in ("a", "both"):
        for item in items:
            path = packet / "items" / str(item["id"]) / "annotation.json"
            # Mock is deliberately unable to masquerade as human-checked evidence.
            annotations[item["id"]] = read_json(path) if mock else reviewed_annotation(path)
            if annotations[item["id"]]["id"] != item["id"]:
                raise ValueError("Annotation ID mismatch")
    conditions = (list(A_CONDITIONS) if stage in ("a", "both") else ["a_raw"] if stage in ("raw", "raw-b") else []) + (list(B_CONDITIONS) if stage in ("b", "both", "raw-b") else [])
    config = {"version": 1, "synthetic": mock, "backend": backend.metadata,
              "manifest_sha256": manifest["manifest_sha256"], "dataset_sha256": manifest["dataset_sha256"],
              "partition": partition, "conditions": conditions, "items": items,
              "code_sha256": code_digest(), "state_tokens": state_tokens, "answer_tokens": answer_tokens,
              "max_side": max_side, "temperature": 0, "seed": 0,
              "pillow_version": importlib.metadata.version("Pillow"),
              "annotations_sha256": digest(annotations)}
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "run_config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError("Run configuration, code, model revision, or annotations changed; use a new output directory")
    write_json(config_path, config)
    log = CallLog(out, backend, config)
    samples = load_samples(dataset, items)
    for index, item in enumerate(items, 1):
        sample = samples[item["id"]]
        generators = []
        if stage in ("a", "both"):
            write_json(out / "states" / str(item["id"]) / "human.json", annotations[item["id"]]["state"])
            generators.append(stage_a(log, sample, annotations[item["id"]], answer_tokens, max_side))
        if stage in ("raw", "raw-b"):
            generators.append(stage_a(log, sample, None, answer_tokens, max_side, conditions=("a_raw",)))
        if stage in ("b", "both", "raw-b"):
            generators.append(stage_b(log, sample, state_tokens, answer_tokens, max_side))
        for generator in generators:
            for record in generator:
                record["synthetic"] = mock
                write_json(out / "records" / f'{item["id"]}__{record["condition"]}.json', record)
        print(f"[{index}/{len(items)}] completed ID {item['id']} ({'MOCK' if mock else backend.metadata['model']})", flush=True)
    records = [read_json(p) for p in sorted((out / "records").glob("*.json"))]
    (out / "predictions.jsonl").write_text("".join(canonical(r) + "\n" for r in records))
    return config
