"""Resumable paired inference and the blinded development gate."""

from pathlib import Path
import html
import re

from idea3_consistency import mmsi_consistency
from idea4_visual_reasoning import data, render, state
from idea4_world_state import backend, calllog, contracts, inventory, prompts, serialize
from . import evidence, geometry, selection

QWEN3 = "Qwen/Qwen3-VL-8B-Instruct"
QWEN3_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
QWEN25 = "Qwen/Qwen2.5-VL-7B-Instruct"
CONDITIONS = ("raw", "pose", "sparse", "localized", "fused_flat", "fused_graph", "neutral", "annotated")
SECONDARY = ("raw", "pose", "fused_graph")
SETTINGS = {"max_side": 768, "answer_tokens": 64, "sparse_tokens": 4096, "localize_tokens": 512}


class PilotMock(backend.MockBackend):
    def generate(self, messages, max_tokens, kind):
        result = super().generate(messages, max_tokens, kind)
        if kind == "extract" and evidence.LOCALIZE in messages[0]["content"][-1]["text"]:
            result["text"] = '{"label":"fixture chair","source_image":"image_1","bbox_2d":[650,350,900,650],"query_camera":"cam2"}'
        return result


def code_fingerprint():
    modules = (selection, geometry, evidence, backend, calllog, contracts, inventory, prompts,
               serialize, data, render, state, mmsi_consistency)
    paths = [Path(module.__file__) for module in modules]
    paths.extend((Path(__file__), contracts.SCHEMA_PATH))
    return selection.digest([data.sha256_file(path) for path in paths])


def model_config(model, manifest_path, family, mock):
    if mock:
        return {"identity": model, "runtime": None}
    manifest = data.read_json(manifest_path)
    expected = QWEN3 if family == "qwen3" else QWEN25
    revision = model["resolved_revision"]
    if (model["model_id"] != expected or not re.fullmatch(r"[a-f0-9]{40}", revision or "")
            or manifest["tokenizer_revision"] != revision
            or (family == "qwen3" and revision != QWEN3_REVISION)):
        raise ValueError(f"Unexpected checkpoint or tokenizer revision for {expected}")
    runtime = {key: value for key, value in manifest.items()
               if key not in {"created_at", "host", "slurm_job_id", "serve_command", "port"}}
    return {"identity": model, "runtime": runtime}


def geometry_inputs(directory, samples, mock):
    config = selection.checked(directory / "geometry.json")
    if (config["mock"] != mock or config["settings"] != geometry.SETTINGS
            or config["exporter_sha256"] != data.sha256_file(Path(geometry.__file__))):
        raise ValueError("Geometry mode, settings, or exporter code changed")
    artifacts = {}
    for item_id, sample in samples.items():
        key = geometry.artifact_key(sample["image_hashes"], config)
        path = directory / f"{key}.npz"
        artifacts[str(item_id)] = {"key": key, "sha256": data.sha256_file(path) if path.is_file() else None}
    return config["sha256"], artifacts


def item_geometry(directory, artifact, image_hashes):
    if artifact["sha256"] is None:
        return None
    path = directory / f"{artifact['key']}.npz"
    if data.sha256_file(path) != artifact["sha256"]:
        raise ValueError(f"Geometry artifact changed during the run: {path}")
    result = geometry.read_geometry(path, artifact["key"])
    if result["metadata"]["image_hashes"] != image_hashes:
        raise ValueError("Geometry artifact images or order do not match")
    return result


def read_evidence(run_dir, item_id, expected):
    path = run_dir / "evidence" / f"{item_id}.json"
    if data.sha256_file(path) != expected:
        raise ValueError(f"Evidence changed for item {item_id}")
    return data.read_json(path)


def read_run(path, complete=True):
    config = selection.checked(path / "run.json")
    summary = data.read_json(path / "status.json")
    if complete and summary["state"] != "complete":
        raise ValueError(f"Run is incomplete: {path}")
    return config, summary


def _validate_protocol(protocol, config, source):
    for key in ("selection_sha256", "code_sha256", "geometry_sha256", "settings", "mock"):
        if protocol[key] != config[key]:
            raise ValueError(f"Evaluation differs from the frozen {key}")
    if config["family"] == "qwen3":
        if protocol["qwen3_model"] != config["model"]:
            raise ValueError("Qwen3 serving identity differs from the development run")
    elif protocol["qwen25_model"] != config["model"] or source["freeze_sha256"] != protocol["sha256"]:
        raise ValueError("Qwen2.5 model or Qwen3 evidence differs from the freeze")


def _record(entry):
    pred, rule = prompts.parse_answer(entry["text"])
    status = "answer_truncated" if entry["status"] == "truncated" else "ok" if pred else "answer_parse_error"
    return {"status": status, "pred": pred if status == "ok" else None, "parse_rule": rule, "call": entry["key"]}


def _localization(sample, log):
    if sample["category"] == "Cam-Cam":
        return None, None, None
    entry = log.call(evidence.localization_messages(sample, SETTINGS["max_side"]), SETTINGS["localize_tokens"], "extract")
    if entry["status"] == "truncated":
        return None, entry["key"], "localization_truncated"
    try:
        value = evidence.parse_localization(entry["text"])
    except ValueError:
        return None, entry["key"], "localization_invalid"
    return value, entry["key"], None


def _sparse(sample, log):
    images, question = sample["images"], sample["question"]
    max_side = SETTINGS["max_side"]
    entry = log.call(prompts.extract_messages(images, question, max_side), SETTINGS["sparse_tokens"], "extract")
    if entry["status"] == "truncated":
        return {"status": "extraction_truncated", "pred": None, "call": None}, entry["key"]
    try:
        inv = inventory.parse_inventory(entry["text"], 2)
    except inventory.InventoryError:
        return {"status": "extraction_invalid", "pred": None, "call": None}, entry["key"]
    messages = prompts.graph_messages(images, question, inv, max_side)
    return _record(log.call(messages, SETTINGS["answer_tokens"], "graph_answer")), entry["key"]


def _process(sample, args, log, config, source_summary):
    item_id = str(sample["id"])
    out = args.out
    calls = {}
    if source_summary is None:
        local, calls["localization"], loc_error = _localization(sample, log)
        g = item_geometry(args.geometry, config["geometry_artifacts"][item_id], sample["image_hashes"])
        item_evidence = evidence.make_evidence(sample["category"], local, g)
        item_evidence["localization_error"] = loc_error
    else:
        item_evidence = read_evidence(args.evidence_run, item_id, source_summary["evidence"][item_id])
    evidence_path = out / "evidence" / f"{item_id}.json"
    data.write_json(evidence_path, item_evidence)
    boards = evidence.boards(sample["images"], item_evidence) if source_summary is None else {}
    for name, board in boards.items():
        calllog._atomic_write(out / "boards" / f"{item_id}_{name}.png", board)

    answers = {}
    for condition in config["conditions"]:
        if condition == "sparse":
            answers[condition], calls["sparse_extraction"] = _sparse(sample, log)
            continue
        messages = evidence.answer_messages(sample, evidence.evidence_text(item_evidence, condition),
                                            boards.get(condition), SETTINGS["max_side"])
        kind = {"raw": "raw_answer", "fused_flat": "flat_answer"}.get(condition, "graph_answer")
        answers[condition] = _record(log.call(messages, SETTINGS["answer_tokens"], kind))
    return {"id": item_id, "category": sample["category"], "answers": answers, "extraction_calls": calls,
            "evidence_sha256": data.sha256_file(evidence_path)}


def run(args, client=None):
    chosen = selection.checked(args.selection)
    selection.check_dataset(args.dataset, chosen["dataset_sha256"])
    samples = selection.samples_for(args.dataset, chosen, args.partition)
    if args.family == "qwen25" and (args.partition != "eval" or args.evidence_run is None):
        raise ValueError("Qwen2.5 needs a completed Qwen3 evaluation via --evidence-run")
    if args.family == "qwen3" and (args.geometry is None or args.evidence_run is not None):
        raise ValueError("Qwen3 needs --geometry")
    if args.partition == "eval" and args.protocol is None:
        raise ValueError("Evaluation requires --protocol")

    if client is None:
        if not args.mock and args.server_manifest is None:
            raise ValueError("Real inference requires --server-manifest")
        client = PilotMock() if args.mock else backend.VLLMBackend(
            args.endpoint, args.served_model, args.api_key_env, args.timeout, args.server_manifest,
        )
    try:
        with selection.exclusive_output(args.out):
            return _run(args, client, chosen, samples)
    finally:
        client.close()


def _run(args, client, chosen, samples):
    source, source_summary = None, None
    model = model_config(client.model_identity(), args.server_manifest, args.family, args.mock)
    if args.family == "qwen3":
        geometry_sha, artifacts = geometry_inputs(args.geometry, samples, args.mock)
    else:
        source, source_summary = read_run(args.evidence_run)
        if source["family"] != "qwen3" or source["partition"] != "eval" or source["selection_sha256"] != chosen["sha256"]:
            raise ValueError("Expected Qwen3 evaluation for this exact selection")
        geometry_sha, artifacts = source["geometry_sha256"], source["geometry_artifacts"]
    protocol = selection.checked(args.protocol) if args.protocol else None
    config = selection.seal({
        "partition": args.partition, "family": args.family, "mock": args.mock,
        "selection_sha256": chosen["sha256"], "dataset_sha256": chosen["dataset_sha256"],
        "conditions": list(CONDITIONS if args.family == "qwen3" else SECONDARY),
        "items": [str(i) for i in samples], "model": model, "settings": SETTINGS,
        "geometry_sha256": geometry_sha, "geometry_artifacts": artifacts,
        "freeze_sha256": protocol["sha256"] if protocol else None,
        "source_run_sha256": source["sha256"] if source else None,
        "source_evidence": source_summary["evidence"] if source_summary else None,
        "cache": str(args.cache.resolve()), "code_sha256": code_fingerprint(),
    })
    if protocol:
        _validate_protocol(protocol, config, source)
    run_file = args.out / "run.json"
    if run_file.exists():
        if not args.resume or selection.checked(run_file) != config:
            raise ValueError("Resume requires an identical run configuration and --resume")
    else:
        selection.new_directory(args.out)
        data.write_json(run_file, config)

    log = calllog.CallLog(args.out, args.cache, client, model["identity"], 1)
    evidence_hashes = {}
    data.write_json(args.out / "status.json", {"state": "running"})
    try:
        for sample in samples.values():
            item_id = str(sample["id"])
            path = args.out / "records" / f"{item_id}.json"
            if path.exists():
                record = data.read_json(path)
                read_evidence(args.out, item_id, record["evidence_sha256"])
                if set(record["answers"]) != set(config["conditions"]):
                    raise ValueError(f"Incomplete terminal record for item {item_id}")
            else:
                record = _process(sample, args, log, config, source_summary)
                data.write_json(path, record)
            evidence_hashes[item_id] = record["evidence_sha256"]
            print(f"{args.partition} {args.family} item {item_id} complete", flush=True)
    except (calllog.PauseRun, KeyboardInterrupt):
        data.write_json(args.out / "status.json", {"state": "paused", "completed": list(evidence_hashes)})
        raise
    summary = {"state": "complete", "evidence": evidence_hashes}
    if args.family == "qwen3":
        _audit_packet(args.out, samples, config, summary)
    data.write_json(args.out / "status.json", summary)
    return summary


def _audit_packet(out, samples, config, summary):
    packet = {"run_sha256": config["sha256"], "evidence": summary["evidence"], "reviewer": "", "items": {}}
    sections = []
    for item_id, digest in summary["evidence"].items():
        record = read_evidence(out, item_id, digest)
        sample = samples[int(item_id)]
        claims = record["fused"]["claims"]
        packet["items"][item_id] = {
            "edges": {c["id"]: "" for c in claims},
            "reference_camera": "" if sample["category"] == "Cam-Obj" else None,
            "oracle_box": None, "oracle_unavailable_reason": "",
        }
        details = html.escape(serialize.render_graph(record["fused"]))
        sections.append(
            f"<section><h2>{item_id} · {sample['category']}</h2><p>{html.escape(sample['stem'])}</p>"
            f'<img width="680" src="boards/{item_id}_annotated.png" alt="Evidence overlay">'
            f"<pre>{details}</pre></section>"
        )
    calllog._atomic_write(out / "audit.html", (
        "<!doctype html><meta charset=utf-8><title>Blinded grounding audit</title><h1>Blinded grounding audit</h1>"
        + "\n".join(sections)
    ).encode())
    data.write_json(out / "audit.template.json", packet)


def audit_labels(path, run_config, summary, run_dir):
    labels = data.read_json(path)
    template = data.read_json(run_dir / "audit.template.json")
    if (labels.get("run_sha256") != run_config["sha256"] or labels.get("evidence") != summary["evidence"]
            or not isinstance(labels.get("reviewer"), str) or not labels["reviewer"].strip()
            or set(labels.get("items", {})) != set(template["items"])):
        raise ValueError("Audit must identify the reviewed run, evidence, reviewer, and all items")
    for item_id, row in labels["items"].items():
        expected = template["items"][item_id]
        record = read_evidence(run_dir, item_id, summary["evidence"][item_id])
        if set(row.get("edges", {})) != set(record["relations"]) or any(
            value not in {"correct", "wrong_frame", "wrong_sign", "unassessable"} for value in row["edges"].values()
        ):
            raise ValueError(f"Missing or invalid edge reviews for {item_id}")
        if expected["reference_camera"] is None:
            if row.get("reference_camera") is not None or row.get("oracle_box") is not None:
                raise ValueError(f"Unexpected object review for camera–camera item {item_id}")
            continue
        if row.get("reference_camera") not in (*evidence.CAMERAS, "unknown"):
            raise ValueError(f"Missing reference frame review for {item_id}")
        if row.get("oracle_box") is not None:
            local = evidence.parse_localization(backend.canonical_json(row["oracle_box"]))
            if not local["box"] or local["query_camera"] != row["reference_camera"]:
                raise ValueError(f"Invalid oracle box for {item_id}")
        elif not isinstance(row.get("oracle_unavailable_reason"), str) or not row["oracle_unavailable_reason"].strip():
            raise ValueError(f"Missing oracle box or reason for {item_id}")
    return labels


def freeze(args):
    run_config, summary = read_run(args.dev_run)
    chosen = selection.checked(args.selection)
    if (run_config["partition"] != "dev" or run_config["family"] != "qwen3"
            or run_config["selection_sha256"] != chosen["sha256"]
            or run_config["code_sha256"] != code_fingerprint()):
        raise ValueError("Freeze requires the complete Qwen3 development run for the current code and selection")
    geometry_config = selection.checked(args.geometry / "geometry.json")
    if geometry_config["sha256"] != run_config["geometry_sha256"]:
        raise ValueError("Development geometry configuration differs from the run")
    labels = audit_labels(args.audit, run_config, summary, args.dev_run)
    counts = {category: {"correct": 0, "total": 0} for category in selection.CATEGORIES}
    oracle = {}
    for item in chosen["items"]:
        if item["partition"] != "dev":
            continue
        item_id = str(item["id"])
        review = labels["items"][item_id]
        record = data.read_json(args.dev_run / "records" / f"{item_id}.json")
        if set(record["answers"]) != set(CONDITIONS) or any(
            answer.get("status") not in contracts.TERMINAL_RECORD_STATUSES for answer in record["answers"].values()
        ):
            raise ValueError(f"Development item {item_id} lacks terminal condition records")
        item_evidence = read_evidence(args.dev_run, item_id, summary["evidence"][item_id])
        statuses = set(review["edges"].values())
        reference = review["reference_camera"]
        local = item_evidence["localization"] or {}
        wrong_frame = bool(statuses and reference in evidence.CAMERAS and local.get("query_camera") != reference)
        if wrong_frame or statuses & {"wrong_frame", "wrong_sign"}:
            raise ValueError(f"Development gate failed: frame or sign error on {item_id}")
        counts[item["category"]]["total"] += 1
        counts[item["category"]]["correct"] += int("correct" in statuses)
        if review["oracle_box"] is not None:
            local = evidence.parse_localization(backend.canonical_json(review["oracle_box"]))
            g = item_geometry(args.geometry, run_config["geometry_artifacts"][item_id], item["image_hashes"])
            inferred = evidence.make_evidence(item["category"], local, g)
            oracle[item_id] = {
                "relations": inferred["fused"]["claims"], "abstention": inferred["abstention"],
                "model_box": item_evidence["localization"],
                "oracle_box": local,
            }
    if any(not c["total"] or c["correct"] * 2 < c["total"] for c in counts.values()):
        raise ValueError(f"Development gate failed: fewer than half the items have an audited correct relation: {counts}")
    if args.out.exists():
        raise ValueError("Refusing to overwrite an existing protocol")
    if run_config["mock"]:
        qwen25 = run_config["model"]
    else:
        if args.qwen25_manifest is None:
            raise ValueError("Real freeze requires --qwen25-manifest")
        manifest = backend._load_manifest(args.qwen25_manifest, "")
        qwen25 = model_config(calllog.identity_for_key(manifest), args.qwen25_manifest, "qwen25", False)
    protocol = selection.seal({
        **{key: run_config[key] for key in ("selection_sha256", "code_sha256", "geometry_sha256", "settings", "mock")},
        "qwen3_model": run_config["model"], "qwen25_model": qwen25,
        "development_sha256": run_config["sha256"], "audit_sha256": data.sha256_file(args.audit),
        "counts": counts, "oracle": oracle,
    })
    data.write_json(args.out, protocol)
    return protocol
