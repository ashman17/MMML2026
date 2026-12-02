from __future__ import annotations

import argparse
import importlib.util
import json
import platform
from pathlib import Path

from .analysis import analyze, make_audit
from .backends import APIBackend, GPUBackend, MockBackend
from .calibration import prepare_calibration, run_calibration
from .data import (DEFAULT_DATASET, DEFAULT_PIN, DEFAULT_SPLIT, checked_manifest, freeze, subset,
                   prepare, read_json, reviewed_annotation, write_json)
from .render import render
from .runner import run
from .state import coverage, digest, validate_state


def backend_options(parser):
    parser.add_argument("--backend", choices=["mock", "vllm", "api"], default="vllm")
    parser.add_argument("--base-url", default="https://ai-gateway.andrew.cmu.edu")
    parser.add_argument("--env-file", type=Path, help="Load API credentials without overwriting environment variables")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--revision", default="main", help="Resolved to an immutable HF commit before loading")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--startup-timeout", type=float, default=600)


def make_backend(args):
    if args.backend == "mock":
        return MockBackend()
    if args.backend == "api":
        return APIBackend(args.model, args.base_url, args.timeout, args.env_file)
    if not importlib.util.find_spec("vllm"):
        raise ValueError("vLLM is not installed. Use the GPU environment, or --backend mock for an infrastructure check.")
    import torch
    if not torch.cuda.is_available():
        raise ValueError("Real Qwen inference requires a CUDA GPU in this runner")
    return GPUBackend(args.model, args.revision, args.tp, args.timeout, args.startup_timeout)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Visual intermediate reasoning pilot; run from MMML2026")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="Pin selection and create blinded human packet")
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    p.add_argument("--pin", type=Path, default=DEFAULT_PIN)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("freeze", help="Freeze completed human eligibility decisions")
    p.add_argument("--packet", type=Path, required=True)
    p = sub.add_parser("subset", help="Copy one category into a separate packet, preserving screening")
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--category", choices=["Cam-Cam", "Cam-Obj", "Cam-Reg"], required=True)
    p = sub.add_parser("validate-state")
    p.add_argument("path", type=Path)
    p = sub.add_parser("review-annotation", help="Human reviewer attestation after inspecting a state")
    p.add_argument("path", type=Path)
    p.add_argument("--reviewer", required=True)
    p.add_argument("--notes", required=True)
    p = sub.add_parser("render")
    p.add_argument("--item", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--neutral", action="store_true")
    p = sub.add_parser("run")
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", choices=["a", "b", "both", "raw", "raw-b"], default="b")
    p.add_argument("--partition", choices=["dev", "eval"], default="eval")
    p.add_argument("--state-tokens", type=int, default=2048)
    p.add_argument("--answer-tokens", type=int, default=64)
    p.add_argument("--max-side", type=int, default=768)
    backend_options(p)
    p = sub.add_parser("analyze")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--bootstrap", type=int, default=2000)
    p = sub.add_parser("audit")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--packet", type=Path, required=True)
    p = sub.add_parser("calibration")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("calibrate")
    p.add_argument("--folder", type=Path, required=True)
    backend_options(p)
    sub.add_parser("check-env")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare(args.dataset, args.split, args.pin, args.out, args.seed)
        result = {"packet": str(args.out), "selected": len(result["items"]), "manifest_sha256": result["manifest_sha256"]}
    elif args.command == "subset":
        result = subset(args.packet, args.out, args.category)
        result = {"packet": str(args.out), "selected": len(result["items"])}
    elif args.command == "freeze":
        result = freeze(args.packet)
        result = {"eligible": len(result["items"]), "manifest_sha256": result["manifest_sha256"]}
    elif args.command == "validate-state":
        record = read_json(args.path)
        state = record.get("state", record)
        validate_state(state)
        result = {"valid": True, "sha256": digest(state), "coverage": coverage(state)}
    elif args.command == "review-annotation":
        record = read_json(args.path)
        validate_state(record["state"])
        if not record.get("author", "").strip() or record["author"].strip().casefold() == args.reviewer.strip().casefold():
            raise ValueError("Set the actual author; a distinct human reviewer is required")
        if not args.reviewer.strip() or not args.notes.strip():
            raise ValueError("Reviewer and review notes are required")
        record.update(reviewer=args.reviewer, review_notes=args.notes, status="reviewed",
                      reviewed_state_sha256=digest(record["state"]))
        write_json(args.path, record)
        reviewed_annotation(args.path)
        result = {"reviewed": record["id"], "sha256": record["reviewed_state_sha256"]}
    elif args.command == "render":
        state = read_json(args.item / "annotation.json")["state"]
        images = [(args.item / f"image_{i}.png").read_bytes() for i in (1, 2)]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(render(images, state, annotated=not args.neutral))
        result = {"image": str(args.out)}
    elif args.command in ("run", "calibrate"):
        if args.command == "run":
            if min(args.state_tokens, args.answer_tokens, args.max_side) <= 0:
                raise ValueError("Token limits and image size must be positive")
            if args.backend != "mock":
                manifest = checked_manifest(args.packet / "manifest.json")
                if manifest["status"] != "eligibility_frozen":
                    raise ValueError("Complete and freeze human screening before real inference")
                if args.stage in ("a", "both"):
                    for item in manifest["items"]:
                        if item["partition"] == args.partition:
                            reviewed_annotation(args.packet / "items" / str(item["id"]) / "annotation.json")
        backend = make_backend(args)
        try:
            if args.command == "calibrate":
                result = run_calibration(args.folder, backend)
                result = {k: result[k] for k in ("synthetic_backend", "correct", "n")}
            else:
                result = run(args.packet, args.dataset, args.out, backend, args.stage, args.partition,
                             args.state_tokens, args.answer_tokens, args.max_side)
                result = {"run": str(args.out), "synthetic": result["synthetic"], "n": len(result["items"])}
        finally:
            backend.close()
    elif args.command == "analyze":
        if args.bootstrap < 0:
            raise ValueError("Bootstrap count must be nonnegative")
        result = analyze(args.run, args.dataset, args.bootstrap)
        result = {"report": str(args.run / "report.md"), "synthetic": result["synthetic"],
                  "records": f'{result["completed_records"]}/{result["expected_records"]}'}
    elif args.command == "audit":
        result = make_audit(args.run, args.packet)
    elif args.command == "calibration":
        result = {"cases": len(prepare_calibration(args.out)), "folder": str(args.out)}
    else:
        import torch
        result = {"platform": platform.platform(), "cuda": torch.cuda.is_available(),
                  "vllm_installed": bool(importlib.util.find_spec("vllm")), "dataset_present": DEFAULT_DATASET.exists()}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc))
