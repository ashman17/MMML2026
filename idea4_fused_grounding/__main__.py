"""Command line for preparing, running, freezing, and scoring the pilot."""

import argparse
from pathlib import Path
import subprocess
import sys

from idea4_world_state import backend, calllog, contracts
from . import analysis, geometry, runner, selection


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=contracts.DEFAULT_DATASET)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="Create a blind packet or seal its reviewed selection")
    prepare.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--screen", type=Path)

    export = commands.add_parser("geometry", help="Export a cache on the VGGT CUDA host")
    export.add_argument("--selection", type=Path, required=True)
    export.add_argument("--partition", choices=("dev", "eval", "all"), default="all")
    export.add_argument("--out", type=Path, required=True)
    export.add_argument("--vggt-source", type=Path)
    export.add_argument("--vggt-revision")
    export.add_argument("--mock", action="store_true")

    run = commands.add_parser("run", help="Run the paired conditions")
    run.add_argument("--selection", type=Path, required=True)
    run.add_argument("--partition", choices=("dev", "eval"), required=True)
    run.add_argument("--family", choices=("qwen3", "qwen25"), default="qwen3")
    run.add_argument("--geometry", type=Path)
    run.add_argument("--protocol", type=Path)
    run.add_argument("--evidence-run", type=Path)
    run.add_argument("--endpoint", default=contracts.DEFAULT_ENDPOINT)
    run.add_argument("--served-model")
    run.add_argument("--api-key-env", default=contracts.DEFAULT_API_KEY_ENV)
    run.add_argument("--server-manifest", type=Path)
    run.add_argument("--timeout", type=int, default=contracts.DEFAULT_TIMEOUT_SECONDS)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--cache", type=Path, required=True)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--mock", action="store_true")

    freeze = commands.add_parser("freeze", help="Apply the blinded development gate")
    freeze.add_argument("--selection", type=Path, required=True)
    freeze.add_argument("--dev-run", type=Path, required=True)
    freeze.add_argument("--audit", type=Path, required=True)
    freeze.add_argument("--geometry", type=Path, required=True)
    freeze.add_argument("--qwen25-manifest", type=Path)
    freeze.add_argument("--out", type=Path, required=True)

    score = commands.add_parser("analyze", help="Score complete paired runs")
    score.add_argument("--selection", type=Path, required=True)
    score.add_argument("--run", type=Path, required=True)
    score.add_argument("--qwen25-run", type=Path)
    score.add_argument("--audit", type=Path)
    score.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            selection.prepare(args.dataset, args.out, args.screen)
        elif args.command == "geometry":
            chosen = selection.checked(args.selection)
            selection.check_dataset(args.dataset, chosen["dataset_sha256"])
            samples = {}
            for part in (("dev", "eval") if args.partition == "all" else (args.partition,)):
                samples.update(selection.samples_for(args.dataset, chosen, part))
            geometry.export(samples, args.out, args.vggt_source, args.vggt_revision, args.mock)
        elif args.command == "run":
            if args.served_model is None:
                args.served_model = contracts.DEFAULT_SERVED_MODEL if args.family == "qwen3" else "qwen2.5-vl-7b"
            runner.run(args)
        elif args.command == "freeze":
            runner.freeze(args)
        else:
            analysis.analyze(args)
    except (backend.TransportError, calllog.PauseRun, KeyboardInterrupt) as exc:
        print(f"Paused: {exc}", file=sys.stderr)
        return 75
    except (ValueError, TypeError, KeyError, OSError, ImportError, subprocess.CalledProcessError,
            backend.ConfigurationError) as exc:
        print(f"Pilot error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
