# Visual intermediate reasoning on MMSI-Bench

This pilot tests whether Qwen2.5-VL-7B can **construct, inspect, and revise an
external visual workspace** to answer multi-image spatial questions. The
workspace combines annotated original views with a qualitative camera/landmark
schematic. It is not a learned latent space or a geometric reconstruction tool.

The experiment separates the usefulness of human-checked states (Stage A) from
the ability to construct states automatically (Stage B). Each visual condition
has a control with the same textual evidence and an unannotated canvas.

Start with [EXPERIMENT_SPEC.md](EXPERIMENT_SPEC.md) and
[ANNOTATION_RUBRIC.md](ANNOTATION_RUBRIC.md). The local
[annotation packet](artifacts/pilot/index.html) contains the frozen selection;
its labels must be completed by actual human reviewers. See
[IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) for what has been verified.

## Commands

### GPT-4o API pilot (2026-10-24)

The user-approved API pilot uses GPT-4o because Qwen is absent from the gateway.
See [API protocol amendment](protocol/API_PILOT.md). The separate
`artifacts/camera-camera` packet contains 4 development and 16 evaluation items;
the original packet remains intact. `--stage raw` runs only the raw-image
baseline; `--stage raw-b` adds the three Stage B conditions. Neither requires
human workspace annotations.

Install `requirements-api.txt` if needed. Credentials can use `LITELLM_KEY`,
`LITELLM_API_KEY`, or `MMML_LITELLM_API_KEY`; never put them in command arguments.

```bash
conda run --no-capture-output -n 11777-project python -m idea4_visual_reasoning run --packet idea4_visual_reasoning/artifacts/camera-camera --backend api --model gpt-4o --env-file .env --stage raw-b --partition dev --out idea4_visual_reasoning/runs/gpt4o-dev-20261024
```

The hosted alias is not weight-pinned. Served model, fingerprint, token usage,
and latency are logged. No automatic API retries or sampling-parameter
fallbacks occur. Existing call logs provide exact-request resumption.

Run commands from the `MMML2026` repository root. Use the project's
`11777-project` Conda environment for preparation, tests, rendering, and analysis.
The command examples assume `conda` is on your shell's PATH.

```bash
conda run -n 11777-project python -m idea4_visual_reasoning check-env
conda run -n 11777-project python -m pytest idea4_visual_reasoning/tests idea3_consistency/test_mmsi_consistency.py -q
```

The packet has already been generated locally. To reproduce it in a new folder:

```bash
conda run -n 11777-project python -m idea4_visual_reasoning prepare --out idea4_visual_reasoning/artifacts/new-pilot
```

Defaults point to the project's pinned Parquet, existing explore/confirm split,
and language-analysis checksum manifest. Use `--dataset`, `--split`, and `--pin`
when these are stored elsewhere. Preparation refuses to overwrite a packet.
No gold answers or reference rationales are read by preparation or inference.

### Human eligibility and Stage A states

1. Open `artifacts/pilot/index.html`. Review each selected question and its views.
2. Complete `screening.csv`: `include` or `exclude`, actual reviewer, and reason.
   Do not replace excluded questions. Freeze these decisions before inference.
3. For Stage A, edit each included item's `annotation.json`: fill in the actual
   author and its `state` according to the rubric. Leave unknown geometry null.
4. A distinct reviewer inspects the original views, state, and rendering, then
   records the review. Changing a state afterward invalidates that review hash.

```bash
conda run -n 11777-project python -m idea4_visual_reasoning freeze --packet idea4_visual_reasoning/artifacts/pilot
conda run -n 11777-project python -m idea4_visual_reasoning validate-state idea4_visual_reasoning/artifacts/pilot/items/ITEM_ID/annotation.json
conda run -n 11777-project python -m idea4_visual_reasoning render --item idea4_visual_reasoning/artifacts/pilot/items/ITEM_ID --out idea4_visual_reasoning/artifacts/review.png
conda run -n 11777-project python -m idea4_visual_reasoning review-annotation idea4_visual_reasoning/artifacts/pilot/items/ITEM_ID/annotation.json --reviewer 'Actual reviewer name' --notes 'Actual review findings'
```

`review-annotation` is a human attestation, not an automated geometry check.
Stage B needs completed eligibility screening, but does not need human states.

### Test the complete pipeline without a GPU

```bash
conda run -n 11777-project python -m idea4_visual_reasoning run --packet idea4_visual_reasoning/artifacts/pilot --backend mock --stage both --partition dev --out idea4_visual_reasoning/runs/mock-dev
conda run -n 11777-project python -m idea4_visual_reasoning analyze --run idea4_visual_reasoning/runs/mock-dev
```

Mock mode may use unreviewed templates and pending eligibility to exercise the
pipeline. All outputs and reports are marked synthetic. Its answers are
deterministic hash-based fixtures, never Qwen results or human annotations.

### Run Qwen on the GPU host

Use an existing CUDA/vLLM project environment, such as the team's `idea3`
environment; install `requirements-gpu.txt` there if needed. Copy the repository
(including the sibling `idea3_consistency` module), the packet, and the pinned
dataset. This runner does not use the API gateway.

```bash
conda run -n idea3 python -m idea4_visual_reasoning calibrate --folder idea4_visual_reasoning/artifacts/calibration --backend vllm
conda run -n idea3 python -m idea4_visual_reasoning run --packet idea4_visual_reasoning/artifacts/pilot --dataset /path/to/MMSI_Bench.parquet --stage b --partition dev --out idea4_visual_reasoning/runs/qwen-dev-b
conda run -n idea3 python -m idea4_visual_reasoning run --packet idea4_visual_reasoning/artifacts/pilot --dataset /path/to/MMSI_Bench.parquet --stage both --partition eval --out idea4_visual_reasoning/runs/qwen-eval
```

Inspect calibration before treating a negative scene result as a reasoning
failure. Freeze the method after development. Use the same model revision and
settings for evaluation. `--revision main` is resolved to an immutable Hugging
Face commit before loading; record that commit and pass it explicitly on later
runs. Initialization has a 600-second limit and each call a 180-second limit,
both configurable. GPU-worker failures are recorded; there are no automatic
retries or unbounded repair loops.

Defaults: state steps 2,048 tokens, final answer 64 tokens, temperature 0,
seed 0, original-image long side at most 768 pixels, workspace 1280×1040.
Change limits using `--state-tokens`, `--answer-tokens`, and `--max-side` on
development only. The workspace itself is not downscaled by `--max-side`.

An optional [Slurm launcher](run_babel.sbatch) uses task-specific environment
variables and writes outputs beneath the repository, without hardcoded users
or node-local cleanup. Supply your allocated partition/QoS to `sbatch`.

### Analyze and independently audit

```bash
conda run -n 11777-project python -m idea4_visual_reasoning analyze --run idea4_visual_reasoning/runs/qwen-eval
conda run -n 11777-project python -m idea4_visual_reasoning audit --run idea4_visual_reasoning/runs/qwen-eval --packet idea4_visual_reasoning/artifacts/pilot
```

The generated audit HTML shows stems, states, and renders, with model answers
withheld. Complete `audit/reviews.csv` independently, then rerun `analyze`.
Audit generation refuses to overwrite labels. State hashes catch stale reviews.

## Artifacts and reproducibility

| Artifact | Purpose |
|---|---|
| `selection.json` | Frozen candidate IDs, input hashes, split, eligibility rules, and exclusions |
| `manifest.json` | Final eligible IDs after human screening; no replacements |
| `state.schema.json` | Machine-readable drawing-state schema |
| `items/ID/annotation.json` | Human state plus distinct author/reviewer attestation |
| `run_config.json` | Model commit, code hash, settings, input manifest, annotation hash |
| `calls.jsonl`, `requests/`, `inputs/` | Raw responses, call status/usage/latency, inspectable prompts and deduplicated images |
| `states/`, `records/`, `predictions.jsonl` | Intermediate states and per-condition predictions, without gold labels |
| `report.md`, `summary.json`, `per_category.csv` | Paired results and failure/coverage accounting |

Identical calls resume from the persisted log, including failed calls. A timeout
stops the worker; later attempts are recorded as backend errors. Preserve that
run, fix the cause, and use a new output directory for a fresh attempt. Code,
model, annotation, and configuration changes cannot silently reuse a run.
For interrupted runs, `analyze` reads completed per-condition records and shows
the full planned denominator with explicit missing counts. Statistical
interpretation waits until all expected records exist.

Only analysis reads gold answers. Reference rationales are never loaded by this
module. Generated packets, images, and runs are local ignored artifacts; code,
rubric, specification, tests, and the lightweight
[frozen selection manifest](protocol/selection.json) are intended for version control.
