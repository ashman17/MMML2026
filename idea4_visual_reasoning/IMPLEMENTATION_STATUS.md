# Implementation status — 2026-10-23

The experiment software and a complete mock execution are ready. **No real Qwen
result or human-checked scene representation has been produced.**

## Completed

- Strict state schema, deterministic annotated/neutral renderer, and bounded
  construction → revision → answer runner.
- All five Stage A conditions, both Stage B branches, and the fixed-state
  render-withholding probe.
- Immutable source/selection fingerprints, distinct author/reviewer checks,
  response and prompt logging, cache resumption, and explicit failure accounting.
- Paired analysis, per-category counts, token/latency accounting, and blinded
  intermediate-state audit generation.
- Configurable generation caps and model/tokenizer revision pinning in the
  shared vLLM adapter; existing default answer cap remains 64.
- Experiment specification, annotation rubric, command-line workflow, and
  optional Slurm launcher. Project notes now summarize this work in Section 25.

## Verified locally

| Check | Result |
|---|---|
| Targeted new tests plus existing consistency tests | 33 passed |
| Python compilation / Slurm shell syntax | Passed |
| Frozen candidate selection | 60 questions: 12 dev + 48 eval |
| Category balance | Dev 4 each, eval 16 each, across Cam-Cam/Cam-Obj/Cam-Reg |
| Exact-image grouping | 60 distinct connected groups; no shared images between selected items |
| Full mock evaluation | 384/384 records, eight conditions × 48 questions, all protocol statuses ok |
| Mock calls | 480 unique calls; shared prefixes/final inputs are cached |
| Blinded intermediate-state audit | 192 state records prepared; zero completed human labels |
| Human state templates | 60 drafts; zero fabricated authors/reviewers |
| Calibration | Six generated map-reading fixtures; mock transport exercised |
| Provenance | Dataset, code fingerprint, and exported schema match the run |

Visual inspection checked a rotated-camera fixture and a real-image empty-state
template. A camera-label overlap when viewpoints coincide was fixed. These AI
software/visual checks do not count as the requested human annotation or actual
Qwen map-reading validation.

## Open the prepared artifacts

- [Blinded selection and annotation packet](artifacts/pilot/index.html)
- [Frozen selection manifest](protocol/selection.json)
- [Synthetic pipeline report](runs/mock-eval/report.md)
- [Synthetic run's blinded audit packet](runs/mock-eval/audit/index.html)
- [Rotated-camera calibration image](artifacts/calibration/case_5.png)

The mock report's numerical accuracies are fixtures for testing aggregation.
They provide no evidence for or against visual reasoning. Do not reuse them as
project findings. Empty human templates in that mock run are not oracle states.

## API pilot update — 2026-10-24

The user chose GPT-4o via the CMU LiteLLM gateway because its model list did not
include Qwen. The API adapter supports the existing `.env` key name, per-call
budgets, usage/latency metadata, failure logging, and no hidden retries. Tests:
37 passed. This is a distinct GPT-4o pilot; it does not establish Qwen capability.

The camera-camera subset is frozen at 4 development and 16 evaluation questions.
Original labels and the original 60-question packet remain intact. Human state
annotation is pending and is unnecessary for `raw` and `raw-b` stages.

Calibration: 4/6 synthetic diagram answers correct. Development is complete:
16/16 condition records, 13 successful and 3 revision failures from two invalid
states containing an extra `$schema` property. All 23 API calls succeeded.
The evaluation run is complete: 64/64 condition records, 85 successful API calls.
Raw-image accuracy is 3/16; each Stage B condition is 1/16, with failed states
retained in the denominator. The report and a 37-state blinded audit packet are
saved in `runs/gpt4o-eval-20261024`. Human audits and Stage A remain pending.
See `protocol/API_PILOT.md` for scope, settings, and run paths. The earlier
no-external-calls statement below describes the original implementation only.

## Original required next experimental steps

1. Human-review the selected items and freeze eligibility decisions using the
   rubric. Selection is frozen; the visually reviewed evaluation manifest is
   intentionally not yet finalized.
2. For Stage A, complete state construction and a distinct person's review.
3. Run calibration and development on the team's CUDA/vLLM GPU host, then
   freeze prompts, model commit, and inference settings before evaluation.
4. Run the evaluation conditions, independently audit intermediate states,
   and generate the real paired-results report.

The local environment is macOS arm64 with no usable CUDA GPU and no vLLM
installation. No model weights were downloaded, no external model calls were
made, and no existing language-analysis annotations were changed.
