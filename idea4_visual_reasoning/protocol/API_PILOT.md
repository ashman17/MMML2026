# GPT-4o API pilot — 2026-10-24

The user selected `gpt-4o` after the CMU gateway model listing did not contain
Qwen2.5-VL-7B. This experiment tests GPT-4o; it does not answer the original
model-specific Qwen hypothesis. Provider-managed model aliases cannot establish
immutable weight identity. Response model IDs and system fingerprints are logged.

## Scope amendment before inference

Use only Cam-Cam questions from the original selection to reduce human review
workload: four development questions and sixteen evaluation questions. Preserve
the original packet and all its labels. Other categories are deferred, not judged
ineligible. The child selection records the parent hash and deferred IDs.

Frozen manifest SHA256:
`4d11a1572f22376f26379ca1744e115dd1160d257731e63e80884eda01111531`.

Packet: `artifacts/camera-camera`. Human labels are preserved verbatim; no new
independent visual eligibility review is claimed. Item 805 remains included
despite reviewer uncertainty about cross-view correspondence. Unknown geometry
is allowed and difficulty is not an exclusion criterion.

## Execution

Run synthetic diagram calibration and development first. The requested conditions
are `a_raw`, `b_text_feedback`, `b_visual_feedback`, `b_visual_withheld`.
The matched Stage B comparison is visual versus textual feedback. Comparing
either loop with raw images uses unequal call budgets and cannot isolate visual
feedback by itself.

Use temperature 0, seed 0, 2048 state tokens, 64 answer tokens, original-image
maximum side 768 pixels, and a 1280 x 1040 workspace. The API adapter does not
silently drop unsupported parameters or retry requests. Record API failures in
the denominator. Preserve runs when development reveals needed changes, then
freeze final settings before evaluation.

Credentials load from `.env` without copying them into outputs. Construction
prompts contain stems and images, but no choices or gold. Only analysis loads
gold. Human authors should use the blinded packet, not the run output folders.
Human-authored states and second reviews remain pending for Stage A.

## Initial calibration

GPT-4o answered 4/6 synthetic diagram questions correctly, with no request
failures. These checks establish basic input compatibility but not reliable
diagram reading. Retain this limitation when interpreting scene results.
The initial result is stored under the legacy filename
`artifacts/calibration/qwen_results.json`; its backend metadata identifies
GPT-4o, not Qwen.

## Development decision

Retain the original prompts, schema, renderer, and token budgets for evaluation.
The development text branch on item 813 emitted an extra `$schema` property;
the strict validator rejects this and logs `revision_failed`. Do not remove the
property post hoc or retry the state. This is a model output-format failure,
not evidence that the API transport is broken. No development correctness
results were used to select settings. Item 916's visual revision also emitted
`$schema`, affecting both its visual-feedback and render-withholding records.
Final development totals: 16 condition records, 13 successful and 3 revision
failures; 23 physical API calls, all transport-successful; 68,065 input tokens
and 9,165 output tokens. All four raw-image baselines completed successfully.

The fixed-setting evaluation run was launched in
`runs/gpt4o-eval-20261024` on the sixteen evaluation questions. Launch is not
completion; inspect the run's records and process status before reporting results.

## Evaluation completion — 2026-10-24

Completed all 64 condition records across 16 questions. All 85 physical API
calls succeeded. Raw-image accuracy is 3/16; each Stage B condition is 1/16.
Failures remain in denominators: text feedback has 5 failed records, visual
feedback and render withholding have 4 each. These arise from extra `$schema`
properties and violation of the Image 1 origin/forward convention, not transport
errors. There are 37 saved states available for independent audit; none has
yet been reviewed by a human.

Visual versus text feedback has identical per-item correctness on this sample.
The resulting zero-width empirical bootstrap interval must not be interpreted
as proof of population equivalence. The visual loop versus raw comparison is
-12.5 percentage points, with a paired bootstrap interval of -37.5 to +12.5.
This small pilot does not establish a visual benefit or rule one out. Stage A
and independent state audits remain necessary to separate representation quality
from model construction failures.
