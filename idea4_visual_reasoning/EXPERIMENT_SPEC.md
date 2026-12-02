# Experiment specification: visual intermediate reasoning

Protocol version 1.0. Prepared 2026-10-23. This is a small exploratory pilot on
the existing public MMSI-Bench artifact, not a new untouched test benchmark.

## Question and hypotheses

Visual intermediate reasoning constructs or revises a spatially meaningful
visual state, inspects its rendering, and uses that feedback in later inference.
The working space is external and explicit; no model training is required.

- **Primary:** a human-checked state rendered visually improves accuracy over
  the same textual state plus an unannotated canvas.
- **Secondary:** a model-generated workspace with visual feedback improves
  accuracy over the same bounded process with textual feedback.
- **Mechanism probe:** hiding the final rendering while holding the generated
  state fixed changes accuracy, indicating an incremental contribution from
  the rendered intermediate.

Source motivation: [project Idea 4](<../../Agentic Project Notes/README.md>),
[Visual Sketchpad](https://arxiv.org/abs/2406.09403),
[ViLaSR](https://arxiv.org/abs/2506.09965), and
[How and What to Imagine?](https://arxiv.org/abs/2605.27310).
These precedents establish relevant methods, not an expected gain for this pilot.

## Inputs and selection

Pin Parquet SHA-256 `72a9c94699ca88f3eba79f330ab28965ee537bccd7cbf563265982a6ff8b74b4`.
Use the existing seed-0 explore/confirm split. Target four development and
sixteen evaluation examples per category: Cam-Cam, Cam-Obj, Cam-Reg.

The automatic screen requires two images and a directional question; it excludes
vertical/axis rotations, metric/comparison questions, routes, and explicit
dynamic-scene cues. Exact patterns are frozen in `selection.json`. This screen
is only a candidate filter, not a claim that visual semantics are verified.

Choose evaluation candidates first, then development, with a seeded shuffle
within category. Select at most one example per connected shared-image group,
using SHA-256 of EXIF-normalized RGB pixels. This is stronger than just blocking
directly shared images across the two partitions, but cannot establish absence
of same-scene overlap among different images. No question is selected according
to model correctness or gold rationale. Record shortfalls without backfilling
after outcomes are known.

Human reviewers inspect all selected views/stems for static-scene horizontal
position/orientation eligibility. Freeze include/exclude decisions before any
real model inference. Excluded questions are not replaced. Prompt development
uses only the development partition; benchmark exposure predates this study.

## State and renderer

Root fields are `version`, `reference_frame`, `query_frame`, `entities`,
`cameras`, `correspondences`, and `notes`; extra fields are rejected. Each entity
has a stable ID, observations, a nullable schematic position, evidence references,
and supported/tentative/unknown status. Observation IDs are unique. Each
observation uses either one point or one bounding box. Identity across views
requires an explicit cross-view correspondence.

- Image coordinates: normalized [0,1], x right/y down, after EXIF orientation.
- Schematic coordinates: [-1,1], x right/y forward relative to Image 1.
- Image 1 camera fixes [0,0], heading 0; positive headings turn clockwise.
- Camera 2 positions/headings remain null unless justified by input evidence.
- Positions are qualitative. Numbers do not imply metric calibration or 3D truth.
- Max eight entities, sixteen correspondence links. Preserve useful bridge
  landmarks; do not prune solely by literal entity names in the question.

The Pillow renderer places original views into fixed panels without warping,
overlays points/boxes/links, and draws supplied camera/landmark positions. It
does no pose estimation, geometry completion, coordinate solving, or answer
selection. Tentative links are dashed; unknown geometry is listed explicitly.
Neutral and annotated boards have identical dimensions and original-view pixels.
The neutral board has no variable state annotations. All state facts, including
those not visible in the diagram, remain in the same textual record in both
primary conditions. Overflowing legends refer readers to that record.

## Conditions and inference

Qwen2.5-VL-7B-Instruct, immutable model commit resolved at initialization,
vLLM, greedy decoding, seed 0, no weight updates. Original-image long side 768;
canvas 1280×1040. Actual model-side token counts are logged; fixed pixel sizes
do not assert equal costs across fundamentally different conditions.

Stage A runs five one-call conditions on each item:

| Name | Inputs beyond question and choices |
|---|---|
| `a_blind` | None |
| `a_raw` | Original images |
| `a_text_state` | Original images + reviewed textual state |
| `a_packaging` | Same as text-state + neutral board |
| `a_visual` | Same as text-state + annotated board |

The primary pair is `a_visual` minus `a_packaging`. State authors and reviewers
never receive choices, gold answers, reference rationales, or model outcomes.
Human-inferred geometry is assistance; this stage tests state usability.

Stage B generates one initial state from the original images and stem. Fork
that exact state into two branches. Each gets one revision call and one final
answer call. The visual branch sees annotated boards; the textual branch sees
neutral boards. Both see their state as identical-format structured text.
Choices appear only at final solving. Initial state is shared, not regenerated.
Revision may legitimately diverge across branches; this is the effect being tested.

`b_visual_withheld` uses the visual branch's revised state and exactly the same
final text prompt as `b_visual_feedback`, replacing only the final board with
its neutral equivalent. The revision itself still had visual feedback. This
probe tests final-stage rendering use, not removal of the entire visual history.

Call limits: two state steps at 2,048 output tokens each and one final answer at
64. Withholding adds a diagnostic final call. Both Stage B methods have equal
maximum call/token budgets, but measured costs may differ. Timeouts default to
180 seconds per call and 600 seconds for model startup; no automatic retries.

Parse errors, truncation, render errors, and unavailable workers are explicit
statuses. Invalid state construction terminates that path; predictions stay null
and score incorrect. Unknown geometry is valid, not a parse failure. Existing
official answer-extraction order is reused and failures are counted.

## Measurements and interpretation

Primary metric: exact A-D accuracy and paired difference. Report 95% paired
bootstrap intervals with 2,000 shared-image-group resamples, seed 0. Report
corrected/newly introduced errors and per-category sample sizes. Secondary
McNemar exact tests apply only when selected image groups are independent;
secondary tests are unadjusted and exploratory.

Preserve the full planned denominator. Missing records are explicitly shown and
prevent completed-run interpretation. Log state coverage, failures, token usage,
and latency; unavailable token measurements are null. Per-method costs include
shared prefixes, while unique physical-call count measures the actual combined
run. Never sum method costs as though shared calls were executed repeatedly.

Independent state audits mark grounding, correspondence, reference-frame, and
schematic errors separately as yes/no/unknown/not_applicable. Report assessed
denominators and unresolved states. These are state-level error rates, not
entity recall or calibrated geometry accuracy. Review hashes prevent stale labels.

Human-state gains with model-state failure motivate better construction. Equal
text/visual gains support structured evidence but do not establish an extra
rendering benefit. A positive Stage B paired result supports this external
reasoning loop for this model and subset. Intervals spanning meaningful gains
and losses are inconclusive. Neither correct answers nor corrupted-diagram
sensitivity alone proves faithful visual reasoning.

## Acceptance and remaining experimental gates

Automated checks cover reference IDs, uncertain/unknown geometry, rendering,
text-evidence equivalence, label separation, paired branching, withholding,
timeouts, truncation, immutable reviews, resumption, and full-denominator scoring.
Six synthetic map-reading cases exercise identity markers and camera headings;
their correctness is defined by simple explicit coordinates. Human inspection
and actual Qwen responses remain separate from software verification.

Real evaluation requires completed human eligibility screening. Stage A also
requires two-person state annotation. A CUDA/vLLM host is required for actual
Qwen inference. Mock outputs are visibly synthetic and support no research claim.
