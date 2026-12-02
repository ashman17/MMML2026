# Qwen + VGGT grounding pilot

Run from the MMML2026 checkout. Local commands use the existing
`11777-project` Conda environment. The pinned MMSI-Bench Parquet is
`data/MMSI_Bench.parquet`. The pilot uses the existing world-state backend,
request cache, answer parser, and graph serializers, and the visual workspace
renderer. It uses one process per run directory and one exporter per geometry
cache directory. Different runs can share a request cache.

## 1. Screen the items

```sh
PILOT=runs/idea4_fused_grounding
conda run -n 11777-project python -m idea4_fused_grounding prepare --out "$PILOT/screening"
```

If the screening packet already exists, start with its `screen.html`. Copy
`screening.template.json` to `screening.review.json`, enter your name and mark
each candidate `include: true` or `include: false`. Give an exclusion reason
for each rejected item. Review only the images and stems in the packet.
Include static horizontal position questions that name a camera frame and,
for camera–object questions, one object to localize. Keep a visible object
even if VGGT might later abstain. Exclude motion, compass, metric, object-frame,
and object-identification questions.

```sh
conda run -n 11777-project python -m idea4_fused_grounding prepare \
  --out "$PILOT/screening" --screen "$PILOT/screening/screening.review.json"
SELECTION="$PILOT/screening/selection.json"
```

The selection takes up to six development and twelve evaluation items per
category. It uses the pinned explore/confirm metadata and prevents exact-image
group overlap. It records shortfalls and earlier evaluation overlap.

## 2. Export geometry on PSC

Copy the checkout, pinned dataset, and reviewed selection to PSC. In a CUDA
environment with the usual project dependencies, install the dependencies of
a checked-out [VGGT source revision](https://github.com/facebookresearch/vggt).
Use a full [VGGT-1B weights revision](https://huggingface.co/facebook/VGGT-1B/commits/main).
Set the following variables on PSC before submission.

```sh
export MMML_WORKDIR=/path/to/MMML2026
export FUSED_PYTHON=/path/to/vggt-env/bin/python
export FUSED_SELECTION=/path/to/selection.json
export FUSED_GEOMETRY=/path/to/geometry-cache
export VGGT_SOURCE=/path/to/vggt-checkout
export VGGT_REVISION=full_hugging_face_commit
sbatch -A "$ALLOCATION" idea4_fused_grounding/geometry.sbatch
```

`FUSED_PARTITION=dev` can limit the first export. Use the same GPU type,
environment, code, and weight revisions for the evaluation export. Copy the
geometry cache back if running the client locally. The export is resumable and
caches each ordered image pair separately. Each artifact includes the camera
matrices, depth and confidence arrays, and content rectangles for the padded
518 × 518 input. Depth unprojection uses the original object box after mapping
it through that content rectangle.

The initial geometric settings use the central 60% of the box, the upper
half of positive in-box confidence scores, and at least 16 samples. A direction
is emitted if the middle 50% of the sampled coordinates lies on one side of
a dead zone equal to 2% of the reference-view median depth. Both reprojection
directions must agree within 10% of target depth for at least 32 samples and
at least 10% of all source samples. These thresholds are pilot defaults.
Re-run development and the audit if any locked settings change.

## 3. Run and audit development

Start the existing [PSC vLLM server](../idea4_world_state/psc/README.md) with
`IDEA4_REQUESTED_REVISION=0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`.
Use its server manifest and the environment variable holding its API key.
Point `GEOMETRY` to the exported cache, and `QWEN3_MANIFEST` to the server
manifest. The default endpoint is `http://localhost:8000/v1`.

```sh
conda run --no-capture-output -n 11777-project python -m idea4_fused_grounding run \
  --selection "$SELECTION" --partition dev --geometry "$GEOMETRY" \
  --server-manifest "$QWEN3_MANIFEST" --out "$PILOT/dev" --cache "$PILOT/calls"
```

A transport error exits 75. Repeat with `--resume` and matching settings.
Run and call outputs never include benchmark labels. Audit `dev/audit.html`
and copy `dev/audit.template.json` to `dev/review.json`. Enter your name and
label each edge as `correct`, `wrong_frame`, `wrong_sign`, or
`unassessable`. On camera–object items independently record `reference_camera`
as `cam1`, `cam2`, or `unknown`. Enter a reviewer-drawn box in the source
image's own coordinates normalized to 0–1000, or give an
`oracle_unavailable_reason`. The oracle box uses the same shape as the
grounder response, for example

```json
{"label":"chair","source_image":"image_1","bbox_2d":[100,200,450,800],"query_camera":"cam2"}
```

Prepare a server manifest for Qwen2.5-VL-7B-Instruct using the same serving
workflow with `IDEA4_MODEL_ID=Qwen/Qwen2.5-VL-7B-Instruct`, a pinned
`IDEA4_REQUESTED_REVISION`, and `IDEA4_SERVED_MODEL=qwen2.5-vl-7b`. Set
`QWEN25_MANIFEST` to that manifest. Freeze locks the evaluated model and
tokenizer identities and runs the same geometry with the oracle boxes. It
requires terminal records, at least half of each category with a reviewed
correct relation, and no reviewed wrong frame or sign.

```sh
conda run -n 11777-project python -m idea4_fused_grounding freeze \
  --selection "$SELECTION" --dev-run "$PILOT/dev" --audit "$PILOT/dev/review.json" \
  --geometry "$GEOMETRY" --qwen25-manifest "$QWEN25_MANIFEST" --out "$PILOT/protocol.json"
```

## 4. Run evaluation and score

Serve the models in separate sessions and point each command at its active
endpoint and manifest. Qwen2.5 reuses the completed Qwen3 evidence and makes
only the three answer calls. These conditions replay the prior method on the
new paired sample with the pilot's common final-answer prompt.

```sh
conda run --no-capture-output -n 11777-project python -m idea4_fused_grounding run \
  --selection "$SELECTION" --partition eval --geometry "$GEOMETRY" \
  --protocol "$PILOT/protocol.json" --server-manifest "$QWEN3_MANIFEST" \
  --out "$PILOT/eval" --cache "$PILOT/calls"

conda run --no-capture-output -n 11777-project python -m idea4_fused_grounding run \
  --selection "$SELECTION" --partition eval --family qwen25 --evidence-run "$PILOT/eval" \
  --protocol "$PILOT/protocol.json" --server-manifest "$QWEN25_MANIFEST" \
  --out "$PILOT/eval-qwen25" --cache "$PILOT/calls"

conda run -n 11777-project python -m idea4_fused_grounding analyze \
  --selection "$SELECTION" --run "$PILOT/eval" --qwen25-run "$PILOT/eval-qwen25" \
  --audit "$PILOT/eval/review.json" --out "$PILOT/analysis"
```

Review the evaluation audit using the same rubric before adding
`--audit`. Omit that flag to score while audit labels are pending. The main
comparison is Fused Graph versus 2D-localized Graph + pose hints on
camera–object items. See `summary.json` and `outcomes.csv` for paired
differences, corrections, introduced errors, coverage, abstentions, audit
scores, and call costs. Latency sums describe recorded requests, while VGGT
inference time is reported separately.

The test suite covers geometry, evidence equivalence, cache identity, and a
synthetic end-to-end run including an interrupted request, the freeze gate,
Qwen2.5 evidence reuse, and scoring.

```sh
conda run -n 11777-project python -m pytest -q idea4_fused_grounding/tests
```
