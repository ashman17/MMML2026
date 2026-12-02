# Language-conditioned reference-frame reader

The experiment asks whether changing the reference-frame phrase changes the answer appropriately for the same two views and named target. The unit of analysis is a scene. Idea 5 supplies the precedent for named-object image positions and a coordinate oracle. Idea 6 supplies the relative-pose convention and motivates testing object and camera channels separately. No former project predictions or benchmark examples enter this pilot.

## Result and transfer decision

**Hold reader transfer.** Frozen Qwen returned the same answer to both wordings on every disagreement pair when given verified object tracks and relative pose. Supplying horizontal positions in the two reference frames recovered three of four genuinely opposite-direction cases. All eight stationary-target cases still failed. Both Modal jobs completed and all 240 model answers parsed.

| Reader input | Disagreement paired /12 | Agreement paired /12 | Both moving, opposite directions /4 | All paired /24 |
|---|---:|---:|---:|---:|
| Deterministic geometry | 12 | 12 | 4 | 24 |
| Qwen with images | 1 | 6 | 1 | 7 |
| Images + object coordinates | 0 | 8 | 0 | 8 |
| Images + relative camera pose | 0 | 5 | 0 | 5 |
| Images + both channels | 0 | 7 | 0 | 7 |
| Conditional structured interface | 3 | 12 | 3 | 15 |

The raw both-channel reader answered the image question correctly on 9/12 disagreement pairs and the scene question on 2/12. Its paired score was 0/12 (95% Wilson interval 0–24%). With the structured interface the model got 11/12 image questions and 4/12 scene questions correct, and 3/12 pairs correct (9–53%). Five agreement pairs and three disagreement pairs switched from paired-wrong to paired-correct; none switched the other way.

The red bowl in `movi-e-711` illustrates a successful switch. Qwen answered left/left with raw evidence. With frame-specific positions it answered right in the images and left in the scene, matching the simulator. The black sneaker in `movi-e-812` illustrates the unresolved error. Both interfaces answered left/left. Its image shift is −0.084 widths and its scene shift is −0.000026 units, well inside the 0.05 stationary band. Across the eight stationary targets, structured Qwen got all eight image directions correct and repeated the image answer for every scene question. It never emitted “still” in this condition. These observations leave both an image-direction shortcut and failure to apply the stationary threshold plausible.

The structured reader clears the agreement and opposite-direction requirements but misses the 10/12 disagreement requirement. The evidence schema and deterministic readout are available for the grounder's independent error analysis. This pilot provides no qualifying Qwen reader for transfer. All cases are simulated, and “still” occurs only in the scene frame. An independent external test with image-still cases would be needed to assess symmetric three-class selection.

The frozen run took 108 seconds from app creation to stop, including the initial image build, with 22.9 seconds inside the inference loop. The conditional run took 39 seconds, including 6.2 seconds in the inference loop. At the published rates for one L40S, two CPU cores and 16 GiB of memory, charging those resources for the full combined 147 seconds gives an estimated **$0.09** before incidental charges. Actual invoiced cost was not retrieved. [Frozen run](https://modal.com/apps/zhengfel/main/ap-EK1uUJqYBhSRYx9RqDM7xa) · [Conditional run](https://modal.com/apps/zhengfel/main/ap-yEpugI0pW8kQz4xPKKmlXp) · [Modal pricing](https://modal.com/pricing)

The saved summaries were independently rescored from the recorded prompts' raw answers. A clean CPU rebuild matched the manifest hash `9e7e2b30c65fa2fd242f0b9cbd6d5397b192424dcd11e1fc03cbb72fa02f7d54` and all 48 RGB files byte-for-byte. [Geometric readout](results/geometry.json) · [Four frozen arms](results/frozen_summary.json) · [Conditional interface](results/structured_summary.json)

## Design fixed before inference

The shared pilot contains 24 unique scene IDs. Eight stationary targets seen by a moving camera supply disagreements. Eight targets seen by a fixed camera supply agreements. Within the eight both-moving cases, four agree and four disagree, with both signs represented equally in each cell. These counts give at least two independent scenes per sign in the smallest both-moving cell. This is a decision pilot for large failures, with wide sampling uncertainty. The stratified sample emphasizes visible motion and does not estimate natural prevalence. [Shared data contract](../idea7_ref_frame_pilot/README.md)

Each query has a fresh context with the same two RGB frames in their original order, the same target phrase, and the same response vocabulary. Only “across the two images” versus “in the fixed scene” varies within a condition. Cases, conditions and questions are shuffled with seed 777. Each condition uses both images. The object channel contains normalized (u,v) and per-view *local* 3D coordinates. The camera channel contains a relative rotation and translation in matching units. A model never receives the source ID, gold answers, regime, visible-mask checks, or its other answer. IDs are used only for local scoring. GPU inference uses a pair index for batching the input assets, which does not appear in the prompt.

The main shortcut is to copy apparent motion for both questions or infer a stationary scene target from camera motion alone. Agreement and camera-only results can reward either shortcut. Both-moving opposite-direction pairs require the answers to switch and the scene answer to be nonzero. The images-only arm controls for visual solvability. Single-channel arms measure what each intervention adds. A further confound is matrix arithmetic. The conditional interface below isolates selection after a known transform. Repeated asset identities, small objects and the low source resolution limit generalization to other imagery.

The primary outcome is both answers exactly correct on one pair, separately for disagreement and agreement. Invalid output counts as incorrect. Case folding, outer whitespace and trailing periods are normalized. Reports also retain per-frame correctness, invalid counts, same-answer rates and regime breakdowns. Wilson intervals describe pilot-scale uncertainty under an independent-scene binomial approximation.

1. Require 24/24 complete deterministic pairs, schema validation, distinct scenes, correct image hashes, and source-track/mask checks. Repair a failed evidence check before interpretation.
2. Use one frozen `Qwen/Qwen3-VL-8B-Instruct` checkpoint, revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, greedy decoding, at most eight new tokens per query. Resample each 128×128 frame to 384×384 using bicubic interpolation consistently in every arm. Four arms × two questions × 24 scenes gives 192 outputs.
3. Hand off the raw both-evidence interface for external predicted-evidence transfer testing if it reaches at least 10/12 paired in **each** stratum and 3/4 on the opposite-direction subset. Report the images-only comparison even when it also passes. A pass need not imply a benefit over images alone.
4. On failure of this gate with a perfect deterministic reader, test one prespecified structured interface on the same images (48 queries). Supply the two horizontal positions in image space and the two in fixed scene space, all continuous, without labels or deltas. Compute these from the identical evidence in an answer-blind transform. This minimal adaptation keeps Qwen frozen and uses zero learned parameters and zero demonstration cases. It moves the pose transformation out of Qwen. Apply the same absolute gate. A pass permits testing this specific interface with the grounder's predicted evidence. A failure leaves reader transfer unqualified. This conditional comparison on the same pilot needs independent confirmation.

## Run

Use the project Conda environment. From this directory:

```sh
conda run -n 11777-project python reader.py
conda run -n 11777-project python -m modal run modal_eval.py
# Only after the frozen both-evidence gate fails
conda run -n 11777-project python -m modal run modal_eval.py --structured
```

The local CPU run writes the deterministic report. Each GPU run saves all raw answers with their prompts and a summary tied to the shared manifest's SHA-256 in `results/`. The four arms run in one L40S container. The existing model cache is mounted read-only. Budget estimate before inference was 10–30 minutes and about $0.40–$1.25 for the frozen run, and 5–15 minutes for a conditional structured pass. Each invocation has a 45-minute function timeout, approximately $1.63 for the requested GPU, CPU and 16 GiB RAM if all run the full interval, before incidental charges. [Modal resource prices](https://modal.com/pricing)

## Reproduce the data on CPU

Required local packages are NumPy, SciPy, Pillow, requests, protobuf (with GetMessageClass) and jsonschema. Run the following with the project environment active. Use an empty cache and output directory for a clean rebuild. The source TFRecords contain many unused layers. The extractor streams one shard at a time and retains RGB, segmentation and source annotations for candidate scenes.

```sh
python fetch_movi.py /tmp/idea7-movi d 0 1
python fetch_movi.py /tmp/idea7-movi e 0 4
python build_pairs.py /tmp/idea7-movi --out /tmp/idea7-pilot-rebuild
```

The builder searches seven frame indices, enforces visibility and motion margins, then maximizes its prespecified visibility/displacement score under the design quotas and unique-video constraint. Curated asset aliases are in `target_names.json`. Sample selection and naming preceded model inference. The shared annotations and image bytes are frozen for use by the parallel grounder.
