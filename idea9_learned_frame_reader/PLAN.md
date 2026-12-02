# Idea 9 (Track 2): Learned multimodal frame reader via external LoRA — audit + draft pre-registration

Status: **draft, 2026-11-30. No GPU spent.** Nothing below runs on Modal until the user approves (budget cap $18).
MMSI-Bench (`data/MMSI_Bench.parquet`, `data/*`) is not read by anything in this folder. Earlier `idea5_*`–`idea9_*` and `checkpoint_idea2/` folders are read-only.

## 0. Questions

- **Q1 (internalized routing + deadband).** Given *unclamped* predicted evidence for both frames and a free-form question, does a LoRA-adapted Qwen3-VL-8B match the symbolic route+clamp readout without a hard-coded clamp?
- **Q2 (visual–geometric fusion).** Given images plus noisy and sometimes wrong predicted evidence, does the adapted reader beat **the best blind readout trained on the same data** by using the images to override bad evidence?

## 1. Audit of cached external data (`audit/audit_scenes.py` → `audit/scene_audit.json`)

Scene keys: MOVi = (variant, split, `metadata/video_name`), which is shared between the 128 and 256 renders. Hypersim = scene name. ARKit = (fold, scene).

| Cohort | Records | Scenes | Source split | Saved predicted evidence |
|---|---:|---:|---|---|
| idea7 discovery pilot | 24 | 24 | MOVi **test**, 128 | grounder v2/v2b (idea7_ref_frame_grounder/predictions) |
| idea7 `eval_24` | 24 | 24 | MOVi **test**, 128 | v2, v2b, no-flow, raw-pose (`eval_24/results/eval24_*.jsonl`) |
| idea7 audit fresh 48 | 48 | 48 | MOVi **test**, 128 | v2, v2b, no-flow, raw-pose (`predictions/batch-*.json`) |
| idea8 VMB holdout 48 | 48 | 48 | MOVi **test**, 128 | `runs/holdout/*` (contains v2 baseline + focal variants; verify at build) |
| idea9 Phase B 96 | 96 | 96 | MOVi **test**, 256 (box-downsampled 128 inputs too) | `phaseB/runs/r128`, `r256` |
| Hypersim pilot calib / test | 22 / 26 | 15 / 17 | Hypersim | round-1 + round-4 recall dev evidence |
| Hypersim cohort_v2 | 31 | 18 | Hypersim | round-2b + round-4 recall dev evidence |
| Hypersim cohort_v3 (Idea 9 Stage A) | 25 | 18 | Hypersim | locked recall config (`idea9_two_obj_transfer/results/idea9_recall_full_cohort_v3_*`) |
| ARKitScenes cohort_b (Stage B, real capture) | 16 | 12 | ARKit Validation | locked recall config |
| RE10K Phase C static pairs (real) | 150 | — | RE10K | VGGT K/pose/depth (`phaseC/phaseC_full.json`) |

**Findings**
1. **All five MOVi cohorts are mutually disjoint, and all come from the MOVi `test` split.** The raw caches overlap only with their own cohort. MOVi publishes `train` (1,024 shards, about 82 GB per variant) and `validation` (16 shards) for both D and E. **Train on `train`, select models on `validation`, and every MOVi evaluation scene is disjoint by construction.** A belt-and-braces check also hashes (asset list, initial positions) across splits before training.
2. **The Hypersim cohorts share scenes.** cohort_v3 shares 12 of its 18 scenes with cohort_v2 and 4 with the pilot calibration split. Hypersim must therefore be split **by scene**. Of the 79 idea8 dev items, **43 (32 cross-view)** lie outside cohort_v3's scenes and are reusable for training. **131 of the 176 `cam_00` Hypersim scenes have never been used by any cohort.**
3. **Excluded from everything in this track:** `idea9_two_obj_transfer/results/*stageC*` and `stageC/` (MMSI-derived), `idea6_geoground_vggt/outputs/mmsi_*`, and `data/`.
4. **Natural wrong-instance errors are rare in the held-out MOVi evidence.** `eval_24` has zero swaps; fresh 48 has 2 large endpoint errors (D-286, E-118). Most natural MOVi errors are scene-frame shrinkage (median ratio 0.53) and sign errors. Those are hard to correct visually from two 128-px frames. This shapes the design (§3).

## 2. Data splits (frozen before any training item is generated)

| Role | MOVi | Hypersim / real |
|---|---|---|
| **Train** | ~900 scenes from MOVi-D/E `train` (one target per scene, image + scene question each) | 43 reusable dev items (real recall evidence) + ~150 new items (real **baseline-extractor** evidence) + GT-perturbed augmentation, all from scenes in neither held-out set |
| **Dev / model selection** | ~150 scenes from MOVi `validation` | 10% of training Hypersim **scenes** |
| **Held-out (primary)** | `eval_24` + fresh 48 + holdout 48 + Phase B 96 @128 = **216 pairs / 432 answers** | cohort_v3 (25) + **fresh Hypersim test** (~40 items from 40 reserved never-used scenes; evidence from both the locked recall config and the baseline extractor) |
| **OOD (secondary)** | unseen deadband values; blind-written paraphrases | ARKit cohort_b (16, real); RE10K Phase C 150 static (real, false-motion rate); SAT_test 46 real (retention, no evidence) |

The idea7 discovery pilot stays unused, because it served as idea7's development data.

## 3. Training mixture (~4.5k items; labels always from simulator or annotation truth)

1. **MOVi single-object, real v2 predictions (~1,800).** Run the unchanged idea7 grounder v2 on train-split scenes (about 5 s per scene, measured on fresh 48). Balance the regimes T1–T4 and the left/right/still labels in both frames, and include natural 0.001–0.04 jitter. The evidence shows **both** frames' signed displacement unclamped, plus per-view 2D boxes in Qwen's native 0–1000 coordinates, so the claimed target is visually checkable. The prompt names no frame and states no threshold.
2. **Visually checkable corruptions (~450, 25% of MOVi).** A wrong-instance swap replaces the target's track with another instance's track from the same scene (realistic noise added). Image-frame Δu sign flips contradict the visible 2D motion. Labels stay the ground truth. Corruptions the images cannot reveal (scene-frame shrinkage) are left to occur naturally, not injected, so the model is not taught to distrust evidence it cannot check.
3. **Hypersim two-object (~1,700).** ~190 items carry real predicted evidence; it includes the baseline extractor's natural look-alike picks, a rich source of real wrong-instance errors. Fit a noise model on the real-prediction residuals (train scenes only). Augment GT evidence with it, and swap in real other instances (with their real masks, boxes and 3D positions) for wrong-instance cases. Frames: ego / cardinal / observer. **Cardinal premises vary in direction and include facing statements**, the lesson of the Stage C failure (where the frame always assumed "due north").
4. **SAT QA-only regularizer (~500).** SAT train camera- and object-motion QA with no evidence, to retain general skills. Idea 6's bootstrapped SAT pairs are *not* used: their labels came from predictions, which would leak grounder errors into the targets.
5. **Modality dropout:** 15% of evidence items have the images removed (so the no-image test is in distribution) and 10% have the evidence removed.
6. **Wording:** 12 train templates plus a deterministic paraphrase grammar. Evaluation wordings are written by a separate blind agent and checked by hand, as in Idea 8 router v2.

LoRA: r = 16, α = 32, all attention and MLP projections (the Act 8 recipe), lr 5e-5, 2 epochs. Images at max side 448. One seed, plus a second only if the primary passes (§6).

## 4. Arms (all scored on the identical held-out items)

| Arm | Inputs | Role |
|---|---|---|
| (a) frozen Qwen3-VL-8B | images + question | floor |
| (b) frozen Qwen | images + unclamped evidence | Q1 reference (idea7 collapse: 11/24) |
| (c) frozen Qwen + symbolic route + clamp (canonical 0.02 / 0.05) | images + clamped evidence | user's deterministic upper bound on following the evidence |
| **(c′) tuned blind readout** | evidence only | **added:** thresholds plus a logistic regression on the evidence features, fit on *the same training data*. The strongest non-visual competitor. |
| **(d) learned LoRA** | images + unclamped evidence | the method |
| (d-noimg) | same LoRA, images withheld | in-distribution via dropout |
| (d-swap) | same LoRA, images from a different held-out scene with the same label | does it look at the images at all? |
| (e) text-only LoRA | identical data and hyperparameters, never sees images | cleanest learned-text-heuristic control |
| prior | majority label per (domain, frame, template) | dataset-prior bound |

## 5. Main confound and its control

**Confound: learned calibration of the grounder, mistaken for multimodal verification.** The LoRA is trained on *predicted* evidence with *true* labels. It can learn the grounder's systematic biases from the numbers alone: 0.53× scene shrinkage implies an effective scene deadband of about 0.02–0.03, and a static camera implies scene = image. That alone would beat (c), whose threshold is fixed at 0.05, with no vision involved. This is the "Python does the reasoning" critique reversed: a three-parameter threshold refit would explain the gain. A second source is dataset priors (label marginals per template or domain).

**Control (pre-registered fusion criterion):** a gain counts as multimodal fusion only if (d) beats **all** of (c′), (e), (d-noimg) and (d-swap). Beating (c) alone shows learned calibration, which is still a reportable finding but a different claim. Override is scored separately:
- **Rescue rate:** on held-out items where (c′) is wrong, the fraction (d) gets right, compared with (d-swap) and (e).
- **Harm rate:** on items where (c′) is right, the fraction (d) gets wrong.
- **Natural vs. controlled errors:** the ecological test is natural errors (MOVi scene errors; Hypersim baseline-extractor look-alike picks on the fresh test). A controlled probe (50% wrong-instance swaps injected into held-out scenes) tests the mechanism only, because it reuses the training corruption family.

## 6. Draft gates (to be locked with code hashes before training)

- **G0 integrity:** zero scene overlap (re-run the audit plus a cross-split content hash); the training-label readout from GT evidence is 100%; nothing reads `data/`.
- **P1 (Q1):** on the 432 pooled MOVi answers, with blind paraphrases, (d) is non-inferior to (c) (lower bound of the paired difference ≥ −3 pp), including on the still subsets, and beats (b) (McNemar p < .05).
- **P2 (Q2 fusion):** on the pooled held-out answers (MOVi + Hypersim), (d) beats (c′), (e) and (d-swap), each with McNemar p < .05 under a Holm correction, with harm(d) ≤ harm(c′) + 3 pp. On the natural-error subset, rescue(d) > rescue(d-swap).
- **P3 (OOD, descriptive):** RE10K false-motion rate ≤ (c)'s 8–10%; ARKit ≥ (c); unseen deadband values and blind wording within 5 pp of in-distribution; SAT_test no more than 5 pp below frozen.
- A second-seed LoRA runs only if P1 or P2 passes. No MMSI run is proposed under this plan. Any MMSI step would be a separate request after P2 passes.

Power: if (c′) gets about 80% of the 432 answers, about 86 items are wrong. Rescuing 25 against 8 harms gives McNemar p ≈ .004, so the design detects net gains of roughly 4 pp or more at the answer level.

## 7. Cost estimate (Modal: L40S $1.95/h, A100-80GB $2.50/h)

| Step | GPU | Hours | $ |
|---|---|---:|---:|
| MOVi train + validation v2 predictions (~1,050 scenes; records fetched inside the container, about 8 MB each) | L40S | 1.6 | 3.1 |
| Hypersim train real predictions (~150 items, baseline extractor, ~0.55 min/item) | L40S | 1.4 | 2.7 |
| Fresh Hypersim test (~40 items; locked recall config ~1.6 min/item, plus baseline extractor) | L40S | 1.4 | 2.8 |
| LoRA (d): ~4.5k items × 2 epochs (Act 8 measured ~2.6 items/s) | A100-80GB | 1.0 | 2.5 |
| Text-only LoRA (e) | A100-80GB | 0.3 | 0.8 |
| Evaluation: ~800 questions × 9 arms | L40S | 0.6 | 1.2 |
| Smoke tests and retries (~15%) | — | — | 1.9 |
| **Core total** | | **~6.3** | **~15.0** |
| Optional second seed (only if P1 or P2 passes) | A100-80GB | 1.0 | 2.5 |

That is about $15 core, or $17.5 with the replicate, against an $18 cap. Dropping the fresh Hypersim test saves $2.8 but leaves only 25 Hypersim test items with few natural errors, which makes P2 on two-object data underpowered.

## 8. Order of work

1. CPU only: build the train/dev/test manifests, the cross-split content hash, the paraphrase grammar, the blind evaluation wordings and the (c′) fit; lock the hashes.
2. Smoke run (~$0.5): 20 MOVi train scenes through grounder v2, plus a 50-step LoRA and evaluation of 10 items.
3. Full prediction jobs → train (d) and (e) → one evaluation pass → score once.

## 9. Build log and deviations (made before any training or held-out inference)

**Approved 2026-11-30:** CPU build plus a ~$0.5 smoke run.

Frozen so far:
- `hypersim/scene_split.json` (sha256 `bd480638…`): held out are the 18 cohort_v3 scenes plus 40 fresh-test scenes. Train has 106 scenes and dev 12. 43 reusable Idea 8 items.
- `eval_wordings/blind_v1.json` (sha256 `f59c3eb0…`): 12 image and 12 scene questions plus 4 suffixes, written by a blind agent and reviewed by hand (`review_v1.json`). There are no exclusions and no overlap with the training templates.
- G0 cross-split check (`audit/g0_cross_split.py`): this passes on the smoke cache and is re-run on the full cache before training.

Deviations:
- **D1, automatic target names.** Hand-written names exist for only ~58 assets, all from test-split cohorts. Train and validation targets are named by frozen Qwen3-VL-8B from a boxed frame plus a crop of the GT mask (`movi/modal_names.py`), and the phrase is the grounder's query. Held-out cohorts keep their original names. This shifts the name style between train and test; it is reported and is part of the OOD story.
- **D2, thresholds stated in the prompt.** The prompt intro follows idea7 eval_24 and states the 0.02 / 0.05 deadbands for *every* arm, so (b) and (d) differ only in learning. 30% of training items state an alternative τ from {(0.01, 0.03), (0.03, 0.08), (0.04, 0.10)}, with labels recomputed from simulator truth. The unseen τ ∈ {(0.015, 0.065), (0.035, 0.12)} are reserved for the OOD probe. This replaces "the prompt states no threshold" in §3.1.
- **D3, GPU fallback.** idea9 functions request `["L40S", "A100-80GB"]`, because L40S capacity was unavailable during the smoke run. The frozen idea7 grounder stays on L40S.
- **D4, evidence channel.** The grounder saves mask-centroid points, not boxes. The checkable-target channel is therefore the tracked point per view on Qwen's 0–1000 grid, for train and held-out alike.

### Smoke run (2026-11-30) — plumbing only; not results

- **Full MOVi build (CPU):** 1,218 train and 188 validation scenes cached (1.4 GB). G0 passes on all of them: 0 wrong-split scenes, 0 frame-hash collisions, 0 content-hash collisions. Selection gives 900 train items (exactly 100 per image × scene cell; 473 moving camera) and 150 validation items (15–18 per cell).
- **Naming:** 20 assets in 40 s. The phrases describe appearance and are sometimes off ("brown wooden surfboard" for a plant saucer), which is expected under D1.
- **Grounder v2 on 20 train scenes:** 141 s of worker time including model load. v2 gets image 19/20 and scene 13/20 (v2b: scene 14/20), an error profile like fresh 48 (46/48, 29/48). The track sheet shows natural wrong-object picks (items 5 and 9), so real wrong-instance errors occur in training.
- **Reader:** 40 smoke items; 48 LoRA steps at **1.62 items/s**. Frozen and adapted predictions are identical on 10 items (5/10 correct, 10/10 parse). This is expected after 6 optimizer steps; the smoke checks plumbing only.
- **Bugs fixed:** the module path inside containers (pins now checked locally against idea7), and a stale volume view in warm `infer` containers (`data_vol.reload()`).
- **Spend:** about $0.4 (all smoke calls, including model loads).
- **Re-estimate:** training at 1.62 items/s puts the 9k-step LoRA at about 1.5 h (about $3.0 on L40S), against the $2.5 planned. The core total moves from about $15.0 to about $15.5.

### Full MOVi grounder job (2026-11-30, approved)

- **Validation (150):** v2 image 133/150, scene 97/150, false-still 42/98 movers. **Train (900):** image 817/900, scene 530/900, false-still 291/600 movers. Training is label-balanced (one third camera-follows or opposite cells), so its false-still rate is higher than fresh 48's 14/36.
- **Names:** 494 train assets give 422 distinct phrases. Generic phrases repeat ("white cardboard box" ×16), a natural source of look-alike errors.
- **GPU:** grounder worker 5,042 s, request 5,276 s, plus naming about 270 s. That is about **$3.0**, so cumulative spend is about **$3.4**.
- **Reader items:** train 1,800 items (sha256 `a8349f8e…`): 309 wrong-instance and 130 image-flip corruptions; 250 no-image and 192 no-evidence. Validation 300 items (sha256 `2edce87a…`). The symbolic readout equals the label on 1,086/1,608 train evidence items (corrupted items included).

### Hypersim builder (2026-11-30, CPU only)

- `hypersim/build_items.py` reuses idea8/idea9 verification unchanged on the existing candidate pools. `hypersim/run_extract.py` calls idea8's locked extractors after hash checks. `hypersim/convert.py` turns evidence into reader evidence, and **reproduces idea8's locked round-4 dev result exactly (51/57 cross-view, 68/79 overall)**.
- **Supply problem.** Under the cohort filters (view overlap ≥ 0.15 in both directions, every object ≥ 4,000 px), the remaining pools yield **train 49 items (19 cross-view), dev 3, fresh test 10 (3 cross-view; only 18 of the 40 reserved scenes have candidates)**. The overlap filter rejects 2,392 train candidates. Nearly all cross-view supply sits in the cohort_v3 scenes, which are held out. Real-evidence Hypersim training would therefore be about 92 items (49 new + 43 reusable), not about 190. The planned fresh Hypersim test cannot be built from cached data.
- **D5 (user decision, 2026-11-30): relax training, drop the fresh test.** Training items only use view overlap ≥ 0.05; labels are still simulator/annotation truth, and lower overlap only makes the predicted evidence noisier. The fresh Hypersim test is dropped, and its 40 never-used scenes join train (`hypersim/scene_split_v2.json`, sha256 prefix `baf7f524`). No model output had been seen for any of these scenes. The two-object held-out set is **cohort_v3 (25) + ARKit cohort_b (16)**. The two-object part of P2 stays secondary and underpowered. The core estimate drops by about $2.8.
- **Two-object held-out evidence is reused, not re-run.** idea9's saved locked-config evidence is converted with `hypersim/convert.py`, which reproduces Stage A cross-view 14/17 and Stage B 12/12 exactly. Held-out prompts use the questions the evidence was routed from: the blind k = 1 paraphrases for cohort_v3 (24/25 differ from canonical), and canonical wording for ARKit, as in Stage B. Symbolic arm (c): cohort_v3 19/25, ARKit 14/16.
- **Hypersim training variety** (`reader/build_hypersim.py --train`):
  - cardinal premises are rotated to a non-north direction in 50% of items, with every option rotated so the gold letter is unchanged;
  - 3 wordings per frame type;
  - 25% real look-alike swaps from each role's alternative candidates;
  - modality dropout;
  - K synthetic copies per item (GT positions and boxes plus noise, random gauge).

  The 43 reusable items give 172 rows at K = 3.
- **Relaxed train build:** 90 items (60 cross-view, 30 co-visible) from 47 scenes, sha256 `37a84e2c…`. Together with the 43 reusable items that is **133 real-evidence training items**. The 90 new items still need the locked pilot extractor (about 32 s/item, so about 50 L40S-min, about $1.6).
- **Budget re-estimate:** spent about $3.4. Remaining core: Hypersim extraction $1.6, LoRA (d) $3.0, text-only LoRA (e) $0.8, evaluation $1.2, retries $1.5, so about **$11.5 core**. The optional second seed adds $3.0, for about $14.5 in total.

### Ready to train (2026-12-01)

- **Hypersim extraction (approved):** 90 train items, 2,329 s request time; with the smoke, about $1.4. **Cumulative about $4.8.** Locked readout on these items: 63/90 overall, 43/60 cross-view, 9 abstentions.
- **Training mixture:** MOVi 1,800 + Hypersim 665 (133 real + 532 synthetic; synthetic evidence implies the gold answer on 327/360 checked) + SAT 500 (obj_movement only; the train-split pool for this filter has no ego_movement) = **2,965 rows**.
- **Held-out sets:**
  - `eval_movi` (864 rows = 432 answers × {blind, template}; the fixed readout gets 321/432);
  - cohort_v3 (25) and ARKit (16);
  - SAT_test retention (46).

  All four MOVi sets were verified to reproduce each run's reported v2 score (17/24, 29/48, 23/48, 52/96).
- **c′:** `thr` with k_image = 0.9, k_scene = **0.35** (an effective scene deadband of 0.0175, consistent with the 0.53× shrinkage). On clean dev it scores 131/158 against the symbolic readout's 121/158.
- **`lock.json`** (written before any reader training or held-out inference) holds the hashes of all data, code and the c′ fit, plus the final gates. P1/P2 are as in §6, with the fresh test removed. The RE10K and unseen-τ probes are deferred (not built this round).
- **Next spend:** (d) LoRA about $2.3, (e) about $0.8, all-arm evaluation about $1.3, so about $4.4, giving a cumulative total of about $9.3 of $18. The second seed (about $2.3) runs only if a gate passes.
