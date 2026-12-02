# Idea 9 Track 2: learned multimodal frame reader (external LoRA)

**Bottom line.** A LoRA on Qwen3-VL-8B, trained only on external predicted evidence (MOVi + Hypersim + SAT; zero MMSI), **does learn frame selection under free-form wording and recalibrates the deadband to the grounder's bias.** On 432 held-out MOVi answers it beats the symbolic route+clamp pipeline by 6.9 pp. **But there is no evidence of visual–geometric fusion.** A blind threshold refit (c′) matches the LoRA, the text-only LoRA does slightly better, and withholding images does not hurt. Both pre-registered gates **fail** (P1 on the still subset, P2 on fusion). Per the lock, no second seed was run, and MMSI-Bench was never opened.

Everything below was scored once, by `reader/score.py`, whose hash was locked before any held-out output existed (`lock.json`; all hashes re-verified at scoring).

## Results

### MOVi held-out (432 answers: eval_24, fresh 48, holdout 48, Phase B 96 @128; blind-written wording)

| Arm | Correct | What it is |
|---|---:|---|
| (a) frozen Qwen, images only | 204/432 (47%) | floor |
| (b) frozen Qwen + unclamped evidence | 263/432 (61%) | idea7's collapse replicates |
| (c) Qwen router → clamp → Qwen reads | 303/432 (70%) | symbolic pipeline (deterministic readout: 304) |
| (c′) Qwen router → **blind threshold refit** | 328/432 (76%) | 2 parameters fit on the training data (k_scene = 0.35) |
| **(d) multimodal LoRA** | **334/432 (77%)** | the method |
| (d) images withheld | 342/432 (79%) | same adapter |
| (d) mismatched images | 300/432 (69%) | images from another scene with the same label |
| (e) text-only LoRA, same data | 347/432 (80%) | never sees images |

Same rows with idea7's template wording: (d) 345/432. The template router is 432/432, but on blind wording it routes only 371/432.

### Two-object held-out and retention

| Set | (a) | (b) | (c) symbolic | (d) | (d) no-img | (d) swap | (e) |
|---|---:|---:|---:|---:|---:|---:|---:|
| cohort_v3 (Hypersim, 25) | 9 | 9 | **20** | 17 | 15 | 15 | 18 |
| ARKit cohort_b (real, 16) | 3 | 4 | **14** | 10 | 6 | 10 | 10 |
| SAT_test retention (46) | 37 frozen | — | — | **42** | — | — | — |

### Gates (`lock.json`)

| Gate | Observed | Result |
|---|---|---|
| **P1** (d non-inferior to c, also on stills; d > b) | overall d − c = **+6.9 pp**, 95% LB +2.8 pp. **Stills: −12.4 pp (LB −20.7)**. d vs b: 106 vs 35 discordant, p = 2e-9 | **FAIL** (still subset) |
| **P2** (d > c′, e, d-swap; harm; rescue) | d vs c′ 46 vs 47 (p = 1.0); d vs e 25 vs 39 (Holm p = 0.21, e ahead); d vs d-swap 69 vs 33 (Holm p = 0.0014). Harm 41/338 vs c′ 10/338. Rescue 46/111 vs swap 42/111 | **FAIL** |
| P3 (descriptive) | template 345 vs blind 334 (within 5 pp); ARKit d 10/16 < c 14/16; SAT 42/46 ≥ 37/46 | mixed |

## What the gains are made of (exploratory, post hoc)

1. **Free-form routing is learned, and it is a language skill.** On the 61 blind questions the frozen Qwen router sends to the wrong frame, the symbolic pipeline gets 33/61. The LoRA gets 48/61 and the text-only LoRA 50/61. On correctly routed questions, (d) beats c′ by only 286 vs 295. A large share of (d)'s margin over (c) is routing, not reading.
2. **The deadband is recalibrated, not internalized as stated.** Every learned reader trades scene stills for scene movers:

   | Readout | Scene still | Scene movers |
   |---|---:|---:|
   | (c) symbolic, 0.05 | 45/56 | 79/160 |
   | (c′) refit, k = 0.35 | 37/56 | 109/160 |
   | (d) LoRA | 30/56 | 114/160 |
   | (e) text-only LoRA | 32/56 | 118/160 |

   The LoRA learned the grounder's 0.53× shrinkage of scene motion, exactly as the two-parameter refit does. That is why P1 fails on stills, and why c′ was the right control.
3. **The images are attended but uninformative.** Mismatched images cost 34 answers (334 → 300), so the adapter does read the images. Correct images add nothing over no images (28 vs 36 discordant, favouring no images), and the text-only model is best. The visually checkable corruptions in training (wrong-instance swaps, image-point flips) did not turn into overrides of natural held-out errors: rescue was 46/111 against 42/111 with mismatched images.
4. **On two-object frames, explicit geometry wins.** The locked symbolic readout scores 34/41, (d) 27/41 and (e) 28/41. Frozen Qwen ignores the evidence block entirely: (b) 13/41, about the same as (a) 12/41. Only 133 real two-object training items existed (D5), so this result is weak in either direction.

## Answer to the research question

- **Q1 (internalized routing and deadband without a hard-coded clamp):** **partly yes.** The learned reader handles free-form wording far better than the frozen router, and it learns a deadband from unclamped numbers. But that deadband is the one that maximizes training accuracy given the grounder's bias, and it gives up stills. It does not reproduce the stated threshold.
- **Q2 (multimodal conflict resolution):** **no, on this data.** Every gain over the symbolic readout is reproduced by an evidence-only model: either the two-parameter refit (c′), or the same LoRA trained without images (e). The main confound named in the plan, learned calibration versus multimodal verification, accounts for the whole effect. Most natural held-out MOVi errors are scene-motion shrinkage and sign errors, which two 128-px frames do not reveal, so there was little visual signal to fuse.

## Deviations (details in PLAN.md §9)

- D1: automatic target names for train-split objects.
- D2: thresholds stated in the prompt for every arm.
- D3: L40S/A100 fallback.
- D4: point-based checkable channel.
- D5: fresh Hypersim test dropped and training overlap relaxed, by the user's decision.
- The RE10K and unseen-τ probes were deferred.

## Cost

About **$8.7** of the $18 cap:

| Step | Cost |
|---|---:|
| Smoke runs | $0.4 |
| MOVi grounder | $3.0 |
| Hypersim extractor | $1.4 |
| (d) training | ~$1.6 |
| (e) training | ~$1.5 |
| Evaluation | ~$0.7 |

The figures are request-time estimates at L40S rates. No second seed was run.

## Files

- `lock.json`: pre-registration, with hashes and gates.
- `reader/results/report.json`: all scores.
- `reader/results/per_item.jsonl`: every item, every arm.
- `reader/results/{frozen,lora_d_mm_s42,text_e_text_s42}.json`: raw outputs.
- `reader/results/train_*.json`: training stats.
- `PLAN.md`: design and build log.
- `audit/`: G0 overlap checks.
