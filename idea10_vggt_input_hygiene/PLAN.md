# P4 · VGGT input hygiene for the pose hint: pre-registered plan

Written 2026-12-01, before any VGGT inference in this folder. All earlier folders are read-only; everything new is in
`idea10_vggt_input_hygiene/`. MMSI-Bench is never opened, listed or run, and no step of this task ends in an MMSI run.

## 1. Question and hypotheses

Every existing pipeline feeds VGGT a **black-padded square, bicubic-resized to 518×518, two views at a time**
(`audit/PREPROCESSING_AUDIT.md`). That includes the pose text the Idea 6 adapter was trained and tested with. Idea 9
found that padding inflates VGGT's focal estimate (1.14× padded vs 1.00× cropped Hypersim) and low input resolution
inflates it more (1.99× at 128 px). It also found that VGGT's K, R, t and depth are only consistent as a set, so the
fix has to happen at the input.

- **H1 (pose).** On real, mixed-aspect images, some preprocessing (geometry × input size × number of views) gives a
  more accurate relative camera pose than the current one, as measured by relative rotation error.
- **H2 (consistency).** The better rule does not raise false motion on static scenes.
- **H3 (downstream).** A pose hint regenerated with the better rule raises camera-motion QA accuracy for the existing
  adapter (no retraining) and/or for raw Qwen3-VL-8B + pose text.

## 2. Data (external, real, GT pose; every scene id recorded under `data/`)

| Domain | Aspect | Source | Sets | Views per set | Role |
|---|---|---|---|---|---|
| ARKitScenes, portrait | 3:4 (480×640) | vga_wide frames + per-frame intrinsics + `lowres_wide.traj` | dev 15 / test 37 | 5 | gated stratum |
| ARKitScenes, landscape | 4:3 (640×480) | same | dev 15 / test 53 | 5 | gated stratum |
| RealEstate10K test | 16:9 (640×360) | chunks 000018+ on the Idea 6 volume (chunks 0–17 were Idea 9 Phase A/C) | ~40 / ~80 (target 120 sets) | 5 | gated stratum |
| Hypersim (idea8 cohorts) | 4:3 (1024×768) | 79 pairs on disk (also used by Idea 9 Phase A) | 26 / 53 pairs | 2 | **descriptive only**, never selects or gates |

- **ARKit** (`data_build/arkit_build.py`): the Validation fold first, with Training-fold visits topping up landscape.
  The Validation fold has only 40 fresh landscape visits. One video per visit. Every visit seen in an earlier folder,
  in P0's pool or in P3's pool is excluded (1,336 videos / 562 visits). Frames are rotated upright from the **GT
  trajectory's gravity**. The `sky_direction` metadata was wrong for 29/120 sets: 21 "Down" sets came out upside
  down and 8 "Left" sets sideways, which the images confirmed. After the fix, median |roll| is 1.8° and the one view
  over 45° is looking straight at the floor.
- **View sets** (same rule for ARKit and RE10K, GT poses only): five frames evenly spaced in time, using the largest
  spacing for which every consecutive rotation is ≤ 30°, the first-to-last rotation is ≤ 60°, and the set is not
  degenerate. ARKit also requires a first-to-last span of ≥ 10° or ≥ 0.4 m, and each step ≥ 3° or ≥ 0.1 m. RE10K
  requires ≥ 10° or a spacing of ≥ 10 frames. Pairs scored: (1, k) for k = 2…5, so 4 pairs per set.
- **Split:** by scene, `sha256("idea10-p4-split|" + unit) mod 3 == 0` → dev, else test. The unit is the ARKit
  visit, the RE10K scene key, or the Hypersim scene. Nothing is chosen by any model output.
- Possible VGGT training overlap: VGGT's training mix includes Hypersim, and may include ARKitScenes. This affects
  absolute errors, not the within-image comparison of preprocessing arms. It is reported as a caveat.

## 3. Arms (`src/p4common.py`, one definition used by the worker and the scorer)

- **Geometry** ∈ {`pad`: black-pad to square, the current pipelines; `crop`: centre-crop to square; `aspect`: resize
  the whole image to long side L, short side rounded to a multiple of 14, no pad, no crop}.
- **Input long side L** ∈ {252, 336, 518}. VGGT needs multiples of 14, so 252 stands in for the requested 256.
  Resampling is PIL bicubic, as in the current pipelines.
- **Views** ∈ {`2`: VGGT sees (1, k) only; `N`: VGGT sees all 5 views at once and the (1, k) pose is read from that
  one run}.
- 18 arms. **Current = `pad@518|2`.** Hypersim has 2-view arms only.

## 4. Metrics (per pair; `src/score_sweep.py`)

1. **Relative rotation error** (°): geodesic angle between predicted and GT R_k1. This is the primary metric.
2. **Translation-direction error** (°): angle between predicted and GT camera-k centres in camera-1 coordinates.
3. **Focal ratio:** mean over both views of ½(log fx_pred/fx_gt + log fy_pred/fy_gt). GT K is mapped into each arm's
   canvas, and padding does not change focal. Reported as the median ratio and the median |log ratio|.
4. **False-motion rate on static pairs** (all scenes are static). RAFT-Large runs fwd/bwd once per pair at native
   resolution, so it is identical for every arm. 8 textured 24-px patches are drawn per pair inside the **central
   square**, which every arm sees, with ≥ 75% fwd-bwd-consistent pixels (≤ 1 px) landing inside view k's central
   square. Each arm then lifts the patch with **its own** K, R, t and depth: the Idea 9 Phase C "full" lift, with the
   gauge set to 5/median view-1 depth. A patch is false motion if |dx| > 0.05. Deviation from Phase C: no
   depth-confidence filter, because confidence differs by arm.
5. **Pose-hint sign accuracy**: agreement between predicted and GT signs of the three quantities the hint text
   states. Yaw sign is scored when |GT yaw| ≥ 5°. Lateral and forward signs are scored when that component is
   ≥ 0.3 × the GT baseline.

**Aggregation.** For each arm, a statistic is computed within each gated stratum (ARKit-portrait, ARKit-landscape,
RE10K) and the three values are averaged: the **stratum-mean median**. Each aspect class gets equal weight. CIs come
from a scene-cluster bootstrap (5,000 resamples of scenes; seed 0). Hypersim is reported separately.

## 5. Rule selection (dev only, before any test inference)

1. Run all 18 arms on dev.
2. **Locked rule** = the 2-view arm with the lowest stratum-mean median rotation error. Near-ties (within 3%) are
   broken by the lower stratum-mean median translation-direction error.
3. The rule, its N-view twin and the test list go into `lock.json` before the test run. Nothing about arms, metrics
   or gates changes after that.

The locked rule is a 2-view rule, because the pose hint is defined for 2-image items. Whether N-view inference helps
is a secondary readout.

## 6. Held-out gates (test scenes, run once)

| Gate | Test | Pass if |
|---|---|---|
| **G1 (primary)** | locked vs `pad@518\|2`, stratum-mean median rotation error | ratio ≤ **0.80** and scene-cluster 95% CI upper bound < 1.00 |
| G2 (no stratum harmed) | per stratum, median rotation error | locked ≤ 1.10 × current in each of the 3 strata |
| G3 (self-consistency) | stratum-mean false-motion rate | locked − current ≤ +2 pp (point estimate); CI reported |
| S1 (secondary) | translation-direction error, \|log f\|, hint sign accuracy | reported with CIs, not gating |
| S2 (secondary) | N-view vs 2-view under the locked geometry and size | ratio of stratum-mean median rotation error, CI |

**Rule verdict:** the rule *passes* iff G1, G2 and G3 all pass. If the dev argmin is `pad@518|2` itself, G1 fails by
construction and that is reported.

## 7. Downstream (only after the test gates are read and Zhengfei approves; no retraining in this task)

- **Items.** SAT test 2-image items: 23 `ego_movement` (camera rotated left/right) + 23 `obj_movement`, from
  `mmml-idea6-geoground-vggt:/sat_parquet/SAT_test.parquet`, never used for Idea 6 training or selection. Plus
  P0's dev split (`idea10_proxy_bench/dev/`), if P0 has published and locked it by then; its item list is hashed
  into `lock.json` before inference. P0's `test/` is never read.
- **Hints.** Pose hints use `format_vggt_heuristic_hint` (`idea6_geoground_vggt/labels.py`), with the same text as
  in training. `old` = VGGT on `pad@518`; `new` = VGGT with the locked rule. Hints are given to 2-image items only,
  as in Idea 6 Act 7a. Items with ≥ 3 images get no hint in any arm, so they are identical across arms and excluded
  from the paired tests.
- **Arms** (Qwen3-VL-8B-Instruct rev `0c351dd0…`, Idea 6 Act 7a prompt, `POST_PROMPT`, `parse_answer_letter`,
  greedy):
  - R0: raw, no hint
  - R-old / R-new: raw + old / new hint
  - A-old / A-new: `boot_lora_pose_text` seed 42 + old / new hint
- **Primary D1:** camera-motion items (SAT `ego_movement` + P0 dev cam–cam), A-new vs A-old, exact two-sided
  McNemar, p < .05 with A-new ahead. **D2:** the same for R-new vs R-old. All other categories are reported,
  not tested.
- **Power, stated now.** With about 43 camera-motion items, McNemar reaches p < .05 only with at least 6 discordant
  items all in one direction. D1 and D2 are therefore expected to be underpowered. §6 S1 (hint sign accuracy on
  hundreds of pairs) is the high-n check that the hint itself got better.
- **Retraining decision (pre-registered).**
  - If the rule fails §6: retraining is **not** worth it, because the better input does not give a better pose.
  - If the rule passes and D1 passes: the existing adapter already benefits. Retraining is not needed for this gain.
  - If the rule passes, D1 fails and D2 passes: retraining **is** recommended. The hint is better and an untuned
    reader uses it, but the adapter does not.
  - If the rule passes and both D1 and D2 fail: retraining is not supported by downstream evidence. Only the
    hint-level gain is reported.
  - In every case, retraining is only proposed, never run, here.

## 8. Compute and budget

- One L40S container per run, using the Idea 7 image (VGGT-1B rev `860abec7…` and torchvision RAFT-Large).
- Smoke run on ≤ 5 dev items first.
- Estimates:
  - dev sweep: ~3.4k VGGT forward passes plus ~300 RAFT pairs, ≈ 15 min ≈ $0.5
  - test sweep: ≈ $1
  - RE10K selection (CPU): ≈ $0.05
  - downstream: ≈ 500 Qwen3-VL generations on A100, ≈ $1
- Expected total ≈ $2.5. The cap is set by Zhengfei, and work stops before exceeding it.
- Stop points:
  - ask before the first full GPU run (dev sweep);
  - ask before the test sweep (held-out);
  - ask before downstream inference.

## Amendment 1 (2026-12-01, written while the dev sweep was running, before any dev result was read and before any downstream item was loaded)

- **Add BLINK `Multi-view_Reasoning` val (133 items) to the downstream camera-motion set.**
  - These are real photo pairs of mixed aspect, each asking whether the camera moved left or right.
  - Idea 6 Act 6 already evaluated the adapter on this set (`modal_act6_train.py`, "BLINK-mv real"); it was never
    used for training.
  - The question text and options are Act 6's: "The images are frames from a video of a static scene. Is the camera
    moving left or right from Image 1 to Image 2?\nOptions: A: left, B: right". Images are resized to max side 512,
    as in Act 6.
- **D1 and D2 run on the pooled camera-motion set.** This is SAT `ego_movement` (23), BLINK-mv (133), and P0 dev
  cam–cam if available. BLINK alone and SAT alone are reported as strata.
- **Power** at n ≈ 156–176: exact McNemar reaches p < .05 with, for example, 12 vs 3 discordant pairs.
- **SAT `ego_movement` keeps its native 2 options** ("rotated left" / "rotated right"). Option order is seeded by
  item index, in Act 6's `Options: A: …, B: …` format, with images at max side 512.
- **Adapter inference follows Idea 6 Act 7a exactly:**
  - `boot_lora_pose_text_seed42` LoRA + projector;
  - 34 `<|box_start|>` placeholders fed from an all-zero VGGT feature dict;
  - `POST_PROMPT`, greedy decoding, max 16 new tokens, `parse_answer_letter`.
