# P4 · VGGT input hygiene for the pose hint

## Final status (2026-12-01, after the held-out test sweep and the downstream QA run)

**Verdict on the pre-registered rule: FAIL.** The locked rule `crop@518|2` passes G1 and G3 and **fails G2**. On
16:9 RealEstate10K it is 22% worse in rotation error than the current padding.

The held-out test covers 172 scenes and 688 pairs per arm and was run once. The rule was locked on dev before any test
inference (`lock.json`, stage `rule`, 12:42).

| Gate | Threshold | Result | Pass? |
|---|---|---|---|
| G1 rotation error, locked vs current (stratum-mean median) | ratio ≤ 0.80, CI upper < 1 | 2.07° → 0.95°, **ratio 0.46 [0.41, 0.54]** | ✓ |
| G2 no stratum worse than ×1.10 | each stratum | ARKit portrait 0.30 [0.26, 0.40]; ARKit landscape 0.35 [0.29, 0.43]; **RE10K 1.22 [1.06, 1.43]** (0.93° → 1.13°) | **✗** |
| G3 false motion (static patches) | locked − current ≤ +2 pp | 21.4% → 11.6%, **−9.9 pp [−12.7, −7.2]** | ✓ |

**Secondary results** (scene-cluster 95% CIs, 172 scenes):
- Translation-direction error: ratio 0.61 [0.53, 0.71].
- |log focal error|: ratio 0.43 [0.38, 0.46]. The focal ratio goes from 1.21 to 1.09; on ARKit it goes from 1.23 to
  1.02, while RE10K stays at about 1.2 under any geometry.
- Hint sign accuracy: 98.7% → 99.0%, a difference of +0.3 pp [−0.2, +0.9]. It is at ceiling.
- N-view vs 2-view under crop@518: rotation ratio 0.86 [0.79, 0.92], translation direction 0.78 [0.69, 0.85].
- Hypersim (descriptive, 53 pairs): rotation 2.05° → 0.26°, focal 1.140 → 1.004, false motion 59% → 19%.

**What this means**
- On 4:3 and 3:4 images, the format of SAT, ARKit, Hypersim and most indoor benchmarks, cropping instead of padding
  cuts VGGT's rotation error about 3× and halves false motion.
- On 16:9 video frames, padding is already accurate. Cropping away 44% of the frame then costs rotation accuracy
  (+22%), even though it still halves false motion there (43% → 23%).
- One square-crop rule is therefore not uniformly better across aspect ratios, and the pre-registered criterion
  correctly flags that.
- Input size dominates everything else. Every 336- and 252-px arm is worse than every 518 arm, with 86–95% false
  motion.

**Exploratory only (chosen after seeing test, so not a claim).** An aspect-dependent rule, crop for aspect ≤ 4:3 and
pad for 16:9, would score 0.81 / 0.91 / 0.93° on the three strata. It would need a fresh held-out set to confirm.

**Retraining decision (PLAN §7, pre-registered):** the rule fails §6, so retraining the adapter on regenerated hints
is **not** warranted. The hint's stated directions are already 98.7% correct, so a more accurate pose barely changes
the text the adapter reads.

**Downstream (PLAN §7 + Amendment 1): D1 and D2 both null.** On 156 camera-motion items (SAT `ego_movement` 23 +
BLINK Multi-view_Reasoning val 133; P0 `dev/` was still empty):

| Arm | Camera motion | Wilson 95% CI |
|---|---:|---|
| R0 raw, no hint | 63/156 | [33.0%, 48.2%] |
| R-old raw + `pad@518` hint | 156/156 | [97.6%, 100%] |
| R-new raw + `crop@518` hint | 155/156 | [96.5%, 99.9%] |
| A-old adapter + old hint | 155/156 | [96.5%, 99.9%] |
| A-new adapter + new hint | 152/156 | [93.6%, 99.0%] |

- **D1 (A-new vs A-old): 0 vs 3 discordant, p = 0.25.** Not passed, and the point estimate goes the wrong way.
- **D2 (R-new vs R-old): 0 vs 1, p = 1.0.** Not passed.
- **Both hints are at ceiling.** The hint's direction in the field each question asks about matches gold 23/23 on
  SAT (yaw) and 133/133 on BLINK (lateral), under **both** rules. The new rule flips a lateral or yaw direction on
  only 2/156 items. With the old hint already perfect, a better pose has nothing left to fix on this QA.
- **The hint itself is the large effect:** R-old vs R0 is 93 vs 0 discordant (p ≈ 2e-28), 40% → 100%.

**Retraining verdict: not warranted** on both pre-registered counts. The rule fails §6, and downstream gives no
evidence that the regenerated hint helps the adapter or a raw reader.

**Left to do:** nothing in this task. The exploratory aspect-dependent rule (crop for ≤ 4:3, pad for 16:9) would
need a fresh held-out pose set. Better downstream evidence would need QA where the current hint is often wrong,
for example larger baselines, small rotations or 3+ views. No MMSI run is warranted.

**Spend:** about $1.6 of the $10 cap, estimated from worker time. The downstream part was about $0.8: hints
79 s and five VLM arms 25–65 s each on L40S, plus model loading and the CPU item build.

| Run | Worker time |
|---|---:|
| RE10K selection (CPU) | 15 s |
| Smoke | 38 s |
| Dev | 326 s |
| Test | 1,001 s |
| Downstream hints (L40S) | 79 s |
| Downstream VLM, 5 arms (L40S) | 25–65 s each + load |

## 1. Audit

See [audit/PREPROCESSING_AUDIT.md](audit/PREPROCESSING_AUDIT.md).
- The current input is `pad@518|2` for every pipeline: the adapter's training pose text (SAT, 4:3), its MMSI test
  pose text, Act 8 RE10K, and the Idea 7/8 explicit pipelines.
- Items with 3 or more images get no pose text at all.

## 2. Data

| Stratum | dev sets | test sets | pairs per set |
|---|---:|---:|---:|
| ARKit portrait (3:4) | 15 | 37 | 4 |
| ARKit landscape (4:3) | 15 | 53 | 4 |
| RE10K (16:9), chunks 18–27 | 38 | 82 | 4 |
| Hypersim (4:3, descriptive) | 26 pairs | 53 pairs | 1 |

ARKitScenes `sky_direction` metadata was wrong for 29 of 120 sets: 21 came out upside down and 8 sideways. These
sets were re-oriented from GT gravity and checked visually (`data_build/arkit_build.py fixrot`). Scene ids are in
`data/arkit/sets_used.json`, `data/re10k/sets.json` and `data/hypersim/pairs.json`, and the test ids are hashed in
`lock.json`.

## 3. Dev sweep (68 scenes, 272 pairs per arm; stratum-mean medians)

| Arm | rot err (°) | trans-dir err (°) | f ratio | false motion | hint sign acc |
|---|---:|---:|---:|---:|---:|
| crop@518\|N | **0.83** | **3.51** | 1.10 | 0.161 | 0.984 |
| **crop@518\|2 (locked)** | **0.95** | 4.70 | 1.11 | **0.151** | 0.988 |
| aspect@518\|N | 1.62 | 5.90 | 1.14 | 0.461 | 0.987 |
| aspect@518\|2 | 1.84 | 6.87 | 1.15 | 0.443 | 0.987 |
| pad@518\|N | 1.98 | 7.72 | 1.21 | 0.244 | 0.980 |
| **pad@518\|2 (current)** | 2.26 | 9.42 | 1.23 | 0.244 | 0.984 |
| crop@336\|2 | 2.75 | 11.42 | 1.06 | 0.861 | 0.980 |
| pad@336\|2 | 3.65 | 16.13 | 1.15 | 0.882 | 0.968 |
| crop@252\|2 | 5.56 | 22.65 | 1.20 | 0.920 | 0.930 |
| pad@252\|2 | 6.11 | 24.98 | 1.38 | 0.913 | 0.920 |

The remaining 336- and 252-px arms are in `results/summary_dev_full.json`. All of them are worse than every 518 arm.

Per stratum, median rotation error in degrees:

| Arm | ARKit portrait | ARKit landscape | RE10K | Hypersim (descriptive) |
|---|---:|---:|---:|---:|
| pad@518\|2 (current) | 2.83 | 3.13 | **0.82** | 1.86 (f 1.145) |
| crop@518\|2 (locked) | **0.73** | 1.10 | 1.02 | **0.28** (f 1.006) |
| aspect@518\|2 | 3.52 | **1.08** | 0.92 | 0.35 (f 1.010) |

Locked vs current on dev, scene-cluster bootstrap over 68 scenes:

| Measure | Locked vs current | 95% CI |
|---|---:|---|
| Rotation error | ratio 0.42 | [0.35, 0.54] |
| Translation-direction error | ratio 0.50 | [0.40, 0.64] |
| \|log f\| | ratio 0.48 | [0.41, 0.57] |
| False motion | −9.3 pp | [−15.1, −4.3] |
| Hint sign accuracy | +0.4 pp | [−0.9, +2.2] (both about 98–99%, at ceiling) |

N-view vs 2-view under crop@518: rotation ratio 0.88 [0.73, 0.98], translation direction 0.75 [0.63, 0.92].

What dev shows (selection data, not confirmation):
1. **Input size matters most.** Every arm at 336 or 252 px is worse than every 518 arm: rotation error is 2.4–6.6°,
   and false motion on static patches is 86–93%. VGGT's pose is reliable only near its training resolution. Feeding
   it fewer pixels is never a free speed-up.
2. **Padding costs about 2× in rotation error on 4:3 and 3:4 frames**, and it inflates focal length (1.23× vs 1.02×
   cropped on ARKit). This reproduces Idea 9 Phase A: Hypersim gives 1.145 padded and 1.006 cropped.
3. **Aspect-preserving (non-square) input works for landscape and fails for portrait.** For portrait it gives 3.52°
   rotation error and 86% false motion: VGGT is unreliable on tall non-square tensors.
4. **RE10K (16:9) is the exception.** Its poses are already accurate when padded (0.82°), and cropping away 44% of
   the frame costs a little (1.02°). Its focal ratio stays at about 1.2–1.3 under every geometry, as Idea 9 found.
   This is the stratum likely to fail G2.
5. **N views help** a further 12% in rotation and 25% in translation direction over 2 views.
6. **The pose hint's stated signs are almost always right already** (98–99%) under every 518 arm, because the hint
   reports only coarse directions. A more accurate pose may therefore not change the hint text much. This is the
   main reason to expect a small downstream effect (D1/D2).

## 4. Held-out test (172 scenes: ARKit portrait 37, ARKit landscape 53, RE10K 82; 688 pairs per arm)

| Arm | rot (°) | tdir (°) | f ratio | false motion | hint acc | ARKit-P | ARKit-L | RE10K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| crop@518\|N | **0.81** | **2.92** | 1.08 | 0.137 | 0.990 | 0.71 | 0.69 | 1.04 |
| **crop@518\|2 (locked)** | 0.95 | 3.72 | 1.09 | **0.116** | 0.990 | 0.81 | 0.91 | 1.13 |
| aspect@518\|N | 1.66 | 4.32 | 1.12 | 0.422 | 0.989 | 3.17 | 0.83 | 0.99 |
| aspect@518\|2 | 1.72 | 4.79 | 1.13 | 0.405 | 0.989 | 3.15 | 0.93 | 1.06 |
| pad@518\|N | 1.92 | 5.46 | 1.18 | 0.231 | 0.987 | 2.54 | 2.37 | **0.86** |
| **pad@518\|2 (current)** | 2.07 | 6.12 | 1.21 | 0.214 | 0.987 | 2.66 | 2.61 | 0.93 |
| crop@336\|2 | 2.39 | 8.73 | 1.03 | 0.878 | 0.985 | 2.60 | 2.85 | 1.73 |
| pad@336\|2 | 3.13 | 11.13 | 1.09 | 0.894 | 0.977 | 3.48 | 4.05 | 1.85 |
| crop@252\|2 | 4.85 | 15.28 | 1.19 | 0.928 | 0.954 | 5.57 | 5.86 | 3.13 |
| pad@252\|2 | 5.32 | 19.51 | 1.28 | 0.931 | 0.932 | 6.05 | 6.59 | 3.33 |

The remaining arms are in `results/summary_test_full.json`, the per-pair rows in `results/rows_test_full.json`, and
the gates in `results/gates_test.json`. Dev and test agree on the ranking of every 518-px arm. Hypersim (descriptive)
is reported in the Final status section above.

## 5. Downstream (PLAN §7 + Amendment 1; run once, after approval)

**Items** (179; `data/downstream/items.json`; gold kept local in `gold.json`):

| Set | n | Source |
|---|---:|---|
| SAT test `ego_movement` (2 images) | 23 | Idea 6 volume `sat_parquet/SAT_test.parquet`, native options, seeded order |
| SAT test `obj_movement` (2 images) | 23 | same; reported, not tested |
| BLINK Multi-view_Reasoning val | 133 | Act 6 question and options |

P0's `idea10_proxy_bench/dev/` was still empty, so no P0 items were used. P0's `test/` was never read.

**Hints.** The old hint uses VGGT on `pad@518`; the new one uses the locked `crop@518`. Both are built from the native
images (`results/downstream_poses_full.json`) and formatted with `format_vggt_heuristic_hint`. The VLM sees images at
max side 512.

**Accuracy** (k/n, Wilson 95%; `results/downstream_summary_full.json`, per-item predictions in
`results/downstream_preds_full.json`):

| Arm | Camera motion (pooled) | SAT ego | BLINK | SAT obj (not tested) |
|---|---:|---:|---:|---:|
| R0 | 63/156 [33.0, 48.2] | 20/23 | 43/133 | 14/23 |
| R-old | **156/156** [97.6, 100] | 23/23 | 133/133 | 14/23 |
| R-new | 155/156 [96.5, 99.9] | 23/23 | 132/133 | 14/23 |
| A-old | 155/156 [96.5, 99.9] | 23/23 | 132/133 | 17/23 |
| A-new | 152/156 [93.6, 99.0] | 23/23 | 129/133 | 17/23 |

**Paired tests on the pooled camera-motion set** (exact two-sided McNemar):

| Test | First only / second only | p | Role |
|---|---:|---:|---|
| **D1** A-new vs A-old | 0 / 3 | 0.25 | primary, **not passed** |
| **D2** R-new vs R-old | 0 / 1 | 1.0 | primary, **not passed** |
| A-old vs R-old | 0 / 1 | 1.0 | descriptive |
| R-old vs R0 | 93 / 0 | 2e-28 | descriptive |

**Why there is no downstream effect: the old hint is already right on these items.**
- On SAT, the hint's direction in the field the question asks about (yaw) matches gold 23/23 under both rules. On
  BLINK that field is lateral, and it matches 133/133 under both rules.
- Old → new, the hint flips a stated direction on 18/156 camera-motion items, but mostly forward, up or pitch. It
  flips lateral or yaw on only 2: both are SAT items with ~0.00 lateral movement, and both readers still answered
  them correctly.
- BLINK pairs orbit the subject: the camera moves sideways and turns the other way, so the yaw direction is opposite
  to the gold answer on 133/133. Raw Qwen reads the lateral field anyway (R-old 133/133).
- The four answers that changed are BLINK items where the hint's direction did not change.
  - On two of them, the new hint's lateral movement was smaller (0.16 → 0.09 and 0.16 → 0.10) while the opposing
    yaw stayed the same. The adapter then followed the yaw.
  - On the other two, the hints were nearly identical (0.07 → 0.08 and 0.12 → 0.11), so those answers flipped on
    almost no change in the text.
  - These are four items, so this is descriptive only.

**What this means for the pose hint.** On SAT and BLINK camera motion, VGGT's directions are already reliable under
the current padding, so better preprocessing cannot raise accuracy. What drives downstream gains is the presence of
the hint: +60 pp for the raw model. Its precision does not matter here.

**Item-build reruns (no inference involved).** The first two `items` runs failed before writing anything. The first
lost the local network (DNS). The second crashed on container startup with a missing `idea7_ref_frame_grounder`
import, fixed by adding each idea package's `.py` files to the other image. Hints and VLM ran once each on the full
set, after a 5-item smoke run.
