# idea10_integration (P6): do the round-1 winners combine on the sealed P0 test?

## Final status

**H1 is supported. The combined system (FULL) beats both the original adapter and raw Qwen3-VL-8B on the sealed P0
test (302 items, run once). Both primary tests reject after Holm correction.**

| Arm | P0 test accuracy | Wilson 95 % |
|---|---|---|
| RAW (Qwen3-VL-8B) | 101/302 = 33.4 % | [28.4, 38.9] |
| ORIG (idea6 adapter, P0 baseline protocol) | 134/302 = 44.4 % | [38.9, 50.0] |
| C (P3 multi-view adapter) | 154/302 = 51.0 % | [45.4, 56.6] |
| P1_ALONE (router v3 → explicit route, else ORIG) | 161/302 = 53.3 % | [47.7, 58.9] |
| P2_ALONE (router L8 → explicit route, else ORIG) | 150/302 = 49.7 % | [44.1, 55.3] |
| **FULL** (router v3 → explicit route if both gates accept, else C) | **177/302 = 58.6 %** | **[53.0, 64.0]** |
| FULL_STAB (secondary, added after dev: stability gate only) | 187/302 = 61.9 % | [56.3, 67.2] |

Primary family (exact two-sided McNemar, Holm at α = .05; b = FULL right and the other arm wrong, c = the reverse; CI = 10,000-resample scene-cluster bootstrap):

| Test | Difference | b / c | p | Holm | Scene-cluster 95 % CI | Expected rerun flips of FULL |
|---|---|---|---|---|---|---|
| FULL vs ORIG | +14.2 pp (177 vs 134 /302) | 63 / 20 | 2.4e-6 | reject | [+8.1, +20.3] pp | ≈ 3 (95 % upper bound ≈ 16); \|b − c\| = 43 |
| FULL vs RAW | +25.2 pp (177 vs 101 /302) | 109 / 33 | 1.1e-10 | reject | [+17.8, +32.5] pp | ≈ 3 (upper bound ≈ 16); \|b − c\| = 76 |

- **Where the gain comes from:**
  - Object–object items: FULL 52/82 vs ORIG 26/82. The explicit route answers 46 items (44 of them object–object) and gets 41/46 right. On those same 46 items, C gets 18, RAW 16 and ORIG 14.
  - Multi-view items: C 38/80 vs ORIG 26/80. Almost all of this is camera-trajectory items (21/21 vs 5/21).
  - Camera–camera and camera–object items: FULL is level with ORIG within noise (+4 and +1 items).
- **What got worse (all listed in §4):**
  - No type and no stratum is below ORIG or RAW.
  - FULL is 1 item below C on camera–object items (56 vs 57/80), because the explicit route accepted two image-2-camera-frame items and got both wrong.
  - At the subtype level, FULL is below ORIG or RAW on:
    - cam_turn (11 vs ORIG 12/20);
    - five multi-view subtypes: mv_objcam 8 vs ORIG 11 / RAW 12 (out of 20), mv_premise_dir 3 vs RAW 6/9, mv_closest_cam 4 vs RAW 6/17, mv_ego 0 vs 1/3, mv_facing 0 vs 1/4.
  - All of these losses come from adapter C, which FULL uses on every multi-view item.
- **Secondary arm FULL_STAB** (exploratory, defined after dev; see PLAN Addendum D1): 187/302, which is FULL +3.3 pp (10 vs 0 discordant, p = .002, CI [+1.1, +6.0]).
  - This repeats the dev finding: the frame-fit gate's verifier mostly rejects correct explicit answers (14 of its 17 test rejections had the right letter).
  - It is not part of the primary family.
- **Rerun noise:**
  - Measured on dev in the same job configuration. The VLM arms flipped on 0/100 items each, and routing 0/100. FULL flipped on 1/100 (the explicit route is not bit-stable).
  - So comparisons between VLM-only arms expect about 0 flips, and comparisons involving an explicit-route arm expect about 3 flips on 302 items.
  - Every primary difference is more than 10× that.
- **Round-1 parts used and dropped:**

| Part | Round-1 verdict (from its Final status) | Used here? | Test result here |
|---|---|---|---|
| P0 proxy benchmark | built + sealed (dev 100 / test 302) | the benchmark | — |
| P1 convention frames + frame-fit gate | passed (accepted 47/50 vs 13/50; gate rejects 46/54 mismatches) | yes: explicit route + router v3 | P1_ALONE 161 vs ORIG 134 /302 (+8.9 pp, 28/1, p = 1.1e-7, CI [+4.5, +13.8]) |
| P2 LoRA router L8 | passed (exact parse 275/280 vs 228/280) | P2_ALONE arm; not chosen for FULL (dev tie, list order) | P2_ALONE 150 vs ORIG 134 /302 (+5.3 pp, 17/1, p = 1.5e-4, CI [+2.3, +8.7]); covers fewer items than v3 (31 vs 46 accepted) |
| P3 multi-view adapter c | partial (G1, G3 pass; G2 fail) | yes: fallback for every non-explicit item (dev rules A2* = A3* = c) | C 154 vs ORIG 134 /302 (+6.6 pp, 44/24, p = .021, CI [+1.4, +11.7]) |
| P4 VGGT crop rule | failed | no (pad@518 kept) | — |
| P5 GT-label obj–obj adapter D | failed | no | — |

- **Other facts:**
  - **Spend:** ≈ $10 of the $20 cap, all on Modal p6 apps ($9.84 billed through the last complete hour; smoke, both dev passes and test).
  - **MMSI-Bench** was never opened, listed or run.
  - **Files:** nothing outside `idea10_integration/` was written. The only outside data is this task's own Modal volume `mmml-idea10-integration`.
  - **Single run:** each held-out step ran exactly once. There were no test reruns.
  - **MMSI proposal:** the results justify one locked MMSI run. A written proposal is in §8, for Zhengfei to decide.

---

## 1. Combined system (locked before test; `lock.json["system"]`)

FULL answers each item in three steps:

1. **Router v3** (P1 router, frozen Qwen3-VL-8B, question text only) produces a frame spec.
2. **Explicit route.** If the item has exactly 2 images and all four options are directions (under `common.option_direction`), P1's extractor runs (Qwen + GroundingDINO + OWLv2 + SAM2 + VGGT, 2 views), followed by `pipeline_v3.readout` with `frames_v3`. The answer is used only if both of P1's locked gates accept:
   - stability gate: s4 ≥ 0.8 and s1 ≥ −2;
   - frame-fit gate: the clause audit passes and verifier P(yes) ≥ τ = 0.95.

   Facing premises use P1's `orientation.py`.
3. **Fallback to adapter C.** Otherwise, adapter c (P3 c_seed42, N-view VGGT pose text) answers. If its reply has no parseable letter, RAW answers.

The rules (R* = v3, A2* = c, A3* = c) were chosen on P0 dev by the pre-registered §4 procedure (PLAN.md, Addendum D1). The inference configuration was the same for every arm:

- Modal L40S, batch size 1, bf16, sdpa, greedy decoding;
- pinned revisions: Qwen `0c351dd…`, VGGT `860abec…`;
- identical images and prompts.

## 2. Test run (once, after Zhengfei's approval, `TEST_UNSEALED.json` 2026-12-01 21:44)

- **Lock:** `make_lock.py check` passed before the run, and again after it.
- **Run directories** (`results/test_runs.json`):

| Step | Directory |
|---|---|
| VLM arms (run 1) | `results/test_vlm_run1_full_20261201_214831` |
| routing | `results/test_route_full_20261201_214831` |
| extraction | `results/test_extract_p1_full_20261201_221152` |
| verifier | `results/test_verify_p1_full_20261201_221152` |
| facing | `results/test_orient_p1_full_20261201_232026` |
| poses | `results/test_poses.json` |

- **Per-item rows:** `results/test_report.json["rows"]` holds every arm's prediction, the source of each answer, correctness, and the explicit-route record (render, letter, s4/s1, audit, P(yes), accept).
- **Diagnostics:** in `results/test_diagnostics.json`, produced by `diagnostics.py`, which was written after the test and is not locked.

## 3. Breakdown by type, stratum and number of images (k/n)

| Subset | RAW | ORIG | C | P1_ALONE | P2_ALONE | FULL | FULL_STAB |
|---|---|---|---|---|---|---|---|
| all | 101/302 | 134/302 | 154/302 | 161/302 | 150/302 | **177/302** | 187/302 |
| cam–cam | 13/60 | 27/60 | 31/60 | 27/60 | 27/60 | 31/60 | 31/60 |
| cam–obj | 34/80 | 55/80 | 57/80 | 54/80 | 54/80 | 56/80 | 56/80 |
| obj–obj | 23/82 | 26/82 | 28/82 | 54/82 | 43/82 | 52/82 | 62/82 |
| multi-view (≥ 3 images) | 31/80 | 26/80 | 38/80 | 26/80 | 26/80 | 38/80 | 38/80 |
| cross-view (P0 stratum) | 58/153 | 61/153 | 60/153 | 76/153 | 71/153 | 72/153 | 77/153 |
| co-visible (P0 stratum) | 25/68 | 41/68 | 42/68 | 53/68 | 47/68 | 53/68 | 58/68 |
| 2 images | 70/222 | 108/222 | 116/222 | 135/222 | 124/222 | 139/222 | 149/222 |

How to read this table:

- The stratum (cross-view vs co-visible) is defined only for P0's object-relation items. The 81 items without a stratum are camera–camera items and a few others.
- Multi-view and ≥ 3 images are the same 80 items.
- The tables in this section use the following noise rule. A VLM-only arm (RAW, ORIG, C) flipped on 0/100 dev items, so its expected rerun flips are about 0 (95 % upper bound 3.7 % of n). A composed arm flipped on 1/100 dev items, so its expected flips are about 1 % of n (upper bound 5.4 % of n).

FULL vs ORIG and FULL vs RAW by subset (exact McNemar, unadjusted; scene-cluster CI). The last column gives the expected rerun flips of FULL at about 1 % of n.

| Subset | FULL vs ORIG | b/c | p | CI (pp) | FULL vs RAW | b/c | p | CI (pp) | Expected flips |
|---|---|---|---|---|---|---|---|---|---|
| cam–cam | +6.7 pp | 7/3 | .34 | [−1.8, +16.4] | +30.0 pp | 23/5 | 9.1e-4 | [+15.5, +44.6] | ≈ 0.6 |
| cam–obj | +1.2 pp | 6/5 | 1.0 | [−6.5, +9.3] | +27.5 pp | 33/11 | 1.3e-3 | [+12.0, +42.4] | ≈ 0.8 |
| obj–obj | +31.7 pp | 31/5 | 1.3e-5 | [+15.7, +46.2] | +35.4 pp | 33/4 | 1.1e-6 | [+20.5, +48.7] | ≈ 0.8 |
| multi-view | +15.0 pp | 19/7 | .029 | [+3.5, +27.2] | +8.8 pp | 20/13 | .30 | [−5.1, +23.7] | ≈ 0 (C only; VLM bit-stable) |
| cross-view | +7.2 pp | 24/13 | .099 | [−1.3, +15.1] | +9.2 pp | 39/25 | .10 | [−2.1, +19.9] | ≈ 1.5 |
| co-visible | +17.6 pp | 16/4 | .012 | [+3.4, +31.5] | +41.2 pp | 31/3 | 7.7e-7 | [+25.0, +55.9] | ≈ 0.7 |
| 2 images | +14.0 pp | 44/13 | 4.7e-5 | [+6.5, +21.6] | +31.1 pp | 89/20 | 1.4e-11 | [+22.3, +39.7] | ≈ 2.2 |

Other secondary comparisons (overall; per-subset values are in `results/test_report.json["tests"]`):

| Comparison | Difference | b/c | p | CI (pp) | Expected flips |
|---|---|---|---|---|---|
| FULL vs C | +7.6 pp (177 vs 154) | 26/3 | 1.5e-5 | [+3.4, +12.2] | ≈ 3 |
| C vs ORIG | +6.6 pp (154 vs 134) | 44/24 | .021 | [+1.4, +11.7] | ≈ 0 (≤ 11) |
| C vs RAW | +17.5 pp (154 vs 101) | 87/34 | 1.6e-6 | [+11.0, +24.2] | ≈ 0 (≤ 11) |
| ORIG vs RAW | +10.9 pp (134 vs 101) | 68/35 | 1.5e-3 | [+4.8, +17.2] | ≈ 0 (≤ 11) |
| P1_ALONE vs ORIG | +8.9 pp (161 vs 134) | 28/1 | 1.1e-7 | [+4.5, +13.8] | ≈ 3 |
| P1_ALONE vs RAW | +19.9 pp (161 vs 101) | 91/31 | 5.0e-8 | [+12.7, +26.8] | ≈ 3 |
| P2_ALONE vs ORIG | +5.3 pp (150 vs 134) | 17/1 | 1.5e-4 | [+2.3, +8.7] | ≈ 3 |
| P2_ALONE vs RAW | +16.2 pp (150 vs 101) | 83/34 | 6.8e-6 | [+9.6, +22.7] | ≈ 3 |
| FULL_STAB vs FULL (secondary) | +3.3 pp (187 vs 177) | 10/0 | .002 | [+1.1, +6.0] | ≈ 3 (upper ≈ 16) |
| FULL_STAB vs C (secondary) | +10.9 pp (187 vs 154) | 36/3 | 3.6e-8 | [+5.6, +16.5] | ≈ 3 |
| FULL_STAB vs ORIG (secondary) | +17.5 pp (187 vs 134) | 69/16 | 5.2e-9 | [+11.2, +23.9] | ≈ 3 |
| FULL_STAB vs RAW (secondary) | +28.5 pp (187 vs 101) | 117/31 | 5.9e-13 | [+20.6, +36.3] | ≈ 3 |

About FULL_STAB vs FULL: \|b − c\| = 10 is above the point estimate of about 3 rerun flips. It is below the conservative 95 % upper bound of about 16, so this secondary result is suggestive, not conclusive. It does repeat the dev result (8/0).

## 4. Categories that got worse

**By type and stratum.** No type, stratum or image-count bucket has FULL below ORIG or RAW. FULL is below C on camera–object items (56 vs 57/80). Two camera–object items (p0t-0085, p0t-0119, subtype obj_in_cam_quad, "you stand at the image-2 camera") were accepted by both gates and answered wrong. C got one of them right.

**By subtype** (n is small, so these are descriptive, not tested):

| Subtype | FULL | Below | Source of FULL's answers |
|---|---|---|---|
| cam_turn | 11/20 | ORIG 12/20 | C (the explicit route never covers turn options) |
| obj_in_cam_quad | 55/78 | C 56/78 | explicit route 2 items (0/2), C otherwise |
| mv_objcam | 8/20 | ORIG 11/20, RAW 12/20 | C |
| mv_premise_dir | 3/9 | RAW 6/9 | C |
| mv_closest_cam | 4/17 | RAW 6/17 | C |
| mv_ego | 0/3 | RAW 1/3, ORIG 1/3 | C |
| mv_facing | 0/4 | RAW 1/4, ORIG 1/4 | C |

On multi-view items, adapter C's gain comes from camera trajectory: mv_traj 21/21 vs ORIG 5/21 and RAW 5/21. On the multi-view object subtypes, C is at or below RAW. This matches P3's G2 failure: C does not help object reasoning across 3 or more views.

The multi-view rows are the same for every arm except C, FULL and FULL_STAB, because ORIG, P1_ALONE and P2_ALONE all answer multi-view items with ORIG. RAW beats ORIG on multi-view items (31 vs 26/80); the idea6 adapter was trained on 2-view inputs.

## 5. Explicit route (diagnostics)

- **Eligibility:** 78/302 items qualify: 2 images, all four options directional, and at least one router produced an executable spec. 200 items meet the first two conditions; the routers abstain or fail to parse on the other 122 of those.
- **Router v3, gate outcomes on the 78 eligible items:**
  - 4 abstain (no frame or no letter; e.g. "no camera of image 1");
  - 3 fail the stability gate (2 of the 3 had the right letter);
  - 20 fail the frame-fit gate: 17 by the verifier (14 had the right letter) and 3 by the audit (2 had the right letter);
  - **46 accepted, 41/46 correct (89.1 %, Wilson [77.0, 95.3])**.

  On the same 46 items, RAW gets 16, ORIG 14 and C 18. By type, the accepted items are obj–obj 41/44 and cam–obj 0/2.
- **The 5 accepted errors:**
  - 2 obj_in_cam_quad items framed at the image-2 camera (p0t-0085, p0t-0119);
  - 1 observer item (p0t-0267);
  - 2 premise_dir items (p0t-0284, p0t-0298).

  The verifier gave all 5 a P(yes) of at least 0.977.
- **Frame-fit rejections of answers with the right letter, by subtype:**
  - ego 6/8;
  - observer 6/7;
  - premise_dir 2/2;
  - facing (audit) 2/2.

  This is the same pattern as on dev (ego, observer, premise_dir, facing). On P0 wording the verifier at τ = 0.95 is too strict. FULL_STAB drops it: coverage rises to 66, with 57/66 correct.
- **Router L8 (P2), accepted answers:**
  - 31 accepted, 27/31 correct (87.1 %).
  - Rule l8>v3 or v3>l8: 48 accepted, 42/48 correct. That is +1 item over v3 alone, which is not significant and was not chosen (dev tie, list order).
  - On P0 wording, L8 covers fewer items than v3. P2's advantage was exact parsing on its own benchmark; here fewer of L8's parses pass both gates.
- **Option normalizer (diagnostic):**
  - It covers 200 two-image test items with all-directional options.
  - On the 180 where `frames_v3` can parse P0's `options_canonical`, the angles agree on 179/180.
  - The one disagreement is p0t-0227 (ego). The explicit route did not answer it (no router produced an executable spec), and FULL answered it with C (correct), so it affects no score.
  - On the other 20, `frames_v3` cannot parse the canonical word (e.g. "backward"), as on dev.

## 6. Rerun noise (PLAN §6)

Measured on P0 dev with the exact test job configuration (two complete dev passes):

- **VLM arms:** raw, orig and c were each 100/100 identical between run 1 and run 2.
- **Routing:** v3 and L8 were 100/100 identical.
- **Explicit route:** extraction, verifier and facing changed 2/28 eligible items between passes.
- **FULL:** 99/100 identical (1 flip, p0d-0094).

What this means for the test:

- **Expected rerun flips:** about 3 for any composed arm on the 302 test items (95 % upper bound about 16, from the Wilson bound on 1/100), and about 0 for RAW/ORIG/C (upper bound about 11).
- **No test rerun:** the test was not rerun (one run, as pre-registered). So test noise is the dev estimate, not a test measurement.
- **GPU type:** the same arms run by P3 on A100-80GB agree with this configuration on only 96–97/100 dev items. Round-1 numbers from other GPU types (e.g. P0's ORIG 45/100 on dev vs 42/100 here) are not directly comparable.

## 7. Held-out hygiene, overlap and deviations

- **Test scenes:** 145 (80 ARKitScenes videos, 65 Hypersim scenes); the ids are in `results/test_diagnostics.json["test_scenes"]`.
  - The ARKit test scenes share 0 videos with P3's 260 training and internal-dev ARKit videos (`idea10_multiview_adapter/data/{train,dev}_scenes.txt`, checked here). P3 also reports 0 shared visits with P0's whole pool.
  - The other components' training data (idea6 ORIG adapter, P2 router) were not re-checked against P0's scenes here; P1's frames and gates have no trained parameters beyond the frozen verifier prompt and τ.
- **Dev only for rules:** P0 dev was used only to choose rules, and it had already been an evaluation set for P3 and P5. Every claim above comes from the sealed test.
- **Deviations, all recorded before test unless noted:**
  1. One dev explicit-route attempt started before routing had finished and ran on the stale 4-item smoke payload. It was discarded unused (`results/discarded/`, about $0.3), and the script was fixed (pipefail, stale-payload removal, a route-file check).
  2. FULL_STAB was added after dev as an exploratory secondary arm (PLAN Addendum D1, hash-locked before test). It was not in the primary family.
  3. The first launch of `run_test.sh` failed with "permission denied" (the file was not executable) before any step ran. It was relaunched once with `zsh run_test.sh`, so no test step ran twice.
  4. `diagnostics.py` was written after the test. It only reads `results/test_report.json` and the test items, and changes no scores.
- **Lock:** `lock.json["system"]` hashes PLAN.md, all code, the dev rules and dev results, 25 read-only upstream files, model revisions, and P0's sealed hashes. `make_lock.py check` passes after the test.

## 8. Proposal: one locked MMSI-Bench run (for Zhengfei to decide; not run here)

The P0 test supports FULL over both ORIG (+14.2 pp) and RAW (+25.2 pp), so a single MMSI run is justified. Proposed protocol:

1. **Freeze everything as locked here:**
   - `lock.json["system"]`: code, rules R* = v3 and A2* = A3* = c, gate thresholds, the option normalizer, decoding, the L40S job configuration and model revisions.
   - No change after seeing any MMSI item.
   - Write `MMSI_PLAN.md` plus an MMSI lock before opening the data. The run would be done by a fresh session that is allowed to open MMSI.
2. **Arms:** RAW, ORIG and FULL as primary; C and FULL_STAB as secondary.
   - Primary: FULL vs ORIG and FULL vs RAW, exact McNemar with Holm at .05, Wilson intervals, scene-cluster bootstrap where MMSI has scene ids.
   - Report all of MMSI's own categories, including the ones that get worse.
3. **Choice of primary (Zhengfei's decision):**
   - **Recommendation: keep FULL as primary.** All of its parts were locked before any held-out data. Frame-fit is the safeguard against routing errors, and wording unlike P0's makes routing errors more likely: on P1's own benchmark the gate rejected 46/54 mismatched frames.
   - **Alternative: make FULL_STAB primary.** It was defined before test and beat FULL on test (10/0). But it was discovered on dev and drops that safeguard.
4. **Expected limits, to be stated in the MMSI plan:**
   - The explicit route covers only 2-image items with all-directional options.
   - The option normalizer was written on P0 wording, so its coverage on MMSI is unknown and should be reported as a diagnostic, not tuned.
   - On P0, the gains come from object–object items (explicit route) and camera-trajectory multi-view items (adapter c). If MMSI has few of either, expect a smaller gain.
   - On P0, adapter c is at or below RAW on multi-view object subtypes.
5. **Cost estimate:** VLM arms are cheap (under $1 for 302 items × 3 arms here). Extraction cost about $0.065 per dev item and dominated test spend. The total should be about $5–15, depending on how many MMSI items are eligible.

## Files

All in `idea10_integration/`:

- **Plan and lock:** `PLAN.md` (pre-registration + Addendum D1), `lock.json`.
- **Code:** `common.py`, `build_inputs.py`, `modal_text.py`, `modal_extract.py`, `modal_vlm.py`, `score.py`, `make_lock.py`, `run_explicit.sh`, `run_test.sh`, `run_vlm_dev.sh`, `run_route_dev.sh`, `spend.py`, `diagnostics.py`.
- **Dev results:** `results/dev_rules.json`, `dev_report.json` (per-item rows), `dev_noise.json`, `dev_runs.json`, `dev_explicit_p2.json`.
- **Test results:** `results/test_report.json` (per-item rows), `test_runs.json`, `test_explicit_p1.json`, `test_poses.json`, `test_diagnostics.json`, plus the raw run directories listed in §2.
- **Logs:** `logs/`.
