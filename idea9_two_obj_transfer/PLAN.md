# Idea 9: fresh validation of high-recall × 3D-identity grounding, real-photo check, gated MMSI bridge

Pre-registration, written 2026-11-30, **before** cohort_v3 is built and before any model sees cohort_v3 or Stage B data.
`idea8_two_obj_routing/` and all earlier folders are read-only. All new files live in `idea9_two_obj_transfer/`.
Budget: $12 on Modal L40S. **MMSI-Bench is not opened in Stage A or B.** Stage C is a written proposal only; it runs only on the user's explicit approval.

## Locked system under test (from `idea8_two_obj_routing/lock.json["recall"]`; nothing re-tuned)
- Extractor: `idea8_two_obj_routing/modal_recall.py::extract_recall`, sha256 `24066f17…`, called unchanged from an idea9 driver (`run_stageA.py`). The driver checks every locked hash before submitting.
- Candidate subset: sources {qwen, qwen640, gdino2, qtile}, all 3 SAM masks.
- Selector: identity (d_rel 0.15, occ_tol 0.10, τ_lo −2), `identity.py` sha256 `bb238aca…`.
- Readout: `analyze.py` (sha256 `47f13364…`), variant `dp`. Router v2 (`a013c3aa…`).
- Locked gate (G3): stability s4 ≥ 0.8 ∧ s1 ≥ −2.
- Fallbacks and router replication: `idea8_two_obj_routing/modal_pilot.py::extract` (sha256 `1c486672…`, recorded now), called unchanged from the same driver. It produces router parses for **all** questions (G1″), F1 (raw Qwen3-VL-8B), F1p, F2 (Idea 6 Act 8 LoRA + pose text), and the pilot fusion grounding (reported only).

## Stage A: cohort_v3 (Hypersim, fresh)
**Cohort** (`cohort_v3/build_v3.py`). Built from the unspent pool `idea8_two_obj_routing/cohort_v2/candidates.jsonl` with the `PLAN_identity.md` protocol:
- excludes every frame pair and (scene, {A, B}) pair in cohort or cohort_v2, and every object excluded by earlier audits;
- filters, quotas (24 cross-view: 8 per frame type, 4 div / 4 non-div; 8 co-visible 3/3/2) and caps (2 cross, 1 co-visible per scene) are imported unchanged; new seed `idea9-cohort-v3`;
- recognizability audit of new objects from GT-mask crops before any inference; excluded objects are replaced by re-running the build; shortfalls accepted, caps not raised;
- gold letters balanced; frozen by hash (`cohort_v3/freeze.json`) before questions are written.
- Pool check (done): 32,129 eligible candidates, 48 scenes, every slot has ≥ 24 scenes. Note: all pool scenes come from the pilot's scene selection; most also host earlier items (different frames/objects). Reported stratum: scenes with no earlier item.

**Questions.** A separate agent that never sees the router, earlier question sets or the gold answers writes 2 questions per item plus 12 underspecified ones, from the same brief as `router_eval_r/brief.md`. Hand-reviewed before inference; exclusions recorded. The k = 1 question drives everything.

**Gates** (criteria identical to `PLAN_identity.md`; evaluated once):
- **G1″** router v2: full tuple ≥ 90% with Wilson LB ≥ 80%, frame type ≥ 95%, underspecified flagged ≥ 75%.
- **G2** cross-view grounded accuracy (locked config) ≥ 65%, ≥ +20 pts over the better of F1/F2, scene-cluster bootstrap 95% CI of the paired difference with lower bound > 0. Exact McNemar p reported.
- **G3** locked gate: accepted ≥ 85% at coverage ≥ 40%; hybrid ≥ pure-grounded and ≥ pure-fallback + 15 pts; accepted accuracy > coverage-matched random gate p95. Pass with either fallback counts.

**Secondary, pre-registered abstention signal (kept separate from G3).** Chosen on spent dev data only (`dev/margin_dev.py`, `dev/margin_dev.json`):
- *identity margin* = min over roles of [log-odds(selected) − max log-odds of any candidate lifted farther than 0.15·|X| from the selected point and its mate].
- Rule: locked gate ∧ margin ≥ **1.0**.
- Dev: AUROC 0.58 (s1: 0.58); accepted 35/38 (92.1%) at 48% coverage vs random-gate p95 92.1%. Prior is weak.
- Disclosure: the first dev selection rule (coverage ≥ 50% and hybrid ≥ pure-grounded) admitted only the trivial threshold, so after one look it was replaced by "higher AUROC signal; max accepted accuracy at coverage ≥ 40%".
- Success on cohort_v3: accepted ≥ 85% at coverage ≥ 40% **and** above the coverage-matched random-gate p95. Reported, not gating.

**Reported, not gating:** pilot fusion rule; oracle-mask arm; 3D-loc / mask recall on GT role-views; error attribution per cross-view miss (router / no candidate / wrong instance / geometry with oracle also wrong); scenes-without-earlier-items stratum.

## Stage B: real-photo domain check (needs a data download; asked separately)
Purpose: does the locked extractor + identity selector survive real photos without tuning? Not an MMSI source.
- **Proposed data: ARKitScenes** (Apple; real iPhone/iPad indoor captures with gravity-aligned poses, depth and labelled 3D boxes; not among MMSI's sources). Assets per scene: `vga_wide` 640×480 frames + intrinsics, `lowres_wide.traj`, `lowres_depth`, `annotation`. About 12–16 validation scenes. Caveat: ARKitScenes is in Omni3D and other spatial training mixes, so it carries the same contamination caveat as Hypersim for the base model (shared by all arms).
- **Cohort:** about 20 items (16 cross-view, 4 co-visible; ego / cardinal / observer), built with the same label rules: gold from 3D box centers; visibility from projected box center + depth test + ≥ 4,000 px projected box area; uniqueness of class names in both views; margins ≥ 10°/15°, distance ≥ 0.5 m; views overlap ≥ 15%. Questions: canonical templates (router already validated; G1 not assessed here). No oracle-mask arm (no instance masks); oracle = GT box centers.
- **Run:** same driver, same locked extractor and F1/F2 code.
- **"No catastrophic collapse" criterion:** cross-view grounded accuracy ≥ 50% **and** not below the better of F1/F2 by more than 1 item. Reported: 3D-loc recall against box centers (hit if within max(0.10·|X|, half the box's horizontal diagonal)).

## Stage C: MMSI-Bench `Pos. Obj.–Obj.` proposal (write only, then stop and ask)
Proposed only if **G2 passes** on cohort_v3 **and** Stage B meets the no-collapse criterion. (This is the user's condition for this track; `PLAN_identity.md` also required G3. G3's result decides whether the MMSI protocol uses the locked gate or pure grounded with F2 only on router/detection abstentions.)

## Costs (L40S ≈ $1.95/h; dev extraction ran 1.6 GPU-min per item)
| Step | GPU time | Est. cost |
|---|---:|---:|
| A: smoke (1 item, both calls) | ~6 min | $0.2 |
| A: locked extractor, 32 items | ~52 min | $1.7 |
| A: router-all + F1/F1p/F2 + pilot grounding, 32 items | ~18 min | $0.6 |
| B: both calls, ~20 items | ~45 min | $1.5 |
| Contingency (cold starts, one retry) | | $1.0 |
| **Stages A+B** | | **≈ $5** |
| C (if approved later): 94 MMSI items | ~2.5–3 h | ~$5 |

---
## Addendum A1 (2026-11-30 06:20, after build, before questions and inference): cohort_v3 as frozen
- Two audit rounds: 8 of 24 new objects excluded (`cohort_v3/qa_exclusions_v3.json`; audit sheets in `cohort_v3/audit/`).
- **25 items, not 32**: 17 cross-view (11 divergent, 6 non-divergent; ego 8, cardinal 6, observer 3) + 8 co-visible, across 18 scenes (2 with no earlier item). Unfilled: cross cardinal/non-div 2, observer/div 1, observer/non-div 4. Cause: per-scene caps and the 15% view-overlap filter (2,618 rejections). Per protocol the shortfall is accepted and caps were not raised.
- Consequence: G2 is tested on 17 cross-view items. Its criteria are unchanged.
- Frozen: `cohort_v3/freeze.json` (items sha256 `21c34902…`).

---
## Addendum A2 (2026-11-30 07:05): Stage A outcome (scored once; nothing re-tuned)
Runs: `results/idea9_recall_full_cohort_v3_20261130_062703` (locked extractor), `results/idea9_pilot_full_cohort_v3_20261130_062703` (router-all, F1/F1p/F2, pilot fusion). Report: `results/idea9_recall_full_cohort_v3_20261130_062703/stageA_report.json`.
- **G1″ PASS.** Tuple 49/50 (Wilson [0.895, 0.996]); frame 49/50; underspecified flagged 11/12.
- **G2 PASS.** Cross-view grounded **14/17 (82%)** against F2 5/17 and F1 5/17: +53 pts, scene-cluster CI [0.27, 0.75], McNemar p = 0.004 (9 vs 0).
- **G3 (locked gate) PASS.** Coverage 21/25, accepted 19/21 (90.5%) against a random-gate p95 of 81%. Hybrid 19/25 equals pure-grounded and beats pure F1/F2 (7/25) by +48 pts.
- **Secondary identity-margin signal FAIL.** Accepted 9/11 at 44% coverage against a random p95 of 91%. AUROC 0.34 (s1: 0.61).
- Stage C condition: G2 met. Stage B is still pending (needs a data-download approval).

---
## Addendum B1 (2026-11-30, after the download approval; written before the Stage B cohort is built and before any inference on it)
Data access and conventions (checked on two scenes before building; overlays `stageB/verify_*.png`):
- ARKitScenes **Validation** videos with `sky_direction = Up` and 3DOD annotations: 189 videos from 66 visits. One video per visit, the first 36 visits in sha256 order (seed `idea9-stageB-v1`) → `stageB/scenes.json`.
- Downloads: `lowres_wide.traj` and the 3DOD annotation per scene in full. From `vga_wide.zip`, `lowres_depth.zip` and `vga_wide_intrinsics.zip` only the needed members, fetched with HTTP range reads (each vga zip is about 2 GB; nothing else is fetched).
- Boxes are `obbAligned` (metres, z-up world = trajectory world). The trajectory is world-to-camera axis-angle (OpenCV axes). The annotation `objectId` is not unique, so the object id is the list index.
- Keyframes every 2 s of the 10 fps trajectory. Depth matches the pose exactly; the 640×480 frame is the nearest one within 20 ms (vga is 30 fps and can sit about 16 ms off the pose).

Cohort rules (replacing the outline in "Stage B" where they differ):
- Visibility uses the low-res depth pixels whose back-projection falls inside the box (padding 2 cm, floor contact dropped), counted in 640×480 pixels. This replaces "projected box center + depth test + projected box area", which would count occluded box area.
  - Visible: ≥ 1,500 px, not touching the image border, box center projects into the image.
  - Gone: < 20 px.
  - Every named object needs ≥ 4,000 visible px.
  - Thresholds, margins (≥ 15° / 10°), distance (≥ 0.5 m), yaw (≥ 15°), view overlap (≥ 15%, depth-based) and class uniqueness across both views are as in idea8.
- Classes: all 17 ARKitScenes 3DOD classes. Names in questions: `tv_monitor` → "TV", `washer` → "washing machine", others verbatim.
- Quotas: cross-view ego 3 div / 3 non-div, cardinal 3/3, observer 2/2 (16); co-visible ego 2, cardinal 1, observer 1 (4). Caps: 2 cross-view and 1 co-visible per scene, not raised. Hashed candidate order; gold letters balanced. Shortfalls accepted.
- Recognizability audit of every named object from crops before any inference, as in Stage A; exclusions are replaced by re-running the build.
- Images stay at native 640×480 (Hypersim was 1024×768).
- Questions: canonical templates only (k = 1), no underspecified set. The router's parse is reported; G1 is not assessed here.

Arms and metrics:
- **Oracle arm added (reported only):** the depth-inside-box pixels, upsampled to 640×480, are passed as oracle masks. They are coarse (256×192 resolution), so an oracle miss may be a mask artifact.
- 3D-loc recall is measured against the oracle-mask lift, as in Stage A. This replaces the plan's "against box centers", because the VGGT frame is not metric-aligned to the GT frame. Mask recall @0.3 against the coarse masks is reported with that caveat.
- **No-collapse criterion unchanged:** locked-config cross-view grounded accuracy ≥ 50% **and** ≥ (better of F1/F2) − 1 item. Locked-gate numbers are reported, not gating.

---
## Addendum B2 (2026-11-30, after the first Stage B build; still before any model inference on Stage B data)
- **What happened:** the B1 pool (36 Validation scenes, 2 s keyframes) produced only 3 items. 247 candidates came from 14 scenes, but 104 of the 106 cross-view frame pairs share essentially no visible content (median depth overlap 0). The overlap measure itself checks out: self-overlap 1.0, adjacent keyframes 0.2–0.5. The ≥ 15% overlap rule is kept, because VGGT cannot register non-overlapping views.
- **Pool change.** Keyframe stride is 1 s. Scenes are taken in a fixed order:
  1. all 66 Validation visits with upright video;
  2. then the 498 Training visits with upright video.

  Within each fold the order is sha256 (same seed), one video per visit. Scenes are processed in batches, rebuilding after each batch, until every quota slot is filled or 300 scenes have been processed; any remaining shortfall is accepted. The stopping rule depends only on the build, never on model outputs.
- **Contamination:** Training-fold scenes are as likely as Validation scenes to be in base-model training mixes (Omni3D uses both). The caveat is shared by every arm, and per-fold results are reported.
- The overlap check now also runs during candidate enumeration, for speed. The criterion and threshold are unchanged. Everything else in B1 is unchanged.

---
## Addendum B3 (2026-11-30, recognizability audit round 1; still before any inference)
- The 300-scene limit was reached: 19 items, with 1 cross-view divergent cardinal slot unfilled (accepted).
- **Audit round 1.** Contact sheets are in `cohort_b/audit/`. 9 of 45 objects were excluded (`stageB/qa_exclusions_b.json`), mostly because the box does not cover the named object in that view (e.g. a "bathtub" box on a wall, a "dishwasher" hidden behind bar stools).
- **Upright rule added.** Some videos marked `sky_direction = Up` contain rotated frames: one item had roll 176°, two had −87°. Keyframes now need |camera roll| ≤ 30°, measured from the gravity direction in the camera frame. MMSI and Hypersim images are upright, and the pre-registered "no rotated input" intent was implicit in choosing `Up` videos. Objects seen only in rotated frames were not audited.
- Rebuild with the same rules; new objects are audited in round 2.

---
## Addendum B4 (2026-11-30 12:02, cohort_b frozen; before any inference)
- Audit rounds 2 and 3 excluded 2 of 12 and 0 of 3 objects. The final rebuild reproduced the same items (sha256 `d28a507e…`).
- **16 items**, not 20: 12 cross-view (ego 3 div / 3 non-div, observer 2/2, cardinal 0/2) and 4 co-visible (ego 2, cardinal 1, observer 1), from 12 scenes (3 items from Validation, 13 from Training). Unfilled: cross-view cardinal div 3, non-div 1. The main rejection was too-small objects (38). Shortfall accepted per protocol.
- The no-collapse criterion is applied to the 12 cross-view items: grounded ≥ 6/12 **and** ≥ (better of F1/F2) − 1.
- Questions are the canonical templates (`questions_b/paraphrases.jsonl`, sha256 `a07e6ad2…`, in `lock.json`).

---
## Addendum B5 (2026-11-30 12:35): Stage B outcome (scored once; nothing re-tuned)
Runs: `results/idea9_recall_full_cohort_b_20261130_120159` and `results/idea9_pilot_full_cohort_b_20261130_120159`. Report: `.../stageB_report.json`.
- **No-collapse criterion MET.** Cross-view grounded is **12/12**, against F2 6/12 and F1 5/12, so ≥ 6/12 and ≥ best − 1. Scene-cluster CI of the difference vs F2 is [0.15, 0.83], McNemar p = 0.031 (6 vs 0).
- Co-visible 2/4: one confident wrong instance, and one no-candidate abstention. All arms miss that second item, and its oracle answer disagrees with the box-center gold, so the gold may be ambiguous.
- Oracle 15/16. 3D-loc recall 39/40 and mask recall 38/40 (against the coarse masks).
- Router parses 16/16. "G1_pass = false" in the report is an artifact of having no underspecified questions; G1 is not assessed in Stage B.
- Locked gate (reported only): coverage 15/16, accepted 14/15, equal to the random-gate p95 (0.933). The base rate is too high for the gate to show anything here.
- Stage C condition (G2 on cohort_v3 and Stage B no-collapse) is met. The Stage C protocol is drafted in `STAGE_C_PROPOSAL.md`. **MMSI not opened.**

---
## Addendum C1 (2026-11-30): Stage C adapters frozen (no MMSI access)
See the "C1 outcome" section of `STAGE_C_PROPOSAL.md`. Blind held-out option wordings parsed 159/161; the Stage A/B replay through the adapter is identical, 41/41. The files are frozen in `lock.json["stageC"]`. The Stage C success criterion is unchanged: hybrid-F1 − F1 ≥ +10 pts and exact McNemar p < 0.05.

## Addendum C2 (2026-11-30): Stage C outcome on MMSI `Pos. Obj.–Obj.` (one run, scored once; nothing re-tuned)
- Bundle: 94 two-image items, answer-free, hash in `lock.json["stageC"]["bundle_sha256"]`. Smoke on 2 items, then one full run per call.
- Infrastructure: the first full grounding call died at item 34 on a local DNS loss (`modal.exception.ConnectionError`, log kept as `results_stageC_full_recall_attempt1_connectionerror.log`); no output was saved or read. It was rerun unchanged once on the user's instruction. The pilot call succeeded first time.
- Predictions for all arms were written and hashed (`predictions_sha256` b10aaa78…) before the answer column was read. Report: `stageC/stageC_report.json`.
- **Primary: hybrid-F1 26/94 (27.7%) vs F1 27/94 (28.7%); diff −1.1 pts, discordant 4 vs 5, McNemar p = 1.0, bootstrap CI [−7.4, +5.3] pts. SUCCESS = false. Null transfer result.**
- Coverage 23/94 (24.5%). Paths: router `unknown` 55, options unmappable 8, no candidate 4, option ambiguous 3, gate reject 1, accepted 23. Covered subset: grounded 7/23 vs F1 8/23. Fallback subset: F1 19/71.
- Sanity: F1 28.7% and F2 25.5% are within ±6 pts of idea6's published numbers.
- Post-hoc attribution of the 16 accepted-wrong items (`stageC/attribution_posthoc.json`): frame mismatch 13, wrong instance 2, geometry 1. The main gap is that the locked cardinal frame reads every premise as "C is due north of A". MMSI premises use other directions, facing/orientation statements, or a different object pair.
- Per the pre-registration, there is no second run and no re-tuning.
