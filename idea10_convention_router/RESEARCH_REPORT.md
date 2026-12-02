# idea10 P1: convention-aware frames and a frame-fit gate

## Final status (2026-12-01): all three pre-registered gates PASS on the held-out test (one locked run)
**Held-out test:** 54 object questions (27 cross-view / 27 covis) from 21 fresh Hypersim scenes, plus 30 abstention questions. Wordings were written blind and checked by hand. Each step ran once. Report: `test/results/test_report.json` (per-item rows).

| Gate (pre-registered) | Criterion | Observed | Result |
|---|---|---|---|
| **G1 routing** (router v3) | executable ≥ 90% with Wilson LB ≥ 80%; abstention ≥ 75% | executable **54/54** (Wilson [0.934, 1.0]); abstention **30/30** | **PASS** |
| **G2 accepted accuracy** (A3 = router v3 + new frames + stability + frame-fit) | ≥ better of F1/F2 on the same items + 20 pp, McNemar p < .05, coverage ≥ 40% | **47/50 (94%)** vs F2 13/50 (26%) and F1 12/50: **+68 pp**, McNemar p = 1.1e-9 (35 vs 1), scene-cluster CI [+54, +80] pp; coverage **50/54** | **PASS** |
| **G3 frame-fit gate** | rejects ≥ 80% of deliberately mismatched parses and accepts ≥ 80% of correct ones | rejects **46/54 (85%)**; accepts **54/54** | **PASS** |

**Arms on the 54 object questions:**

| Arm | Correct |
|---|---|
| A0, old router + old frames (the locked idea9 pipeline) | **16/54** |
| A1, old router + regex direction/turn + new frames | 25/54 |
| A2, router v3 + new frames | **47/54** |
| Oracle (gold spec, GT masks, GT facing) | 52/54 |
| F1, raw Qwen3-VL-8B | 12/54 |
| F2, Act 8 adapter + pose text | 16/54 |

**Hybrids** (accept, else fall back):
- A3 else F2: **50/54**. Against the old pipeline's hybrid (A0 else F2, 21/54): McNemar p = 3.7e-9 (29 vs 0), CI [+40, +67] pp.
- A3 else F1: 47/54. Against F1 alone: 12/54.

**Per convention** (A2 correct / n; A0 in parentheses):

| Convention | A2 (A0) |
|---|---|
| card_camera | 6/6 (0) |
| card_facing | 6/7 (2) |
| card_rel_north | 3/3 (3) |
| card_rel_other | 7/8 (0) |
| query-from-premise | 2/3 (0) |
| reversed | 2/2 (0) |
| ego | 8/9 (8) |
| obs_compass | 2/3 (1) |
| obs_object_facing | 1/1 (0) |
| obs toward | 2/3 (2) |
| obs turn | 8/9 (0) |

By stratum: cross-view 25/27 (A0 10/27); covis 22/27 (A0 6/27).

The old pipeline is correct only where the convention matches its locked assumptions (north premise, ego, toward-facing). This reproduces the MMSI failure mode on fresh data. The new frames fix it.

**Errors and caveats (stated plainly):**
- **A2's 7 misses.**
  - 4 abstentions: no candidate passed the identity check for picture, table, sink or bed. They go to the fallback.
  - 3 accepted-wrong: one ego item where the oracle is also wrong (geometry near the boundary), and two observer items that are correct with oracle masks (most likely a wrong instance).
  - None was a routing error.
- **G3 weak spots.** The gate catches only 8/13 target/anchor swaps and 3/6 premise-subject swaps. Role-level errors remain its weak spot, as on dev.
- **Abstentions:** 19/30 came from the LLM's own unknown/unsupported label; 11/30 came from the deterministic guard (missing premise 4, missing standing position 3, ego without an image 3, person slot 1).
- **Facing:** 6/7 facing-premise questions were correct with predicted facings, but n is small. On dev the estimator was within 30° on only 17/26 objects. Facing remains the weakest component.
- **Optimism.** The test conventions and wording style come from the same generator family as dev (a different writer, scenes and objects). Router v3 was tuned on dev wordings, so 54/54 routing on blind but stylistically similar wordings may not transfer to MMSI-style wording.
- **Domain.** Hypersim only; ARKitScenes is not included. n = 54 is small.
- **Scenes.** 13 of the 21 test scenes are in P0's Hypersim pool (P0-dev side; Addendum T2). P0 may use them for dev items, never for its test.
- **No MMSI run was made.** Whether MMSI is warranted is the user's decision. A locked MMSI run of A3 else F2 is the natural candidate, but that belongs to P6 / Zhengfei.

**Modal spend:** about **$5 of $12**, estimated from run timings.
- Dev: about $1.6.
- Test:
  - routing (84 questions);
  - extraction of 54 items in 2 calls, about 90 L40S-min;
  - verifier on 116 pairs;
  - 8 facing crops;
  - F1/F2 on 54 items;
  - one extractor smoke on a dev item.

**Done:**
- **Frame layer** (`frames_v3.py`).
  - Covers 8-way relation premises (including other object pairs), object-facing and camera-facing premises, observers facing toward / away / object-facing / compass / camera with turns, and ego frames for any camera k.
  - **135/135 unit tests pass** (synthetic geometry, random rigid transforms). Three sign mutations are each caught.
  - Reproduces 120/120 legacy golds.
- **Router v3** (`router_v3.py`, `SCHEMA.md`). Prompt revision 1 is final.
  - Dev: executable **386/395**, abstention **114/120**. Router v2: 121/395 and 98/120.
  - Bridge to P2's schema: `from_p2`.
- **Frame-fit gate** (`framefit.py`): clause audit + back-translation verifier, τ = 0.95 by the pre-registered rule.
  - Dev: accepts **444/475** correct (question, parse) pairs (93.5%) and rejects **565/648** mismatched pairs (87.2%).
  - The audit alone rejects 0/53 target/anchor swaps; with the verifier, 46/53. Premise-subject swaps: 28/38.
  - Both dev thresholds of G3 (≥ 80% each) are met.
- **Pipeline** (`pipeline_v3.py`): reproduces idea9 Stage A exactly.
- **Frames ceiling on dev** (gold parse; `results/dev_frames_ceiling.json`): predicted evidence 961/1117, oracle masks 1110/1117.
- **Facing estimator** (`orientation.py`): 17/26 within 30° on dev. **This is the weakest component** (details below).
  - Facing-premise questions after both gates: card_facing 9/13 accepted correct, obs_object_facing 7/10.
- **Lock:** `lock.json["system"]`, written 2026-12-01 13:50, before any test data. It hashes the code, the prompt, τ, and the read-only upstream idea8 files; those match idea8's own locks.

**Modal spend:** about **$1.6 of $12**, estimated from run timings (not a billing figure).
- Router smoke, full v2+v3 router run, and router revision 1: about 6.5, 5.8 and 0.1 GPU-min of generation, plus model loads.
- Verifier: 19 s.
- Orientation: 26 crops.
- F1/F2: smoke plus a full run of 3 GPU-min.
- Verifier attempt 1 hung locally before any Modal app existed; it spent $0 and was rerun once.
- Several jobs waited 10–20 min for a GPU while other idea10 sessions held the workspace's L40S slots.

**Test cohort (built and locked 2026-12-01; no model has seen it).** Details in PLAN Addenda T1–T3.
- Fresh Hypersim scenes: 40 not in P0's pool on the P0-dev side, then 42 P0-pool scenes on the P0-dev side.
- Adapted idea8 builder with per-scene intrinsics, frames_v3 gold, and margin ≥ 15° that also agrees with OBB-centre gold.
- **54 object items: 27 cross-view / 27 covis, 21 scenes, 11 conventions.** Shortfall vs the 66 target: 12.
- 5 hand-audit rounds excluded 15 objects, one exterior camera and one exterior-only scene. Facing fronts: 11 confirmed, 6 set to "no front".
- Gold recomputed from the exported evidence: 54/54; minimum margin 15.3°.
- 30 abstention questions.
- A separate blind writer produced 84 wordings. All were checked by hand with no exclusions. No exact duplicates of dev wordings.
- 108 G3 pairs.
- `lock.json["test"]` hashes items, questions, gold, pairs, builder outputs, `modal_extract.py` (idea8 extractor with explicit phrases) and `test/run_test.py`.
- Downloads: about 0.7 GB of Hypersim range reads (ledger `data/hypersim_test/fetch_ledger.jsonl`).

**Test run:** approved by the user and run once (PLAN Addendum R1). Results are above.
- Runs:
  - routing `results/test_route_full_20261201_161200`;
  - extraction `results/test_extract_{a,b}_full_*`, merged into `results/test_extract_merged`;
  - verifier `results/test_verify_full_20261201_161353`;
  - facing `results/test_orient_full_20261201_173410`;
  - F1/F2 `results/test_vlm_full_20261201_173409`.
- Each step ran once. The only split was extraction into two halves, to avoid the 2-h timeout.
- Ego frames with k > 2 remain unit-tested only.

## Dev revision log
1. framefit audit, revision 1 (after the first audit-only dev check, before any model output):
   - "clockwise" no longer counts as unsupported;
   - facing cues need a directed verb ("looking at", not "looking from");
   - turn cues need a direction, and the parse turn must match it;
   - "turn to face the opposite way" counts as 180°.

   Result: accept-correct went from 386/395 to 394/395, and reject-mismatch from 255/395 to 302/395.

2. **Router v3 prompt, revision 0 → 1.** This is the first of at most 3 allowed revisions; revision 0 is saved as `results/router_v3_rev0.py`.
   - Revision 0 on dev: executable 352/395, abstain 112/120. Router v2 got 121/395 and 98/120; v2 + regex got 173/395 and 98/120.
   - Failures it targets:
     - compass-facing observers missing the north premise (14/25 wrong);
     - "about-face" emitted as compass facing (10/25);
     - reversed premises with subject and reference swapped (5/25);
     - "From the X" anchors (4/25);
     - camera-facing observers emitted as compass (5/25);
     - double questions not marked unsupported (7/12);
     - facing premises marked unsupported (5/30).
   - Change: slot instructions were rewritten and the few-shot examples replaced. Examples use objects and wordings that are not in the dev set (piano, easel, harp, coat rack, aquarium, hamper, kettle ...).
   - **Revision 1 on dev: executable 386/395 (97.7%), abstain 114/120 (95.0%).** This is optimistic because the prompt was tuned on these questions; the blind test is the check.
   - Remaining misses: compass-facing observers 4/25, clock questions 3/12, two-question items 3/12, facing premises 3/30, camera premise 1/30, reversed premise 1/25. A second revision is still allowed but has not been used.

3. **Dev runs after revision 1:**
   - verifier → τ = 0.95 (rule: the largest τ with correct-pair acceptance ≥ 85%);
   - pipeline arms (`results/dev_route_rev1_full_20261201_120947/dev_score.json`);
   - F1/F2 (`results/dev_vlm_full_20261201_132032`);
   - G2 preview (`.../g2_dev.json`).

   The system was locked after these runs. No further dev changes were made.

## Hygiene notes
- MMSI was not opened. While looking for raw Hypersim data I ran `ls data` once. That printed the top-level file names in `data/`, including the MMSI files. No MMSI file was opened or read, and nothing under `data/images/` was listed.
- P0's `idea10_proxy_bench/test/` was never read. Only its `PLAN.md` and the top-level listings of `dev/` and `data/` were read, for coordination.
