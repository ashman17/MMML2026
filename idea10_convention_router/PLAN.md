# idea10 P1: convention-aware frames and a frame-fit gate for the explicit two-object pipeline

**Status: DRAFT, not locked.**
- Written 2026-12-01 before any held-out data exists and before any full model run.
- Thresholds marked *(dev)* are fixed from dev data only, by the rules stated here. `lock.json` will be written after dev tuning and before the test cohort is built.
- MMSI-Bench is never opened. No step of this plan ends in an MMSI run.
- Earlier folders are read-only and are only imported. Their locked files are hash-checked by the drivers.

## Motivation
On the one locked MMSI run of the idea9 pipeline:
- 55 of 94 items were unrouted.
- 13 of the 16 accepted errors were frame-convention mismatches.

This is quoted as aggregate motivation only. The cardinal frame hard-codes "premise object is due north of the anchor". The observer frame hard-codes "facing the premise object". Ego frames allow only images 1 and 2. Nothing checks that the parse covers the question.

## Hypothesis
1. A generalized frame layer plus a router that outputs the premise direction or facing explicitly turns convention-varied questions into correct answers. The frame layer covers 8-way premises, object-facing and camera-facing premises, observers with arbitrary facing and turns, and camera-k ego frames.
2. A frame-fit gate, independent of the evidence-stability gate, rejects questions whose clauses the parse does not cover. Accuracy on accepted items is then high enough to beat the VLM baselines by a wide margin.

## Components (code in this folder; unit tests in `tests/`)
- **`frames_v3.py`: generalized frame layer.**
  - Every frame is a ground-plane basis. The answer is the nearest option angle.
  - North can be fixed by `relation(S, Q, d)`, `facing(S, d)` or `camera(k, d)`.
  - Observer = position object × facing (`toward`, `object_facing`, `compass`, `camera`) × turn (0/90/180/270). `away` = `toward` + 180.
  - Ego works for any camera k.
  - The 118 unit tests in `tests/` cover these with synthetic geometry and random rigid transforms. Mutation checks catch sign errors.
  - The layer reproduces all 120 legacy cohort golds exactly.
- **`router_v3.py`: router v3.**
  - Frozen Qwen3-VL-8B, text only, greedy decoding.
  - Flat JSON schema (`SCHEMA.md`), including `unsupported` and `unknown`.
  - The deterministic guard covers pronoun slots, missing slots and degenerate premises. It extends the router v2 guard.
  - Scoring is semantic: phrases are bound to gold roles leniently, then the parse must give identical bearings on 24 random worlds.
- **`framefit.py`: frame-fit gate.** It never sees images or geometry.
  - (a) Clause audit. Compass premise words, image references, facing verbs, a person's stance, turn cues and unsupported cues must each be consumed by the parse. Parse objects must occur in the question.
  - (b) Back-translation verifier. The parse is rendered as a canonical question. Qwen3-VL-8B, text only, is asked whether it asks the same thing as the original. The score is P(yes) from the Yes/No logits.
  - Accept iff (a) passes and P(yes) ≥ τ *(dev)*.
- **`pipeline_v3.py`: readout over evidence.**
  - Reuses the locked idea8/idea9 grounding unchanged: candidate subset, identity selector, up-vector RANSAC and the stability gate (s4 ≥ 0.8 ∧ s1 ≥ −2).
  - It now handles any number of named objects and object facings.
  - Replication check: on cohort_v3 it reproduces idea9 Stage A exactly (grounded 19/25, oracle 25/25, coverage 21/25).
- **`orientation.py`: object-facing estimator** (proposed; to be written and dev-tested). Two routes:
  - **Flat objects** (picture, TV, whiteboard, mirror-like, door). Facing = the thin horizontal PCA axis of the object's lifted mask points, signed toward the camera that sees the object. This matches the GT definition used by idea10_proxy_bench.
  - **Other objects.** Qwen3-VL-8B is shown a zoom crop and asked for the object's 8-way facing relative to that camera ("toward the camera", "away", "left", ...). The answer is mapped to the world through that camera's pose, then snapped to the nearest horizontal principal axis of the object's lifted points if within 30°.
  - Stability perturbs facings by ±10°.

## Data
**Dev** (`dev/`): the 120 spent cohort items (idea8 cohort and cohort_v2; idea9 cohort_v3 and cohort_b). That is 57 scenes, all used before. Every scene ID is listed in `dev/build_report.json`.
- `dev/build_dev_specs.py` generates 1,489 convention variants. Gold is recomputed from GT geometry with frames_v3. Each variant has margin ≥ 15° to every option boundary and query/premise ground distance ≥ 0.5. 1,117 variants carry gold.
- The 25 conventions are: ego k=1,2; cardinal relation with north, with another direction, reversed, and queried from the premise object; camera premise; facing premise; observer toward with turns 0/90/180/270; observer at the premise object; observer compass-facing; observer camera-facing; observer object-facing; 5 unknown kinds and 5 unsupported kinds.
- `dev/select_dev.py` takes a stratified sample of 515: 335 with gold, 60 facing variants for routing only, and 120 abstentions.
- The wordings were written by two separate subagents from answer-free descriptions (`dev/brief.md`). The writers never saw the router, the parser, the audit or any other question set. The joined file is `dev/questions.jsonl` with `dev/gold.jsonl`.
- Dev pipeline runs reuse the cached grounding evidence of the earlier runs, so no GPU is needed. Caveat: those candidates were generated for the original object names, not for the writers' synonyms. This is optimistic for dev. Test runs extract fresh evidence with the routed phrases.

**Deliberately mismatched (question, parse) pairs (dev).** Each correct dev parse gets one perturbed parse, from one of these:
- premise direction rotated by 45–180°;
- premise kind swapped (facing ↔ relation);
- ego view changed;
- turn dropped or added;
- target and anchor swapped;
- premise subject replaced by another named object;
- the legacy north-only reading of a non-north question.

The unsupported dev questions paired with their best executable mis-parse are added. Abstention items are not gated.

**Test (held out; built only after the lock):** a fresh cohort on fresh scenes.
- Scenes must be absent from every earlier idea folder. They must also be absent from idea10_proxy_bench's sealed test split, so that P6's test stays clean.
- P0's split is a fixed hash rule: a scene is in P0 dev iff `sha256("idea10-split|"+id) mod 100 < 25`. I would take my test scenes from the P0-dev side, from scenes that P0 has not placed in dev items if possible. I never read P0's `test/` folder.
- Target is about 60 object items, ≥ 50% cross-view, built with the idea9 Stage A/B construction rules (visibility, uniqueness, overlap ≥ 15%, upright, margins ≥ 15°).
- Conventions are spread over: non-north relation premises (≥ 15), north relation (≥ 5), camera premise (≥ 5), flat-object facing premise (≥ 8), observer with turn/away (≥ 10), observer compass-facing (≥ 5), and ego k=1,2 (≥ 10).
- About 30 abstention questions are added. Deliberately mismatched (question, parse) pairs are built from the test questions in the same way as for dev.
- Wordings are written blind by a separate subagent from answer-free specs. I check every one by hand before inference. No wording is reused from dev.
- Frames with k > 2 are unit-tested only. The cached and fresh evidence pipelines are 2-view, so a multi-view extractor is out of scope here and is reported as left.

## Arms
| Arm | Router | Frames | Gates |
|---|---|---|---|
| A0 old | router v2 (locked) | legacy (north-only / toward-only / k≤2) | stability |
| A1 new frames, old router | router v2 slots + regex direction/turn/image extraction from the question | frames_v3 | stability |
| A2 new router + new frames | router v3 | frames_v3 | stability |
| A3 + frame-fit | router v3 | frames_v3 | stability ∧ frame-fit |
| Oracle | gold spec | frames_v3 | GT masks, no gate |
| F1 | raw Qwen3-VL-8B, 2 images + MC | | |
| F2 | best adapted VLM = idea6 Act 8 `re10k_wb_lora_pose_text` (seed 42) + pose text, as in idea9 | | |

Hybrids send rejected or abstained items to F1 (primary) or F2.

## Pre-registered gates (test; evaluated once)
- **G1 routing.**
  - Router v3 semantic-equivalence accuracy on the blind convention-varied test wordings ≥ 90%, with Wilson lower bound ≥ 80%.
  - ≥ 75% of abstention questions abstain.
  - Router v2 is reported on the same items.
- **G2 accepted accuracy.**
  - On test object items accepted by A3, A3 accuracy ≥ (better of F1/F2 on the same accepted items) + 20 pp.
  - Exact two-sided McNemar p < .05 on those accepted items.
  - Coverage of A3 ≥ 40%.
  - The scene-cluster bootstrap CI of the difference is reported.
- **G3 frame-fit gate.**
  - It rejects ≥ 80% of deliberately mismatched (question, parse) pairs. This is the threshold given in the task, assessed on dev; the test set is reported as well.
  - It accepts ≥ 80% of correct parses. Without this condition a reject-all gate would pass.
- **Reported (not gating):** A0 vs A2 vs A3 hybrid accuracy (McNemar, scene-cluster CI); per-convention accuracy; coverage vs accepted-accuracy curve over τ; error attribution (router / frame-fit miss / no candidate / wrong instance / facing estimate / geometry); oracle arm.

## Dev rules for free parameters
- **τ (verifier)** = the largest τ on a fixed grid {0.05, 0.1, …, 0.95} such that the gate accepts ≥ 85% of correct dev parses. Ties go to the higher mismatch rejection. The clause-audit regexes may be revised on dev only, and every revision is logged in this file.
- **Router v3 prompt.** At most 3 prompt revisions, each scored on the dev wordings. The few-shot examples never use dev objects or dev wordings. The final prompt is hashed in `lock.json`.
- **Orientation estimator.** The flat/other split rule and the 30° snap are fixed now. Only the VLM crop prompt wording may change, on dev.

## Statistics
- Wilson 95% intervals for every proportion, always printed as k/n.
- Exact two-sided McNemar for paired arms.
- Scene-cluster bootstrap (10k) for differences.

## Budget and compute (Modal L40S ≈ $1.95/h)
| Step | Est. GPU | Est. cost |
|---|---:|---:|
| Smokes (≤ 5 items each) | ~10 min | $0.3 |
| Dev: router v2+v3 on 515 questions, ≤ 3 prompt revisions | ~45 min | $1.5 |
| Dev: verifier on ~1,300 pairs | ~15 min | $0.5 |
| Dev: F1/F2 on 335 gold questions (baseline reference) | ~25 min | $0.8 |
| Dev: orientation crops | ~10 min | $0.3 |
| Test: fresh extractor on ~60 items (1.6 GPU-min/item) | ~100 min | $3.3 |
| Test: routers, verifier, F1/F2, orientation | ~30 min | $1.0 |
| Contingency | | $1.5 |
| **Total** | | **≈ $9** (cap requested: $12) |

## Open decisions (asked before the first full GPU run)
1. **Budget cap.** The task's `$[BUDGET]` was left unfilled.
2. **GT facings for the dev facing variants.** Options:
   - fetch the Hypersim instance OBBs for the 57 dev scenes (small metadata files, by range read as in idea8);
   - or label the facing of the dev objects by hand.
3. **Test scene source**, relative to P0's split (above). Also approval to download fresh Hypersim/ARKitScenes frames for the test cohort.

---
## Addendum D1 (2026-12-01, the user's answers; before any full GPU run)
- **Budget cap: $12 of Modal.** Spent so far: about $0.15 on a 5-question router smoke.
- **Full dev GPU run approved:** routers v2 and v3 on the 515 dev questions, then the verifier on the dev pairs. Text only; no held-out data.
- **GT facings for dev:** fetch the Hypersim instance OBB metadata for the dev scenes by range reads, as idea8 did, and pick the front axis by hand only where it is ambiguous. ARKitScenes dev objects use the annotation OBB in the same way.
- **Test scenes:** fresh scenes on the P0-dev side of P0's hash split only, that is `sha256("idea10-split|"+id) mod 100 < 25`. Scenes already used in P0 dev items are avoided where possible. P0's `test/` is never read. Only the needed frames are downloaded.

---
## Addendum D2 (2026-12-01, dev tuning finished; before the test cohort is built)
- **Router v3:** prompt revision 1 is final. Revision 0 is kept as `results/router_v3_rev0.py`. Revisions 2–3 were not used.
  - Dev: executable 386/395, abstain 114/120.
  - Router v2 on the same questions: 121/395 and 98/120.
- **Frame-fit gate.**
  - Audit regexes: revision 1, logged in RESEARCH_REPORT.md.
  - Verifier τ = **0.95**, by the pre-registered rule: the largest τ whose dev correct-parse acceptance is ≥ 85%.
  - Dev: accepts 444/475 (93.5%) of correct (question, parse) pairs and rejects 565/648 (87.2%) of mismatched pairs.
  - Verifier attempt 1 hung locally before any Modal app existed; it was killed and rerun once (`results/dev_verify_attempt1_note.txt`).
- **Orientation estimator:** the rule is as pre-registered (flat route if planar, else snapped VLM). The VLM prompt is unchanged. Dev: 17/26 within 30°.
- **F1/F2 baseline job:** `modal_vlm.py` copies idea8's F1/F2 code unchanged. On test, F2's pose text comes from the extractor's VGGT pose, as in idea9.
- **Test cohort extraction:** an idea8 `modal_recall.extract_recall` copy that takes explicit role → phrase maps from the router v3 parse, because the parse now names up to 5 objects. This is the only change to the extractor: candidate generation, SAM, verify and lift are unchanged. It will be written before the test lock and hash-locked with it.
- **Gates are unchanged:** G1, G2 and G3 as in the main plan.

---
## Addendum T1 (2026-12-01, test cohort build; before any item is frozen, worded or shown to a model)
This addendum is appended after `lock.json["system"]`, so it changes PLAN.md's hash. The test-stage lock records the new hash. Code, prompts and τ are unchanged.
- **Scenes** (`test/build/select_scenes.py`): 40 Hypersim scenes, all of them
  - 1024×768 centred pinhole;
  - absent from every earlier folder;
  - **not in P0's 150-scene pool**;
  - on the P0-dev side of P0's split.

  Of the 259 eligible scenes, 150 are in P0's pool. ARKitScenes is not used for now: every fresh ARKitScenes visit is in P0's pool.
- **Builder** (`test/build/build_test.py`): adapted from idea8 `build_v2`.
  - Thresholds are imported unchanged.
  - Projection uses per-scene `M_cam_from_uv`.
  - Gold comes from frames_v3, with margin ≥ 15° on visible centroids **and** the same answer with OBB centres.
  - Facing GT: thinner horizontal OBB axis, signed toward the viewing camera, then hand-reviewed.
  - Quotas: 66 object items, ≥ 50% cross-view, ≤ 3 items per scene.
- **Changes made after the first candidate enumeration and before any selection** (no model output was involved):
  - (a) stride 10 → 5 frames;
  - (b) confusable-group uniqueness narrowed to {table, desk, counter} and {cabinet, dresser, night stand, shelves, bookshelf}, plus idea8's per-class uniqueness;
  - (c) cameras with pitch > ~53° are skipped (one camera was vertical);
  - (d) the shortlist takes cross-view pairs first.

  Reason: the first pass yielded 12 scenes and 86 cross-view triples, too few for the quotas. Shortfalls are accepted. Caps are not raised.
- **Abstention questions:** 30, three per abstention kind, on test objects.
- **Wordings:** a new blind writer (a separate subagent) that sees only the answer-free test specs and the brief. Every question is checked by hand. Exact or near-duplicate overlap with dev wordings is checked.

## Addendum T2 (2026-12-01; first build pass; still before any item is frozen, worded or shown to a model)
- **What happened.** The first build on the 40 tier-1 scenes gave 42 items, only 12 of them cross-view (29%), with shortfalls in every convention.
  - The per-scene cap (3) binds: 17 scenes have candidates.
  - Cross-view candidates mostly fail the 15% overlap rule (84 dropped).
- **Changes. These are not tuned on any model output.**
  - (a) Assignment processes cross-view rows first, so covis items no longer fill a scene's cap before its cross-view items.
  - (b) The scene pool adds **tier 2**: the 42 P0-dev-side scenes that are in P0's Hypersim pool. This is within the user's approval ("P0-dev-side scenes, avoiding P0 dev items where possible"). Tier-1 scenes are used first. Tier-2 scenes may host P0 dev items. P0's `test/` and `queue_test.jsonl` are never read.
- The per-scene cap stays at 3. Shortfalls are accepted. The ≥ 50% cross-view rule of PLAN "Test" is reported as met or not met. It is not forced by relaxing filters.

## Addendum T3 (2026-12-01; cohort frozen; before wording or any inference)
- **Hand audit.** Five rounds on sheets (`test/build/audit/`; decisions in `test/build/qa_exclusions.json` and `facing_review.json`). Excluded:
  - 15 objects: mislabelled or poorly visible masks (a cushion labelled "chair", a printer labelled "bookshelf", slivers at the image edge, objects glimpsed far through doorways), and "pillow" where several pillows were visible;
  - one exterior camera (ai_034_001) and one scene with only exterior views (ai_017_009).

  Facing fronts: 11 objects confirmed and 6 set to "no front"; items with "no front" cannot take a facing convention.
- **≥ 50% cross-view rule enforced deterministically.** After the exclusions, covis items are dropped in reverse assignment order until covis ≤ cross. No filter was relaxed.
- **Frozen cohort** (`test/build/freeze.json`, items sha256 `e18b91ce…`): **54 items, 27 cross-view / 27 covis, from 21 scenes.**

  | Convention | Items |
  |---|---|
  | ego | 9 |
  | observer with turn | 9 |
  | cardinal, other direction | 8 |
  | cardinal, facing premise | 7 |
  | cardinal, camera premise | 6 |
  | cardinal, north | 3 |
  | observer, compass facing | 3 |
  | observer, toward | 3 |
  | cardinal, queried from the premise object | 3 |
  | cardinal, reversed | 2 |
  | observer, object facing | 1 |

  Shortfall against the 66-item target: 12. Gold was recomputed from the exported camera-1 evidence: 54/54 agree, minimum margin 15.3°. Gold letters: A 14, B 14, C 13, D 13.
- **Abstention questions:** 30 (3 per kind) on test objects (`test/abstain_specs.jsonl`).
- G1 is assessed on the 54 executable + 30 abstention blind wordings. G2 and the reported arms use the 54 object items. G3 uses the gold parse plus one seeded corrupted parse per executable question (`test/verify_pairs.jsonl`).
- **Test extractor:** `modal_extract.py`. It is identical to idea8 `extract_recall` except that phrases are taken from the router parses (diff recorded in its docstring). It is hash-locked in `lock.json["test"]`.

## Addendum R1 (2026-12-01): test run approved
The user approved "Run test once". The extractor is smoked on one *dev* item (cohort_v3), so the test set is never used for smoke runs. Every test Modal step then runs once, in the order of `test/run_test.py`. Any rerun is recorded together with its reason.
- **R1 log.**
  - Test routing: 1 call (`results/test_route_full_20261201_161200`).
  - Verifier: 1 call (116 pairs).
  - Extractor smoke on dev item h9-test-002: it reproduces the cached idea9 behaviour (identical unresolved role; working oracle lifts).
  - Test extraction is run as two calls of 27 items each (`test/extract_payload_{a,b}.pkl`), because a single call (~100 min) risks the 2-h function timeout. The two evidence files are merged unchanged into one results folder for scoring. Each item is extracted once.
