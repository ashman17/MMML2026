# Idea 8 — Two-object reference-frame grounding, free-form routing, selective abstention

## Final status (2026-11-30; work stopped here at the user's request)

**Bottom line.** On external Hypersim data, explicit two-object grounding plus a deterministic frame readout solves cross-view relative-position questions *when the right object instances are found*. Routing and geometry are solved. The remaining problem, cross-view instance localization, has a dev-validated fix that has **not** yet been confirmed on a fresh cohort.

**No MMSI-Bench transfer was proposed or run.** The protocol requires G2 and G3 to pass on a fresh external cohort first, and that has not happened. MMSI-Bench was never opened, apart from an answer-free regex count of question stems (`PLAN.md` §0).

| Round | What was tested | Data | Outcome |
|---|---|---|---|
| 1. Pilot (§1–8) | Router v1 + Qwen/GDINO candidates + fusion + stability gate | Fresh test (26) | **G1, G2, G3 fail.** Oracle masks 26/26. Router pronoun bug. |
| 2a. Router v2 (§10) | Redefined slots + deterministic guard | Fresh blind questions (120) | **G1 passes** (95/96; underspecified 20/24) |
| 2b. Re-test (§11) | Router v2, unchanged grounder and gate | Fresh cohort_v2 (31) | G1 replicates (61/62). **G2, G3 fail** (cross-view 14/23 vs F2 11/23). Oracle 22/23. |
| 3. Identity check (§12) | Cross-view 3D consistency as selector/gate | Spent cohorts (dev) | Stopped at dev: candidates lacked recall. |
| 4. Candidate recall (§13) | + Qwen tiled grounding, all SAM masks, identity selector | Spent cohorts (dev) | **Dev decision rule met:** 3D-loc recall 201/207; cross-view **51/57** vs F2 26/57. Locked; **not yet tested fresh.** |

**What is established** (fresh-data evidence):
- **Geometry is not the bottleneck.** With ground-truth instance masks and everything else predicted (VGGT depth and pose, floor-plane up, frame math), accuracy is **26/26** (pilot test) and **29/31** (re-test).
- **Free-form routing works.** Router v2 passed G1 on two fresh blind question sets (95/96, 61/62 tuples), with all three frame types (ego, premise-cardinal, observer).
- **Fallbacks are weak where it matters.** On divergent cross-view items (where the 2D shortcut is wrong), the Idea 6 Act 8 LoRA gets 5/10 and 5/11, and raw Qwen3-VL-8B 2/10 and 3/11.

**What is not established:**
- That the full predicted pipeline beats the fallbacks on fresh data. Both fresh tests failed G2 because of instance localization.
- That the round-4 configuration generalizes. It was chosen among 21 dev configurations (next best 48/57).
- That the gate abstains usefully. With better grounding it accepts 76/79 dev items, so beating a random gate is fragile.
- Anything about MMSI-Bench.

**Open work, in order.**
1. **cohort_v3.** Build it from the unspent `cam_01+` pool under `PLAN_identity.md` (24 cross-view + 8 co-visible; blind questions). Run the extractor locked in `lock.json["recall"]` once, plus F1/F2, and score G1″/G2/G3. Estimate about $2. `modal_recall.py` does not compute F1/F2; a small separate job is needed so the locked file's hash stays unchanged.
2. **Only if G2 and G3 pass:** propose the single locked, zero-tuning MMSI `Pos. Obj.–Obj.` transfer check and ask before running it. MMSI images are real scans (ScanNet, Matterport3D, and others), not renders, so a domain gap is expected.
3. **Known weak spots to keep in mind:**
   - Qwen3-VL emits 3D boxes on many Hypersim renders (a mild contamination signal).
   - Five dev misses are confident wrong picks (s4 = 1.0), which no current gate catches.
   - Router v2 over-commits on a few underspecified questions ("north" used as an object).

**Cost.** About **$6.1** of Modal (L40S) in total, against the $10 budget. About 5.6 GB of Hypersim network transfer; 2.2 GB on disk under `data/hypersim/`.

---

## Pilot summary (2026-11-29; kept as originally written)

**Verdict.** The external pilot failed all three pre-registered gates (G1 router, G2 grounding, G3 abstention). Under the protocol, no MMSI-Bench transfer check is proposed.

**Main finding.** The geometry stage is not the bottleneck.
- **Oracle masks:** with ground-truth instance masks (and everything else predicted: VGGT depth and pose, floor-plane up vector, frame math), accuracy is **26/26 on test** and **18/18 on cross-view**.
- **Where the errors come from:** routing (5 items) and localization (4 items).
- **Divergent stratum:** where the naive 2D shortcut is wrong, predicted grounding scores **9/10**, against **5/10** for Idea 6's Act 8 LoRA + pose text and **2/10** for raw Qwen3-VL-8B.

Folder: `idea8_two_obj_routing/` (all earlier `idea*` folders untouched; Idea 6/7 code and weights were used read-only).

---

## 1. Data: Hypersim two-object cohort (external; not an MMSI source)

- **Why not MOVi.** Over 234 cached scenes, MOVi has 1 cross-view pair against 4,807 co-visible ones. On co-visible pairs the naive 2D answer agrees with the true answer 95% of the time (`feasibility/`).
- **Why Hypersim.** It provides photoreal indoor renders, per-pixel world positions, instance masks, camera poses and a z-up world. Hypersim is not among MMSI-Bench's eight sources (ScanNet, Matterport3D, nuScenes, Waymo, AgiBot-World, DTU, DAVIS 2017, Ego4D; per arXiv 2505.23764 §3.2).
- **Scenes.** All 176 Hypersim scenes with the standard 60° pinhole camera (`cam_00`), drawn in three seeded waves. Calibration and test are split by scene before any content is read (`cohort/scene_selection.json`).
- **Labels.**
  - Gold labels come from the bbox center and must agree with the visible-surface centroid (computed from per-pixel world positions).
  - Each label must sit ≥ 10–15° from a decision boundary and ≥ 0.5 m from the anchor.
  - Both views must overlap ≥ 15%.
  - Object class names must be unique among objects visible in either view.
  - Every named object must cover ≥ 4,000 px.
- **Recognizability audit (pre-inference).** I reviewed 160 GT-mask crops before any model ran and excluded 35 objects as unrecognizable, mis-labeled, multi-object masks, or seen through glass. Reasons are recorded per object in `cohort/qa_exclusions.json`.
- **Cohort.** 48 items in total:

  | Split | Items | Scenes | Composition |
  |---|---:|---:|---|
  | Calibration | 22 | 15 | — |
  | Test | 26 | 17 | **18 cross-view** (A only in view 1, B only in view 2; 10 divergent) + **8 co-visible** |

  - Three frame types: ego (camera k, left/right × nearer/farther), cardinal ("C is due north of A"; compass) and observer (stand at A facing C; front/back × left/right).
  - Gold option letters are balanced (A–D within ±1).
  - The cohort is frozen in `cohort/freeze.json`.
- **G0 integrity: PASS** (`tests/`, 12/12). Readout from GT evidence matches gold on all 48 items, test cross-view items are ≥ 50% divergent, data sources are clean, and hashes match. The frame math is also invariant between MOVi world and camera coordinates.

## 2. System (zero training)

**Router.** Frozen Qwen3-VL-8B, text-only, JSON slots `{target, anchor, premise, frame_type, ego_view}`. The prompt was hashed before any test question existed (`lock.json`). The 96 test questions plus 16 underspecified ones were written by a separate agent that never saw the router, then checked by hand against the specs.

**Grounder.** For each routed phrase × view:
1. Candidate boxes come from Qwen3-VL (an explicit 2D prompt, with a 640-px retry) **plus** GroundingDINO's top 2.
2. SAM2 turns each box into a mask.
3. Qwen zoom-crop yes/no log-odds score each mask; an object counts as present in a view at log-odds ≥ 0.
4. VGGT-1B lifts each mask into camera-1 coordinates; the depth+pose variant was chosen on calibration (it tied the point head 13/13).
5. A RANSAC floor plane gives the up vector, and the deterministic frame readout produces the answer.

**Gate.** Accept iff stability s4 ≥ 0.8 **and** identity log-odds s1 ≥ −2. Stability is the fraction of 50 perturbations that keep the answer (resampled pixels, ±1.5° pose, ±3° up). The thresholds were fit on calibration only and locked before test scoring (`lock.json`). Rejected items go to a fallback.

**Fallbacks.**
- **F1:** raw Qwen3-VL-8B.
- **F2:** Idea 6 Act 8 `re10k_wb_lora_pose_text` (LoRA + VGGT pose text). Its helpers are copied verbatim and tested equal to the originals.
- **F1p:** raw Qwen + pose text (exploratory).

## 3. Results (test split; Wilson 95% CIs in `results/run_full_20261129_233145/report.json`)

| Stratum | Grounded (predicted) | **Oracle mask** | F1 raw Qwen | F1p + pose text | F2 Act 8 |
|---|---:|---:|---:|---:|---:|
| Cross-view (18) | **13/18** | **18/18** | 5/18 | 6/18 | 10/18 |
| — divergent (10) | **9/10** | 10/10 | 2/10 | 2/10 | 5/10 |
| — non-divergent (8) | 4/8 | 8/8 | 3/8 | 4/8 | 5/8 |
| — ego / cardinal / observer | 6/8 · 3/4 · 4/6 | 8/8 · 4/4 · 6/6 | 4/8 · 0/4 · 1/6 | 4/8 · 1/4 · 1/6 | 5/8 · 1/4 · 4/6 |
| Co-visible (8) | 4/8 | 8/8 | 3/8 | 3/8 | 5/8 |
| All test (26) | 17/26 | 26/26 | 8/26 | 9/26 | 15/26 |

### Gate outcomes

| Gate | Criterion | Observed | Result |
|---|---|---|---|
| **G1 Router** | full slot tuple ≥ 90% (Wilson LB ≥ 80%); frame type ≥ 95%; underspecified flagged ≥ 75% | tuple **74/96 (77%)**, LB 0.68; frame **94/96 (98%)**; flagged **4/15** | **FAIL** |
| **G2 Grounding** | cross-view ≥ 65%, ≥ +20 pts over the best fallback, scene-cluster CI > 0 | **72%** vs F2 56% (+16.7 pts); CI [−0.12, +0.44]; McNemar p = 0.45 (5 vs 2 discordant) | **FAIL** |
| **G3 Abstention** | accepted ≥ 85% at coverage ≥ 40%; hybrid ≥ grounded and ≥ fallback + 15 pts; beats coverage-matched random gate | coverage 73%, accepted **84.2% (16/19)**, random-gate p95 73.7%; hybrid **69.2%** (F2) vs grounded 65.4% / F2 57.7% | **FAIL** (narrow) |

On the rejected items, geometric accuracy is 1/7 against F2's 2/7. The gate is selecting the right items; it falls short only on the absolute 85% bar and on the size of the hybrid's margin.

## 4. Failure taxonomy (post-hoc, exploratory; the lock was not changed)

**Geometry: 0 errors.** The oracle-mask arm is perfect, and VGGT pose is fine on these renders.

**Routing: 5 of the 9 test misses.**
- **Pronoun-as-anchor.** In observer questions ("…where is X relative to *you*?") the router fills `anchor` with the pronoun ("you", "this person", "them"). That accounts for **18 of the 22** G1 tuple failures. The grounder then tries to localize "you", which produced 3 wrong test answers.
- This is a flaw in my slot definition ("the reference object the target is located relative to"), not a parsing limit: frame type was 98% correct.
- The other routing misses are 1 cardinal routed as observer and 1 dropped premise (an abstention, which falls back).
- The router also over-commits on underspecified questions (11/15 not flagged). Most were routed as ego with an invented image index.

**Localization: 4 misses.**
- An object is not found at all (bathtub, picture).
- An object is found in the wrong view (a door detected in view 2 when ground truth has it in view 1); the stability gate caught this one (s4 = 0.14).
- An ambiguous doorway/door is present in both views.

**Qwen3-VL output mode.** On many Hypersim renders Qwen3-VL answered *every* box prompt with 9-number **3D** boxes. That is consistent with Hypersim being in its 3D-grounding training data (Omni3D). GroundingDINO candidates were added because of it. This is also a mild contamination caveat: the model may have seen these images, though not our labels.

## 5. What this means for the Idea 6 `Obj–Obj` regression

- The positive part: once instances are correctly localized, explicit two-object lifting plus a deterministic frame readout solves cross-view relative positioning, including premise-cardinal and observer frames, which make up most MMSI `Obj–Obj` stems. Pose-text models get 2–5 of 10 divergent items; grounding gets 9 of 10.
- The pilot does **not** yet show that the full predicted pipeline beats Act 8 reliably at n = 18. The fixable gap is upstream: a router slot definition, and localization coverage on objects Qwen won't box.

## 6. Suggested next steps (as of the pilot; superseded by "Open work" at the top)

1. ~~**Router v2.**~~ Done (§10, G1 passes). Redefine the observer slot ("the object the person stands at, never a pronoun"), and require "unknown" when the image or premise is unnamed. Freeze it, then validate on a **fresh** paraphrase set written blind by a separate agent. The current 112 questions are now dev data.
2. **Oracle-route diagnostic** (≈ $0.4 GPU). Re-run localization with spec phrases on the same cohort to split routing errors from localization errors. This is diagnostic only, not a re-test.
3. A fresh test cohort is needed for any re-test. The standard-camera Hypersim pool is exhausted, so extend to `cam_01+` trajectories or tilt-shift scenes (which need intrinsics handling).

## 7. Deviations from `PLAN.md` (all made before test scoring)

| Planned | Actual | Reason |
|---|---|---|
| 24 test cross-view items | 18 | Pool of standard-camera scenes exhausted after three waves; test per-scene cap raised 2 → 3. |
| 24 calibration items | 22 | Same supply limit. |
| Exploratory 3-view stratum | Not built | Dropped to save time. |
| — | Size floor (≥ 4,000 px) and recognizability audit added | Spot-check found tiny/ambiguous objects. |
| Gold letters from a seeded shuffle | Deterministically balanced | Seeded shuffle gave D 13 / A 4 on test. |
| Qwen-only box candidates | Qwen + GroundingDINO | Qwen 3D-box mode on Hypersim. |
| — | `under-4` excluded from G1 scoring | Arguably resolvable; decided before router output. |

## 8. Cost and data (pilot only; see the top for the cumulative total)

- **Modal:** about **$1.1** in total (5 smoke runs plus one 23-minute L40S full run).
- **Hypersim:** about **4.0 GB** of network transfer, above the 1–2 GB estimate (mostly a 1 MB read-ahead buffer bug in stage 1, since fixed), and **941 MB** on disk under `data/hypersim/`. Unused position maps can be pruned.
- **Code environments:** CPU code runs in the `ai_dev` conda env (h5py). Analysis and Modal run in `11777-project`.

## 10. Router v2 (2026-11-30)

**Changes** (`router_v2.py`; v1 stays locked and untouched):
- `anchor` is redefined as "the object the person stands at; never a person or pronoun".
- Explicit rules say when to answer "unknown".
- Five few-shot examples use objects that appear in neither question set.
- A deterministic guard turns a parse into "unknown" when: an ego frame names no image, a cardinal or observer frame has no premise, an object slot is missing, or any slot is a person or pronoun.

**Protocol:**
1. One development pass on the v1 question set, which is now dev data: 95/96 tuple, 14/15 flagged.
2. Hash-frozen in `lock.json` (`router_v2_py_sha256`).
3. A separate agent, blind to both routers and to the v1 questions, wrote a **fresh** set: 96 item questions plus 24 underspecified ones (`router_eval_v2/`). I reviewed every question by hand before inference; there were no exclusions.
4. Scored **once** (`results/router_v2_test_20261130_001434/score_router_eval_v2.json`).

| Router | Full tuple | Wilson 95% | Frame type | Underspecified flagged | G1 |
|---|---:|---|---:|---:|---|
| v1 (pilot set) | 74/96 | [0.68, 0.84] | 94/96 | 4/15 | FAIL |
| **v2 (fresh blind set)** | **95/96** | **[0.94, 1.00]** | **95/96** | **20/24** | **PASS** |
| Regex baseline (fresh set) | 22/96 | [0.16, 0.32] | 43/96 | 23/24 | — |

**Remaining misses (5):**
- **Ego frame named only by vantage point:** "Standing where the first photo was taken…" was read as an observer frame, so the guard sent it to "unknown". This is a safe failure that ends in the fallback.
- **Over-commitment on underspecified questions (4):**
  - North used as an object: "taking north to be straight ahead"; "faces north".
  - Standing *between* two objects read as standing at one and facing the other.
  - A singular "the photo" with two images present, read as image 1.

The two "north" cases could be caught by a guard that rejects compass words in the `premise` slot. That is left for a v3 so the frozen v2 result stays clean.

**What this does and does not establish:**
- Routing was responsible for 5 of the 9 grounded test misses in the pilot, so the fixed router removes the largest error source.
- G2 and G3 cannot be re-scored on the same test cohort without turning it into dev data. A re-test needs a fresh cohort (e.g. Hypersim `cam_01+` trajectories) and the unchanged locked gate. The oracle-route diagnostic (§6.2) is now optional.
- Over-commitment on ambiguous questions is not caught downstream: the geometry gate measures evidence quality, not question semantics.

Router v2 cost: two router-only L40S runs, about $0.3. The Idea 8 total is now about **$1.4**.

## 11. Re-test: fresh cohort, router v2, locked gate (2026-11-30; pre-registered in `PLAN_retest.md`)

### Cohort (`cohort_v2/`)
- 31 never-seen test items from 18 scenes: 23 cross-view (11 divergent) and 8 co-visible.
- Every item uses at least one frame from a Hypersim trajectory other than `cam_00`; 9 items pair `cam_00` with `cam_01`.
- No old frame pair or object pair is reused.
- Filters are identical to the pilot. A pre-inference audit excluded 16 of 70 new objects (`qa_exclusions_v2.json`).
- One divergent cardinal slot could not be filled; the shortfall was accepted, as pre-registered. That leaves divergence at 11/23 (48%), just under the pilot's 50% balance target.
- G0 checks pass: the ground-truth readout matches gold on 31/31 items.
- 21 items (16 cross-view) come from scenes never in the pilot's test split.

**Questions.** 62 item questions plus 12 underspecified ones, written by a blind agent and reviewed by hand with no exclusions (`router_eval_r/`).

**System.** Unchanged extractor with router v2. Gate and variant are locked from the pilot (`dp`, s4 ≥ 0.8, s1 ≥ −2); there was no recalibration.

### Results

| Stratum | Grounded | **Oracle mask** | F1 raw | F1p + pose | F2 Act 8 |
|---|---:|---:|---:|---:|---:|
| Cross-view (23) | **14/23** | **22/23** | 9/23 | 10/23 | 11/23 |
| — divergent (11) | 7/11 | 10/11 | 3/11 | 4/11 | 5/11 |
| — ego / cardinal / observer | 6/8 · 5/7 · 3/8 | 8/8 · 7/7 · 7/8 | 5/8 · 2/7 · 2/8 | 5/8 · 2/7 · 3/8 | 3/8 · 0/7 · 8/8 |
| Co-visible (8) | 7/8 | 7/8 | 3/8 | 2/8 | 6/8 |
| Cross-view, scenes never in pilot test (16) | 7/16 | 15/16 | 5/16 | 6/16 | 7/16 |
| All (31) | 21/31 | 29/31 | 12/31 | 12/31 | 17/31 |

### Gate outcomes

| Gate | Observed | Result |
|---|---|---|
| G1′ (router v2 replication) | tuple **61/62** (Wilson [0.91, 1.00]), frame 61/62, underspecified flagged 11/12 | **PASS** |
| G2 | cross-view **61%** (needs ≥ 65%) vs F2 48%: +13 pts (needs +20), CI [−0.26, +0.50], McNemar p = 0.61 | **FAIL** |
| G3 | coverage 65%, accepted **75%** (needs 85%), coverage-matched random gate p95 **80%** | **FAIL** |

- With F2, the hybrid scores 23/31 (74%), against pure grounded 21/31 and pure F2 17/31.
- On rejected items, grounded accuracy is 55%: the stability/identity gate no longer separates good items from bad.

### Failure taxonomy (post-hoc)

| Error source | Misses | Detail |
|---|---:|---|
| Routing | 0 | |
| Wrong-view detection | 4 | An object visible only in view 2 also gets a confident detection in view 1. The pre-registered rule averages the two positions. |
| Low confidence in the right view | 2 | Below 0 in both views; the argmax picks the wrong view, and s1 = −1.7 passes the gate. |
| Object not found in any view | 4 | Abstains to the fallback. |
| Geometry (oracle also wrong) | 2 | |

**Exploratory selection rule.** "Take the single best view, no averaging" improves the pilot test (13 → 15/18) but not the re-test (14 → 13/23). It is not a robust fix and was not adopted.

### Conclusions
1. **Routing is solved** for these three frame types. Router v2 replicated: 95/96, then 61/62.
2. **Geometry is not the bottleneck.** Oracle masks give 26/26 and 29/31.
3. **The binding constraint is cross-view instance identity.** The detectors find a look-alike in the view where the object is absent, and crop-check log-odds cannot tell. Stability under perturbation does not detect this, because a confidently wrong view is stable.
4. The most promising next step is a **geometric identity check**:
   - Accept a view's detection only if its lifted 3D position is consistent with the other view. Either the other view's detection reprojects to it, or it projects outside the other view's frustum or behind an occluder.
   - Use the cross-view disagreement as the gate signal instead of perturbation stability.
   - It must be pre-registered and tested on another fresh cohort; this re-test cohort is now spent.

### Cost and data (cumulative)
- **Modal:** the re-test run took 17 L40S-minutes. Idea 8 total is about **$2.0**.
- **Hypersim:** another 1.6 GB of transfer (0.42 + 1.2) for `cam_01+`, about 5.6 GB in total. **`data/hypersim/` is now 2.2 GB on disk** and can be pruned to the frames the cohorts use.

## 12. Round 3: geometric cross-view identity check (dev stage only; `PLAN_identity.md`)

**Method.** Each candidate detection is projected into the other view using VGGT intrinsics, pose and depth. A candidate is *consistent* if a same-role candidate in the other view agrees in 3D, or if its position is outside or occluded in the other view.
- The extractor now saves intrinsics and depth.
- A VGGT-only job recomputed them for the 79 spent dev items; poses matched the stored ones exactly (0.000°).

**Dev results** (spent cohorts only: pilot calibration + pilot test + re-test; 57 cross-view / 79 items):

| Object selection on dev | Cross-view correct |
|---|---:|
| Pre-registered fusion rule (pilot) | **36/57** |
| Identity selector (pre-registered; best grid point) | 26/57 |
| Identity "veto" + fusion (exploratory) | 35/57 |
| Oracle: best-IoU candidate in the true view | 24/57 (38/156 roles have no candidate with IoU ≥ 0.3) |

| Gate on dev (fusion selection) | Coverage | Accepted accuracy |
|---|---:|---:|
| Locked stability gate | 51/79 | 78% |
| Consistency only | 45/79 | 82% |
| Stability ∧ consistency | 35/79 | **86%** |

**Why the selector fails.**
- 30 of 161 true-view candidates project as "visible" in the other view, so they are rejected when they have no match. These are premise objects visible in both views, plus depth error.
- 27 of 80 wrong-view candidates project *outside* the other view, so geometry cannot refute them.
- Separately, the oracle row shows that the right object is often never among the candidates.

**Decision.** G2 cannot pass with unchanged candidates, and the MMSI decision needs G2 and G3. Round 3 therefore stopped before building cohort_v3: nothing was locked and no test inference ran. The unspent `cam_01+` candidate pool remains a clean test source.

**What would move the needle.** *Candidate recall* in the correct view, measured on the dev cohorts as the fraction of roles with an IoU ≥ 0.3 candidate. Options:
- more and lower-threshold GroundingDINO boxes;
- SAM2 automatic masks scored by Qwen;
- tiled or zoomed Qwen grounding to sidestep its 3D-box mode on Hypersim.

Then re-gate with stability ∧ consistency on a fresh cohort.

**Cost.** One VGGT-only run (about 3 minutes). Idea 8 total is about **$2.1**. No new data was downloaded.

## 13. Round 4: detector candidate recall (dev stage; `PLAN_recall.md`)

**Method.** One extended extraction (`modal_recall.py`) was run over the 79 spent dev items with router v2 parses for all of them.
- **Sources.** Every candidate source runs on each phrase × view, and each candidate keeps the set of sources that proposed it:
  - current: Qwen 2D, the 640 px retry, GroundingDINO top-2;
  - new: GroundingDINO native top-8, OWLv2 top-5, Qwen on four overlapping 60% tiles, Qwen "every instance".
- **Masks.** SAM2 keeps all three masks per box.
- **Sweep.** 7 pre-listed source subsets × 3 selectors were then scored locally.
- **Sanity check.** On cohort_v2 (router unchanged), the re-run baseline subset gives mask recall 66/82 against 62/82 stored, within the pre-registered ±5.

**Recall** (207 GT role-views; a 3D-loc hit lies within 0.10·|X| of the oracle-mask lift):

| Candidate sources | Mask IoU ≥ 0.3 | 3D-loc ≤ 0.10 | Candidates per role-view |
|---|---:|---:|---:|
| Current extractor (baseline) | 167 | 174 | 2.0 |
| + all 3 SAM masks | 177 | 182 | 4.3 |
| + GDINO native top-8 | 187 | 191 | 11.3 |
| + OWLv2 top-5 | 199 | 203 | 9.4 |
| **+ Qwen tiles** | **198** | **201** | 12.4 |
| + Qwen every-instance | 177 | 182 | 4.4 |
| All sources | 202 | 205 | 22.9 |

**Cross-view grounded accuracy on dev (57; F2 = 26/57, F1 = 20/57).** Gate: locked stability gate (t4 = 0.8, t1 = −2) on all 79 items.

| Sources / selector | fusion | identity | veto |
|---|---:|---:|---:|
| Baseline | 39 | 37 | 40 |
| + all 3 SAM masks | 36 | 35 | 40 |
| + GDINO top-8 | 32 | 39 | 35 |
| + OWLv2 | 40 | 44 | 41 |
| **+ Qwen tiles** | 41 | **51** | 41 |
| + every-instance | 36 | 35 | 40 |
| All | 38 | 48 | 38 |

**Readings.**
- **More candidates hurt the fusion rule.** The per-view arg-max picks up more look-alikes.
- **More candidates help the round-3 identity selector a lot.** Once the true object is usually among the candidates, cross-view 3D agreement is what separates it from look-alikes. Round 3's negative result (§12) was a recall problem, as diagnosed.
- **A confound in round 3.** Its dev numbers used the pilot run's router-v1 parses. With v2 parses on the baseline candidates, identity scores 37/57 against fusion 39/57, not 26 against 36.

**Chosen configuration** (`lock.json["recall"]`): baseline sources + Qwen tiles, all 3 SAM masks, identity selector (0.15, 0.10, τ = −2), locked stability gate. On dev:
- **Recall.** 3D-loc 201/207 (97%).
- **Cross-view.** **51/57 (89%)** against F2 26/57 (scene-cluster CI of the difference [0.30, 0.58]).
- **Gate.** Coverage 76/79, accepted 67/76 (88.2%) against a random-gate p95 of 86.8%.
- **Hybrid.** 68/79, equal to pure-grounded and far above pure F2 (40/79).
- **Stability ∧ consistency gate.** 33/34 accepted, but its hybrid (56/79) falls below pure-grounded, so it would fail G3's "hybrid ≥ pure-grounded" clause.

**Decision rule** (`PLAN_recall.md`): 3D-loc ≥ 90%, cross-view ≥ 40/57, a gate with accepted ≥ 88% at coverage ≥ 40%. **All three are met.**

**Caveats.**
- The winner was chosen from 21 dev configurations, and the next best is 48/57.
- The gate now accepts almost everything, so G3's random-gate clause is the fragile part on fresh data.
- These are dev numbers only. Nothing has run on a fresh cohort, and MMSI was not touched.

**Remaining cross-view misses (6/57).**
- One abstention: no anchor candidate.
- Five confident wrong picks with s4 = 1.0. Three of these have low identity log-odds (0.25–3).

**Cost.** The dev extraction took 125 L40S-minutes (about $4; larger than the $2–3 estimate because each role-view now has about 20–30 masks to verify). Idea 8 total is about **$6.1**. No new data was downloaded.

## 9. Reproduce (all rounds; numbered 9 for historical reasons, kept last)

Run everything from `MMML2026/idea8_two_obj_routing/` unless noted. Modal commands run from `MMML2026/`.
- **Envs.** `ai_dev` (h5py, cohort code, tests); `11777-project` (numpy 2, modal, analysis).
- **Evidence pickles** contain numpy-2 arrays, so analyze them in `11777-project`.

```bash
conda run -n ai_dev python -m pytest -q tests/ -p no:cacheprovider
```

**Round 1: pilot.**
```bash
conda run -n 11777-project modal run idea8_two_obj_routing/modal_pilot.py --mode full
```
```bash
conda run -n 11777-project python -I analyze.py calibrate results/run_full_20261129_233145
```
```bash
conda run -n 11777-project python -I analyze.py evaluate results/run_full_20261129_233145
```

**Round 2a: router v2** (dev question set, then the fresh blind set; scored with `score_router.py`).
```bash
conda run -n 11777-project modal run idea8_two_obj_routing/modal_router.py --version v2 --qset test
```
```bash
conda run -n 11777-project python -I score_router.py results/router_v2_test_20261130_001434/router.json router_eval_v2
```

**Round 2b: re-test on cohort_v2.**
```bash
conda run -n 11777-project modal run idea8_two_obj_routing/modal_pilot.py --mode full --cohort cohort_v2 --router v2 --qdir router_eval_r
```
```bash
conda run -n 11777-project python -I analyze.py retest results/run_full_cohort_v2_v2_20261130_004330
```

**Round 3: identity check** (dev only).
```bash
conda run -n 11777-project modal run idea8_two_obj_routing/modal_pilot.py --mode vggt_only --cohort cohort,cohort_v2
```
```bash
conda run -n 11777-project python -I fit_identity.py --dry
```
```bash
conda run -n 11777-project python -I diagnostics/identity_veto_and_gate_dev.py
```

**Round 4: candidate recall** (dev only; about 2 GPU-hours).
```bash
conda run -n 11777-project python -I recall/diag_current_recall.py
```
```bash
conda run -n 11777-project modal run idea8_two_obj_routing/modal_recall.py --mode dev
```
```bash
conda run -n 11777-project python -I recall/analyze_recall.py results/recall_dev_cohort_20261130_030145 results/recall_dev_cohort_v2_20261130_030145
```
```bash
conda run -n 11777-project python -I recall/dev_gate_check.py
```

**Files.**

| Area | Files |
|---|---|
| Pre-registrations | `PLAN.md` (pilot), `PLAN_retest.md`, `PLAN_identity.md`, `PLAN_recall.md` (each with an appended outcome) |
| Cohorts | `cohort/` (pilot: build scripts, `frames.py`, `items.jsonl`, `freeze.json`, `qa_exclusions.json`, `audit/`); `cohort_v2/` (`build_v2.py`, `items.jsonl`, `freeze.json`, `qa_exclusions_v2.json`, and `candidates.jsonl`, the unspent pool for cohort_v3) |
| Router | `router.py` (v1), `router_v2.py`; question sets `router_eval/` (dev), `router_eval_v2/` (fresh), `router_eval_r/` (cohort_v2) |
| GPU | `modal_pilot.py` (full pipeline + F1/F2), `modal_router.py`, `modal_recall.py` (round-4 extractor) |
| Analysis | `analyze.py`, `identity.py`, `fit_identity.py`, `score_router.py`, `diagnostics/`, `recall/` |
| Locks | `lock.json`: router v1/v2 hashes, pilot gate (`dp`, t4 = 0.8, t1 = −2), `recall` configuration and file hashes. No `identity` entry. |
| Results | `results/run_full_20261129_233145/` (pilot), `results/run_full_cohort_v2_v2_20261130_004330/` (re-test), `results/router_v2_*`, `results/run_vggt_only_20261130_012227/`, `results/recall_dev_*` (round 4), `recall/dev_report.json`, `recall/dev_gate_check.json` |
