# Idea 8 — Two-object reference-frame grounding, free-form routing, selective abstention

Status: **DRAFT pre-registration. Nothing has run on GPU yet. MMSI-Bench has not been opened for this idea.**
Isolation: everything lives in `idea8_two_obj_routing/`. All `idea6_*`, `idea7_*` and `checkpoint_idea2/` are imported read-only (no edits).

## 0. What the inspection changed

1. **MOVi cannot test cross-view two-object lifting.** `feasibility/movi_two_object_count.py` ran on CPU over the 234 MOVi-D/E scenes already cached by Idea 7. It used static, uniquely named objects, moving-camera frame pairs and up to 23 frames of separation. Results:
   - **1** pair has A visible only in view 1 and B visible only in view 2, against **4,807** co-visible pairs. The Kubric camera always looks at the scene center.
   - Among co-visible pairs with a lateral gap above 0.3, the naive 2D answer ("compare B's u in view 2 with A's u in view 1") matches the view-1-frame answer **95.2%** of the time (4,352/4,572).
   - A MOVi two-object cohort would therefore be solvable without any 3D lifting. MOVi is demoted to a CPU-only plumbing test.
2. **The MMSI `Pos. Obj.–Obj.` frame is mostly *not* egocentric.** An answer-free regex scan read only the 94 stems in Idea 6's `mmsi_obj_obj_inputs.parquet`. No options, answers or predictions were read. Counts:

   | Frame cue | Stems (of 94) |
   |---|---:|
   | Cardinal words | 46 |
   | Explicit cardinal premise ("X is north of Y. …") | ≥14 |
   | "facing" (observer placed at an object) | 15 |
   | front/behind | 28 |
   | Image/figure reference | 23 |
   | Plain left/right | 6 |

   The input parquet holds exactly two images per item.
   - Implication: the router must parse a **premise** (a third object that defines the frame) as well as a target and an anchor.
   - Idea 6 had camera pose but no object coordinates, so it could not compute a premise-defined frame at all. This is a mechanistic explanation of the 29→23/94 regression, consistent with Act 8 H2.
   - These counts set only the **frame-type inventory** of the external pilot. No MMSI stem is used as router dev or test text, and no threshold is touched by them.
3. **Idea 7's abstention signal does not transfer as-is.**
   - RAFT cycle-consistent surface flow only exists when the *same* object is visible in both views.
   - In a cross-view two-object item, A is lifted from view-1 depth and B from view-2 depth, so the RAFT signal is undefined.
   - The 85.7% (6/7) RealEstate10K figure was conditioned on *ground-truth* pose error, which is an oracle signal. A deployable gate must use inference-time signals only (§3).

## 1. Pipeline under test (zero training)

```
question ──► Router (frozen Qwen3-VL-8B, text-only, JSON) ──► {target B, anchor A, premise C?, frame_type, axis, view refs}
images ──► per-object, per-view grounding (Idea 7 v2 parts: multi-candidate Qwen box → SAM2 mask → crop-verify log-odds)
        ──► VGGT-1B N-view point maps + pose (+ background RANSAC refine from geometry_utils)
        ──► lift each object's mask into anchor frame (Camera 1 by default): X_A, X_B, X_C
        ──► frame construction:  ego(view k): camera-k axes | premise-cardinal: north := ground-proj(X_C − X_A), up := floor-plane normal
                                 | observer: origin X_A, forward := ground-proj(X_C − X_A)
        ──► deterministic readout of B−A in that frame → option letter
        ──► GATE: accept geometric answer, or fall back to VLM answer
```
Fallbacks are the two existing systems: **(F1)** raw frozen Qwen3-VL-8B with images and the multiple-choice question, and **(F2)** the Idea 6 Act 8 `re10k_wb_lora_pose_text` checkpoint with VGGT pose text, loaded read-only from the `mmml-idea6-geoground-vggt` volume. Testing F2 is what unifies Idea 6 and Idea 7.

## 2. External data

| Role | Source | Why |
|---|---|---|
| **Primary test + calibration (proposed)** | **Hypersim** (photoreal indoor; per-frame RGB, per-pixel world position, NYU40 + instance maps, camera poses, z-up). Small subset only. | Real-looking rooms like MMSI's. Camera paths rotate enough to give real cross-view pairs. Per-pixel world positions give **verified visible-surface centroids**, the same gauge VGGT lifts, which avoids Idea 7's center-of-mass mismatch. Instance maps make localization auditable. A known gravity axis supports cardinal-premise labels. To my knowledge Hypersim is not an MMSI source; to be checked against the MMSI paper before locking. |
| Plumbing / unit tests (CPU only) | Cached MOVi-D/E (`/private/tmp/idea7-movi*`) | GT-evidence readout must give 100% on the two-object math, including all three frame types. |
| Fallback alternative if Hypersim is refused | RealEstate10K (GT SfM camera poses) + object centers triangulated from 2 hand-clicked frames per object | Real photos, but labels depend on annotation, not a simulator, so this is weaker verification. |

**Cohort construction (CPU, before any GPU):**
- **Scenes:** standard-projection scenes only (exclude tilt-shift camera parameters). Scenes are split disjointly into calibration and test.
- **Item:** two frames with ≥ 25% background overlap (projected from GT positions) and an object pair {A, B} whose NYU40 class names are unique among objects visible in either frame.
- **Strata (test):**
  - Cross-view: A only in view 1, B only in view 2. This is the decisive stratum.
  - Co-visible: both objects in one view. This is the 2D-shortcut control.
- **Frame types:** ego-view-k quadrant (front-left / front-right / back-left / back-right, as seen from camera k), premise-cardinal (4 of 8 compass options), and observer-facing ("standing at A facing C, where is B?").
- **Label margin:** every gold label must be at least 10° from a sector boundary, and the lateral/depth offset must be at least 0.3 m. Items that fail are dropped, not re-labelled.
- **Divergence balance:** at least 50% of test items must have a naive view-local 2D answer that differs from the gold answer (the eval_24 "disagreement" idea).
- **Sizes:**

  | Split | Items | Composition |
  |---|---:|---|
  | Calibration | 24 | — |
  | Test | 32 | 24 cross-view + 8 co-visible; ≈ 11 per frame type |
  | Exploratory 3-view | 8 | Not gated |

- **Freeze:** manifest hashes are written to `freeze.json` before inference, as in Idea 7.

## 3. Main confound and controls

**Main confound: frame leakage, i.e. a 2D shortcut.** If the answer can be read from one view's 2D layout, a "grounding win" says nothing about cross-view lifting. MOVi shows this is the default state of synthetic data (95% agreement). *Control:* the decisive stratum is cross-view and divergence-balanced, and co-visible items are reported separately as the shortcut-available baseline.

Secondary confounds and their controls:

| Confound | Control |
|---|---|
| **Instance identity** (the "chair" in view 2 is a different chair) | Class-unique filter, plus an **oracle-mask arm**: GT instance masks with predicted VGGT depth and pose. The gap between predicted and oracle masks isolates localization from geometry. A **GT-geometry arm** gives the 100% ceiling. |
| **Abstention threshold gaming** | Gate thresholds are fit **only on the calibration split** (maximize selective accuracy subject to coverage ≥ 50%) and locked in `lock.json` before the test run. On test we report the full risk–coverage curve and AURC, and compare the gate with a **coverage-matched random gate** (10k permutations). |
| **Router paraphrase leakage** | The router prompt is frozen and hashed **before** any free-form questions exist. Paraphrases are written by a separate agent that sees only the slot spec and a style brief, never the router prompt. A rule-based parser is reported as a baseline. |

**Gate signals (inference-time only):**
- s1 = min crop-verify log-odds over A, B and C (identity).
- s2 = background RANSAC inlier fraction (pose).
- s3 = relative depth IQR inside each mask (occlusion or boundary spill).
- s4 = **decision stability**: the fraction of 50 perturbations that keep the answer. Perturbations resample mask pixels, jitter pose by ±1.5°, and jitter the floor normal by ±3°. This is the margin-to-boundary signal.
- s5 = floor-plane inlier fraction (cardinal and observer frames only).

## 4. Pre-registered gates (all must pass before any MMSI proposal)

| Gate | Where | Pass criterion |
|---|---|---|
| **G0 Integrity** | CPU | (a) Readout from GT evidence = 100% on all items, on both Hypersim and the MOVi plumbing set. (b) At least 50% of cross-view test items are divergent. (c) No overlap with MMSI sources. (d) Manifest frozen. |
| **G1 Router** | Frozen Qwen text-only | On ≥ 120 held-out free-form questions (≈ 2 per item, plus 16 underspecified ones): (a) exact match on the full slot tuple ≥ 90% with Wilson lower bound ≥ 80%. (b) Frame type ≥ 95%. (c) Underspecified questions flagged ≥ 75% (they route to fallback). |
| **G2 Grounding** | Test, cross-view stratum, router output (not the GT spec) | (a) Accuracy ≥ 65%. (b) At least +20 pp over the better of F1 and F2, with a paired-bootstrap 95% lower bound > 0. (c) Oracle-mask and GT-geometry arms are reported for attribution. |
| **G3 Abstention** | Test, with thresholds locked on calibration | (a) Hybrid accuracy ≥ pure-grounded **and** ≥ pure-fallback + 15 pp. (b) Accepted-set accuracy ≥ 85% at coverage ≥ 40%. (c) Accepted-set accuracy is above the 95th percentile of the coverage-matched random gate. |

**Outcomes:**
- **Pass:** propose §6.
- **G2 passes, G3 fails:** report it. Iterate on the calibration split only, and any re-test requires a fresh test split.
- **G2 fails:** stop. Write the failure taxonomy (identity / pose / depth / frame-construction) from the oracle arms.

## 5. Compute estimate (Modal L40S at about $1.95/h)

| Step | GPU-min | Notes |
|---|---:|---|
| Hypersim subset extraction | 0 (CPU container) | About 1–2 GB fetched with HTTP range reads. Under $0.30 of CPU time. |
| Router (≈ 140 text prompts) | 3 | Shares the loaded Qwen. |
| Two/three-object grounder on 64 items | 60–80 | Idea 7 v2 took about 21 min for 24 single-object pairs. Here there are 2–3 objects per item, VGGT runs once per item, and SAM2 needs no video tracking. |
| Oracle-mask, GT arms and perturbations | ~0 | CPU, reusing saved VGGT outputs. |
| F1 raw Qwen + F2 Idea 6 Act 8 LoRA | 10–12 | 64 items each. |
| Debug and rerun overhead | +30% | |
| **Total pilot** | **≈ 95–125** | **≈ $3–4; hard cap $8** (Modal timeouts, at most 1 container). |
| *(Later, only if approved) MMSI Obj–Obj transfer, 94 items* | ≈ 110 | ≈ $3.6 |

## 6. Gated MMSI transfer check (proposal only; will ask before running)

- **Scope:** a single locked run on `Positional Relationship (Obj.–Obj.)` (N = 94), with the exact pipeline, router prompt and gate thresholds from `lock.json`. There is zero tuning.
- **Primary comparison:** hybrid vs raw (29/94) and vs Act 8 (21/94), using an exact McNemar test.
- **Also reported:** coverage, plus accuracy on the accepted and rejected subsets.
- **Motion (Obj.):** this involves dynamic objects and the 0.53× shrinkage, so it is out of scope unless a separate single-object gate is added.
