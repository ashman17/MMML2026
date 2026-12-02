# Idea 8 re-test pre-registration: fresh cohort, router v2, locked gate (written 2026-11-30, before building the cohort)

## Purpose
Re-test G2 (grounding) and G3 (abstention) on items none of which were seen before. The router is replaced by router v2 (G1 passed on a fresh blind set). **Nothing else changes.**

## Locked components (no recalibration)
- **Router:** `router_v2.py`, sha256 `a013c3aa…` (in `lock.json`).
- **Grounding extractor:** `modal_pilot.py`, same models, prompts, GroundingDINO candidates and lifting. The only change is that routed phrases come from router v2.
- **Readout and gate:** from `lock.json`. Lifting variant `dp`. Gate: accept iff stability s4 ≥ 0.8 and identity log-odds s1 ≥ −2. There is no calibration split this time.
- **Fallbacks:** F1 (raw Qwen3-VL-8B) and F2 (Idea 6 Act 8 LoRA + pose text), unchanged.

## Fresh cohort (`cohort_v2/`, test only)
- **Source:** Hypersim standard-camera scenes. Every item must use at least one frame from a trajectory other than `cam_00`; pairs may mix `cam_00` with `cam_01+`.
- **Never seen before:** no frame pair, and no (scene, {A, B}) object pair, from the old cohort.
- **Filters identical to the pilot:**
  - views overlap ≥ 15%;
  - every named object ≥ 4,000 px;
  - the bbox-center label and the visible-centroid label agree;
  - margins ≥ 10° (cardinal) or ≥ 15° (ego / observer), distance ≥ 0.5 m;
  - class names unique among visible objects;
  - previous object exclusions apply, and new objects get the same recognizability audit before inference.
- **Quota:**
  - 24 cross-view items: 8 per frame type, each split 4 divergent / 4 non-divergent.
  - 8 co-visible items: 3 ego, 3 cardinal, 2 observer.
  - Per scene: at most 2 cross-view and 1 co-visible item.
  - Selection is random (seeded hash) among valid candidates.
  - **If supply runs short, the shortfall is accepted and reported; caps will not be raised.**
- Gold option letters are balanced, and the cohort is frozen by hash before any questions are written.

## Questions
- A separate agent, blind to the routers and to all earlier question sets, writes 2 questions per item plus 12 underspecified ones.
- I review them by hand before inference and lock any exclusions.
- The k = 1 question drives the pipeline and both fallbacks.
- **G1′ (replication):** same criteria as G1, scored on all questions.

## Gates (identical to `PLAN.md` §4)
- **G2:** cross-view grounded accuracy ≥ 65%; at least +20 pts over the better of F1/F2; scene-clustered bootstrap 95% CI lower bound > 0.
- **G3:** accepted-set accuracy ≥ 85% at coverage ≥ 40%; hybrid ≥ pure-grounded and ≥ pure-fallback + 15 pts; accepted accuracy above the coverage-matched random gate's 95th percentile. Assessed with each fallback; a pass with either fallback counts.
- **Sensitivity (reported, not gating):** the same metrics restricted to scenes that were never in the old test split.

## Decision
- If G2 and G3 both pass, I will **propose** a single locked, zero-tuning MMSI `Pos. Obj.–Obj.` transfer check and ask before running it.
- Otherwise: report and stop.
