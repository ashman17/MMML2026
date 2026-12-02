# Idea 8 round 3: geometric cross-view identity check (pre-registration, 2026-11-30)

Written before development of the check and before cohort_v3 exists.

## Problem
In the re-test, routing caused 0 errors and oracle masks scored 29/31, yet predicted grounding scored 14/23 on cross-view items. The misses came from object instance placement:
- a look-alike detection in the view where the object is absent, which was then averaged in;
- low confidence that ended in the wrong view;
- no detection at all.

Perturbation stability cannot flag a confidently wrong view.

## The identity check (replaces only object selection and the gate)
For each candidate detection `c` of role r in view v, with lifted camera-1 position X_c:
1. **Visibility in the other view v′.** Project X_c into v′ using VGGT pose and intrinsics, then classify it:
   - `outside`: behind the camera or outside the image;
   - `occluded`: v′ depth at that pixel < z·(1 − occ_tol);
   - `visible`: otherwise.
2. **Match.** `c` is *matched* if v′ has a candidate c′ for the same role with log-odds ≥ τ_lo (= −2, fixed) and ‖X_c − X_c′‖ ≤ d_rel · z_c, where z_c is c's depth in camera 1.
3. **Consistency.** `c` is *consistent* if it is matched, or if it is `outside`/`occluded` in v′ (its absence there is explained).
4. **Selection.**
   - Among consistent candidates with log-odds ≥ τ_lo, take the highest log-odds.
   - If it is matched, use the mean of the pair.
   - If no candidate is consistent, the role is **unresolved**.
5. **Gate.** Accept the geometric answer iff the router produced a complete parse, every role is resolved, and the min log-odds of the selected candidates is ≥ t_id. Otherwise use the fallback.

The readout, frames, up-vector fit, lifting variant (`dp`), router v2, extractor models and prompts are all unchanged.

**Free parameters** (grids fixed now):

| Parameter | Grid |
|---|---|
| d_rel | {0.10, 0.15, 0.25} |
| occ_tol | {0.05, 0.10, 0.20} |
| t_id | {−2, 0, 2, 4} |

## Development and lock (dev data only)
- **Dev data:** pilot calibration + pilot test + re-test cohorts (79 items; all spent).
- **Extra inputs needed:** VGGT intrinsics and depth maps, which earlier runs did not save. A VGGT-only Modal job recomputes them for the dev items; R21 must match the stored pose within 0.5°.
- **Fitting procedure:**
  1. Choose (d_rel, occ_tol) by the highest dev cross-view grounded accuracy, ignoring the gate. Ties go to the middle values (0.15, 0.10).
  2. Choose t_id by the highest dev accepted accuracy subject to coverage ≥ 50% over all dev items. Ties go to higher coverage.
- All three values are written to `lock.json` (`identity`) **before** cohort_v3 inference.

## Fresh cohort v3 (`cohort_v3/`, test only)
- Drawn from the remaining `cam_01+` candidate pool (`cohort_v2/candidates.jsonl`).
- Excludes every frame pair and every (scene, {A, B}) object pair used in cohort or cohort_v2.
- Same filters, recognizability audit, quotas (24 cross-view at 8 per frame type with 4/4 divergence; 8 co-visible) and caps (2 cross-view, 1 co-visible per scene).
- Shortfalls are accepted and caps are not raised. Gold letters are balanced, and the cohort is frozen before questions exist.
- Questions: a blind agent writes 2 per item plus 12 underspecified, reviewed by hand. k = 1 drives the pipeline.
- The extractor is the same as in the re-test, plus it saves intrinsics and depth.

## Gates (identical criteria to `PLAN.md` §4)
- **G1″:** router v2 on the new questions (replication).
- **G2:** cross-view grounded accuracy (identity selection) ≥ 65%, ≥ +20 pts over the better of F1/F2, scene-cluster CI lower bound > 0.
- **G3:** accepted ≥ 85% at coverage ≥ 40%; hybrid ≥ pure-grounded and ≥ pure-fallback + 15 pts; above the coverage-matched random gate's p95. A pass with either fallback counts.
- **Reported, not gating:** the pre-registered pilot rule (fusion + stability gate) on the same evidence; the oracle-mask arm; a stratum of scenes never in any earlier test split.

## Decision
- If G2 and G3 pass, I will propose the single locked MMSI `Pos. Obj.–Obj.` transfer check and ask before running it.
- Otherwise: report and stop.

---
## Outcome (2026-11-30): stopped at the dev stage, before cohort_v3

- **Pre-registered selector.** On dev it scored **26/57** cross-view, against **36/57** for the existing fusion rule. Grid: 24–26/57 across all (d_rel, occ_tol); `diagnostics/identity_selector_grid_dev.txt`.
- **Exploratory "veto" variant.** Dropping refuted candidates and then applying the fusion rule gave 34–35/57: no gain.
- **Consistency as a gate signal.** Paired with stability it helped on dev: 30/35 (86%) accepted at 44% coverage, against 40/51 (78%) for the locked stability gate. But object selection is unchanged, so G2 would fail as before.
- **Ceiling diagnostic.** Picking the best-IoU candidate in the true view gives only 24/57, and 38/156 object roles have no candidate with IoU ≥ 0.3 in the correct view. The bottleneck is **candidate generation**, not selection.
- **Decision.** The MMSI decision requires both G2 and G3, and G2 is not attainable with this selection. So **no identity parameters were locked, cohort_v3 was not built, and no test inference ran.** The remaining fresh candidate pool is unspent.
