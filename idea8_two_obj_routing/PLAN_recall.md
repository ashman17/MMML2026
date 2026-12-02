# Idea 8 round 4: detector candidate recall (pre-registration, 2026-11-30)

Written after measuring the current extractor's recall on the spent dev cohorts (`recall/diag_current_recall.py`) and before any new candidate generator was run.

## Starting point (dev: pilot calib + pilot test + re-test; 79 items, 207 GT role-views)
- **Metrics.** A role-view is the object of one role (A / B / C) in the view where the GT says it is visible.
  - Mask recall @ IoU 0.3: 154/207 (74%). @ 0.5: 130/207.
  - Box recall @ 0.3: 172/207.
  - 3D localization recall: 160/207 (77%). A hit is a candidate whose lifted point lies within 0.10·|X| of the oracle-mask lift X.
- **Misses at mask IoU 0.3.**
  - Detection miss (no box): 24.
  - Segmentation miss (box IoU ≥ 0.3 but the SAM mask is wrong; often box IoU > 0.9): 21.
  - Routed phrase ≠ object name: 8 (all router v1 pronoun errors in the pilot run).
- **Candidate counts.** 15 role-views have no candidate at all. Most have 1–2.

## What changes (candidate generation only)
For each routed phrase × view, candidates come from a union of sources. Every candidate keeps the set of sources that proposed it, so any subset can be re-scored locally from one GPU run.

| Source | Description |
|---|---|
| `qwen`, `qwen640` | The current Qwen 2D prompt and its 640 px retry (unchanged). |
| `gdino2` | The current GroundingDINO setting (512 px square, threshold 0.12, top-2), unchanged. |
| `gdino8` | GroundingDINO at the processor's native resolution, threshold 0.08, top-8. |
| `owl5` | OWLv2-large (`google/owlv2-large-patch14-ensemble`), query "a photo of a {phrase}", top-5 boxes, score ≥ 0.05. |
| `qtile` | The same Qwen 2D prompt on four overlapping tiles (each 60% × 60%, corners), boxes mapped back. |
| `qall` | Qwen asked for every instance (up to 4 boxes). |

- **Box dedup.** Boxes with IoU > 0.8 merge (their source sets are unioned).
- **Masks.** SAM2 keeps all three multimask outputs per box (dedup at mask IoU > 0.85). The mask the current rule would pick is flagged `sam_pick`, so the baseline subset (`qwen`, `qwen640`, `gdino2`, `sam_pick` only) reproduces the current extractor. Its recall must match the stored evidence within ±5 role-views; this is the sanity check.
- **Unchanged.** Verify (Qwen crop yes/no log-odds), lifting (`dp`), router v2 (hash-locked), VGGT, readout, frames and up-vector fit.

## Dev evaluation (spent data only; nothing here is a test)
1. **Recall.** Mask @ 0.3 and 3D-loc @ 0.10 for each source subset in a fixed list:
   - baseline;
   - baseline + `sam3` (all masks);
   - + `gdino8`;
   - + `owl5`;
   - + `qtile`;
   - + `qall`;
   - all.
2. **Downstream grounded accuracy on the dev cross-view items (57)** for each subset × selector:
   - `fusion`: the locked pilot rule;
   - `identity`: round 3, (d_rel, occ_tol) = (0.15, 0.10);
   - `veto`.
3. **Gate.** For the best (subset, selector), stability gate t4 = 0.8, t1 = −2 (locked), and stability ∧ consistency, on all 79 dev items.

## Decision rule (fixed now)
I will propose a fresh test cohort only if one (subset, selector) reaches all three of:
- dev recall 3D-loc @ 0.10 ≥ 90%;
- dev cross-view grounded accuracy ≥ 40/57 (70%; above G2's 65% to allow for dev optimism);
- a gate with dev accepted ≥ 88% at coverage ≥ 40%.

If so, that configuration is locked in `lock.json["recall"]`. I would then ask before building cohort_v3, which would run the unchanged `PLAN_identity.md` cohort and gate protocol (G1″/G2/G3) with this extractor. Otherwise I report and stop. MMSI is not touched in either case.

## Cost
One Modal L40S job over the 79 dev items, run per cohort. Estimate: about 4 × 410 extra Qwen generations plus about 12k verify passes, roughly 60–80 min, about $2–3. Idea 8 total would be about $5 (budget $10). A 2-item smoke run goes first.

---
## Outcome (2026-11-30): dev decision rule met; configuration locked
- **Sanity check.** On cohort_v2, the re-run baseline gives mask recall 66/82 against 62/82 stored (within ±5).
- **Recall** (3D-loc @ 0.10, out of 207):
  - baseline 174;
  - + sam3 182;
  - + gdino8 191;
  - + owl5 203;
  - + qtile 201;
  - + qall 182;
  - all 205.
- **Best configuration: baseline + sam3 + qtile with the identity selector.**
  - Cross-view **51/57** against F2 26/57.
  - Locked stability gate: coverage 76/79, accepted 67/76 = 88.2%, random-gate p95 86.8%, hybrid 68/79 = pure-grounded.
- **All three criteria met.** Written to `lock.json["recall"]` with hashes of `modal_recall.py`, `identity.py`, `analyze.py` and `recall/analyze_recall.py`. Full tables: `recall/dev_report.json`, `recall/dev_gate_check.json`, `RESEARCH_REPORT.md` §13.
- **Open caveats.**
  - Selection over 21 dev configurations means the result is optimistic.
  - The router-v1 confound in round 3's dev numbers (see report §13).
- **Next step (requires the user's go-ahead).** Build cohort_v3 under the `PLAN_identity.md` cohort and gate protocol and run the locked extractor. Not started.
