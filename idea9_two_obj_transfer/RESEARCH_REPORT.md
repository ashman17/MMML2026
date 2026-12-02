# Idea 9: fresh validation of high-recall × 3D-identity grounding (Stages A and B done; Stage C drafted, awaiting approval)

Pre-registration: `PLAN.md` (Addenda A1/A2 cover Stage A; B1–B5 cover Stage B). `idea8_two_obj_routing/` was used strictly read-only: its locked Modal functions were imported and called unchanged, and all locked hashes were checked by `run_stageA.py` before every submission. MMSI-Bench was opened only in Stage C2, after Stages A and B passed and the user approved it (Addendum C2).

## Stage A: cohort_v3 (fresh Hypersim, never seen by any model or by the dev selection)

**Cohort.**
- Drawn from the unspent `cam_01+` pool. No frame pair or object pair from cohort or cohort_v2 was reused.
- Two pre-inference audit rounds excluded 8 of 24 new objects.
- **25 items**: 17 cross-view (11 divergent) + 8 co-visible, from 18 scenes. Seven cross-view slots went unfilled because of per-scene caps and the overlap filter; per protocol this was accepted and caps were not raised.
- Questions: 50 + 12 underspecified, written by a blind agent from answer-free specs and reviewed by hand with no exclusions.

| Stratum | Locked grounded | Oracle mask | F1 raw Qwen | F1p + pose | F2 Act 8 | Pilot fusion rule |
|---|---:|---:|---:|---:|---:|---:|
| **Cross-view (17)** | **14/17** | 17/17 | 5/17 | 4/17 | 5/17 | 11/17 |
| — divergent (11) | 9/11 | 11/11 | 2/11 | 2/11 | 1/11 | |
| — ego / cardinal / observer | 7/8 · 6/6 · 1/3 | 8/8 · 6/6 · 3/3 | 4/8 · 0/6 · 1/3 | | 3/8 · 1/6 · 1/3 | |
| Co-visible (8) | 5/8 | 8/8 | 2/8 | 3/8 | 2/8 | |
| All (25) | 19/25 | 25/25 | 7/25 | 7/25 | 7/25 | 16/25 |

| Gate | Observed | Result |
|---|---|---|
| G1″ router v2 | tuple 49/50 (Wilson LB 0.895), frame 49/50, underspecified 11/12 | **PASS** |
| G2 grounding | 82% vs F2 29%: +53 pts, scene-cluster CI [0.27, 0.75], McNemar p = 0.004 (9 vs 0 discordant) | **PASS** |
| G3 locked gate (s4 ≥ 0.8 ∧ s1 ≥ −2) | coverage 84%, accepted 19/21 = 90.5% (random p95 81%), hybrid 19/25 = pure-grounded ≥ fallback + 48 pts | **PASS** |
| Secondary: identity margin ≥ 1.0 | coverage 44%, accepted 9/11 = 82% (random p95 91%); AUROC 0.34 | **FAIL** |

**Recall** (locked subset, GT role-views): 3D-loc @ 0.10 **61/64**; mask @ 0.3 60/64.

**The six non-correct items (post-hoc).**
- **Three abstentions: no candidate passes identity.** TV (covis), door (covis), sofa (cross, observer). All three fall back to F2, which also misses them.
- **Two confident wrong instances**, with s4 = 1.0, s1 = 7–8 and margin 2–3.5. One is cross-view ego (h9-test-016, the counter); one is co-visible (h9-test-005). The locked gate accepts both, and the margin signal does not catch them either: the wrong pick wins by a wide log-odds margin.
- **One wrong instance caught by the gate** (h9-test-022, observer premise; s4 = 0.42).

Oracle masks score 25/25, so geometry, pose and the readout did not cause any miss.

**Interpretation.**
- The round-4 dev result (51/57) replicates on fresh data: 14/17. G2's margin over F2 is large and significant even at n = 17.
- G3 passes here, but mostly because the fallbacks are weak: on the 4 rejected items F1 and F2 both score 0/4.
- Confident wrong-instance picks are still the residual error. Neither stability nor the identity margin detects them. The margin even ranks them as *more* confident (AUROC < 0.5), so that signal is dropped.

**Caveats.**
- Small n: 17 cross-view items, only 3 observer cross-view items, and 1 cross-view item from a scene with no earlier item.
- All scenes come from the pilot's scene pool (different frames and objects).
- Hypersim contamination: Qwen3-VL emits 3D boxes on many renders. This is what Stage B addresses.

**Cost.** About 55 L40S-minutes including smokes and cold starts, roughly **$1.8**. Estimate from run timings: extractor 30 min, pilot/fallback 10 min, smokes 3.5 min, plus model loads.

## Stage B: real-photo domain check (ARKitScenes; not an MMSI source)

**Data.**
- ARKitScenes upright videos with 3D box annotations, one video per visit.
- Only the needed frames were fetched, by HTTP range reads from Apple's per-scene zips: 300 scenes, about 0.8 GB on disk in total.
- Gold comes from 3D box centers. Visibility uses the depth pixels that fall inside each box; those pixels also form coarse oracle masks.

**Cohort changes, all made before inference** (Addenda B1–B4):
- **Pool widened.** The 36-Validation-scene pool produced only 3 items, because almost no cross-view frame pair shares visible content. The pool was widened to Validation-then-Training visits, with keyframes every 1 s and a stopping rule tied only to the build.
- **Upright rule.** Some "Up" videos contain rotated frames, so a roll ≤ 30° rule was added.
- **Audit.** Three audit rounds excluded 11 of 60 objects.

**Final cohort: 16 items** — 12 cross-view (ego 6, observer 4, cardinal 2 non-divergent) and 4 co-visible, from 12 scenes. 13 items come from Training videos and 3 from Validation. Images are native 640×480. Questions are canonical templates.

| Stratum | Locked grounded | Oracle (box masks) | F1 raw Qwen | F2 Act 8 | Pilot fusion rule |
|---|---:|---:|---:|---:|---:|
| **Cross-view (12)** | **12/12** | 12/12 | 5/12 | 6/12 | 12/12 |
| — divergent (5) | 5/5 | 5/5 | 3/5 | 4/5 | |
| — ego / cardinal / observer | 6/6 · 2/2 · 4/4 | | 3/6 · 0/2 · 2/4 | 3/6 · 1/2 · 2/4 | |
| Co-visible (4) | 2/4 | 3/4 | 1/4 | 2/4 | |
| All (16) | 14/16 | 15/16 | 6/16 | 8/16 | 15/16 |

**Outcome.**
- **The no-collapse criterion is met:** 12/12 ≥ 6/12, and well above F2 (6/12). The difference vs F2 has scene-cluster CI [0.15, 0.83], McNemar p = 0.031.
- Recall: 3D-loc 39/40, mask 38/40.
- The two co-visible misses are one confident wrong instance (s4 = 1) and one no-candidate abstention. On the abstention item every arm, including the oracle, disagrees with the box-center gold, so that label may be ambiguous (the chair is partly tucked under the table).
- The locked gate accepts 15/16 at 14/15 correct. The base rate is too high for this to show anything (random p95 0.933), so it is reported only.

**Caveats.**
- 12 cross-view items, with no divergent cardinal item.
- Base-rate items here are easier than Hypersim: large furniture, ≥ 4,000 visible px.
- ARKitScenes may be in base-model training data (Omni3D), but that applies equally to every arm.

**Cost.** Extractor 13.7 min plus pilot/fallbacks 3.6 min of L40S, about **$0.6**. Running total for Idea 9 is about **$2.5 of $12**.

## Stage C: MMSI `Pos. Obj.–Obj.` (one locked run)
Proposal in `STAGE_C_PROPOSAL.md`.

**C1 done** (no MMSI access, $0). The adapters that read MMSI's question and option format are built, tested and frozen in `lock.json["stageC"]`:
- Blind held-out option wordings parse **159/161**.
- Replaying Stage A/B through the adapter gives identical answers (**41/41**).
- A dry run of the scorer reproduces Stage B.
- The driver refuses to run without `--c2-approved`.

**C2 outcome (approved; one run, scored once): null transfer result.**

| Arm (n = 94) | Correct | Accuracy | Wilson 95% |
|---|---:|---:|---|
| **hybrid-F1** (primary) | 26 | 27.7% | [19.6, 37.4] |
| F1 (raw Qwen3-VL-8B) | 27 | 28.7% | [20.6, 38.6] |
| F1p | 30 | 31.9% | [23.4, 41.9] |
| hybrid-F2 | 23 | 24.5% | [16.9, 34.0] |
| F2 (Act 8 LoRA + pose text) | 24 | 25.5% | [17.8, 35.2] |

- Primary: hybrid-F1 − F1 = −1.1 pts (discordant 4 vs 5, exact McNemar p = 1.0, item-bootstrap CI [−7.4, +5.3] pts). The pre-registered criterion (≥ +10 pts and p < 0.05) is **not met**.
- Coverage of the grounded path is 23/94 (24.5%). The router returned `unknown` on 55 items; options were unmappable on 8; no candidate on 4; option ambiguous on 3; gate reject on 1. On the covered items the grounded answer was right 7/23 vs F1 8/23. F1 on the fallback items was 19/71.
- F1 and F2 are within ±6 pts of idea6's published numbers, so the fallbacks behaved as before.
- **Why it fails (post-hoc, descriptive; `stageC/attribution_posthoc.json`):** of 16 accepted-but-wrong items, 13 are frame mismatches, 2 wrong instances, 1 geometry. The locked cardinal frame assumes the premise object is *due north* of the anchor. MMSI's cardinal premises usually state other directions ("south of", "east of"), the way something faces ("facing north", "the door faces south"), or relate a different object pair. The router classed these as `cardinal` anyway and the gate accepted them, because the gate measures pose and selection stability, not whether the premise fits the frame. On the few items that match the locked convention (object premise due north of the anchor), the grounded answer was right 3/5. For the 3 wrong items with a single non-north object premise, rotating by the premise angle would give the gold letter 3/3. This is an observation for any future work, not a result.
- Stage A/B transfer (12/12 cross-view on ARKitScenes) did not carry over because the cohorts were built in the locked frame's own premise form, whereas MMSI questions mostly fall outside it.

**Cost.** L40S time: grounding call 100 min, pilot call 21 min, the failed grounding attempt about 40 min, smokes about 3 min, plus cold starts. That is about 2.8 h, roughly **$5.5**. Idea 9 total is about **$8 of $12**.

## Reproduce (from `idea9_two_obj_transfer/`)
```bash
conda run -n ai_dev python cohort_v3/build_v3.py build
```
```bash
conda run -n 11777-project python -I dev/margin_dev.py
```
```bash
conda run -n 11777-project python -I run_stageA.py --call recall --mode full
```
```bash
conda run -n 11777-project python -I run_stageA.py --call pilot --mode full
```
```bash
conda run -n 11777-project python -I score_stageA.py results/idea9_recall_full_cohort_v3_20261130_062703 results/idea9_pilot_full_cohort_v3_20261130_062703
```
```bash
cd stageB && conda run -n ai_dev python -I build_b.py scenes 300 && conda run -n ai_dev python -I build_b.py keyframes && conda run -n ai_dev python -I build_b.py candidates && conda run -n ai_dev python -I build_b.py build
```
```bash
conda run -n 11777-project python -I run_stageA.py --call recall --mode full --cohort cohort_b --qdir questions_b
```
```bash
conda run -n 11777-project python -I score_stageA.py results/idea9_recall_full_cohort_b_20261130_120159 results/idea9_pilot_full_cohort_b_20261130_120159 --cohort cohort_b --qdir questions_b --report stageB_report.json
```
