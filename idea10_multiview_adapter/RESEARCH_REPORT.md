# P3 — Multi-view adapter (`idea10_multiview_adapter/`)

## Final status
**Status 2026-12-01 (complete): G1 passes, G2 fails, G3 passes for b and for the winner c (both seeds).
On P0 dev (blind wording, fresh rooms) the multi-view arms beat the 2-view adapter a by +16 pp on
multi-view items (13/25 vs 9/25), but the test is underpowered (n = 25; McNemar p = .22 for b) and the
whole gain comes from one question family (camera trajectory).** No MMSI file was opened and no MMSI run
is part of this task. I do not recommend one; the decisive comparison is P6 on the sealed P0 test.

E1 = P0 dev (`idea10_proxy_bench/dev/items.jsonl`, sha256 `ad32f0bf…`, 100 items, 38 scenes, 0 shared with
my training rooms). Converted item list hashed into `lock.json` before inference (`508101…`). Each arm was
run **once**, with no reruns. A 5-item format smoke test of the external-bundle code path used internal
dev items, not P0 items. k/n with Wilson 95 % intervals:

| arm | E1: ≥ 3 images (25) | E1b: 2 images (75) | all P0 dev (100) |
|---|---|---|---|
| raw | 8 (32 %, [17, 52]) | 20 (27 %, [18, 38]) | 28 ([20, 38]) |
| heur (raw + N-view pose text) | 9 | 30 | 39 |
| a (idea6 adapter + pose text) | 9 (36 %, [20, 56]) | 36 (48 %, [37, 59]) | 45 ([36, 55]) |
| a_nopose (act7a protocol = P0 baseline) | 9 | 36 | 45 |
| gate (2 img → a, ≥ 3 → raw) | 8 | 36 | 44 ([35, 54]) |
| **b mixed, seed 42** | **13 (52 %, [34, 70])** | 37 (49 %, [38, 60]) | 50 ([40, 60]) |
| **c MV only, seed 42 (winner)** | **13 (52 %, [34, 70])** | 41 (55 %, [44, 65]) | 54 ([44, 63]) |
| c MV only, seed 123 | 13 | 40 | 53 ([43, 63]) |

Pre-registered gates (PLAN.md), E1 = items with ≥ 3 images:
- **G1 (non-inferior to raw, −3 pp margin): PASS** for b, c s42 and c s123. All three are +20 pp vs raw
  (b: 13/25 vs 8/25, 7 vs 2 discordant, McNemar p = .18, scene-cluster CI [0, +43] pp). The strict CI version
  also passes, because the lower bound is 0.
- **G2 (beats a, McNemar p < .05): FAIL** for all three. b vs a: +16 pp, 5 vs 1 discordant, p = .22
  (cluster CI [0, +40]). c s42 vs a: +16 pp, 8 vs 4, p = .39. c s123 vs a: +16 pp, 6 vs 2, p = .29.
  n = 25 is below the pre-registered 60-item threshold, so G2 is underpowered. It is a non-significant
  positive difference, not evidence of no effect.
- **G3 (2-view retention ≥ a − 2 pp on SAT_test + BLINK-mv): PASS** (b 165, c 166, c s123 165 vs a 159/179).

What the E1 numbers actually show:
- **The gain is one family.** On the 6 camera-trajectory items ("where was the camera at Image N
  relative to Image 1"), b and c get 6/6 and c s123 gets 5/6, against 2/6 for a and 1/6 for raw. On the
  other 19 multi-view items (object–camera, observer, premise-compass, nearest camera, ego) **the arms
  are flat**: raw, heur, a, b and c s42 all score 7/19, and a_nopose and c s123 score 8/19. Multi-view training taught the model to read the N-view pose
  block for camera motion, which is the family closest to the training templates. It did not help questions
  that also need object localisation.
- **The motivating regression did not reproduce on P0 dev.** On multi-view items, a (9/25) is not below raw
  (8/25). So "fixing" it cannot be demonstrated here; the MMSI drop (72 → 56/198) involved different
  questions and is untestable under the held-out rule.
- **Gating baseline:** the pre-registered rule (2 images → a, otherwise raw) scores 44/100. It is
  below b (50) and c (54), but not significantly (gate vs c: 9 vs 19 discordant, p = .087). On 2-image items
  it equals a by construction (36/75).
- **2-image items in blind wording (E1b)** are a stricter retention check than E2. Results: c 41 vs a 36/75
  (+6.7 pp, p = .33) and b 37/75. By P0 type, cam_cam goes a 8 → c 12/20, cam_obj 15 → 17/25, obj_obj
  13 → 12/30. Multi-view-only training does not hurt 2-view questions, and it may help camera ones.
- **c is the right winner and replicates.** c s42 and s123 differ by 1 item overall (54 vs 53/100).
- raw at 28/100 is near the 4-option chance level (25 %). There were no unparsed answers in any arm.

Internal evidence (before E1, unchanged): pseudo-labels match the ARKit trajectory on 1297/1301 rotation,
1299/1380 translation, 305/310 extreme-turn and 331/370 nearest-camera items. Winner c was chosen on the
internal multi-view dev (c 385 vs b 361/517, p = .008). Both seeds pass G3.

Spend: **≈ $15.2** of the $40 cap. That is $14.25 for training and dev evals (Modal billing, 2026-12-01 UTC)
plus $0.96 for E1 (VGGT poses, format smoke test, and 7 eval runs; billing for 2026-12-02 UTC).
About $2 was lost to a local network outage that killed the first b/c runs, which were relaunched detached
and unchanged. About $1.7 was lost to a Modal preemption of c seed 123 at step ~3,200; Modal restarted
it from scratch, and the restart is not bit-identical (step-400 loss 0.2971 vs 0.2990).

Per-item rows: `results/eval_<arm>_seed<s>_p0dev.jsonl`. All tests: `results/analysis.json`.
Bundle record: `results/e1_bundle_report.json`.

## Results on internal data (seed 42; k/n, Wilson 95 %)
| arm | internal MV dev (517) | SAT_test (46) | BLINK-mv (133) | retention pooled (179) |
|---|---|---|---|---|
| raw | 219 (42.4 %, [38.2, 46.7]) | 28 | 45 | 73 (40.8 %, [33.9, 48.1]) |
| heur (raw + N-view pose text) | 224 (43.3 %) | 30 | 133 | 163 (91.1 %) |
| a (idea6 adapter + N-view pose text) | 284 (54.9 %, [50.6, 59.2]) | 27 | 132 | 159 (88.8 %, [83.4, 92.7]) |
| a_nopose (act7a convention) | 275 (53.2 %) | 27 | 132 | 159 |
| gate (2 img → a, ≥ 3 → raw) | 219 | 27 | 132 | 159 |
| b mixed (1,804 two-view + 1,800 MV) | 361 (69.8 %, [65.7, 73.6]) | 32 | 133 | 165 (92.2 %, [87.3, 95.3]) |
| **c MV only (3,600 MV)** | **385 (74.5 %, [70.5, 78.0])** | 33 | 133 | 166 (92.7 %, [88.0, 95.7]) |
| c, seed 123 | 377 (72.9 %, [68.9, 76.6]) | 32 | 133 | 165 (92.2 %) |

Internal dev by family (rotation 109 / translation 118 / cam_obj 120 / obj_obj 112 / extreme turn 26 / nearest 32):
raw 75/31/48/30/16/19; a 74/46/89/30/23/22; b 102/68/93/47/24/27; c 103/71/97/61/24/29;
c seed 123 104/74/99/48/24/28.
Paired tests: `results/analysis.json` (exact McNemar, scene-cluster bootstrap on the dev set).
Per-item rows: `results/eval_<arm>_seed<s>_sat_test+blink+mvdev.jsonl`.

---

## What was built
- **Rooms.** 260 upright ARKitScenes videos (240 train, 20 internal dev), one per room, all drawn from the 300
  rooms earlier idea folders had used. P0 took every fresh upright room (266) and excluded earlier-folder
  rooms by construction, so these are the only ARKit rooms disjoint from both P0 dev and the sealed P0 test
  (checked: 0 shared videos, 0 shared visits). Scene ids: `data/train_scenes.txt`, `data/dev_scenes.txt`.
  - A first selection (v1, fresh Training-fold rooms) turned out to share 150 rooms (61 identical videos) with
    P0's pool. It was discarded after a 5-set smoke test, before any full run (`data/discarded_v1/`).
- **View sets.** 765 sets of 3–6 frames (222/212/173/158 of N = 3/4/5/6; one 4-view set dropped for a
  missing frame), consecutive frames ≥ 15° or ≥ 0.5 m apart, ≤ 75° yaw step, ≤ 40 s span.
- **Geometry.** One N-view VGGT-1B pass per set, idea6 preprocessing (black-pad to square, 518 px), poses
  relative to Image 1, point maps in Image-1 coordinates pooled to 16×16 (21 min on one L40S).
- **Objects.** Frozen Qwen3-VL-8B with idea6's detection prompt on all 3,327 frames; boxes lifted with
  idea6's rule; a label seen in several views is used only if its lifted points agree within 0.15‖X‖.
- **Questions.** Five families, all requiring the N-view pose block, 70 % of view pairs excluding Image 1
  (so answers need chaining): rotation, translation, camera–object across views, object–object across
  views in an "Image k faces north" frame, and which-image aggregation (nearest camera, furthest turn).
  3,600 train items (700/700/900/700/600) from 240 rooms; 517 internal dev items from 20 rooms.
- **Pseudo-label audit** (VGGT answer vs ARKit trajectory, same views; `results/pseudolabel_audit.json`):

  | family | train | dev |
  |---|---|---|
  | rotation | 1297/1301 | 109/109 |
  | translation | 1299/1380 | 108/118 |
  | extreme turn | 305/310 | 26/26 |
  | nearest camera | 331/370 | 30/32 |

  Object families have no ground truth here (they come from Qwen boxes + VGGT points, as in idea6 Act 6).
- **Pose text.** `mv_common.format_pose_text`: byte-identical to idea6's hint for 2 views (unit-tested), one
  extra line per view for N > 2.

## Deviations from the task text
- Eval set: Zhengfei chose P0 dev (not a private blind set) on 2026-12-01.
- Rooms: earlier-folder ARKit rooms instead of fresh ones (reason above). No Hypersim/SAT multi-frame data
  were needed; SAT enters only through the unchanged 2-view half.

## E1 procedure (as run)
1. `python eval_bundle.py` converts P0 dev into `data/eval/p0dev_noposes.jsonl`. It uses P0's
   `prompt_question` verbatim and P0's image resize rule, and drops scenes in my train/dev lists (0 dropped;
   P0 writes ARKit ids as `ak_<video>`, which is handled). All 25 multi-view items were hand-checked
   (question, options, gold), image sizes were checked, and one item's views were inspected visually.
2. `python make_lock.py --e1 data/eval/p0dev_noposes.jsonl` was run before any inference.
3. `modal run modal_labelgen.py::eval_bundle_main --name p0dev` computes N-view VGGT poses, after a 5-item smoke test.
4. Format smoke test on 5 internal dev items in the external-bundle format (`data/eval/fmtcheck.jsonl`).
5. Each arm was run once (`eval_main --sets p0dev`), then `python analyze.py --e1 p0dev`.
P0's own baselines use the act7a protocol, our a_nopose arm (45/100 here).


## Files
`PLAN.md` (pre-registration + Addendum A1), `lock.json`, `mv_common.py` (pose text, prompt, question
families, parser), `data_build/arkit_fetch.py`, `data_build/build_items.py`, `modal_labelgen.py`,
`modal_train.py`, `analyze.py`, `make_lock.py`, `tests/test_mv_common.py`, `results/` (per-item rows,
`pseudolabel_audit.json`, `analysis.json`), `logs/`. Checkpoints: Modal volume
`mmml-idea10-multiview-adapter`, `models/{b,c}_seed42`, `models/c_seed123`.
