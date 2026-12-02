# idea10_proxy_bench (P0): an MMSI-free multi-view spatial QA proxy benchmark

## Final status (2026-12-01)

**Built and sealed.** Dev = 100 items (38 scenes), test = 302 items (145 scenes), from 150 fresh Hypersim scenes and
266 fresh ARKitScenes visits, disjoint from every earlier idea folder (`data/exclusions.json`: 176 Hypersim scenes,
532 ARKit videos + every other video of the same visits). Dev/test share no scene. Test is written to `test/`, hashed in
`lock.json` (items.jsonl `e9cdf106…`, 840 images), made read-only, and `test/README.md` forbids any agent from reading
it until P6. No model has been run on test.

**Dev baselines (run once, approved with a $5 cap): the proxy reproduces only part of the MMSI pattern.**
Raw Qwen3-VL-8B 28/100 vs Idea 6 `boot_lora_pose_text` s42 45/100 (+17.0 pp, McNemar p = 0.006, scene-cluster
95% CI [+5.7, +28.9] pp).
- **V1 holds:** cam–obj 7/25 → 15/25 (+32.0 pp, p = 0.039), matching MMSI (adapter helps camera–object).
- **V2 fails:** obj–obj 11/30 → 13/30 (+6.7 pp, p = 0.75). On MMSI the adapter hurt obj–obj; here it does not.
  The direction splits by frame: camera-viewpoint `ego` 4/9 → 3/9 and `facing` 4/8 → 3/8 go down, while
  `premise_dir` 1/8 → 3/8 and `observer` 2/5 → 4/5 go up. All cells are tiny.
- **V3 fails:** multi-view 8/25 → 9/25 (+4.0 pp, p = 1.0). Flat, not the drop seen on MMSI.
- cam–cam 2/20 → 8/20 (+30.0 pp, p = 0.07), same direction as MMSI.
Per PLAN.md nothing about the benchmark was changed after seeing these numbers. With n = 25–30 per type, V2/V3 are
consistent with "no effect" in either direction; the honest reading is that the dev proxy confirms the cam–obj gain but
does not reproduce the obj–obj and multi-view harm.

| Type | dev (target) | test (target) |
|---|---:|---:|
| cam–cam | 20 (20) | 60 (60) |
| cam–obj | 25 (25) | 80 (80) |
| obj–obj | 30 (30) | **82 (100), 18% short** |
| multi-view (3–6 images) | 25 (25) | 80 (80) |
| **total** | **100** | **302** |

- **Cross-view share** (target and anchor never visible in one common image): object items dev 56/74 (76%),
  test 153/221 (69%); within obj–obj dev 18/30 (60%), test 41/82 (50%). Requirement (≥ 50%) met in both.
- **Sources:** dev 50 ARKit / 50 Hypersim; test 138 ARKit / 164 Hypersim.
- **Subtype shortfalls (reported, not hidden):** `closest_obj` 2/8 dev, 2/24 test (four uniquely nameable,
  recognizable objects in two images is rare); `observer` 5/7, 16/25; `mv_ego` 2/3, 3/10; test `ego` 22/25,
  `premise_dir` 27/30. Type totals were kept by filling from same-type subtypes (Addendum A2), except test obj–obj.
- **Reference-frame variety:** premise directions cover all 8 compass directions (test: N 7, NE 4, E 4, SE 7, S 3,
  SW 4, W 2, NW 5); facing items use all 8 directions; observer items mix "facing toward" and "back to".
- Per-item records (`dev/items.jsonl`) hold the prompt, options, gold letter, gold label, the full gold computation
  (rule, positions, angles, margin), the answer-free spec, object ids with per-image pixel counts, and audit results.

## Audits (two independent checks on every item, plus recognizability)
| Check | dev | test |
|---|---|---|
| Geometry recompute (independent code; box centres **and** visible-surface centroids; margin ≥ 15°) | 154/165 pass | 471/474 pass |
| Blind answerer (subagent, top-down sheet, no gold) | 112/112 agree | 341/349 agree |
| Recognizability (GT-mask crops, by hand) | 21/102 objects dropped | 78/342 objects dropped |
| A3/A3b camera-frame reading check (`ego`, `mv_ego`) | 9/22 dropped | 26/66 dropped |

- The 8 test answerer disagreements are all `cam_turn` items in one answerer batch; recomputing the heading change
  directly from that packet's own headings gives the gold bin every time, so they are answerer errors and were kept
  (`audit/answerer_test_review.json`). The 3 items the answerer marked ambiguous are all removed by A3b.
- Every wording was written blind by separate subagents (dev and test separately) from answer-free specs and checked
  by hand against its spec; option texts were also checked mechanically (`tools/check_options.py`). 8 test stems that
  copied or nearly copied a dev stem were reworded by a fresh blind subagent; no test stem now has similarity > 0.9 to
  any dev stem (`wording/edits_test.json`).
- Left/right handedness of both world frames was checked against image positions (Hypersim 353/353, ARKit 28/28).

## Plan addenda (all before any model output; details in PLAN.md)
- **A1** generator reservoir kept per (subtype, stratum) so cross-view candidates survive.
- **A2** reserve items from same-type subtypes keep the type totals when a scarce subtype runs out.
- **A3** "nearer/farther from the camera" must also hold for straight-line distance (≥ 0.3 m gap).
- **A3b** "left/right of A from camera k" must also hold by image angle (both in front, ≥ 10°); found by the blind answerer.
- **A4** append-only extension of the seeded queue for object subtypes (same order and caps), fully re-audited.
- **A5** type fill takes cross-view items first; co-visible obj–obj trimmed so obj–obj stays ≥ 50% cross-view
  (cost: test obj–obj 97 → 82).

## Dev baselines (`results/dev_full/`, scored by `score.py`)
Protocol fixed in PLAN.md / `modal_baselines.py` (Idea 6 Act 7a format; VGGT pose text on 2-image items only; greedy).
Both arms parsed every answer (0 unparsed).

| Type | raw k/n [Wilson 95%] | adapter k/n [Wilson 95%] | diff | fixed / broken | McNemar p | scene-cluster CI of diff |
|---|---|---|---:|---|---:|---|
| cam–cam | 2/20 [2.8, 30.1] | 8/20 [21.9, 61.3] | +30.0 | 7 / 1 | 0.070 | [0.0, 61.9] |
| cam–obj | 7/25 [14.3, 47.6] | 15/25 [40.7, 76.6] | +32.0 | 10 / 2 | 0.039 | [11.5, 54.2] |
| obj–obj | 11/30 [21.9, 54.5] | 13/30 [27.4, 60.8] | +6.7 | 6 / 4 | 0.754 | [−18.2, 22.5] |
| multi-view | 8/25 [17.2, 51.6] | 9/25 [20.3, 55.5] | +4.0 | 3 / 2 | 1.000 | [−16.7, 32.0] |
| **overall** | 28/100 [20.1, 37.5] | 45/100 [35.6, 54.8] | +17.0 | — | 0.006 | [5.7, 28.9] |

- By source: ARKit 17/50 → 25/50 (p = 0.13), Hypersim 11/50 → 20/50 (p = 0.022).
- Object items, cross-view 18/56 → 27/56 (p = 0.049); co-visible 7/18 → 9/18 (p = 0.75).
- 2-image items 20/75 → 36/75; ≥ 3-image items 8/25 → 9/25 (the adapter gets no pose text there, as in Act 7a).
- Raw cam–cam (2/20) is below the 25% chance rate; raw over-picks "B" (40/100 predictions vs 25 gold), the adapter
  over-picks "A" (41/100 vs 27 gold).
- Proxy validity: V1 holds; V2 and V3 do not (`results/dev_full/scores.json` → `proxy_validity`).

## Compute and cost so far
Data building ran locally (HTTP range reads). Modal: one failed smoke run (VGGT step only), one 5-item smoke run,
and one full dev run (VGGT on L40S; each Qwen arm on an A100-80GB, 21 s and 41 s of generation plus model load).
Total Modal spend is well under the $5 cap (estimated < $1; exact figure on the Modal dashboard).

## Files
`PLAN.md`, `lock.json`, `dev/items.jsonl` + images, `test/` (sealed), `data/scenes_used.json`, `data/exclusions.json`,
`results/benchmark_stats.json`, `audit/` (recompute, A3/A3b, answerer in/out/review, recognizability sheets + reviews),
`wording/` (brief, specs, blind wordings, edit logs), `src/` and `tools/` (generator, selection, assembly, audits),
`modal_baselines.py`, `score.py`.
