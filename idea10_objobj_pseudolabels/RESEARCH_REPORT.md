# P5: object–object pseudo-labels from the explicit grounder (`idea10_objobj_pseudolabels/`)

## Final status (2026-12-01, final): Stage 1 failed L1; GT-label arm D fails primary gate G1′ on P0 dev (p = .18); H2′ not supported

**P0-dev result (run once, 2026-12-01 19:55, after Zhengfei's go-ahead; lock.json["A4_p0dev"]).** P0 dev has 100
items in 38 scenes: 30 object–object (18 cross-view / 12 co-visible) and 25 camera–object. Each arm ran once; no reruns.
k/n with Wilson 95%:

| Arm | Object–object | — cross-view | — co-visible | Camera–object | All 100 |
|---|---|---|---|---|---|
| R raw | 11/30 = 36.7% [21.9, 54.5] | 6/18 | 5/12 | 7/25 = 28.0% | 30/100 |
| A s42 (original) | 10/30 = 33.3% [19.2, 51.2] | 8/18 | 2/12 | 15/25 = 60.0% | 41/100 |
| A s123 | 10/30 = 33.3% | 7/18 | 3/12 | 15/25 = 60.0% | 41/100 |
| **D s42 (GT labels)** | **16/30 = 53.3%** [36.1, 69.8] | 13/18 | 3/12 | 15/25 = 60.0% | 43/100 |
| D s123 | 11/30 = 36.7% [21.9, 54.5] | 10/18 | 1/12 | 14/25 = 56.0% | 40/100 |
| D_shuf s42 | 9/30 = 30.0% | 7/18 | 2/12 | 16/25 = 64.0% | 43/100 |

| Gate (pre-registered, PLAN A2) | Result | Verdict |
|---|---|---|
| **G1′** obj–obj D s42 − A s42 ≥ +8 pp and McNemar p < .05 | +20.0 pp (10 vs 4), p = .18, scene-cluster CI [0.0, +42.9] | **FAIL** (p) |
| G2′ obj–obj D ≥ R | 16/30 vs 11/30 (+16.7 pp, p = .30) | pass |
| G3′ cam–obj D − A ≥ −3 pp | 15/25 vs 15/25 (0 discordant) | pass |
| G4′ (secondary) D s123 − A s123 > 0 | 11/30 vs 10/30 (+3.3 pp, 6 vs 5, p = 1.0) | pass (barely) |
| G5′ (secondary) D − D_shuf > 0 | 16/30 vs 9/30 (+23.3 pp, 9 vs 2, p = .065) | pass |

**H2′ is not supported**, because G1′ fails. The point estimate is large, but the evidence is weak:
- **Seed variance is as large as the effect.** D s123 is 11/30, the same as raw and only 1 item above A s123. The
  +20 pp comes from one seed.
- **The gain is narrow.** For D s42 it sits in ego (8/9 vs A 3/9) and observer (5/5 vs 2/5), the two three-object
  conventions D trained on most. It is on cross-view items (13/18 vs 8/18), the opposite of internal dev.
  D is worse on `facing` (1/8; s123 0/8), a convention with no training items in D.
- **Rerun noise is about the size of the gate.** A s42 reproduces P0's own run on 96/100 responses (same inputs and
  protocol; bf16 GPU nondeterminism). But 3 of the 4 flips are object–object, so A s42 is 10/30 here vs 13/30 in
  P0's run. Raw reproduces 97/100 (30/100 here vs P0's 28/100).
- The pre-registered reading for "D > A and D > D_shuf" (label quality binds) is suggested by seed 42 only. With n = 30
  and seed 123 flat, I would not claim it.

Camera–object retention holds (G3′). No MMSI access; P0 test was not opened. Spend ≈ $13.4 of $50.

**What is left:** nothing pre-registered. A stronger test would need more object–object items (P0 test, reserved
for P6) or more seeds. Neither is in scope, and neither was run.

**Update after L1.** Zhengfei chose the GT-label ceiling arm (PLAN Addendum A2): arm **D** trains the Act 6 recipe
with object–object items whose names and answers come from Hypersim/ARKit GT, and the control **D_shuf** permutes
those answers. The first build gave only 394 items (< 600 floor), so I stopped and asked. Zhengfei chose to mine more
training pairs (Addendum A3, CPU only). Result: **633 GT items** from 182 pairs in 70 scenes. That is ego 270,
cam_premise 180, rel_premise 125, observer 58; 98 cross-view; 468 Hypersim / 165 ARKit. The 900 target was not reached
because three-object conventions need three uniquely named objects, so D has fewer object–object items than the
original adapter (633 vs 900); this works against D. Training and eval code passed smoke tests. **No full training
and no P0-dev inference yet;** P0's dev split is not sealed yet.

**Training (done).** D s42, D_shuf s42 and D s123 each trained on 3,333 items (1,000 SAT cam + 800 SAT obj + 900
original cam–obj + 633 object–object). Last-200 answer-token loss on the object–object items: D 0.234 / 0.232,
D_shuf 0.279.

**Internal dev, sanity only (not a gate; D's training data uses the same GT rules, so a D gain here is expected and
is not evidence for H2′).** 100 object–object (13 cross-view) + 40 camera–object, k/n with Wilson 95%:

| Arm | Object–object | — cross-view | — co-visible | Camera–object |
|---|---|---|---|---|
| R raw | 31/100 = 31.0% [22.8, 40.6] | 4/13 | 27/87 | 8/40 = 20.0% [10.5, 34.8] |
| A s42 (original) | 27/100 = 27.0% [19.3, 36.4] | 5/13 | 22/87 | 34/40 = 85.0% [70.9, 92.9] |
| A s123 | 21/100 = 21.0% [14.2, 30.0] | 4/13 | 17/87 | 36/40 = 90.0% |
| **D s42 (GT labels)** | **36/100 = 36.0%** [27.3, 45.8] | 4/13 | 32/87 | 35/40 = 87.5% [73.9, 94.5] |
| D s123 | 35/100 = 35.0% [26.4, 44.8] | 3/13 | 32/87 | 34/40 = 85.0% |
| D_shuf s42 | 31/100 = 31.0% [22.8, 40.6] | 4/13 | 27/87 | 33/40 = 82.5% |

Paired on object–object: D s42 − A s42 +9 pp (13 vs 4, McNemar p = .049; scene-cluster CI [0.0, +18.4]);
D s123 − A s123 +14 pp (18 vs 4, p = .004; CI [+6.9, +20.7]); D − D_shuf +5 pp (13 vs 8, p = .38); D − R +5 pp (15 vs
10, p = .42). Camera–object: D − A +2.5 pp (2 vs 1). Reading: correct labels move the adapter from below raw back to
slightly above it, and only on co-visible items. Every arm stays near chance (25%) on object–object, and nothing
improves cross-view. A large P0-dev effect is therefore unlikely; the P0-dev run decides the gates.

### Stage 1 (original P5 question): stopped, gate L1 failed

**Bottom line.** On Hypersim scenes with GT, the high-recall + 3D-identity grounder gives object–object labels
that are only slightly better than the original one-pass labels. On the same 944 tuples, the grounder is right
on **176/944 = 18.6%** [16.3, 21.2] and one-pass on **150/944 = 15.9%** [13.7, 18.4]. That is +2.7 pp
(scene-cluster CI [+0.2, +6.3]), exact McNemar p = 8.7e-7 (28 vs 2 discordant). Pre-registered gate L1 needed
≥ 85% and ≥ +10 pp, so **L1 fails**. Per PLAN §4, I stopped before Stage 2 (full labeling) and Stage 3 (training).
No training run, no P0-dev inference, and no MMSI access took place.

**Why it fails: naming and instance identity, not geometry.**

| Where the labels break (Stage 1, 60 pairs → 51 with resolved tuples, 40 scenes) | Grounder (G) | One-pass (O) |
|---|---|---|
| Names whose localized instance is a valid instance of the named class | 126/172 = 73.3% [66.2, 79.3] | 104/172 = 60.5% [53.0, 67.5] |
| — wrong class / bad or split mask / unresolved / unmapped name | 14 / 21 / 1 / 10 | 25 / 31 / – / 12 |
| Tuples with an ambiguous name (another same-class instance ≥ 100 px in view) | 1,204/2,234 | 1,016/2,808 |
| **Geometry given valid, unique instances** (label = GT on those instances) | **176/204 = 86.3%** [80.9, 90.3] | 174/228 = 76.3% [70.4, 81.4] |

- **Geometry is mostly fine** for the grounder, and better than one-pass. This repeats idea8/idea9: with the
  right instances, lifting and frame readout work.
- **Names are the problem.** Qwen's DETECT names ("chair", "pillow", "cabinet", "table") usually refer to one of
  several same-class objects in Hypersim rooms. Every label that uses such a name is unverifiable, and it is
  just as ambiguous as training text. A fifth to a quarter of names are also localized to the wrong object
  (e.g. "sofa" → an armchair, "table" → a chair).
- **The stability gate does nothing here.** s4 = 1.0 on all 2,234 tuples that pass the 11.5° margin rule, and the
  identity selector already enforces s1 ≥ −2. So "gate-accepted" = "margin-passing" (L2's 100% acceptance is
  vacuous). This matches idea9: confident wrong instances have s4 = 1.0.
- **Original Act 6 labels, replayed exactly** on these pairs (same-view pairs, camera-1 x/z quadrants): 10/66 =
  15.2% [8.4, 25.7] correct excluding ambiguous names; 10/111 = 9.0% counting them wrong; 47/111 = 42.3%
  correct w.r.t. the instances actually localized. The old adapter's 900 object–object labels were therefore
  mostly wrong or unverifiable, which fits its object–object regression.
- **A GT-free fix does not appear to exist in this data** (post hoc, exploratory). Dropping any name for which
  the grounder finds ≥ 2 distinct candidate instances (log-odds ≥ 0) keeps 34/2,234 tuples (5 pairs), 14 of
  them correct. Looser thresholds keep 114–144 tuples at 10–12% correct.

**What passed:** pipeline checks only. GT and VGGT camera-1 conventions agree (camera-2 direction and object
directions match to ~0.05). The labeler runs at ~70 s/pair.
**What failed:** L1 (both accuracy criteria; the p-value criterion passed).
**Not done (blocked by L1):** Stage 2 full labeling (362 pairs prepared, images fetched), arms O/B/C training,
the internal-dev winner choice, and P0-dev evaluation (gates G1–G5). H2 is untested.

**What is left / options** (decision for Zhengfei):
1. Stop P5 here and report it as a null: grounder labels do not fix the label problem because the names are
   ambiguous.
2. A **GT-label ceiling arm** (new scope, needs a plan addendum and approval). Train the same recipe with
   object–object items whose names and answers come from Hypersim/ARKit GT (unique names, ≥ 15° margins, as in
   `build_idev.py`) on training-pool scenes. Evaluate on P0 dev against A and R. This tests H2's premise
   directly: do *correct* object–object labels teach the adapter at all? Estimated ~$6 (one training run +
   evals); no grounder labeling needed.
3. Proceeding with grounder labels as planned is **not** recommended: ~80% of the labels are wrong or
   unverifiable.

**Spend:** ≈ $4.0 of the $50 cap (`logs/spend.md`).

---

## Details

### Protocol followed
PLAN.md (pre-registered 2026-12-01) plus Addendum A1 (before Stage 1). Hashes are in `lock.json["stage1"]`
(PLAN, all P5 code, upstream read-only sources, pools/pairs/internal-dev manifests), locked before the Stage 1
GPU run. Stage 1 used the first 60 Hypersim train-pool pairs in seeded order (44 scenes, ≤ 3 per scene; 9 pairs
yielded no resolved tuple). The scoring rules were fixed before any Stage 1 label was scored
(`score_stage1.py`, `gt_hypersim.NAME_RULES`). The smoke run (5 pairs) was used only to debug code.

### Stage 1 tables (k/n, Wilson 95%)
Accuracy excluding ambiguous names (the L1 metric) | counting ambiguous as wrong | instance-relative (secondary):

| Labeler / subset | n tuples | excl. ambiguous | ambiguous = wrong | instance-relative |
|---|---:|---|---|---|
| Original Act 6 replay | 111 | 10/66 = 15.2% | 10/111 = 9.0% | 47/111 = 42.3% |
| O, new conventions, all | 2,808 | 174/1,792 = 9.7% | 174/2,808 = 6.2% | 912/2,808 = 32.5% |
| O, margin ≥ 11.5° | 2,066 | 142/1,290 = 11.0% | 142/2,066 = 6.9% | 751/2,066 = 36.4% |
| G, gate-accepted (= margin-passing) | 2,234 | 176/1,030 = 17.1% | 176/2,234 = 7.9% | 1,152/2,234 = 51.6% |
| — G cross-view | 576 | 70/219 = 32.0% | 70/576 = 12.2% | 353/576 = 61.3% |
| — G co-visible | 1,658 | 106/811 = 13.1% | 106/1,658 = 6.4% | 799/1,658 = 48.2% |
| — G ego / rel_premise / cam_premise / observer | 552/552/760/370 | 21.6 / 12.2 / 21.4 / 10.9% | 9.1 / 6.2 / 9.5 / 5.4% | 56.9 / 44.6 / 57.9 / 41.1% |

Gate L1 (paired, G-accepted tuples where O also labels and neither is ambiguous/degenerate, n = 944): G 18.6%
vs O 15.9%. G-acc ≥ 85%: **no**. Diff ≥ +10 pp: **no** (+2.75 pp). p < .05: yes (8.7e-7). **L1 FAIL.**
Gate L2 (accepted fraction ≥ 40%): 2,234/2,234; passes, but vacuously (s4 ≡ 1.0).

### Files
- `PLAN.md` (+ Addendum A1), `lock.json`, `logs/spend.md`
- Data: `data/pools.json` (pools and exclusions), `data/pairs.jsonl` (all view pairs with split),
  `data/sat_pairs.jsonl`, `data/idev/items.jsonl` (internal dev, 140 GT items; never run), `data/label_*.jsonl`
  (labeler manifests), `data/images/`, `data/sat/`. Scenes used so far: the 60 Stage 1 pairs
  (`data/sel_stage1.jsonl`), the 5 smoke pairs (`data/sel_smoke.jsonl`), and the 44 internal-dev pairs (GT only).
- Code: `modal_label.py` (VGGT + DETECT + one-pass + locked grounder), `labels.py` (tuples, frames_v3 readout,
  s4), `gt_hypersim.py`, `score_stage1.py`, `build_train.py`, `build_idev.py`, `modal_train.py` (training/eval copy,
  MMSI eval removed; not yet run), `modal_sat_export.py`, `data_build/`.
- P0 dev: `build_p0dev.py`, `data/p0dev/` (inputs), `results/eval/p0dev_*.jsonl` (per-item responses),
  `results/eval_p0dev_summary.json`, `results/eval_p0dev_rows.jsonl`, `results/p0dev_gates.json`.
- Results: `results/stage1_stage1.json` (summary), `results/stage1_stage1_rows.jsonl` (per-tuple rows, both
  labelers, GT outcome), `results/stage1_stage1_orig_rows.jsonl`, `results/stage1_stage1_names.jsonl`,
  `results/label_runs/stage1/*.pkl` (raw evidence).

### Caveats
- Hypersim rooms are cluttered; real-photo scenes (ARKit) may have fewer same-class duplicates. ARKit GT only
  covers 17 furniture classes, so it was not used for Stage 1.
- The ambiguity rule is class-level: a descriptor such as "white chair" might disambiguate for a reader, but the
  rule cannot see attributes. The instance-relative column shows the upper bound if every such name were
  resolved the way the labeler resolved it. Even then the grounder is right on only 51.6% of tuples, so L1 would
  still fail.
- Hypersim renders may be in Qwen3-VL's pretraining data (noted in idea8); this would, if anything, favour the
  labelers.
