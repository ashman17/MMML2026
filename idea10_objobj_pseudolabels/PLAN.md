# idea10_objobj_pseudolabels (P5): do grounder-quality object–object labels teach the pose-text adapter?

Pre-registration, written 2026-12-01, before any label is generated, any model is trained, or any held-out item is
seen. Every earlier folder is read-only; all new code and outputs live here. MMSI-Bench is never opened, listed,
sampled or run (SHARED RULES §1). No step ends in an MMSI run. Budget cap: **$50 Modal** (set by Zhengfei 2026-12-01).

## 1. Hypothesis

The Idea 6 `boot_lora_pose_text` adapter got worse on object–object questions (MMSI aggregate, quoted only as
motivation: 29 → 23/24 of 94). Its 900 object–object labels came from one-pass Qwen boxes lifted on an 8×8 VGGT
grid. They were co-visible only, with one convention ("Image 1 faces ⟨d⟩", compass quadrants), and nothing
checked them against GT.
**H1 (labels):** the idea8 high-recall + 3D-identity grounder, with its locked stability gate, gives much more
accurate object–object labels than the one-pass pipeline.
**H2 (adapter):** replacing the adapter's object–object items with gate-accepted grounder labels, in varied
frame conventions and with ≥ 50% cross-view items, improves object–object accuracy over the original adapter
without hurting camera–object questions.

## 2. Scenes and data hygiene

- **Hypersim training pool.** The 176 scenes on disk (`idea8_two_obj_routing/data/hypersim/`), minus every
  scene in an earlier evaluation cohort (idea8 `cohort`, `cohort_v2`; idea9 `cohort_v3`: 45 scenes) and the 12
  idea9 learned-reader dev scenes. All 176 are in P0's exclusion list, so **no training scene can appear in P0's
  dev or test**. The remaining pool is split by `sha256("p5-split|"+scene) mod 100 < 25` → **internal-dev scenes**
  (never used for training) vs **train scenes**.
- **ARKitScenes training pool.** The 300 videos cached in `idea9_two_obj_transfer/data_arkit/` (all in P0's
  exclusion list), minus the 12 `cohort_b` evaluation videos **and every video of the same visit**. Same hash split.
- **SAT.** The static `SAT_train` pairs (cam_motion and obj_motion with no object moved) that the original
  bootstrap drew from (Modal volume `mmml-idea6-geoground-vggt`, `feature_cache/sat_train.pt`). SAT has no 3D GT.
- Every scene/video/SAT index used is written to `data/scenes_used.json`, with its role (train / internal-dev /
  label-quality).
- Read-only reuse: idea8 `modal_recall.py` candidate generation (locked sources `qwen, qwen640, gdino2, qtile`, SAM
  `all3`, crop verification), `identity.make_selector(d_rel=0.15, occ_tol=0.1)`, `analyze.fit_up`, and the s4
  perturbation; idea6 `DETECT_PROMPT`, `_lift_box_to_3d`, `format_vggt_heuristic_hint` and the Act 6 training loop;
  idea10 P1 `frames_v3.py` for every frame computation. Copied code is marked "verbatim" with the source file
  and its SHA-256 in `lock.json`. The router is **not** used: phrases come straight from the item spec.

## 3. Label generation (one pipeline, two labelers on identical tuples)

Per view pair (two frames of one scene, scene overlap ≥ 15% by GT/depth reprojection for Hypersim/ARKit; SAT
pairs as given):
1. **Names.** Frozen Qwen3-VL-8B with idea6 `DETECT_PROMPT` on each view (padded square, 512 px; as the original
   bootstrap) → up to 3 (label, box) per view. Names are lower-cased; a name proposed twice in one view, or names
   that differ only in plural, are dropped.
2. **One-pass labeler (O)**, the original method: each name keeps the box of the view that proposed it (view 1
   if both), lifted with idea6 `_lift_box_to_3d` on the 8×8 pooled VGGT camera-1 point map (conf ≥ 0.8; same
   VGGT protocol as the SAT cache: black pad to square, 518 px).
3. **Grounder labeler (G)**: each name is grounded in **both** views with the locked recall configuration, and
   the position comes from the identity selector. Gate per label: **s4 ≥ 0.8 and s1 ≥ −2** (locked
   `lock.json["recall"]["gate"]`), with s4 the 50-perturbation stability of the *label* under the tuple's
   frame and options.
4. **Up vector**: `fit_up` on the VGGT camera-1 cloud, the same for O and G. Camera k's forward is the VGGT
   optical axis.
5. **Tuples.** For ordered name pairs (target B, anchor A), plus a third name C where a convention needs one:
   - `ego_k` (k ∈ {1, 2}): left/right × nearer/farther from camera k;
   - `rel_premise`: "C is ⟨d⟩ of A", d uniform over 8 directions; compass answer family (cardinal or
     intercardinal, whichever has the larger margin);
   - `cam_premise`: "Image k was taken facing ⟨d⟩" (the original convention, generalized to both k and all 8 d);
   - `observer`: standing at A facing C, turn ∈ {0, 180}; front/back × left/right.
   **Cross-view** tuple: under G, the anchor and target are each "seen" only in different views (identity status
   `outside`/`occluded` in the other view). **Co-visible**: both seen in one common view.
6. **Margin filter (both labelers):** the label's bearing must be ≥ 11.5° from every decision boundary under that
   labeler's own geometry (the original `0.20·sep` rule), and the planar separation must be ≥ 0.12 × the median
   scene depth.

**Training sets.**
- **G900** (arm B) and **G1800** (arm C): gate-accepted G tuples sampled with a seeded hash order. Constraints:
  ≤ 8 tuples per view pair; ≥ 50% cross-view; conventions balanced (ego 30%, rel_premise 25%, cam_premise 20%,
  observer 25%, ±5%); gold options balanced within ±3%; sources as available, target ⅓ each of SAT / Hypersim /
  ARKit. G900 ⊂ G1800.
- **O900** (arm O): **the same 900 tuples as G900**, labelled by O instead. Label differences are then the only
  difference between arms O and B.
- Wordings: 6 or more hand-written training templates per convention, sampled per item. These are training
  text, not evaluation items, and are disjoint from every evaluation wording (exact-match check against P0 dev
  once it exists).
- Pose text: `format_vggt_heuristic_hint(R2, t2)` from the same VGGT run, relative pose camera 2 ← camera 1
  (the SAT-cache convention). Images are resized to max side 448 (as Act 6).

## 4. Stage 1: label quality on Hypersim GT (decides whether training is worth it)

**Sample**: the first 60 Hypersim train-scene view pairs in seeded order (≤ 3 per scene). **Every** tuple the
pipeline produces on them is scored before any training. (These tuples may also go into training; the GT check
does not filter them.)

**GT.** Hypersim world positions (`position.hdf5`), instance maps and mesh-object OBBs; up = world +z. A
labeler's object is matched to the GT instance that covers the majority of its pixels (O: inner 65% of the box;
G: the selected mask, in each view it uses). Outcomes per label:
- `correct`: the frames_v3 readout on the GT OBB centres of the matched instances, with GT camera axes and GT up,
  equals the label;
- `wrong_geometry`: the matched instances are right, but the label disagrees with GT;
- `wrong_identity`: G fused two views that matched different instances, or a match covers < 50% of pixels;
- `ambiguous_name`: the matched instance's NYU40 class has another instance with ≥ 100 px in the shown views.
  These are reported but excluded from the accuracy denominator; they are also reported with them counted wrong.

**Reported** (Wilson 95% CIs, k/n): accuracy of (i) the original Act 6 convention replayed exactly (cam-1 xz plane,
"Image 1 faces north", quadrants) for O; (ii) O under the new conventions; (iii) G, all labels; (iv) G,
gate-accepted. Also the accepted fraction, overall and split by cross-view/co-visible and by convention. Paired
comparison G-accepted vs O on the same tuples uses exact McNemar, with a scene-cluster bootstrap of the
difference.

**Gate L1 (go/no-go for training):** G-accepted accuracy ≥ **85%** **and** G-accepted − O ≥ **+10 pp** on the
same tuples, with McNemar **p < .05**. If L1 fails, I stop, report, and ask before training.
**L2 (descriptive):** accepted fraction ≥ 40%. Below that, labeling cost is re-estimated before Stage 2.

## 5. Arms (all: Act 6 `boot_lora_pose_text` recipe, unchanged)

Rank-16 LoRA (α 32, dropout 0.05, q/k/v/o/gate/up/down), lr 5e-5, AdamW wd 0.01, cosine to 5e-6, grad-accum 8,
1 epoch, answer-token CE, pose text on every item, 34 zero dummy geo tokens, `POST_PROMPT`, images max side 448,
SAT swap augmentation and 25% blank images on SAT cam items as in Act 6. Training is a copy of
`train_and_eval_act6` with its MMSI evaluation **removed**.

| Arm | 1,000 SAT cam | 800 SAT obj | 900 cam–obj (original one-pass) | object–object | n |
|---|---|---|---|---|---:|
| R | raw Qwen3-VL-8B, no LoRA, no pose text | | | | — |
| A | original adapter (existing checkpoints `act6_models/boot_lora_pose_text_seed{42,123}`) | | | original 900 | 3,600 |
| O | same | same | same | **O900** (one-pass labels, new tuples) | 3,600 |
| B | same | same | same | **G900** (grounder labels) | 3,600 |
| C | same | same | same | **G1800** | 4,500 |

The SAT/cam–obj items of O/B/C are the same items as Act 6 (same selection code and seed). O, B and C are trained
with seed 42.
**Winner W** ∈ {B, C}: the higher object–object accuracy on the internal dev set (§6); ties → B (smaller). W is
retrained with seed 123. Arm A's seed 123 already exists.

Decompositions (secondary): A → O = new images, conventions and cross-view items with old-quality labels;
O → B = label quality alone; B → C = quantity.

## 6. Evaluation sets

**Internal dev** (for smoke tests, sanity and choosing W; never used for any gate): GT-labelled items from the
internal-dev Hypersim scenes and ARKit videos. Target 100 object–object (≥ 50% cross-view) + 40 camera–object.
Names are GT classes that are unique by P0's confusable groups; gold comes from GT via frames_v3, with a ≥ 15°
margin. Template wordings (dev only). Prompt protocol as P0 (below).

**Test = P0 dev** (`idea10_proxy_bench/dev/`, decided by Zhengfei), read once when sealed, with its item list
SHA-256 added to `lock.json` **before** any inference on it. Strata:
- **object–object** = P0 types `ego`, `premise_dir`, `facing`, `observer` (2 images), split cross-view /
  co-visible;
- **camera–object** = `obj_in_cam_quad`, `closest_obj`;
- secondary: `mv_objobj` (3–6 images; arms see pose text only on 2-image items, as P0's protocol), cam–cam.
Prompt protocol: exactly P0's (`Image k:` before each image, stem, `\nOptions: A: …`, idea6 `POST_PROMPT`,
`parse_answer_letter`, max side 768 px for 2 images, 512 px for ≥ 3; VGGT pose text for 2-image items with pad-to-
square 518 input). Greedy, 16 tokens. Arms on test: R, A s42, A s123, O s42, B s42, C s42, W s123.
P0 dev is not used for any decision before this run.

## 7. Gates on P0 dev (pre-registered)

Primary arm: **W seed 42** vs **A seed 42**, paired on the same items.
- **G1 (object–object gain):** W − A ≥ **+8 pp** and exact two-sided McNemar **p < .05**. A scene-cluster bootstrap
  95% CI (10k) is reported.
- **G2 (not below raw):** W ≥ R on object–object (point estimate).
- **G3 (camera–object retention):** W − A ≥ **−3 pp** (point estimate), McNemar reported.
- **G4 (replication, secondary):** W s123 − A s123 > 0 on object–object.
- **G5 (label-quality attribution, secondary):** B − O > 0 on object–object.
H2 is supported only if G1–G3 all pass.

**Power warning (written before any data).** P0 plans ~30 object–object dev items. With n = 30, +8 pp is
about 2.4 items. McNemar p < .05 needs at least 6 discordant pairs with none going the other way, so G1 can only
pass if the effect is very large (≳ +20 pp). A G1 failure at this n is therefore weak evidence against H2; it
will be reported as "not detected", with the CI.

## 8. Statistics

Wilson 95% intervals for proportions; exact two-sided McNemar for paired arms; scene-cluster bootstrap (10k) for
paired differences when items share scenes; k/n everywhere. No multiplicity correction on the single primary
test (G1). Secondary tests are labelled exploratory.

## 9. Compute and stopping rules

All GPU work runs on Modal. Grounder and labelers use L40S (idea8 image); training and eval use A100-80GB (Act 6
image). Each stage is smoke-tested on ≤ 5 items first. **I stop and ask Zhengfei before**: the Stage 1 GPU run,
the full labeling run, the first training run, and the P0-dev test inference. Rough estimate: Stage 1 ~$4,
labeling ~$15–20, 3 + 1 trainings ~$6, internal-dev and P0-dev eval ~$5, smokes and cold starts ~$5; total
≈ $35–40 of $50. Spend is logged in `logs/spend.md`.

## 10. What would change the plan (only before the affected stage, logged as dated addenda)

- L1 fails → stop (no training).
- Fewer than 900 accepted cross-view-eligible tuples after the full labeling budget → the cross-view quota is
  lowered to what was obtained and reported; G1800 shrinks to what exists (≥ 1,350, else arm C is dropped).
- P0 dev not sealed when training ends → wait and ask.

## Addendum A1 (2026-12-01, before Stage 1; written after the 5-pair smoke test only)

Clarifications from building the pipeline. No gate or threshold changes.
1. **Pools.** The Hypersim pool has 122 scenes (91 train / 31 internal dev). The ARKit pool has 288 videos;
   pairs were built for the first 140 in seeded order (CPU-time cap), giving 78 train and 31 internal-dev
   pairs. SAT: 140 static pairs from bootstrap-pool positions ≥ 2500, which never supplied an original label.
2. **Eligible training tuples:** G gate-accepted (incl. G's margin/separation rule) **and** O has positions for
   every object. O900 relabels exactly these tuples with O's readout, whatever O's own margin. "Margin filter
   (both labelers)" in §3.6 is therefore applied to O only in Stage 1 reporting (the `O_margin_ok` subset).
3. **Stage 1 outcomes** (implemented in `score_stage1.py`, rules fixed before any Stage 1 label is scored):
   - `wrong_identity` also covers a match covering < 50% of the mask/box pixels (`bad_mask`), and a name whose
     matched NYU40 class is incompatible with the name. The table is in `gt_hypersim.NAME_RULES`, written
     before scoring and unchanged since.
   - `gt_degenerate`: two names matched the same instance. These tuples are excluded.
   - **Secondary metric:** *instance-relative accuracy*: correct w.r.t. the instances each labeler
     localized, with ambiguous names counted. It is reported alongside the L1 metric and does not change L1.
4. **Internal dev** (`data/idev/items.jsonl`, built from GT before any model run on it): 100 object–object (13
   cross-view, 87 co-visible) + 40 camera–object, from 44 internal-dev pairs. Cross-view is scarce under the
   strict GT uniqueness rule, so W is chosen on all 100 object–object items, as planned.
5. **Labeler timing (smoke):** ~70 s per pair plus ~30 s model load per container → full labeling of ~300 pairs
   ≈ 6 L40S-hours (≈ $12), below the earlier estimate.

## Addendum A2 (2026-12-01): GT-label ceiling arm, approved by Zhengfei after L1 failed

Stage 1 failed L1 (RESEARCH_REPORT.md), so arms O/B/C are cancelled: their labels are ~80% wrong or unverifiable.
Zhengfei chose to test H2's **premise** instead: *do correct object–object labels teach the pose-text adapter
object–object relations at all?* Everything below was written before any GT training item was generated and
before any training or P0-dev inference.

**Hypothesis H2′.** With 900 object–object items whose names and answers come from GT, the Act 6 recipe beats
the original adapter on object–object questions without losing camera–object accuracy.

**Training items (`build_gt_train.py`).**
- Pairs: every *train*-split pair in `data/pairs.jsonl` (Hypersim 204, ARKit 78); none from internal-dev scenes,
  P0's pool, or any earlier evaluation cohort. SAT has no GT, so it is not used here.
- Objects and gold: exactly `build_idev.py`'s rules (GT instances of named classes, "seen" ≥ 4,000 px and not
  touching the border, unique by confusable group with no other group instance ≥ 100 px in either view,
  frames_v3 gold on GT centres, margin ≥ 15°, planar distances ≥ 0.5 m). Names are the GT class names.
- Conventions and specs: `labels.enumerate_specs` (ego k, cam_premise, rel_premise, observer turn 0/180).
- Sampling (seeded hash order): ≤ 6 items per pair. Shares ego 30 / rel_premise 25 / cam_premise 20 /
  observer 25%. Within a convention, half cross-view in a strict pass, then shortfalls filled with co-visible.
  Answer counts per convention ≤ 1.15× uniform. n = 900, or every eligible item if fewer (the count is reported;
  < 600 → stop and ask).
- Wording: the TRAINING templates in `build_train.py` (not the internal-dev templates). Option order is shuffled
  per item. Pose text: VGGT-1B R2/t2 from `modal_label.py::vggt_pose` (pad-to-square 518, same as eval).

**Arms (Act 6 `boot_lora_pose_text` recipe unchanged; `modal_train.py`).** 1,000 SAT cam + 800 SAT obj + 900
original one-pass cam–obj (identical selection code and RNG sequence) + 900 object–object items:
- **D** = 900 GT-labelled items. Seed 42 (primary) and seed 123 (replication).
- **D_shuf** = the same 900 items, images and questions, with the gold *answer meaning* permuted at random among
  items of the same convention and option family (seeded). This keeps the answer marginals and destroys label
  correctness. Seed 42. It separates "correct labels" from "exposure to new images, conventions and question
  forms".
- **A** = original adapter (existing seeds 42 and 123). **R** = raw Qwen3-VL-8B.

**Evaluation sets.**
- Internal dev (`data/idev/items.jsonl`, 140 items, unchanged): sanity only, never a gate. It is built with the
  same GT rules as D's training data, so a D gain there is expected and is **not** evidence for H2′.
- **Test = P0 dev**, run once when P0 seals it, with its item-list hash locked first; protocol as in §6. Arms: R,
  A s42, A s123, D s42, D s123, D_shuf s42.

**Gates on P0 dev (pre-registered; D s42 vs A s42, paired).**
- **G1′** object–object: D − A ≥ +8 pp and exact McNemar p < .05 (scene-cluster bootstrap CI reported).
- **G2′** object–object: D ≥ R (point estimate).
- **G3′** camera–object: D − A ≥ −3 pp (point estimate).
- **G4′** (secondary) replication: D s123 − A s123 > 0 on object–object.
- **G5′** (secondary) attribution: D − D_shuf > 0 on object–object.
H2′ is supported only if G1′–G3′ pass. The power warning of §7 applies unchanged (~30 object–object items).
Cross-view vs co-visible, convention and source are reported descriptively.

**Interpretation, fixed in advance.** If G1′ fails with D ≈ A, even correct object–object labels in this recipe
do not move object–object accuracy at this n, and better pseudo-labels (P5's original aim) are not worth
pursuing for this adapter. If D > A and D > D_shuf, label quality is the binding constraint. That would point to
an object-naming/identity fix (Stage 1's failure mode), not to geometry.

**Compute.** VGGT poses for ~280 pairs (L40S, ~5 min), 3 training runs (A100-80GB, ~45 min each), evals on internal
dev (140 items × 4 arms) and P0 dev (~100 items × 6 arms). Estimate ≈ $10–12; cumulative ≈ $16 of $50. I stop and
ask before the first full training run and before P0-dev inference.

## Addendum A3 (2026-12-01): more training pairs for arm D (approved by Zhengfei)

The first GT build gave 394 items (< 600 floor), so I stopped and asked. Cause: only 71 of the 282 train pairs have
≥ 2 uniquely named GT objects (1,164 candidate tuples; ≤ 6 per pair → ≤ 418). Zhengfei chose to mine more pairs.
`data_build/pairs_gt.py` (CPU, GT visibility only) uses the same pools, train split and pair rules, plus:
≤ 8 pairs per Hypersim scene (was 3), all ARKit train videos (was the first 140) with ≤ 3 pairs each, and pairs must
have ≥ 2 objects accepted by `build_idev.objects_from`. Arm D samples from the union of these pairs and the
earlier train pairs with the unchanged sampler (≤ 6 per pair, same shares and caps). Target 900; if fewer remain,
all available items are used provided ≥ 600 (count reported). D_shuf follows D. Nothing else changes; no model
output has been seen for any GT training item.

## Addendum A4 (2026-12-01, before any P0-dev inference): P0-dev inputs
P0 sealed its dev split at 19:02 (100 items, 38 scenes; `idea10_proxy_bench/dev/items.jsonl`, SHA-256
ad32f0bf…e3cc, locked in `lock.json["A4_p0dev"]`). Nothing on P0 dev has been run by P5.
- Inputs are built by `build_p0dev.py` to match P0's `modal_baselines.py` byte for byte: `prompt_question`, LANCZOS
  resize to max side 768 px (2 images) / 512 px (≥ 3 images), PNG. Pose text comes from P0's own
  `results/dev_full/vggt_poses.json` (same VGGT revision, pad-to-square 518, 2-image items only). This replaces the
  "VGGT poses via modal_label.py::poses" step: same model and input rule, and A s42 can then be checked against P0's
  own Act 6 s42 run (45/100) as a protocol check (not a gate).
- Strata as §6: object–object = P0 type `obj_obj` (subtypes ego, premise_dir, facing, observer; 30 items, 18 cross /
  12 co-visible); camera–object = `cam_obj` (obj_in_cam_quad, closest_obj; 25 items). cam_cam and multi are reported
  descriptively. Gates G1′–G5′ unchanged (A2). Each arm runs once.
