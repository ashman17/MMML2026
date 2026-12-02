# Next round of Idea 2 experiments: agent prompts (MMSI stays untouched)

Written 2026-12-01. Each block below is a complete prompt for one Claude Opus agent. Each block starts with `[paste SHARED RULES]`: replace that line with the full **SHARED RULES** block below, and fill in `$[BUDGET]`.

Suggested order:
- Start **P0** (external proxy benchmark) first, or together with the others.
- **P1–P5** are independent and can run in parallel. Each builds its own dev data.
- **P6** (integration) runs only after P0 has locked its test split and P1–P5 have reported.

| Prompt | Folder it creates | Question | Gap it targets (from the final report) |
|---|---|---|---|
| P0 | `idea10_proxy_bench/` | A locked external stand-in for MMSI | Further MMSI use would contaminate it |
| P1 | `idea10_convention_router/` | Can generalized frames + a frame-fit gate fix the convention errors? | 13/16 accepted errors on MMSI were frame-convention mismatches; 55/94 unrouted |
| P2 | `idea10_learned_router/` | Does a LoRA router beat the prompted router on convention-heavy wording? | The learned reader's gain was routing (48–50/61 vs 33/61) |
| P3 | `idea10_multiview_adapter/` | Can the adapter handle 3+ views instead of hurting them? | Multi-step items fell 72 → 56/52 of 198; the adapter trained on 2 views |
| P4 | `idea10_vggt_input_hygiene/` | Does native-resolution, cropped VGGT input improve the pose hint and the downstream QA? | Focal bias 1.99× at 128 px, 1.14× padded |
| P5 | `idea10_objobj_pseudolabels/` | Do grounder-quality object–object labels teach the adapter object–object relations? | Object–object fell 29 → 23–24/94 under the adapter |
| P6 | `idea10_integration/` | Do the winners combine, on the locked proxy test? | — |

---

## SHARED RULES (paste at the top of every prompt)

```text
SHARED RULES — read before anything else.

Project: CMU 11-777 multimodal ML project "Idea 2: Language-Conditioned Geometric Evidence for
Multi-View Spatial QA". Root: /Users/zhengfeili/2026_Fall/11777/11777Project/MMML2026/.
Read for context first:
  - final_idea2_submission/evidence/claims_final.md  (every result so far, with denominators)
  - final_idea2_submission/paper/idea2_main.tex      (method, Eqs. 1–4, RQ1–RQ4)
  - the RESEARCH_REPORT.md / PLAN.md of the folders named in your task.

1. MMSI-Bench is permanently held out. Do NOT open, load, list, sample, embed, or run anything on
   data/MMSI_Bench.parquet, data/images/, data/items.jsonl, data/keys.jsonl, data/sample.json,
   data/reviews.sqlite3, protocol/, or any per-item MMSI prediction file (*mmsi*preds*, *mmsi*.jsonl,
   idea9_two_obj_transfer/stageC/). Do not run run_stageC.py or any MMSI evaluation script.
   Do not copy MMSI question wording, templates, or option formats from memory or from reports.
   Aggregate MMSI numbers already printed in reports may be quoted as motivation only.
   No task in this round ends in an MMSI run; if you think one is warranted, say so in your report
   and stop.
2. All existing folders are read-only. Create exactly one new folder (named in your task) and
   write only there. Import or copy code from earlier folders; never edit it in place.
3. Pre-registration. Before any held-out inference, write PLAN.md (hypothesis, arms, dev/test
   splits, primary metric, pass/fail gates with thresholds) and lock.json (SHA-256 of the plan,
   the test-item list, configs and prompts). Decide every threshold, prompt and rule on dev data
   only. Each held-out set is run once; record it in the report if you ever rerun.
4. Questions for held-out sets are written blind: a separate subagent writes free-form wordings
   from answer-free specifications, without seeing the router, templates or parser. Check every
   item by hand before inference. Never reuse question wordings across dev and test.
5. Statistics: Wilson 95% intervals for proportions, exact two-sided McNemar for paired arms,
   scene-cluster bootstrap for differences when items share scenes. Always print k/n.
6. Compute: GPU work runs on Modal (see existing modal_*.py files for images, volumes and caching).
   Smoke-test on <= 5 items first. Budget cap for this task: $[BUDGET] of Modal spend; stop and ask
   before exceeding it. Stop and ask Zhengfei before the first full GPU run and before any held-out
   test inference.
7. Deliverables in your folder: PLAN.md, lock.json, code, results/*.json with per-item rows,
   RESEARCH_REPORT.md that opens with a "Final status" section (what passed, what failed, exact
   numbers, what is left). Report failures and nulls as plainly as successes.
8. Data hygiene: MMSI draws images from public datasets (some may overlap ARKitScenes, ScanNet,
   etc.). Do not use MMSI to check overlap; just record every scene ID you use.
```

---

## P0: Build a locked external proxy benchmark (`idea10_proxy_bench/`)

```text
[paste SHARED RULES]

Task: build an external, MMSI-free multi-view spatial QA benchmark that the rest of this round
uses for its final comparison, so MMSI never needs to be touched.

Why: MMSI-Bench has already been used twice (full 1,000-item evaluation; one locked 94-item
object–object run) and is now frozen. We need a stand-in that covers the same question types.

Build, from scenes with ground-truth 3D (Hypersim, ARKitScenes; add ScanNet/ScanNet++ only if
access and licensing are already in place on this machine or on Modal):
  - Question types: camera–camera motion, camera–object position, object–object position, and
    multi-view (3–6 images) questions that need combining views. Include object–object questions
    with varied reference-frame conventions: premise in any compass direction ("X is south of Y"),
    object-facing statements ("the door faces east"), observer frames ("standing at X facing Y"),
    and camera-k ego frames.
  - Cross-view items, where the target and anchor appear in different images, must be at least
    half of the object items.
  - Multiple-choice with 4 options; gold computed from ground-truth geometry; record the
    computation per item.
  - Wordings written blind (rule 4), with deliberate paraphrase variety.
  - Use fresh scenes, disjoint from every scene used in earlier idea folders
    (idea8_two_obj_routing/cohort*, idea9_two_obj_transfer/cohort_*, data_arkit, idea9_* dev data).
    Write the exclusion list into the folder.

Splits: dev (~100 items, shared with P1–P5) and test (~300+ items, sealed). Seal test: write it to
test/ with a SHA-256 in lock.json, and add a README line that no agent may read test/ until P6.
Ambiguity audit: two independent checks (geometry recompute + a blind answerer subagent) on every
item; drop items where gold is ambiguous within a 15° margin.

Report per-type counts, a scene list, and baseline accuracy on DEV ONLY for raw Qwen3-VL-8B and
the existing pose-text adapter (idea6_geoground_vggt boot_lora_pose_text, seed 42), to confirm the
proxy reproduces the qualitative MMSI pattern (adapter helps camera–object, hurts object–object
and multi-view). Do not run anything on test.
```

---

## P1: Convention-aware frames and a frame-fit gate (`idea10_convention_router/`)

```text
[paste SHARED RULES]

Task: make the explicit two-object pipeline handle the reference-frame conventions that broke it,
and stop it from answering when the question does not fit the parsed frame.

Background (from the final report): the pipeline is router r(q) -> high-recall candidates ->
3D cross-view identity -> VGGT lift -> angle readout (idea8_two_obj_routing/router_v2.py,
identity.py, modal_recall.py; idea9_two_obj_transfer/run_stageA.py, score_stageA.py; config in
idea9_two_obj_transfer/lock.json). With oracle masks it is perfect on Hypersim and ARKitScenes. On
the locked MMSI run, 55/94 items were unrouted and 13 of 16 accepted errors were frame-convention
mismatches. The cardinal frame assumes the premise is "o_p is due north of o_a", and nothing
checks whether the question actually fits the frame.

Do:
  1. Generalize the frame layer: premise in any of 8 compass directions; object-facing premises
     ("the sofa faces west": needs an object orientation estimate — propose one, e.g. from the
     VLM on a zoom crop, or from a second named object); observer frames with arbitrary facing;
     camera-k ego frames for k > 1. Unit-test the readout with synthetic geometry for every
     convention.
  2. Extend the router schema to output the premise direction/facing explicitly, plus an
     "unsupported" label. Keep the pronoun/missing-slot guard.
  3. Add a frame-fit gate: a check, independent of the evidence-stability gate, that the parse
     covers every spatial clause in the question (e.g. re-generate the question from the parse and
     compare, or a second-pass verifier). Measure coverage vs. accuracy-when-accepted on dev.
  4. Data: build dev questions over existing dev scenes; build a fresh blind test cohort on fresh
     Hypersim/ARKitScenes scenes (or use P0's dev split for development if it exists; never P0
     test).
Arms: old router + old frames; new frames with the old router; new router + new frames;
+ frame-fit gate; oracle masks; raw Qwen3-VL; best adapted VLM.
Pre-register gates, e.g.: routing accuracy on convention-varied blind wordings >= 90%;
accepted-item accuracy >= baseline + 20 pp with p < .05; frame-fit gate rejects >= 80% of
deliberately mismatched questions on dev.
```

---

## P2: A learned (LoRA) router (`idea10_learned_router/`)

```text
[paste SHARED RULES]

Task: test whether a small LoRA trained to parse questions into the frame schema beats the
prompted frozen router, especially on convention-heavy and paraphrased wording.

Background: in the learned-reader study (idea9_learned_frame_reader/; reader/modal_reader.py,
run_train.py, eval_arms.py), most of the learned reader's gain came from routing: on 61 blind
questions the frozen router misroutes, the symbolic pipeline got 33, the multimodal LoRA 48, and a
text-only LoRA 50. Images added nothing. So routing is a language problem that a text-only LoRA
may solve directly.

Do:
  1. Define the target: the structured parse used by the explicit pipeline (frame, target, anchor,
     pivot, premise direction/facing, or unknown/unsupported). Coordinate the schema with
     idea10_convention_router/ if it exists (read-only); otherwise use router_v2's schema plus
     premise direction.
  2. Generate training data synthetically: templated parses -> varied wordings from a generator
     subagent (several paraphrase styles, distractor clauses, pronouns, unanswerable cases). Keep
     generator prompts and test-wording authors separate (rule 4).
  3. Train a rank-16 text-only LoRA on Qwen3-VL-8B (the reader recipe), plus one smaller-model
     variant if cheap.
  4. Evaluate on fresh blind wordings: exact-parse accuracy, per-slot accuracy, abstention
     calibration (unknown when it should be), and end-to-end answer accuracy when the parse feeds
     the explicit pipeline with oracle masks (isolates routing from grounding).
Arms: frozen prompted router (router_v2), few-shot frozen router with a longer prompt, LoRA router.
Pre-register gates, e.g.: LoRA exact-parse accuracy >= frozen + 10 pp (McNemar p < .05) on blind
wordings, with an abstention false-accept rate <= frozen.
```

---

## P3: A multi-view benchmark adapter (`idea10_multiview_adapter/`)

```text
[paste SHARED RULES]

Task: fix the adapter's multi-view regression by training on 3+ views, and test simple
training-distribution gating as a baseline.

Background: the geometry-supervised adapter (idea6_geoground_vggt/modal_act6_train.py, condition
boot_lora_pose_text; rank-16 LoRA, 3,600 two-image examples from SAT plus VLM x VGGT pseudo-labels;
VGGT pose given as a text sentence, labels.format_vggt_heuristic_hint) improved camera–object
questions but lost accuracy on multi-image reasoning: a held-out category that is mostly 3–10
images fell from 72/198 to 56 and 52/198. It never saw more than two images.

Do:
  1. Extend pseudo-label generation to N = 3–6 views (VGGT handles N views natively): pose text
     for every view relative to view 1, and questions that need chaining (e.g. "between image 2
     and image 4, which way did the camera turn?", object seen in image 1 relative to the camera
     of image 4). Use SAT/Hypersim/ARKitScenes multi-frame sequences, never MMSI.
  2. Train: (a) the 2-view recipe as is (baseline, reuse the seed-42 checkpoint if available);
     (b) mixed 2-view + multi-view; (c) multi-view only. Two seeds for the winner.
  3. Gating baseline: route by input type (2 images -> adapter, more -> raw), with the rule fixed
     before evaluation.
  4. Evaluate on a fresh external multi-view set (P0 dev if it exists; otherwise build your own
     blind dev/test), plus 2-view retention (SAT test, BLINK multi-view) to make sure (b)/(c) don't
     lose the 2-view gain.
Pre-register gates, e.g.: on multi-view test, (b) >= raw (non-inferiority margin 3 pp) and
(b) > (a) with p < .05; on 2-view retention, (b) within 2 pp of (a).
```

---

## P4: VGGT input hygiene for the pose hint (`idea10_vggt_input_hygiene/`)

```text
[paste SHARED RULES]

Task: find the VGGT preprocessing that gives the most accurate camera pose and intrinsics on real,
mixed-aspect multi-view images, and test whether a better pose hint improves downstream QA.

Background (idea9_vggt_geometry_generalization/: focal_audit.py, phaseA/, phaseB/, phaseC/,
README.md): VGGT overestimates focal length 1.99x on 128-px inputs vs 1.02x at 256 px, and 1.14x
on black-padded vs 1.00x on cropped Hypersim. Correcting focal length after inference creates false
motion on real static scenes (10% -> 98% of patches), because VGGT's K, R, t, D are only consistent
as a set. The pose-text adapter and the explicit pipeline may have used padded or downscaled inputs.

Do:
  1. Audit how the existing pipelines preprocess images for VGGT (idea6_geoground_vggt,
     idea8/idea9 two-object code): resolution, padding vs cropping, aspect handling. Report
     exactly.
  2. On external real data with ground-truth poses (ARKitScenes, RealEstate10K, Hypersim; mixed
     aspect ratios), sweep: input long side {256, 336, 518}, pad vs center-crop vs
     aspect-preserving resize, and 2 vs N views. Metrics: relative rotation error, translation
     direction error, focal ratio, and false-motion rate on static pairs. Scene-cluster CIs.
  3. Pick a preprocessing rule on dev scenes only, lock it, confirm on held-out scenes.
  4. Downstream: regenerate the pose hint with the locked rule and evaluate the existing adapter
     (no retraining) and raw + pose text on external QA (SAT test, P0 dev if it exists). Then
     report whether retraining is worth it; do not retrain unless the gate passes.
Pre-register gates, e.g.: locked rule cuts median rotation error by >= 20% vs current
preprocessing on held-out scenes; downstream camera-motion accuracy improves with p < .05.
```

---

## P5: Object–object pseudo-labels from the explicit grounder (`idea10_objobj_pseudolabels/`)

```text
[paste SHARED RULES]

Task: test whether training the adapter on object–object labels produced by the high-recall +
3D-identity grounder teaches the VLM object–object relations that pose text cannot.

Background: the adapter's 900 object–object pseudo-labels came from one-pass Qwen localization +
VGGT lift (idea6_geoground_vggt), and it got worse on object–object questions (29 -> 23–24/94 on
the earlier held-out run). The later grounder (idea8_two_obj_routing/identity.py, modal_recall.py;
config in idea9_two_obj_transfer/lock.json['recall'] or idea8 lock.json['recall']) reaches 51/57
on dev cross-view and is perfect with oracle masks; it is too slow to run at test time on
everything, but it can label training data offline.

Do:
  1. Label quality first: on scenes with ground-truth 3D (Hypersim), compare the old one-pass
     labels and grounder labels against GT. Report label accuracy and the accepted fraction under
     the stability gate.
  2. Generate ~1,000–2,000 object–object (and cross-view) training items with the grounder over
     SAT/Hypersim/ARKitScenes scenes disjoint from all evaluation scenes; keep only gate-accepted
     labels. Use varied frame conventions (coordinate with idea10_convention_router/ if it exists).
  3. Train: original adapter recipe vs. same recipe with object–object items replaced by grounder
     labels vs. + more object–object items. Two seeds for the winner.
  4. Evaluate on fresh blind object–object cohorts (P0 dev, or your own fresh Hypersim/ARKitScenes
     cohort), split cross-view vs. co-visible, plus camera–object retention.
Pre-register gates, e.g.: object–object test accuracy beats the original adapter by >= 8 pp with
p < .05 and is not below raw Qwen; camera–object within 3 pp of the original adapter.
```

---

## P6: Integration on the locked proxy test (run last) (`idea10_integration/`)

```text
[paste SHARED RULES]

Run only after idea10_proxy_bench/ has sealed its test split and P1–P5 have written their
RESEARCH_REPORT.md files.

Task: combine only the components whose pre-registered gates passed, decide the combination rule on
P0 dev, lock it, then run the proxy test exactly once.

  1. Read each idea10_* report's "Final status". List passed/failed components with numbers.
  2. Define the system: e.g. router (P1/P2 winner) -> explicit pipeline when the frame-fit and
     stability gates accept; otherwise the best adapter (P3/P5 winner) with the pose hint
     preprocessed per P4; raw Qwen as the last fallback. Fix every rule on P0 dev.
  3. Pre-register: arms (raw, original adapter, each passed component alone, full system), primary
     metric (overall proxy-test accuracy), per-type breakdown, McNemar vs. raw and vs. the original
     adapter, scene-cluster CIs.
  4. Stop and ask Zhengfei before unsealing test. Run once. Report everything, including categories
     that got worse.
     Rerun noise: P5 found that bf16 GPU reruns of the same arm on the same inputs flip ~4% of answers
     (A s42: 96/100 identical; obj–obj 13/30 vs 10/30). Before test, either make inference
     deterministic (fixed kernels, batch size 1, same GPU type for every arm) or measure the noise by
     running one arm twice on P0 dev, and state it next to every test difference. Run all arms in the
     same job configuration.
     Status after the first round (2026-12-01): passed — P1 convention frames + frame-fit gate, P2
     LoRA router (feeds P1 via router_v3.from_p2()); partial — P3 multi-view adapter c (gain only on
     camera-trajectory items, G2 underpowered); failed — P4 crop rule (keep current preprocessing),
     P5 GT-label adapter (G1′ p = .18). P0 dev has already been used as the evaluation set by P3 and
     P5, so treat it as dev only; claims come from the sealed test.
  5. Do not run MMSI. If results justify it, end the report with a written proposal for a single
     locked MMSI run, for Zhengfei to decide.
```
