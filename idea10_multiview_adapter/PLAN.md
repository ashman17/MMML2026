# P3 — Multi-view adapter (`idea10_multiview_adapter/`): pre-registered plan

Written 2026-12-01, before any training or held-out inference. Locked by `lock.json` (SHA-256 of this
file, configs, prompts, code). Anything added later goes in a dated **Addendum** at the bottom; nothing
above the addendum line changes after locking.

## Background
The idea6 pose-text adapter (`boot_lora_pose_text`, rank-16 LoRA on Qwen3-VL-8B, 3,600 two-image items)
lifted camera–object accuracy but lost multi-step items on MMSI (72/198 raw → 56 and 52/198), a category
that is mostly 3–10 images. Two facts from the code (idea6 `modal_act7a_full1000.py`):
1. the adapter never saw more than two images in training;
2. at evaluation, items with ≥ 3 images got **no pose text** (pose text was 2-view only).
So the regression mixes an unseen image count with an unseen prompt format (no pose block after a LoRA
that always saw one). MMSI is not used again here (shared rule 1); MMSI numbers are motivation only.

## Hypotheses
- **H1 (fix):** adding 3–6-view training items with N-view pose text (arm b) makes the adapter no worse
  than raw Qwen on multi-view questions and better than the 2-view adapter (a).
- **H2 (retention):** (b) keeps the 2-view behaviour of (a).
- **H3 (baseline):** a fixed input-type gate (2 images → a, ≥ 3 → raw) is a strong, zero-training
  alternative; we report how (b) compares with it.

## Training data (no MMSI, no human labels)
- **Two-view part** = the idea6 Act 6 mixture, item selection replicated exactly from
  `modal_act6_train.py` (same seed, same rng calls): 1,000 SAT camera-motion, 800 SAT object-motion,
  900 VLM×VGGT camera–object, 900 VLM×VGGT object–object (SAT_train images, idea6 VGGT cache).
- **Multi-view part (new):** ARKitScenes upright videos from the **300 rooms (visits) that earlier idea
  folders already used** (idea9 Stage B pool), minus any visit in P0's pool — 0 video and 0 visit
  overlap with `idea10_proxy_bench/data/arkit_pool.json`, checked. Why: P0 took all 266 fresh upright
  rooms, and P0 excludes every earlier-folder room by construction, so these are the only ARKit rooms
  guaranteed disjoint from P0 dev *and* the sealed P0 test. (A first selection, v1, shared 150 rooms
  with P0's pool; it was discarded after a 5-set smoke test, before any full run; ids kept in
  `data/discarded_v1/`.) One video per visit, hash order (seed `idea10-p3-multiview-v2`); 260 videos:
  240 train, 20 internal dev. Up to 3 time-disjoint view sets per video with N ∈ {3,4,5,6}
  (uniform), consecutive views ≥ 15° yaw or ≥ 0.5 m apart, ≤ 75° yaw step, ≤ 40 s span, |roll| ≤ 30°
  (ARKit trajectory used for frame *selection* only).
  - Geometry: **one N-view VGGT-1B pass** per set, preprocessing identical to idea6 (black-pad to square,
    518 px); poses re-expressed relative to view 1 (`R_k R_1^T`, `t_k − R_k R_1^T t_1`); point maps mapped
    to view-1 camera coordinates and pooled to 16×16 cells (confidence-weighted).
  - Objects: frozen Qwen3-VL-8B with the Act 6 `DETECT_PROMPT` on every 512-px square-padded frame;
    boxes lifted with the Act 6 rule (inner 65 % of box, conf-weighted, reject mean conf < 0.8). A label
    sighted in several views is usable only if all its lifted points agree within 0.15‖X‖ (else it may be
    two instances and is dropped).
  - Question families (answers from VGGT only; 4 options; 2–3 paraphrase templates each; for N ≥ 3,
    70 % of view pairs exclude Image 1 so the pose text must be **chained**):
    `rotation` (which way did the camera turn between Image i and Image j; |yaw| 15–150°),
    `translation` (dominant left/right/forward/backward move from i to j in i's frame; 1.5× dominance),
    `cam_obj` (object seen in Image a relative to the camera of Image b, quadrant, 0.18 r margin),
    `obj_obj` (object in Image a vs object in Image b, compass with "Image k faces north", 0.2 sep margin),
    `aggregate` (nearest camera to Image i, 1.3× margin; camera turned furthest left/right vs Image i, 10° margin).
  - Train pool balanced to 700 rotation / 700 translation / 900 cam_obj / 700 obj_obj / 600 aggregate
    (= 3,600; shortfalls filled from the remaining pool). Internal dev = all items from the 20 dev videos.
  - **Audit:** camera-only answers are recomputed from the ARKit trajectory and the agreement is reported
    (`results/pseudolabel_audit.json`). The audit does not filter items (Act 6 recipe has no filter).
- **Pose text:** `mv_common.format_pose_text` — for N = 2 byte-identical to idea6
  `format_vggt_heuristic_hint` (unit-tested); for N > 2 one line per view k = 2..N, all relative to Image 1.
- **Prompt:** `Image 1: <img> … Image N: <img>` + pose text + `3D scene geometry tokens: <34 placeholders>`
  + question + Act 6 POST_PROMPT (= idea6 act7a `_make_multi_messages`).

## Arms
| Arm | Weights | Input |
|---|---|---|
| raw | frozen Qwen3-VL-8B | images + question (act7a raw) |
| heur | frozen | + N-view pose text |
| a | idea6 `boot_lora_pose_text` seed 42 (reused unchanged; seed 123 also available) | + N-view pose text + 34 prefix tokens |
| a_nopose | same as a | act7a convention: pose text only on 2-image items |
| b (mixed) | new LoRA | 1,800 two-view (stratified half of Act 6: 500/400/450/450, balance kept) + 1,800 multi-view |
| c (mv only) | new LoRA | 3,600 multi-view |
| gate | derived, no inference | 2 images → a, ≥ 3 images → raw (fixed now, before any evaluation) |

All trained arms use the Act 6 recipe unchanged: rank 16, α 32, dropout 0.05, q/k/v/o/gate/up/down,
AdamW lr 5e-5 (LoRA) and 2e-4 (34 learned prefix tokens, `no_vggt` projector), cosine to 5e-6,
grad-accum 8, 1 epoch, 448-px training images, 25 % blanked images on SAT camera items, 50 % SE(3) swap
on SAT items, decoding greedy ≤ 16 tokens, letter parser from idea6. Equal training budget (3,600 items)
for a, b, c. Seeds: 42 for b and c; the **winner gets seed 123** too.

**Winner rule (dev only):** higher accuracy on the internal multi-view dev (`mvdev`, templated,
pseudo-labelled), provided its 2-view retention (SAT_test + BLINK-mv, pooled 179) is within 2 pp of (a);
if both or neither qualify, the higher `mvdev` accuracy wins; exact tie → b.

## Evaluation sets
- **E1 multi-view test** = P0 dev split (`idea10_proxy_bench/dev`, blind wordings by P0), items with
  3–6 images. Chosen by Zhengfei on 2026-12-01 instead of a private blind set. Items whose scene id is
  in this folder's training scene list (`data/train_scenes.txt`) are **dropped before inference** (rule
  fixed now). No prompt, threshold or rule in P3 is tuned on E1; it is run once per arm. The P0 item
  list is hashed into `lock.json` (addendum) before the first E1 inference.
- **E1b** = P0 dev 2-image items (secondary: does b/c keep a's camera–object gain on real 2-view items).
- Images for E1/E1b follow P0's fixed rule (max side 768 px for 2-image items, 512 px for ≥ 3 images,
  P0 PLAN "Wording"), with P0's stem + options text. Every arm gets the same images.
- **E2 2-view retention** = SAT_test (46 real, idea6 4-option protocol, eval rng 999) + BLINK
  Multi-view Reasoning val (133), pooled n = 179, idea6 VGGT pose cache, 512-px images.
- **mvdev** (development only, never a gate): internal templated items from 20 ARKit dev videos.
- Pose text at evaluation: one N-view VGGT pass per item with the preprocessing above.

## Primary metric and gates (decided now)
Primary metric: accuracy on E1. Statistics: Wilson 95 % for proportions, exact two-sided McNemar for
paired arms, scene-cluster bootstrap (10k) for differences on E1; always k/n.
- **G1 non-inferiority:** acc(b) − acc(raw) on E1 ≥ −3 pp (point estimate). Reported alongside, not
  required: whether the scene-cluster 95 % CI lower bound is ≥ −3 pp ("strict").
- **G2 fix:** acc(b) > acc(a) on E1 with exact McNemar p < .05.
- **G3 retention:** acc(b) on E2 ≥ acc(a) on E2 − 2 pp (point estimate).
- H1 passes iff G1 and G2 pass; H2 iff G3 passes. The same gates are reported for (c) and for the
  winner's second seed (seed 123); a gate "replicates" if it passes for both seeds.
- **Gating baseline (H3, descriptive):** on all P0 dev items report gate vs b and gate vs a (McNemar,
  cluster CI). By construction gate = raw on ≥ 3-image items and = a on 2-image items.
- **Power note (written before seeing P0 dev):** if E1 has < 60 usable items the gates are reported as
  underpowered; G2 needs ≥ 6 net discordant pairs to reach p < .05. The decisive comparison is then
  P6 on the sealed P0 test, which this task does not touch.
- Secondary (descriptive): per family / per image count; a_nopose vs a on E1 (does the missing pose
  block itself explain part of the regression?); heur vs raw.

## Budget and stops
Modal cap $40 (Zhengfei, 2026-12-01). Smoke tests on ≤ 5 items/sets first. Stop and ask before the
first full GPU run and before any E1 inference. No MMSI file is opened; no MMSI run is part of P3.

---
## Addendum A1 (2026-12-01, after the baseline dev evals, before any b/c result or any E1 inference)
- Arm b's stratified half has 1,804 two-view items, not 1,800: the "every 2nd item per stratum" rule splits
  the four 225-item quadrant/cardinal strata of the two bootstrapped families into 113 each (452 per family).
  Total b = 3,604. Kept as is (the rule was fixed before training; changing it now would be a post-hoc edit).
- The first full b/c runs were killed by a local network outage (client disconnect stops a `modal run`
  app); no checkpoint was saved. Both were relaunched unchanged with `modal run --detach`.
- Observation (descriptive, does not change any rule): on the templated internal dev, (a) already beats
  raw (284 vs 219/517) and a_nopose scores 275/517, so the internal dev does not reproduce the multi-step
  regression; E1 (blind P0 wording) remains the only test of H1.
