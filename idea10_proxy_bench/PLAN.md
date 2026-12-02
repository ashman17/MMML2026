# idea10_proxy_bench: an external, MMSI-free multi-view spatial QA benchmark (P0)

Pre-registration, written 2026-12-01, **before** any item is generated, worded or shown to a model.
All earlier folders are read-only; everything new lives in `idea10_proxy_bench/`.
MMSI-Bench is never opened, listed or run (SHARED RULES §1). No step of this task ends in an MMSI run.

## Purpose
A locked stand-in for MMSI-Bench's geometric categories, so the final comparison of this round (P6) never
touches MMSI. It must (i) cover camera–camera motion, camera–object position, object–object position under
varied reference-frame conventions, and multi-view (3–6 image) questions; (ii) have gold answers computed
from ground-truth 3D with every computation recorded; (iii) be free of gold ambiguity at a 15° margin; and
(iv) reproduce, on **dev only**, the qualitative MMSI pattern of the Idea 6 pose-text adapter.

## Sources and scene hygiene
- **Hypersim** (synthetic, exact per-pixel world positions + instance maps + oriented 3D boxes). Every scene that
  appears anywhere in an earlier idea folder is excluded (`data/exclusions.json`, built by
  `tools/build_exclusions.py`: 176 scenes; this is every standard-camera scene, so all fresh scenes have
  per-scene intrinsics `M_cam_from_uv`; tilt-shift scenes are excluded, leaving 250 fresh pinhole scenes).
- **ARKitScenes** (real iPhone/iPad video, gravity-aligned poses, low-res depth, oriented 3D boxes for 17
  furniture classes). Excluded: all 532 video ids found in earlier folders **and every other video of the
  same visit** (same physical room). Only upright (`sky_direction == Up`) 3DOD videos; one video per visit.
- ScanNet / ScanNet++ are **not** used: no access or licence is in place on this machine or on Modal.
- Every scene id used is written to `data/scenes_used.json`. MMSI is not used to check overlap.
- **Split by scene before any item is generated**: a scene goes to dev iff
  `sha256("idea10-split|" + scene_id)` mod 100 < 25. Dev and test share no scene.

## Question types (all 4-option multiple choice; gold from GT geometry)
Notation: images are numbered as shown. "Ground plane" = plane orthogonal to gravity; all angular labels
are computed on the ground plane. Camera forward = ground projection of the optical axis.

| Type | Subtype | Images | Gold computation |
|---|---|---|---|
| **cam–cam** | `cam_pos_quad`: where is camera j relative to camera i (front/back × left/right) | 2 | angle of ground(c_j − c_i) in camera i's (forward, right) basis |
| | `cam_pos_card`: camera j moved forward / backward / left / right (dominant direction) | 2 | same angle, 4 bins centred on the axes |
| | `cam_turn`: heading change i→j: about the same / turned left / turned right / turned around | 2 | signed yaw between forwards; bins (−45, 45), [45, 135], [−135, −45], beyond ±135 |
| **cam–obj** | `obj_in_cam_quad`: where is object X relative to camera k (front/back × left/right) | 2 | angle of ground(X − c_k) in camera k's basis |
| | `closest_obj`: which of 4 named objects was closest to camera k | 2 | 3D distance camera centre → object centre |
| **obj–obj** | `ego`: from camera k's viewpoint, B relative to A (left/right × nearer/farther) | 2 | ground(B − A) in camera k's (forward, right) basis |
| | `premise_dir`: "C is ⟨d⟩ of A" for any of the 8 compass directions d; direction of B from A (or from C) | 2 | north is rotated so that bearing(A→C) = d; bearing of B |
| | `facing`: "the F faces ⟨d⟩" (F a flat wall object: picture, TV, whiteboard; ARKit tv_monitor); direction of B from A | 2 | compass with bearing(n_F) = d, n_F = outward normal of F's thin OBB axis |
| | `observer`: standing at A facing C (or with one's back to C), where is B (front/back × left/right) | 2 | ground(B − A) in basis forward = ±ground(C − A) |
| **multi-view** | `mv_objobj`: A seen only in image i, B only in image j ≠ i; frame = camera k / premise / observer | 3–6 | as obj–obj |
| | `mv_objcam`: X seen only in image i; relative to camera k ≠ i (X not visible in k) | 3–6 | as `obj_in_cam_quad` |
| | `mv_traj`: where did the last camera end up relative to the first camera's position and facing | 3–6 | as `cam_pos_quad` (first vs last), consecutive images overlap |
| | `mv_closest_cam`: which image was taken closest to X (options = 4 of the images) | 4–6 | camera-centre distances |

Compass answers use either the cardinal family {N, E, S, W} (bins centred on the axes) or the intercardinal
family {NE, SE, SW, NW} (quadrants); for each item the family with the larger margin is used, so each item's
four options are one whole family. Premise directions are drawn uniformly over the 8 directions (seeded), so
"north" premises are ≈ 1/8 of `premise_dir` items.

**Cross-view items** are object items whose named objects are not all visible in one common image
(cam–obj: X not visible in camera k's image; obj–obj: A and B in different images). Required: ≥ 50% of all
object items (cam–obj + obj–obj + mv object subtypes) and ≥ 50% within obj–obj.

## Construction rules (fixed now)
- **Visibility.** Hypersim: instance pixels at 1024×768. ARKit: low-res depth pixels whose back-projection
  lies inside the 3D box, counted in 640×480 pixels. "Seen" = ≥ 4,000 px, not touching the border, centre in
  frame. "Not visible" = < 20 px. Every named object must be "seen" in at least one shown image.
- **Names must be unique** across all shown images by *confusable group* (e.g. {cabinet, dresser,
  night stand, shelves, bookshelf}, {table, desk}, {chair, stool}, {stove, oven}, {washer, dishwasher}):
  no other instance of the group with ≥ 100 px in any shown image. Mirrors, structural and `other*` classes
  are never named.
- **Views must connect**: 2-image items have scene overlap ≥ 15% (Hypersim: re-projection of position maps;
  ARKit: depth re-projection, as in idea9 Stage B); in multi-view items every consecutive pair overlaps ≥ 15%
  and every image is linked to the item by a chain. Images must be upright (camera roll ≤ 30°).
- **Margins (ambiguity rule).** Angular answers: the true angle is ≥ **15°** from every decision boundary.
  Distances between objects or cameras that define an angle: ≥ 0.5 m on the ground plane (camera
  translation ≥ 0.5 m; `mv_traj` ≥ 0.75 m). Distance answers (`closest_*`): nearest ≤ 0.85 × second nearest and
  the difference ≥ 0.3 m. `cam_turn`: |yaw| ≥ 15° from 45° / 135° edges.
- **Facing objects**: thin axis length ≤ 0.35 × the next-smallest extent; thin axis within 15° of horizontal;
  sign = toward the camera(s) that see F, and every seeing camera lies within 75° of the normal.
- **Option order** is shuffled with a seeded RNG; gold letters are balanced to within ±3 per split per type.
- **Per-scene caps**: ≤ 6 items per scene per split, ≤ 2 per subtype per scene.
- Selection among valid candidates is random (seeded hash order), never by any model's output.

## Ambiguity audit (two independent checks on every item; before any model inference)
1. **Geometry recompute** (`tools/recompute.py`, written separately from the generator and sharing no
   label code with it): reloads raw data and recomputes each gold answer with (a) box centres and
   (b) visible-surface centroids (median of the object's world points over all shown images). An item is
   dropped unless (a) reproduces the gold exactly with margin ≥ 15° (or the distance rule) **and** (b) gives
   the same answer.
2. **Blind answerer**: a subagent that never sees gold, generator, or this plan's label code receives the
   worded question, options and a numeric top-down geometry sheet (object/camera positions in a randomly
   rotated gravity-aligned frame, camera headings, facing normals) and answers. Every disagreement is reviewed
   by hand: dropped if the wording or gold is ambiguous, kept (and logged) if the answerer erred.
3. **Recognizability**: GT-mask crops of every named object are checked; unrecognizable or mis-named objects
   cause their items to be dropped (logged in `audit/`).
Dropped items are not replaced by relaxing any rule; slots may be refilled only from the same seeded queue.

## Wording (SHARED RULES §4)
- A separate subagent writes all question stems and option texts from **answer-free specs** (type, image
  references, object names, premise, the 4 option meanings in display order; no gold, no geometry), with
  deliberate paraphrase variety. It never sees the generator, templates, parser or router. Dev and test are
  worded by **different subagent calls**; no stem may repeat across splits (exact-match check plus my review).
- I check every item by hand against its spec before any inference; edits are logged.
- Prompt to the VLMs (fixed now): `Image k:` before each image, then the stem, then
  `\nOptions: A: …, B: …, C: …, D: …` (the option format the Idea 6 adapter was trained with, taken from
  `idea6_geoground_vggt/modal_act6_train.py`), then idea6's `POST_PROMPT`; letters parsed with idea6's
  `parse_answer_letter`. Images: max side 768 px for 2-image items, 512 px for ≥ 3 images (idea6 Act 7a rule).

## Splits and sizes (targets after audit)
| Type | dev | test |
|---|---:|---:|
| cam–cam | 20 | 60 |
| cam–obj | 25 | 80 |
| obj–obj | 30 | 100 |
| multi-view | 25 | 80 |
| **total** | **100** | **320** |
Within obj–obj (test): ego 25, premise_dir 30, facing 20, observer 25. Roughly half of each type from each
source; shortfalls in one source are filled from the other and reported. If audits leave a type short of
target by > 20% the shortfall is reported, not hidden by relaxing rules.

**Sealing.** `test/items.jsonl` and `test/images/` are written once, hashed into `lock.json`, and
`test/README.md` states that no agent may read `test/` until P6. After sealing, this agent does not read
`test/` again; no model is run on test in this task.

## Dev baselines (dev only; descriptive check of proxy validity)
Arms: (R) raw Qwen3-VL-8B-Instruct (rev `0c351dd0…`); (P) the Idea 6 Act 6 `boot_lora_pose_text` adapter,
seed 42, with VGGT-1B pose text on 2-image items and no pose text on ≥ 3-image items (exactly the Act 7a
protocol: pad-to-square 518 VGGT input, `format_vggt_heuristic_hint`, zero dummy geo tokens). Greedy, 16 tokens.

**Proxy-validity check** (qualitative MMSI pattern, P − R on dev, per type, k/n with Wilson CIs and exact
McNemar; n is small so this is a direction check, not a significance test):
- V1: cam–obj: P − R > 0.
- V2: obj–obj: P − R < 0.
- V3: multi-view: P − R < 0.
- Reported: cam–cam (MMSI: P ≫ R), overall, by source, cross-view vs co-visible.
The proxy "reproduces the qualitative pattern" if V1–V3 all hold; otherwise the mismatch is reported as is.
Nothing about the benchmark is changed after seeing these numbers.

## Compute
Modal only. Smoke test on ≤ 5 dev items first; stop and ask before the full dev run. Estimated: VGGT on
~75 two-image dev items (L40S, < 5 min) + two Qwen3-VL arms on 100 items (A100-80GB, ~10 min each with
loads) ≈ **$2–3**.

---
## Addendum A1 (2026-12-01, before any wording, audit or model run)
Construction fix, no model output seen. The generator keeps at most 40 candidates per scene per subtype
(seeded hash order) to bound memory. In the first pass this reservoir was shared across strata, so plentiful
co-visible candidates crowded out the scarce cross-view ones. The reservoir is now kept per (subtype, stratum),
40 each. All scenes are regenerated with the fixed code; nothing else changes.

## Addendum A2 (2026-12-01, after regeneration, before any wording, audit or model run)
Construction fix, no model output seen. With the pre-registered caps (≤ 6 items per scene, ≤ 2 per subtype per
scene, ≤ 2 per frame set) two subtypes cannot be filled because their candidates come from few scenes:
`closest_obj` (four uniquely nameable objects all "seen" across the two images: candidates in only 22 scenes over
both splits; queue test 8 vs 33 wanted, dev 7 vs 11) and cross-view `observer` (14 scenes; test queue 19 vs 34).
The caps are **not** relaxed (that would concentrate items in a few rooms). Instead the **type totals** of the
size table are kept by queuing reserve items from same-type subtypes with ample candidates
(test: `obj_in_cam_quad` +20, `ego` +6, `facing` +6; dev: +4, +2, +1). `assemble.py` first fills every subtype up
to its target in queue order; if a type's total is still below the table, it then adds passing items of that type
in queue order. The resulting subtype counts (so `closest_obj` and `observer` will be below their sub-targets) are
reported, not hidden. Queue before this change: `logs/queue_report_preA2.json`.

## Addendum A3 (2026-12-01, during the hand check of wordings, before any model run)
Ambiguity fix, no model output seen. Camera-frame obj–obj options say B is "nearer to / farther from the camera
than A". Gold defines this by depth along camera k's ground-plane forward axis, but a reader may compare
straight-line distances from camera k, which can disagree when the objects are far apart sideways. New drop rule
(`tools/ego_dist_check.py`, applied to `ego` and `mv_ego`): keep an item only if the straight-line reading (3-D and
ground-plane distances from camera k to the box centres) gives the gold answer with a gap ≥ 0.3 m. Dev check:
6 of 18 queued items dropped.

## Addendum A4 (2026-12-01, after the non-model audits, before any model run)
No model output seen. The recognizability review dropped many named objects (dev 18/95, test 72/318) and the A3
rule dropped further camera-frame items, leaving obj–obj well below target (dev 20/30, test 72/100 before the blind
answerer). Following "slots may be refilled only from the same seeded queue", `src/extend_queue.py` appends
candidates to the queue **without changing it**: same seeded hash order (cross-view first), same caps counted over the
items still alive, skipping any candidate that names an object already rejected by the recognizability review. Extra
per subtype: dev ego 4, premise_dir 4, facing 3, observer 3, obj_in_cam_quad 4, closest_obj 2; test 12, 12, 10, 10,
10, 5 (no test `closest_obj` candidate fit under the caps). The new items (`data/queue_{split}_ext.jsonl`) were worded by
fresh blind subagents (dev and test separately), hand-checked, and passed through every audit (recompute, A3,
recognizability of the new objects, blind answerer). `assemble.py` reads the extension after the original queue.

### Addendum A3b (2026-12-01, from the test blind-answerer flags, before any model run)
The blind answerer flagged camera-frame obj–obj items where "B left/right of A as seen from camera k" differs between
the lateral-offset reading (gold) and the image-angle reading (which object is further right in the view). Added to
`tools/ego_dist_check.py`: keep only if both A and B are in front of camera k and the bearing of B minus the bearing of
A has the gold sign with ≥ 10°. Applied to every `ego` / `mv_ego` item in both splits (dev main 9/18 dropped in total
under A3+A3b, test main 20/54, test ext 6/12, dev ext 0/4).

## Addendum A5 (2026-12-01, at assembly, before sealing test and before any model run)
After all audits the test split held only 41 passing cross-view obj–obj items, so the type-total fill (A2) brought
obj–obj to 97 with a 42% cross-view share, violating this plan's "≥ 50% within obj–obj". The rule is kept, not relaxed:
(i) the A2 fill now takes cross-view reserve items first, and (ii) if obj–obj is still below 50% cross-view, the
latest-queued co-visible obj–obj items are removed until co-visible = cross-view. Test: 15 co-visible obj–obj items
removed → obj–obj 82 (18% below the target of 100, reported as a shortfall), test total 302. Dev was unaffected by
(ii) (18/30 cross-view); (i) changed one dev pick.
