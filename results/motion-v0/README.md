# Motion run (motion-v0): results and what they mean

Qwen2.5-VL-7B-Instruct on the two MMSI-Bench motion categories, with the grounded pipeline v2
(`grounded.py`, commit `11ef29b`). Ashman ran it on the Orchard cluster in one Slurm allocation (job 178811):
a 5-question smoke test, then Motion (Cam.), then Motion (Obj.). The run finished with no errors, and every
question has an output. The report JSONs it produced are in [`evidence/`](evidence/).

## Summary

1. **Camera motion: camera hints are the main win.** On Motion (Cam.), giving Qwen the VGGT camera motion
   as text raises accuracy from 15% to 47%. On the held-out test half it goes from 22% to 43%.
2. **Grounded, structured reasoning keeps that win and makes every step checkable.** It reaches 51% vs
   47% for the hint baseline. That is a tie (p = 0.82), not an improvement.
3. **The model really uses the geometry.** With another question's geometry swapped in and everything else
   unchanged, accuracy falls from 51% to 21% (paired 15/72 vs 37/72, p < 0.001). That is the images-only level.
4. **Object motion: nothing beats chance (25%).** On Motion (Obj.) every condition scores 24–26%, and the
   wrong-geometry control doesn't hurt either. Our grounding is static: it averages each object's position
   across images and so has no notion of an object moving. The controls show this directly.
5. **The verification judge is sound but almost never fires.** It eliminated an answer 3 times in 146
   questions. The claim-based confidence score carries no signal (AUROC 0.46).

## Setup

| Subset | Questions | Content |
|---|---|---|
| `motion-cam-v0` | 74 (37 dev + 37 test) | All of Motion (Cam.). The dev half is the camgeo-v0 dev set. |
| `motion-obj-v0` | 76 (38 dev + 38 test) | All of Motion (Obj.) |
| `motion-v0` | 150 | Both |

Each question has 2 images and 4 options, so chance is 25%. Dev/test is the team's explore/confirm split
(`protocol/subsets/*.json`). The v2 prompts were designed after looking at the camgeo-v0 dev results,
so **the test half is the clean estimate.**

Conditions (each one adds a step to the previous):

| Condition | What Qwen gets |
|---|---|
| `images` | The images and the question (midterm baseline) |
| `images_vggt` | + VGGT camera motion between the images, as text ("camera hints"; midterm method) |
| `g_cot` | + 3D object grounding (Grounding DINO boxes placed in 3D with VGGT depth), free chain of thought |
| `g_struct` | Same grounding, with a structured argument (premises citing cameras/objects, then inferences) |
| `g_struct_verified` | + the judge: claims extracted from the argument are checked against the geometry, and an answer is eliminated only if a claim is contradicted |
| `*_wronggeo` | Control: the same pipeline with another question's geometry |

## Results

### Accuracy

| Condition | Motion (Cam.) all (n=74) | Motion (Cam.) test (n=37) | Motion (Obj.) all (n=76) | Both (n=150) |
|---|---|---|---|---|
| images | 14.9% [9–25] | 22% (8/37) | 26.3% [18–37] | 20.7% |
| images_vggt | **47.3%** [36–59] | 43% (16/37) | 23.7% [16–34] | 35.3% |
| g_cot | 43.8% [33–55] | – | 14.5% [8–24] | 28.9% |
| g_struct | **50.7%** [39–62] | 49% (18/37) | 23.7% [16–34] | 36.9% |
| g_struct_verified | **51.4%** [40–63] | 50% (18/36) | 25.7% [17–37] | 38.4% |
| g_struct_wronggeo | 21.9% [14–33] | 22% (8/37) | 25.0% [17–36] | 23.5% |
| g_struct_verified_wronggeo | 40.3% [30–52] | – | 29.7% [21–41] | 34.9% |

Square brackets are Wilson 95% intervals. A few questions have no output in the grounded conditions,
mostly from 1 unparsed object list on Motion (Cam.), so n is 72–76 for those rows.

### Paired comparison with the hint baseline

| | Motion (Cam.) | Motion (Obj.) |
|---|---|---|
| g_struct vs images_vggt | +2.7 pts, p = 0.82 | 0.0 pts, p = 1.00 |
| g_struct_verified vs images_vggt | +4.2 pts, p = 0.65 | +1.4 pts, p = 1.00 |
| g_struct_wronggeo vs images_vggt | **−26.0 pts, p = 0.001** | +1.3 pts, p = 1.00 |
| g_cot vs images_vggt | −4.1 pts, p = 0.69 | −9.2 pts, p = 0.19 |

McNemar exact test on the questions both conditions answered.

### Ladder (the same 146 questions in every row, both categories)

| Step | Accuracy | p vs previous | p vs images |
|---|---|---|---|
| images | 20.5% | – | – |
| + camera hints | 35.6% | 0.005 | 0.005 |
| + 3D grounding, free CoT | 28.8% | 0.17 | 0.12 |
| + structured argument | 37.7% | 0.053 | 0.002 |
| + judge elimination | 38.4% | 1.00 | 0.001 |

On Motion (Cam.) alone (72 questions) the ladder is 13.9% → 47.2% → 44.4% → 51.4% → 51.4%.

## Interpretation

### Motion (Cam.): the hints carry the result, and the grounded reasoning depends on them

- **Camera hints roughly double or triple accuracy.** The effect holds on the test half (22% → 43%), so it
  isn't tuned to the dev set.
- **The structured argument doesn't lose the hint gain**, unlike the earlier camgeo-v0 run, where the grounded
  prompt fell 25+ points behind on Motion (Cam.). Its gain over the hint baseline (+3–4 points) is well inside
  the noise: 95% intervals at n = 74 are about ±12 points. Report it as "matches the baseline while producing
  a checkable argument", not "beats it".
- **Free chain of thought doesn't help** (44% vs 47%). The structure is what keeps the reasoning on the camera evidence.
- **The wrong-geometry control is the cleanest causal result we have.** Same prompt, same object list, only the
  geometry swapped: 51% → 21–22%, on both halves. The model reads and follows the geometry; the gain isn't
  from the prompt format or extra text.

### Motion (Obj.): a clear negative result, and why

Every condition is within noise of chance. Three observations explain it:

- **Geometry doesn't affect accuracy.** Correct and wrong geometry score the same (25% vs 24%), even though
  they change the answer on half the questions (g_struct and g_struct_wronggeo agree on only 51%). The
  geometry moves the answers around but carries no useful signal.
- **The grounding rarely contains the moving object, and never as motion.**
  - The object named in the question is detected in only 38/76 questions.
  - In both images it is linked as one object in only 3 questions, and appears as two unlinked same-label objects in 4.
  - Even when it is linked, the stitching step (`stitch()` in `grounded.py`) merges an object's detections
    across images and **averages their 3D positions**. The reasoner only ever sees one position per object, so
    "X moved left" can't be read from the grounding by design.
- **Many of these questions are beyond box-centre geometry anyway.**
  - Robot grippers seen from wrist cameras, where the camera itself moves with the object.
  - Which way a pedestrian's head is turned.
  - How far a hand-held object rotated about the vertical axis.
  - Robot-frame axis conventions given in the question text.

  VGGT also assumes a static scene, so a large moving object distorts the camera poses themselves.

**Takeaway:** a pipeline built on a static 3D reconstruction helps with viewpoint change but has no
representation of object motion. Fixing that would take per-image object positions and displacements,
which would still not cover gripper, head-direction or rotation questions.

### The judge and confidence

- **Elimination barely acts.**
  - On the first answers, the judge's verdicts were 84 consistent, 45 no checkable claims, 13 uncertain and
    4 inconsistent.
  - Elimination changed 3 answers in total (2 wrong → right, 1 right → wrong), and none on Motion (Cam.).
  - So g_struct_verified ≈ g_struct; their small accuracy difference comes from 1–2 questions with
    different denominators, not from the judge.
- **The judge rarely fires because the reasoner was shown the same geometry the judge checks against.** Claims
  are mostly restated hints: 222 supported, 129 uncertain, 5 contradicted.
- **Judge-on-wrong-geometry control: suggestive, not significant.** On Motion (Cam.), checking against wrong
  geometry gives 29/72 vs 37/72 (p = 0.12). Don't present it as a validation.
- **Judge v2 on the baselines' free-text answers** almost never finds a checkable claim (no claims on 74/74
  images-only and 53/74 hint answers on Motion (Cam.)). Pose-jitter verdict flip rate is about 1%, so it is
  stable, but it has little to say.
- **Judge v1 (LLM judge) is useful on Motion (Cam.) hint answers only.**
  - Flags 14/74 hint answers, with precision 0.79 vs a base error rate of 0.53.
  - Accuracy is 53% when it says "consistent" and 21% when it says "inconsistent".
  - On Motion (Obj.) its precision is *below* the base error rate (0.66–0.70 vs 0.74–0.76), so it carries no signal there.
- **Confidence carries no signal.** The share of checked claims that are supported does not rank answers: AUROC
  0.46, and keeping only the 25% most confident answers gives 39% vs 38% for all of them. The
  "confidence from supported claims" part of the design doesn't work in its current form.

## Caveats

- **Small n.** 74 and 76 questions per category; any difference under about 15 points is not significant at this size.
- **Only the test half is untouched.** The v2 prompts were designed after the camgeo-v0 dev results, so
  quote the Motion (Cam.) test-half numbers for the clean estimate.
- **Single model, single sample.** Temperature-0 decoding, Qwen2.5-VL-7B only.
- **One run per question.** No seed variance estimate.
- **The earlier camgeo-v0 run (other categories) used the v1 pipeline.** Its results are not comparable
  line for line with the numbers here.

## Reproduce / inspect

- Code: branch `mike`, commit `11ef29b`. The run patch only added a cluster-specific runtime hook to
  `gcp/grounded.sbatch`.
- Subsets: `protocol/subsets/motion-cam-v0.json`, `motion-obj-v0.json`, `motion-v0.json`.
- Run: `bash gcp/submit_motion.sh` (see `gcp/README.md`, section 3b).
- Recompute every table from the saved outputs:
  `python grounded.py progress --model Qwen/Qwen2.5-VL-7B-Instruct --ids subset:motion-v0`, and
  `python grounded.py report ...` with the same arguments. This needs the run's `runs/` and `data/grounded/`
  directories (Mike has the archive, `results_2.tgz`).
- `evidence/` holds the reports from that run, per subset:
  - `progress_*`: running accuracy, CIs, paired tests and flags.
  - `grounded_*`: ladder, controls, judge and confidence.
  - `score_*`: baseline accuracy.
  - `judge_*`, `judge2_*`: judges v1 and v2 on the baselines.
