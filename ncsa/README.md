# Running Idea 2 on NCSA Delta

These scripts replace `psc/` now that Bridges-2 is closed. The pipeline is unchanged: VGGT runs, then a vLLM server
for Qwen2.5-VL-7B starts inside the job and `workflow.py` answers, scores and judges against it.

Assumptions to check first:

- **Delta, not DeltaAI.** DeltaAI nodes are ARM (GH200), where `pip install vllm` needs a different build.
- **GPU partition `gpuA40x4`** (A40, 48 GB, like the midterm's L40S). Run `sinfo -s` to see the partitions;
  override with `sbatch -p gpuA100x4 ...` if A40 queues are long.
- **Account.** Run `accounts` on a login node. Delta accounts look like `<proj>-delta-gpu` (GPU jobs) and
  `<proj>-delta-cpu`; your project folder is `/projects/<proj>`. Below, `<proj>` is that short project code.

## 1. Pack the project on Windows (one file, so you only do Duo once)

From `F:\CMU-MMML` in PowerShell (about 770 MB; the parquet is not needed because the images are already extracted):

```powershell
tar -czf $env:TEMP\mmml_ncsa.tgz workflow.py grounded.py ncsa analyses/language data/items.jsonl data/keys.jsonl data/sample.json data/images data/vggt protocol runs
```

## 2. Copy it to Delta

```powershell
scp $env:TEMP\mmml_ncsa.tgz <netid>@login.delta.ncsa.illinois.edu:/projects/<proj>/<netid>/
```

Create `/projects/<proj>/<netid>` first if it doesn't exist (`ssh` in, then `mkdir -p /projects/<proj>/$USER`). Keep everything in `/projects`: the venv and model
weights (about 30 GB in all) don't fit comfortably in `$HOME`.

## 3. Unpack and set up (login node, once)

```bash
cd /projects/<proj>/$USER && mkdir -p MMML && tar -xzf mmml_ncsa.tgz -C MMML
export MMML_WORKDIR=/projects/<proj>/$USER/MMML
cd $MMML_WORKDIR && mv runs runs-midterm && mkdir runs   # runs resume, so keep the midterm runs aside
module avail python                   # pick a 3.10-3.12 module if the default is different
export MMML_PYTHON_MODULE=python      # or e.g. python/3.11.x
bash $MMML_WORKDIR/ncsa/setup_env.sh  # venv + vLLM + VGGT, then downloads both models (~20 min)
```

Add the two `export` lines to `~/.bashrc` so later logins and jobs pick them up.

## 4. Smoke test on the 66-question sample

```bash
cd $MMML_WORKDIR
sbatch -A <proj>-delta-gpu --time=00:45:00 --export=ALL,IDS=sample,CONDITIONS="images images_vggt",JUDGE_SOURCES="images_vggt" ncsa/run_qwen.sbatch
squeue -u $USER
tail -f mmml-qwen-<jobid>.out         # the vLLM log is runs/qwen-vllm-<jobid>.log
```

The midterm VGGT batches are included, so `images_vggt` reuses them instead of recomputing. Greedy decoding on a
different GPU won't be bit-identical, but the sample scores should be within a couple of answers of the midterm
ones (compare with `reports/score_*` from the midterm). That confirms vLLM, VGGT hints and the judge all work.

## 5. Full runs

```bash
sbatch -A <proj>-delta-gpu --export=ALL,IDS=all ncsa/run_vggt.sbatch                                # only if VGGT must be redone
sbatch -A <proj>-delta-gpu --export=ALL,IDS=all,CONDITIONS="images images_vggt" ncsa/run_qwen.sbatch
sbatch -A <proj>-delta-gpu --export=ALL,IDS=all,CONDITIONS=,JUDGE_SOURCES="images images_vggt" ncsa/run_qwen.sbatch  # judge only
```

To judge the midterm traces instead of regenerating them, copy them in first: `cp runs-midterm/*.jsonl runs/`.
Useful commands: `squeue -u $USER --start` (estimated start), `scancel <jobid>`, `sacct -j <jobid>` (finished jobs).

## Multimodal subset (`camgeo-v1`)

All Idea 2 experiments from now on use a frozen subset, `protocol/subsets/camgeo-v1.json`, built by
`workflow.py subset`. It keeps the team's explore/confirm split as dev/test, and keeps questions that pass two filters:

1. **Camera-geometry category**: Motion (Cam.), Cam.–Cam., Cam.–Obj., Cam.–Reg. (336 questions: 167 dev, 169 test).
2. **VGGT self-consistent**: VGGT is run a second time with the images reversed. A question is dropped if the two
   runs disagree on any camera pair by more than 10° rotation, or 45° translation direction when the cameras are
   at least 0.05 apart.

Neither filter looks at answers, so the subset can't be tuned on the results. VGGT's depth confidence isn't used:
it is lowest on Motion (Cam.), the category where the hints help most. A blind-model text filter is implemented
(`--blind-csv`, `ncsa/run_blind.sbatch`) but not used: in these categories the blind model is close to chance.

```bash
python workflow.py subset --name camgeo-v0                                       # category filter only, usable now
sbatch -A <proj>-delta-gpu --export=ALL,IDS=all,REVERSE=1 ncsa/run_vggt.sbatch   # ~same time as the forward run
python workflow.py subset --name camgeo-v1                                       # once data/vggt_rev/ is complete
```

Then commit `protocol/subsets/camgeo-v1.json`, and pass `--ids subset:camgeo-v1:dev` while developing, and
`--ids subset:camgeo-v1:test` only for the final numbers.

## Judge v2 (claim extraction + geometric checks)

Judge v1 asked Qwen to compare a trace with the hint text. Its flags carried no information (precision equal to
the base error rate) because it treated omissions as contradictions, flagged claims the geometry can't check,
reacted to 1° wobble, and misread directions. Judge v2 splits the job:

1. **Extraction (LLM, without the geometry).** Qwen lists the trace's explicit camera claims as JSON: quote, from
   image, to image, `turn`/`tilt`/`move`, direction. Claims whose quote isn't in the trace are dropped, so an
   omission can't become a contradiction.
2. **Checking (code).** Each claim is compared with the VGGT pose of image *to* relative to image *from*:
   - rotations below `--rot-deg` (5°) are uncertain, not contradictions;
   - a move direction counts only if it is at least `--trans-frac` (30%) of the camera displacement, and the
     displacement is at least `--min-baseline` (0.05);
   - "moved left" that matches a left pan (and vice versa) is uncertain rather than contradicted.
3. **Verdict**: inconsistent if any claim is contradicted, else consistent if any is supported, else uncertain
   (or no claims).

The extraction is stored, so `--report-only` recomputes everything for free. Each report includes:
- judge v1 on the same traces, for comparison;
- a dead-zone sweep (rotation × translation thresholds; 0/0 shows the noise-sensitive behaviour);
- a wrong-geometry control, where each item is checked against another item's cameras. If precision doesn't drop,
  the judge isn't using the geometry;
- pose-jitter robustness: the share of verdicts that change when the cameras are perturbed by about 2°, with and
  without the dead zone.

```bash
cp runs-midterm/compatible_Qwen_Qwen2.5-VL-7B-Instruct_*.jsonl runs/   # judge the midterm traces, v1 results included
sbatch -A <proj>-delta-gpu --time=01:00:00 --export=ALL,IDS=subset:camgeo-v0:dev,CONDITIONS=,JUDGE2_SOURCES="images images_vggt" ncsa/run_qwen.sbatch
python workflow.py judge2 --provider compatible --model Qwen/Qwen2.5-VL-7B-Instruct --source-condition images_vggt   --ids subset:camgeo-v0:dev --report-only --rot-deg 10                 # try other thresholds without the GPU
```

Choose the thresholds on dev only, then run test once.

## Grounded reasoning pipeline (poster)

`grounded.py` runs the poster pipeline end to end. Every stage writes resumable records, so a job that times
out can be resubmitted as it is.

| Stage | What happens | Output |
|---|---|---|
| `objects` | Qwen lists objects per image, including every object named in the question or options | `data/grounded/objects.jsonl` |
| `ground` | Grounding DINO boxes each object; VGGT depth and cameras lift each box to a 3D point in Image 1's camera frame | `data/grounded/ground/<id>.json` |
| (stitching) | Code merges same-label detections closer than 15% of the scene depth across views, and computes relations from any camera's viewpoint with a dead zone | computed on the fly |
| `reason` | Qwen answers with images + grounding: `g_cot` (free), `g_struct` (premises `P1…` and inferences `I1: P1 and P2 imply…`, with `STRUCTURED: no` fallback) | `runs/*_g_*.jsonl` |
| `verify` | Qwen extracts camera and object-relation claims (entity names only, no positions); code checks them; a contradicted answer is eliminated and Qwen re-answers with the contradiction explained, for up to 2 rounds | `runs/*_g_struct_verified.jsonl` |
| `report` | Ablation ladder with McNemar tests, controls, elimination and confidence statistics | `reports/grounded_*.json` |

Confidence is the share of checked claims that the geometry supports (Laplace-smoothed), reported as AUROC
and as accuracy on the most confident 25/50/75% of questions. The report also gives every number again on the
questions whose named objects were all boxed.

The two controls use the same objects with wrong geometry: entity positions permuted, and cameras from another
question.
- `g_struct_wronggeo`: the reasoner sees the wrong geometry.
- `g_struct_verified_wronggeo`: the judge checks against it.

If the gains come from the geometry, both controls should do worse than the real pipeline.

```bash
sbatch -A <proj>-delta-gpu --time=00:45:00 --export=ALL,IDS=subset:camgeo-v0:dev,LIMIT=5 ncsa/run_grounded.sbatch   # smoke test
sbatch -A <proj>-delta-gpu --export=ALL,IDS=subset:camgeo-v0:dev ncsa/run_grounded.sbatch
sbatch -A <proj>-delta-gpu --export=ALL,IDS=subset:camgeo-v0:dev,STAGES="reason verify report" ncsa/run_grounded.sbatch  # rerun later stages
```

The ladder's first two rows (`images`, `images_vggt`) are read from the midterm runs: copy them into `runs/` first.
Check the grounding with `python grounded.py ground-stats --ids subset:camgeo-v0:dev` before reading any accuracy.
Its numbers don't use answers, so you can tune the box threshold and object prompt on them safely.

## 6. Copy results back

```powershell
scp -r <netid>@login.delta.ncsa.illinois.edu:/projects/<proj>/<netid>/MMML/runs F:\CMU-MMML\delta-runs
scp -r <netid>@login.delta.ncsa.illinois.edu:/projects/<proj>/<netid>/MMML/reports F:\CMU-MMML\delta-reports
```

Copy into separate folders first, so the midterm runs in `runs/` aren't overwritten by accident.

## If something breaks

- `module load` warning, or setup says the Python version is wrong: run `module avail python`, then
  `export MMML_PYTHON_MODULE=<name>`.
- vLLM exits during startup: check `runs/qwen-vllm-<jobid>.log`. Out of memory on a 40 GB A100: add
  `--max-model-len 16384` to `vllm serve`, or stay on A40.
- `Invalid account or account/partition combination`: use the `-delta-gpu` account with a `gpu*` partition.
