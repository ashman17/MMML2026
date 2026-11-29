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
tar -czf $env:TEMP\mmml_ncsa.tgz workflow.py ncsa data/items.jsonl data/keys.jsonl data/sample.json data/images data/vggt protocol runs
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
