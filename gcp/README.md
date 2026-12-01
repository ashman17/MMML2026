# Running the Idea 2 experiments on a Slurm cluster (Google Cloud)

Thank you for running this! Everything is driven by the scripts in this folder. Run them from the repository root.

## What you need

- A Slurm cluster with GPU nodes (one GPU per job; at least 24 GB, ideally A100 40/80 GB or L4 24 GB) and a
  filesystem shared between the login and compute nodes (the default for Google Cloud's Slurm deployments).
- Python 3.10–3.12 and internet access on the login node (for `pip` and Hugging Face downloads).
- About 35 GB of disk: model weights (~25 GB), dataset (~1.5 GB), venv (~8 GB).

No accounts, API keys or credentials are needed: the models and the MMSI-Bench dataset are public.

## 1. Set up (once, on the login node, ~20–30 min)

```bash
git clone <repo-url> MMML2026 && cd MMML2026 && git checkout mike
bash gcp/setup.sh
```

This creates `.venv-gcp/`, prefetches Qwen2.5-VL-7B, VGGT-1B and Grounding DINO into `.hf/`, downloads MMSI-Bench
(checksum-verified) and extracts its images into `data/`. If home space is tight, set `HF_HOME=/path/on/big/disk`
before running it (and keep it set for the jobs). If `python3` is not 3.10–3.12, set `MMML_PYTHON=python3.11`.

## 2. Smoke test (5 questions, ~30 min)

```bash
LIMIT=5 GPU_SBATCH="-p <gpu-partition>" bash gcp/submit_all.sh
```

`GPU_SBATCH` holds whatever your cluster needs for a one-GPU job (partition name, GPU type such as
`--gpus=a100:1`, account). `CPU_SBATCH` does the same for the small report job. Leave either out if the defaults work.

Check that all four jobs finish (`squeue -u $USER`, then `sacct -u $USER`) and that `mmml-report-*.out` ends
with the reports written. Note: `LIMIT` shortens only the pipeline; the baseline still runs its full question set.

## 3. Full run (~4–8 GPU hours in total)

```bash
rm -f mmml-*.out
GPU_SBATCH="-p <gpu-partition>" bash gcp/submit_all.sh
```

| Job | What it does | Typical time |
|---|---|---|
| `mmml-vggt` | VGGT camera poses for the 167 questions | 10–20 min |
| `mmml-baseline` | Qwen with images only, and with camera hints; judges v1 and v2 (starts after vggt) | 1–2 h |
| `mmml-grounded` | Objects → Grounding DINO + VGGT → reasoning → verification and answer elimination | 2–5 h |
| `mmml-report` | CPU only: all tables, recomputed from saved outputs (after both of the above) | < 5 min |

Every stage resumes from where it stopped. If a job hits its time limit or a node is preempted, resubmit the same
script, e.g. `sbatch -p <gpu-partition> gcp/grounded.sbatch`, then `sbatch gcp/report.sbatch`.

## 3b. Motion run (current experiment)

Run it in the same checkout as the camgeo-v0 run (or unpack that run's results archive into the repository root
first), so its VGGT poses and baselines for the 37 shared Motion (Cam.) questions are reused.

```bash
git pull
GPU_SBATCH="-p <gpu-partition>" bash gcp/submit_motion.sh
```

Phase 1 runs all 74 Motion (Cam.) questions; phase 2 (all 76 Motion (Obj.) questions) starts when phase 1's GPU
jobs end; then a combined report and the results archive (`PACK=0` skips it). `PHASES=cam` submits phase 1 only.
Smoke test first with `LIMIT=5 PHASES=cam`. Older outputs (camgeo-v0, including Cam.–Obj.) are kept: the new
pipeline writes v2 records next to them and its grounding to `data/grounded/ground-v2/`.

**Early checks while it runs** (login node, a few seconds, read-only):

```bash
source gcp/env.sh && python grounded.py progress --model "$MODEL" --ids subset:motion-cam-v0
```

It prints each condition's accuracy so far with a 95% interval, accuracy by category, a paired comparison with the
camera-hint baseline (`images_vggt`), and early flags (unparsed objects or answers, a condition 10+ points behind
`images_vggt`, dropped claims, unstructured traces). The job logs show the same table after each stage, and every
reason/verify line shows the running accuracy. Send a screenshot of any flags.

## 4. Send the results back

```bash
bash gcp/pack_results.sh
```

This writes `mmml_results_<date>.tgz`, which holds the model outputs, grounding, poses, reports and job logs (a few
MB to a few hundred MB; no weights or images). Please send that file back.

## If something breaks

| Symptom | Fix |
|---|---|
| `vLLM exited during startup` (log in `runs/qwen-vllm-<jobid>.log`) | Out of memory on a 24 GB GPU: resubmit with `VLLM_MAX_MODEL_LEN=16384` |
| `CUDA out of memory` in the grounded job's `ground` stage | Another process holds the GPU; the job stops vLLM before this stage, so check `nvidia-smi` on the node |
| `Invalid partition` / job pending forever | Put the right partition/GPU options in `GPU_SBATCH` |
| `MMML_WORKDIR=... is not the repository root` | Submit from the repository root (the scripts locate it from the submit directory) |
| Grounding DINO error about `threshold`/`box_threshold` | Send the log back: it's a transformers version difference |

Other settings (environment variables, all optional): `IDS` (default `subset:motion-v0`), `MODEL`, `CONTROLS=0` (skip the wrong-geometry controls), `REVERSE=1`
(also run reversed-order VGGT), `STAGES` for `grounded.sbatch` (e.g. `"reason verify"`).
