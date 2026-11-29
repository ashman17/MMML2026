# MMSI-Bench human vs model evaluation

- 66 questions across the 11 categories; 6 per category (2 easy, medium, hard)
- 2 sets for review (set A: R1, R2; set B: R3, R4); each reviewer has 33 queestions.

## Setup

Initial setup:
```bash
python3 -m venv .venv
.venv/bin/pip install pyarrow==25.0.1
.venv/bin/python workflow.py download
.venv/bin/python workflow.py prepare --sample-only
.venv/bin/python workflow.py serve --host 127.0.0.1 --port 8766 --provider litellm --model gpt-5.6-terra
```

Open `http://127.0.0.1:8766/?reviewer=R1` (or `R2`, `R3`, `R4`) in a browser.
Answer the questions as a human reviewer, then compare with the model; explain its errors.
- Mike: R1
- Alex: R2
- Ashman: R3
- Vicky: R4


Relaunching the page:
```bash
cd /data/MMML
.venv/bin/python workflow.py serve --host 127.0.0.1 --port 8766 --provider litellm --model gpt-5.6-terra
```

Use `previous` in case you mess up

NB: Don't commit `data/`


# Send reviews back

Reviewer run:
```bash
.venv/bin/python workflow.py export-review --reviewer R2 --out exports/R2.json
```

Then I'll run
```bash
.venv/bin/python workflow.py import-review --path exports/R2.json
```

## VGGT camera hints (Qwen on PSC)

> Bridges-2 is closed: use [`ncsa/README.md`](ncsa/README.md) for NCSA Delta. The PSC instructions below are kept for reference.

Compares `images` (baseline) with `images_vggt` (same prompt + VGGT-estimated camera poses as text) on all 1,000 questions.

```bash
python workflow.py prepare --force                 # extract images for all 1,000 items (not only the sample)
pip install git+https://github.com/facebookresearch/vggt
sbatch --export=ALL,MMML_WORKDIR=$PWD psc/run_vggt.sbatch                                    # writes data/vggt/<id>.json
sbatch --export=ALL,MMML_WORKDIR=$PWD,IDS=all,CONDITIONS="images images_vggt" psc/run_qwen.sbatch
python workflow.py score --provider compatible --model Qwen/Qwen2.5-VL-7B-Instruct --ids all  # per-category table
```

### Alternative: serve on PSC, run locally through an SSH tunnel

Results land directly in your local `runs/`; only the model runs on PSC.

1. One-time: register your public key (`~/.ssh/id_ed25519.pub`, never the private one) with PSC's SSH key management so you don't type your password each time. Otherwise type it yourself when `ssh` asks; never store it in a file.
2. On PSC (login node): get the data and start the server. VGGT runs first unless `RUN_VGGT=0`.
   ```bash
   python workflow.py download && python workflow.py prepare --force
   sbatch --export=ALL,MMML_WORKDIR=$PWD psc/serve_qwen.sbatch
   ```
   When the job is running, its `slurm-<jobid>.out` prints the tunnel command. The API key is generated in `~/.mmml_vllm_key` (readable only by you).
3. Locally: copy the VGGT output, put the key in `.env.local` as `MMML_API_KEY=...`, open the tunnel (leave it running), and run both conditions:
   ```bash
   scp -r <user>@data.bridges2.psc.edu:<workdir>/data/vggt data/   # file transfers use the data host, not the login host
   ssh -N -L 8000:<compute-node>:8000 <user>@bridges2.psc.edu
   python workflow.py model --provider compatible --model Qwen/Qwen2.5-VL-7B-Instruct --base-url http://127.0.0.1:8000/v1 --condition images --ids all --timeout 600
   python workflow.py model --provider compatible --model Qwen/Qwen2.5-VL-7B-Instruct --base-url http://127.0.0.1:8000/v1 --condition images_vggt --ids all --timeout 600
   python workflow.py score --provider compatible --model Qwen/Qwen2.5-VL-7B-Instruct --ids all
   ```
   If the tunnel or laptop drops, reopen the tunnel and rerun the same command; finished items are skipped.

VGGT runs in batches of 100 questions (`--batch-size`). Each finished batch is written as one file, `data/vggt/batches/<ids>_batch_NNN.jsonl`, so you can pull results while the job is still running:
```bash
scp "<user>@data.bridges2.psc.edu:<workdir>/data/vggt/batches/*.jsonl" data/vggt/batches/
```
`images_vggt` reads hints from these bundles when the per-item files are absent. A bundle only appears once its batch is complete, and finished batches are skipped on resubmission.

### LLM-as-judge: does a trace contradict the VGGT geometry?

`workflow.py judge` sends a second, text-only Qwen call the first run's reasoning trace plus the VGGT geometry text (no images, question or options) and parses `Inconsistent: True/False`. Results go to `runs/<provider>_<model>_judge_<source-condition>.jsonl`; the summary (inconsistency rate, and the source run's accuracy when consistent vs inconsistent, per category) goes to `reports/judge_<model>_<source-condition>_<ids>.json`. Items without VGGT output are skipped.

On PSC, judge existing traces without re-running the model (`CONDITIONS=""`):
```bash
sbatch -A <account> --gpus=l40s-48:1 --time=01:30:00 --export=ALL,MMML_WORKDIR=$PWD,IDS=all,CONDITIONS="",JUDGE_SOURCES="images images_vggt" psc/run_qwen.sbatch
```

`data/vggt/*.json` stores raw extrinsics/intrinsics, so the hint text (`camera_hint_lines`) can change without re-running VGGT; bump `VGGT_HINT_VERSION` when it does.

## AI generation
NB: the reviewer interface (as well as saving reviewer answers in the databases) has been AI-generated. AI was used to help automate the querying of ChatGPT with LiteLLM.
