#!/bin/bash
#SBATCH --job-name=mmml-baseline
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
# Midterm baselines on the same questions as the pipeline: Qwen with images only, and with VGGT camera hints;
# then judge v1 (midterm) and judge v2 on both sets of traces. Needs the VGGT job's output (data/vggt/).
set -euo pipefail
source "${MMML_WORKDIR:-$SLURM_SUBMIT_DIR}/gcp/env.sh"
source gcp/lib.sh
show_gpu
start_vllm
for condition in images images_vggt; do
  python workflow.py model --provider compatible "${LLM_ARGS[@]}" --condition "$condition" --ids "$IDS" --timeout 600
done
python grounded.py progress --model "$MODEL" --ids "$IDS" || true   # baseline accuracy so far
for source in images images_vggt; do
  python workflow.py judge --provider compatible "${LLM_ARGS[@]}" --source-condition "$source" --ids "$IDS" --timeout 600
  python workflow.py judge2 --provider compatible "${LLM_ARGS[@]}" --source-condition "$source" --ids "$IDS" --timeout 600
done
