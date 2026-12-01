#!/bin/bash
#SBATCH --job-name=mmml-blind
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=48g
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
# Blind Qwen2.5-VL-7B (no images) on all 1,000 questions x 4 option rotations, scored from A-D logits.
# Writes analyses/language/outputs/05_circular_questions.csv for `workflow.py subset --blind-csv`.
# Submit from $MMML_WORKDIR: sbatch -A <proj>-delta-gpu ncsa/run_blind.sbatch   (LIMIT=8 for a smoke test)

set -euo pipefail
source "${MMML_WORKDIR:?Set MMML_WORKDIR}/ncsa/env.sh"
python -c 'import torch, transformers, accelerate, pandas' 2>/dev/null || {
  echo 'Missing packages: python -m pip install accelerate pandas' >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

cd analyses/language
python 05b_blind_from_items.py --quantization none ${LIMIT:+--limit "$LIMIT"}
