#!/usr/bin/env bash
#SBATCH --job-name=idea4-visual
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=idea4-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

# Supply partition/QoS to sbatch for your allocation. Run from the repo checkout.
# Data and output should live on shared storage so the records survive job exit.
IDEA4_CONDA_ENV="${IDEA4_CONDA_ENV:-idea3}"
IDEA4_PACKET="${IDEA4_PACKET:-idea4_visual_reasoning/artifacts/pilot}"
IDEA4_DATASET="${IDEA4_DATASET:?Set IDEA4_DATASET to the pinned Parquet path}"
IDEA4_STAGE="${IDEA4_STAGE:-b}"
IDEA4_PARTITION="${IDEA4_PARTITION:-dev}"
IDEA4_REVISION="${IDEA4_REVISION:-main}"
IDEA4_OUTPUT="${IDEA4_OUTPUT:-idea4_visual_reasoning/runs/qwen-${SLURM_JOB_ID:-local}}"

conda run --no-capture-output -n "$IDEA4_CONDA_ENV" python -m idea4_visual_reasoning run \
    --packet "$IDEA4_PACKET" --dataset "$IDEA4_DATASET" --backend vllm \
    --stage "$IDEA4_STAGE" --partition "$IDEA4_PARTITION" --revision "$IDEA4_REVISION" \
    --out "$IDEA4_OUTPUT"
conda run --no-capture-output -n "$IDEA4_CONDA_ENV" python -m idea4_visual_reasoning analyze \
    --run "$IDEA4_OUTPUT" --dataset "$IDEA4_DATASET"
