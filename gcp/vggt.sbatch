#!/bin/bash
#SBATCH --job-name=mmml-vggt
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
# VGGT camera poses for the midterm-style hints (images_vggt) and judge v2. REVERSE=1 also runs the reversed
# image order, needed to build the pose-consistency subset (camgeo-v1). Submit from the repository root.
set -euo pipefail
source "${MMML_WORKDIR:-$SLURM_SUBMIT_DIR}/gcp/env.sh"
source gcp/lib.sh
show_gpu
python workflow.py vggt --ids "$IDS"
if [ "${REVERSE:-0}" = 1 ]; then
  python workflow.py vggt --ids "$IDS" --reverse
fi
