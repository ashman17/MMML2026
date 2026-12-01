#!/bin/bash
#SBATCH --job-name=mmml-vggt
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=48g
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
# Submit from $MMML_WORKDIR with your GPU account: sbatch -A <account>-delta-gpu ncsa/run_vggt.sbatch

set -euo pipefail
source "${MMML_WORKDIR:?Set MMML_WORKDIR}/ncsa/env.sh"
IDS="${IDS:-all}"
REVERSE="${REVERSE:-0}"   # 1: images in reverse order, into data/vggt_rev/ (pose self-consistency check for `subset`)
python -c 'import vggt, torch' 2>/dev/null || { echo 'VGGT/torch missing: run bash ncsa/setup_env.sh first' >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ "$REVERSE" = 1 ]; then
  python workflow.py vggt --ids "$IDS" --reverse
else
  python workflow.py vggt --ids "$IDS"
fi
