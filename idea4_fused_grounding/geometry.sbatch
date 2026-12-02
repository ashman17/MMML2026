#!/bin/bash
#SBATCH --job-name=mmml-fused-vggt
#SBATCH --partition=GPU-shared
#SBATCH --gpus=l40s-48:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8

set -euo pipefail
: "${MMML_WORKDIR:?Set the MMML2026 project directory on PSC}"
: "${FUSED_PYTHON:?Set the absolute Python path for the VGGT environment}"
: "${FUSED_SELECTION:?Set the reviewed selection.json path}"
: "${FUSED_GEOMETRY:?Set the geometry cache directory}"
: "${VGGT_SOURCE:?Set the checked-out facebookresearch/vggt source directory}"
: "${VGGT_REVISION:?Set the full facebook/VGGT-1B weights revision}"
cd "$MMML_WORKDIR"
"$FUSED_PYTHON" -m idea4_fused_grounding geometry \
  --selection "$FUSED_SELECTION" --partition "${FUSED_PARTITION:-all}" --out "$FUSED_GEOMETRY" \
  --vggt-source "$VGGT_SOURCE" --vggt-revision "$VGGT_REVISION"
