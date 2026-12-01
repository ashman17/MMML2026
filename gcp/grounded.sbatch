#!/bin/bash
#SBATCH --job-name=mmml-grounded
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
# Grounded reasoning pipeline (grounded.py): objects -> Grounding DINO + VGGT -> reason -> verify/eliminate.
# Every stage resumes, so a job that hits its time limit can be resubmitted unchanged.
#   STAGES   subset of "objects ground reason verify" (default: all, in that order)
#   CONTROLS 1 (default) also runs the wrong-geometry controls; 0 skips them
#   LIMIT    first N questions only (smoke test)
set -euo pipefail
source "${MMML_WORKDIR:-$SLURM_SUBMIT_DIR}/gcp/env.sh"
source gcp/lib.sh
STAGES="${STAGES:-objects ground reason verify}"
CONTROLS="${CONTROLS:-1}"
EXTRA=(--ids "$IDS" ${LIMIT:+--limit "$LIMIT"})
has() { [[ " $STAGES " == *" $1 "* ]]; }
progress() { python grounded.py progress --model "$MODEL" --ids "$IDS" || true; }   # running accuracy + early flags
show_gpu

if has objects; then
  start_vllm
  python grounded.py objects "${LLM_ARGS[@]}" "${EXTRA[@]}"
  progress
fi
if has ground; then
  stop_vllm                                   # Grounding DINO + VGGT need the GPU memory vLLM holds
  python grounded.py ground "${EXTRA[@]}"
  python grounded.py ground-stats --ids "$IDS"
fi
if has reason; then
  start_vllm
  conditions="g_cot g_struct"; [ "$CONTROLS" = 1 ] && conditions="$conditions g_struct_wronggeo"
  python grounded.py reason "${LLM_ARGS[@]}" "${EXTRA[@]}" --conditions $conditions
  progress
fi
if has verify; then
  start_vllm
  python grounded.py verify "${LLM_ARGS[@]}" "${EXTRA[@]}" --source g_struct
  if [ "$CONTROLS" = 1 ]; then
    python grounded.py verify "${LLM_ARGS[@]}" "${EXTRA[@]}" --source g_struct --wrong-geometry
  fi
  progress
fi
