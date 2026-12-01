#!/bin/bash
#SBATCH --job-name=mmml-grounded
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64g
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
# Grounded reasoning pipeline (grounded.py). Every stage resumes, so a timed-out job can be resubmitted as is.
# Submit from $MMML_WORKDIR: sbatch -A <proj>-delta-gpu --export=ALL,IDS=subset:camgeo-v0:dev ncsa/run_grounded.sbatch
#   STAGES   subset of "objects ground reason verify report" (default: all, in that order)
#   CONTROLS 1 (default) also runs the wrong-geometry controls; 0 skips them
#   LIMIT    first N questions only (smoke test)

set -euo pipefail
source "${MMML_WORKDIR:?Set MMML_WORKDIR}/ncsa/env.sh"
mkdir -p runs
MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
IDS="${IDS:-sample}"
STAGES="${STAGES:-objects ground reason verify report}"
CONTROLS="${CONTROLS:-1}"
EXTRA=(--ids "$IDS" ${LIMIT:+--limit "$LIMIT"})
LLM=(--model "$MODEL" --base-url http://127.0.0.1:8000/v1)
LOG="runs/qwen-vllm-${SLURM_JOB_ID:-local}.log"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
has() { [[ " $STAGES " == *" $1 "* ]]; }

server_pid=""
start_vllm() {
  [ -n "$server_pid" ] && return
  vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --dtype bfloat16 \
    --max-model-len 32768 --limit-mm-per-prompt '{"image":10,"video":0}' \
    --mm-processor-kwargs '{"max_pixels":1003520}' --enforce-eager >> "$LOG" 2>&1 &
  server_pid=$!
  for attempt in $(seq 1 180); do
    python -c 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=2)' >/dev/null 2>&1 && return
    kill -0 "$server_pid" 2>/dev/null || { echo "vLLM exited during startup; see $LOG" >&2; exit 1; }
    sleep 5
  done
  echo "vLLM did not become ready; see $LOG" >&2; exit 1
}
stop_vllm() {
  [ -z "$server_pid" ] && return
  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
  server_pid=""
}
trap stop_vllm EXIT

if has objects; then
  start_vllm
  python grounded.py objects "${LLM[@]}" "${EXTRA[@]}"
fi
if has ground; then
  stop_vllm                                    # Grounding DINO + VGGT need the GPU memory vLLM holds
  python grounded.py ground "${EXTRA[@]}"
  python grounded.py ground-stats --ids "$IDS"
fi
if has reason; then
  start_vllm
  conditions="g_cot g_struct"; [ "$CONTROLS" = 1 ] && conditions="$conditions g_struct_wronggeo"
  python grounded.py reason "${LLM[@]}" "${EXTRA[@]}" --conditions $conditions
fi
if has verify; then
  start_vllm
  python grounded.py verify "${LLM[@]}" "${EXTRA[@]}" --source g_struct
  [ "$CONTROLS" = 1 ] && python grounded.py verify "${LLM[@]}" "${EXTRA[@]}" --source g_struct --wrong-geometry
fi
if has report; then
  python grounded.py report --model "$MODEL" --ids "$IDS"
fi
