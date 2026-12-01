#!/bin/bash
#SBATCH --job-name=mmml-qwen
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64g
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
# Submit from $MMML_WORKDIR with your GPU account: sbatch -A <account>-delta-gpu ncsa/run_qwen.sbatch
# Same pipeline as psc/run_qwen.sbatch. An A40 has 48 GB, like the L40S used for the midterm.

set -euo pipefail
source "${MMML_WORKDIR:?Set MMML_WORKDIR}/ncsa/env.sh"
mkdir -p runs
MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
CONDITIONS="${CONDITIONS-images}"     # may be set to "" to only run the judge
IDS="${IDS:-sample}"
JUDGE_SOURCES="${JUDGE_SOURCES:-}"   # e.g. "images images_vggt": judge those traces against VGGT
JUDGE2_SOURCES="${JUDGE2_SOURCES:-}" # same, with judge v2 (claim extraction + geometric checks)
command -v vllm >/dev/null || { echo 'vLLM missing: run bash ncsa/setup_env.sh first' >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [[ " $CONDITIONS " == *" images_vggt "* ]]; then
  python workflow.py vggt --ids "$IDS"   # skips batches that already exist
fi

vllm serve "$MODEL" \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --max-model-len 32768 --limit-mm-per-prompt '{"image":10,"video":0}' \
  --mm-processor-kwargs '{"max_pixels":1003520}' --enforce-eager \
  > "runs/qwen-vllm-${SLURM_JOB_ID:-local}.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT

ready=0
for attempt in $(seq 1 180); do
  if python -c 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=2)' >/dev/null 2>&1; then
    ready=1
    break
  fi
  if ! kill -0 "$server_pid" 2>/dev/null; then
    echo "vLLM exited before becoming ready; see runs/qwen-vllm-${SLURM_JOB_ID:-local}.log" >&2
    exit 1
  fi
  sleep 5
done
if [ "$ready" -ne 1 ]; then
  echo "vLLM did not become ready; see runs/qwen-vllm-${SLURM_JOB_ID:-local}.log" >&2
  exit 1
fi

for condition in $CONDITIONS; do
  python workflow.py model --provider compatible --model "$MODEL" \
    --base-url http://127.0.0.1:8000/v1 --condition "$condition" --ids "$IDS" --timeout 600
done
if [ -n "$CONDITIONS" ]; then
  python workflow.py score --provider compatible --model "$MODEL" --ids "$IDS" --conditions $CONDITIONS
fi
for source in $JUDGE_SOURCES; do
  python workflow.py judge --provider compatible --model "$MODEL" \
    --base-url http://127.0.0.1:8000/v1 --source-condition "$source" --ids "$IDS" --timeout 600
done
for source in $JUDGE2_SOURCES; do
  python workflow.py judge2 --provider compatible --model "$MODEL" \
    --base-url http://127.0.0.1:8000/v1 --source-condition "$source" --ids "$IDS" --timeout 600
done
