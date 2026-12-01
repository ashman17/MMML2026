export VLLM_PORT="${VLLM_PORT:-$((20000 + ${SLURM_JOB_ID:-0} % 40000))}"
# vLLM server helpers shared by the GCP jobs. Source after env.sh.
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-32768}"    # lower to 16384 on 24 GB GPUs (L4) if startup runs out of memory
VLLM_GPU_UTIL="${VLLM_GPU_UTIL:-0.90}"
VLLM_LOG="runs/qwen-vllm-${SLURM_JOB_ID:-local}.log"
server_pid=""

start_vllm() {
  [ -n "$server_pid" ] && return 0
  mkdir -p runs
  vllm serve "$MODEL" --host 127.0.0.1 --port "$VLLM_PORT" --dtype bfloat16 \
    --max-model-len "$VLLM_MAX_MODEL_LEN" --gpu-memory-utilization "$VLLM_GPU_UTIL" \
    --limit-mm-per-prompt '{"image":10,"video":0}' --mm-processor-kwargs '{"max_pixels":1003520}' \
    --enforce-eager >> "$VLLM_LOG" 2>&1 &
  server_pid=$!
  for _ in $(seq 1 180); do
    python -c 'import os, urllib.request; urllib.request.urlopen("http://127.0.0.1:" + os.environ["VLLM_PORT"] + "/v1/models", timeout=2)' >/dev/null 2>&1 && return 0
    kill -0 "$server_pid" 2>/dev/null || { echo "vLLM exited during startup; see $VLLM_LOG" >&2; exit 1; }
    sleep 5
  done
  echo "vLLM did not become ready in 15 minutes; see $VLLM_LOG" >&2
  exit 1
}

stop_vllm() {
  [ -z "$server_pid" ] && return 0
  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
  server_pid=""
}
trap stop_vllm EXIT

LLM_ARGS=(--model "$MODEL" --base-url "http://127.0.0.1:$VLLM_PORT/v1")
show_gpu() { nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true; }
