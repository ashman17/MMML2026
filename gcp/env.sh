# Sourced by the GCP setup script and every job. Override any variable before sourcing (or before sbatch,
# which forwards your environment). Jobs must be submitted from the repository root.
MMML_WORKDIR="${MMML_WORKDIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
[ -f "$MMML_WORKDIR/workflow.py" ] || { echo "MMML_WORKDIR=$MMML_WORKDIR is not the repository root" >&2; return 1 2>/dev/null || exit 1; }
MMML_PYTHON="${MMML_PYTHON:-python3}"                 # needs Python 3.10-3.12
MMML_VENV="${MMML_VENV:-$MMML_WORKDIR/.venv-gcp}"
export HF_HOME="${HF_HOME:-$MMML_WORKDIR/.hf}"        # ~25 GB of weights: point at a large shared disk if home is small
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$MMML_WORKDIR/.pip-cache}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$MMML_WORKDIR/.vllm-cache}"
export MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
export IDS="${IDS:-subset:motion-v0}"                 # Motion (Cam.) + Motion (Obj.), 150 questions (dev and test)
if [ -f "$MMML_VENV/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$MMML_VENV/bin/activate"
fi
cd "$MMML_WORKDIR"
