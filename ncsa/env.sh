# Sourced by the NCSA Delta setup script and jobs: loads Python, activates the venv, keeps caches off $HOME.
# Override any of these before sourcing (or before sbatch, which forwards your environment).
: "${MMML_WORKDIR:?Set MMML_WORKDIR to the project copy on Delta, e.g. /projects/<account>/$USER/MMML}"
MMML_PYTHON_MODULE="${MMML_PYTHON_MODULE:-python}"   # see `module avail python`; needs Python 3.10-3.12
MMML_VENV="${MMML_VENV:-$MMML_WORKDIR/.venv-ncsa}"

if command -v module >/dev/null 2>&1; then
  module load "$MMML_PYTHON_MODULE" >/dev/null 2>&1 || echo "warning: could not load module $MMML_PYTHON_MODULE" >&2
fi
export HF_HOME="${HF_HOME:-$MMML_WORKDIR/.hf}"        # Qwen (~16 GB) and VGGT (~5 GB) weights
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$MMML_WORKDIR/.pip-cache}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$MMML_WORKDIR/.vllm-cache}"
if [ -f "$MMML_VENV/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$MMML_VENV/bin/activate"
fi
cd "$MMML_WORKDIR"
