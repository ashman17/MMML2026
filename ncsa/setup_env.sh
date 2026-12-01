#!/bin/bash
# One-time setup on a Delta login node: venv with vLLM + VGGT, and model weights prefetched into $HF_HOME.
# Usage: export MMML_WORKDIR=/projects/<account>/$USER/MMML && bash ncsa/setup_env.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"

python3 - <<'EOF'
import sys
v = sys.version_info[:2]
if not (3, 10) <= v <= (3, 12):
    sys.exit(f"Python {v[0]}.{v[1]} found; load a 3.10-3.12 module (export MMML_PYTHON_MODULE=...) and rerun")
EOF

if [ ! -f "$MMML_VENV/bin/activate" ]; then
  python3 -m venv "$MMML_VENV"
fi
source "$MMML_VENV/bin/activate"
python -m pip install --upgrade pip
python -m pip install vllm            # brings its own CUDA-enabled torch
python -m pip install einops huggingface_hub safetensors pillow accelerate pandas   # last two: blind run
python -m pip install --no-deps git+https://github.com/facebookresearch/vggt

python -c 'import torch, vllm, vggt; print("torch", torch.__version__, "| vllm", vllm.__version__, "| vggt ok")'
huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct >/dev/null
huggingface-cli download facebook/VGGT-1B >/dev/null
huggingface-cli download IDEA-Research/grounding-dino-tiny >/dev/null
echo "Setup done. Weights are in $HF_HOME."
