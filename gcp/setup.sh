#!/bin/bash
# One-time setup, run on the login node from the repository root: bash gcp/setup.sh
# Creates the venv, prefetches the three models, downloads MMSI-Bench (~670 MB, checksum-verified) and extracts it.
set -euo pipefail
source "$(dirname "$0")/env.sh"

"$MMML_PYTHON" - <<'EOF'
import sys
v = sys.version_info[:2]
if not (3, 10) <= v <= (3, 12):
    sys.exit(f"Python {v[0]}.{v[1]} found; set MMML_PYTHON to a 3.10-3.12 interpreter and rerun")
EOF
command -v nvidia-smi >/dev/null || echo "note: no GPU on this node (fine for setup; jobs need one)"

[ -f "$MMML_VENV/bin/activate" ] || "$MMML_PYTHON" -m venv "$MMML_VENV"
source "$MMML_VENV/bin/activate"
python -m pip install --upgrade pip
python -m pip install vllm            # brings a CUDA-enabled torch and transformers
python -m pip install einops huggingface_hub safetensors pillow accelerate pandas pyarrow
python -m pip install --no-deps git+https://github.com/facebookresearch/vggt
python -c 'import torch, vllm, vggt, transformers; print("torch", torch.__version__, "| vllm", vllm.__version__, "| transformers", transformers.__version__)'

huggingface-cli download "$MODEL" >/dev/null
huggingface-cli download facebook/VGGT-1B >/dev/null
huggingface-cli download IDEA-Research/grounding-dino-tiny >/dev/null

python workflow.py download
[ -f data/items.jsonl ] || python workflow.py prepare
mkdir -p runs reports
echo "Setup done. Next: bash gcp/submit_all.sh (see gcp/README.md)"
