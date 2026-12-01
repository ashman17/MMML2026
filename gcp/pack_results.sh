#!/bin/bash
# Package every output into one archive to send back: bash gcp/pack_results.sh
# Holds model outputs, grounding, VGGT poses, reports and job logs; no model weights, images or venv.
set -euo pipefail
cd "$(dirname "$0")/.."
out="mmml_results_$(date +%Y%m%d_%H%M).tgz"
paths=()
for p in runs reports data/grounded data/vggt data/vggt_rev protocol/subsets; do
  [ -e "$p" ] && paths+=("$p")
done
shopt -s nullglob
logs=(mmml-*.out)
tar -czf "$out" "${paths[@]}" "${logs[@]}"
echo "Wrote $out ($(du -h "$out" | cut -f1)). Send this file back."
