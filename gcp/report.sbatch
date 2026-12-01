#!/bin/bash
#SBATCH --job-name=mmml-report
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out
# CPU only: scores, judge v2 analyses (sweep, wrong geometry, jitter) and the pipeline's ablation report, all
# recomputed from saved outputs. Safe to rerun at any time.
set -euo pipefail
source "${MMML_WORKDIR:-$SLURM_SUBMIT_DIR}/gcp/env.sh"
status=0
python workflow.py score --provider compatible --model "$MODEL" --ids "$IDS" --conditions images images_vggt || status=1
for source in images images_vggt; do
  python workflow.py judge2 --provider compatible --model "$MODEL" --source-condition "$source" --ids "$IDS" --report-only || status=1
done
python grounded.py ground-stats --ids "$IDS" || status=1
python grounded.py report --model "$MODEL" --ids "$IDS" || status=1
python grounded.py progress --model "$MODEL" --ids "$IDS" || status=1
echo "Reports are in reports/; package everything with: bash gcp/pack_results.sh"
exit $status
