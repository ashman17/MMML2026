#!/bin/bash
# Submit the whole run from the repository root: bash gcp/submit_all.sh
#
#   vggt ──afterok──> baseline ──┐
#   grounded ────────────────────┴──afterany──> report
#
# Environment (all optional):
#   GPU_SBATCH  extra sbatch options for GPU jobs, e.g. "-p a2-highgpu --gpus=a100:1" (cluster-specific)
#   CPU_SBATCH  extra sbatch options for the report job, e.g. "-p debug"
#   IDS         questions to run (default subset:camgeo-v0:dev)
#   LIMIT=5     smoke test on 5 questions (pipeline only; baselines follow IDS)
#   REVERSE=1   also run reversed-order VGGT (for the camgeo-v1 subset)
set -euo pipefail
cd "$(dirname "$0")/.."
source gcp/env.sh
[ -f data/items.jsonl ] || { echo "Run bash gcp/setup.sh first" >&2; exit 1; }
read -r -a gpu <<< "${GPU_SBATCH:-}"
read -r -a cpu <<< "${CPU_SBATCH:-}"
export IDS

vggt=$(sbatch --parsable ${gpu[@]+"${gpu[@]}"} gcp/vggt.sbatch)
baseline=$(sbatch --parsable ${gpu[@]+"${gpu[@]}"} --dependency=afterok:"$vggt" gcp/baseline.sbatch)
grounded=$(sbatch --parsable ${gpu[@]+"${gpu[@]}"} gcp/grounded.sbatch)
report=$(sbatch --parsable ${cpu[@]+"${cpu[@]}"} --dependency=afterany:"$baseline":"$grounded" gcp/report.sbatch)

cat <<EOF
Submitted for IDS=$IDS:
  vggt      $vggt
  baseline  $baseline  (after vggt succeeds)
  grounded  $grounded
  report    $report  (after baseline and grounded finish)
Watch:   squeue -u \$USER        Logs: <job-name>-<job-id>.out in $(pwd)
Results: bash gcp/pack_results.sh once the report job is done
EOF
