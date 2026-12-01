#!/bin/bash
# Motion run, from the repository root: bash gcp/submit_motion.sh
#
# Phase 1, Motion (Cam.), all 74 questions (subset:motion-cam-v0; its 37 dev questions are camgeo-v0's):
#   vggt ──afterok──> baseline ──┐
#   grounded ────────────────────┴──afterany──> report (motion-cam)
# Phase 2, Motion (Obj.), all 76 questions (subset:motion-obj-v0), starts once phase 1's GPU jobs have ended:
#   vggt ──afterok──> baseline ──┐
#   grounded ────────────────────┴──afterany──> report (motion-obj) ──> report (motion-v0, both) ──> pack
#
# Every stage resumes and skips what is already done with the same prompt version, so the VGGT poses, baselines
# and judges of the 37 dev questions from the camgeo-v0 run are reused; the grounded stages (objects, ground,
# reason, verify) are new versions (v2) and run on every question. Earlier outputs are never deleted.
#
# Environment (all optional): GPU_SBATCH, CPU_SBATCH (as in submit_all.sh), LIMIT=5 (smoke test of the pipeline),
# PHASES="cam obj" (default; "cam" alone submits only phase 1), PACK=1 (default: package the results at the end).
set -euo pipefail
cd "$(dirname "$0")/.."
source gcp/env.sh
[ -f data/items.jsonl ] || { echo "Run bash gcp/setup.sh first" >&2; exit 1; }
read -r -a gpu <<< "${GPU_SBATCH:-}"
read -r -a cpu <<< "${CPU_SBATCH:-}"
PHASES="${PHASES:-cam obj}"

mkdir -p runs/provenance
stamp=$(date +%Y%m%d_%H%M)
git rev-parse HEAD > "runs/provenance/motion-$stamp.commit" 2>/dev/null || true
git diff > "runs/provenance/motion-$stamp.patch" 2>/dev/null || true
python -m pip freeze > "runs/provenance/motion-$stamp.packages" 2>/dev/null || true

after=""            # dependency of the next phase's GPU jobs: the previous phase's GPU jobs have ended
last_report=""
submit_phase() {    # $1 = subset name
  local ids="subset:$1" dep=() vggt baseline grounded
  [ -n "$after" ] && dep=(--dependency=afterany:"$after")
  vggt=$(IDS="$ids" sbatch --parsable ${gpu[@]+"${gpu[@]}"} ${dep[@]+"${dep[@]}"} gcp/vggt.sbatch)
  baseline=$(IDS="$ids" sbatch --parsable ${gpu[@]+"${gpu[@]}"} --dependency=afterok:"$vggt" gcp/baseline.sbatch)
  grounded=$(IDS="$ids" sbatch --parsable ${gpu[@]+"${gpu[@]}"} ${dep[@]+"${dep[@]}"} gcp/grounded.sbatch)
  last_report=$(IDS="$ids" sbatch --parsable ${cpu[@]+"${cpu[@]}"} --dependency=afterany:"$baseline":"$grounded" gcp/report.sbatch)
  after="$baseline:$grounded"
  printf '%-16s vggt %s  baseline %s  grounded %s  report %s\n' "$1" "$vggt" "$baseline" "$grounded" "$last_report"
}

echo "Submitted:"
for phase in $PHASES; do
  case "$phase" in
    cam) submit_phase motion-cam-v0 ;;
    obj) submit_phase motion-obj-v0 ;;
    *) echo "Unknown phase $phase (use cam and/or obj)" >&2; exit 1 ;;
  esac
done
final=$(IDS="subset:motion-v0" sbatch --parsable ${cpu[@]+"${cpu[@]}"} --dependency=afterany:"$after":"$last_report" gcp/report.sbatch)
echo "motion-v0        report $final  (both phases together)"
if [ "${PACK:-1}" = 1 ]; then
  pack=$(sbatch --parsable ${cpu[@]+"${cpu[@]}"} --dependency=afterany:"$final" --job-name=mmml-pack \
    --time=00:30:00 --output=mmml-pack-%j.out --wrap="cd $(pwd) && bash gcp/pack_results.sh")
  echo "pack             $pack"
fi
cat <<EOF
Watch:    squeue -u \$USER        Logs: <job-name>-<job-id>.out in $(pwd)
Accuracy so far (any time, on the login node):
  source gcp/env.sh && python grounded.py progress --model "\$MODEL" --ids subset:motion-cam-v0
EOF
