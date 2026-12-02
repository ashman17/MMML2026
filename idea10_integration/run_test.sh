#!/bin/zsh
# P6 held-out test: runs every step ONCE. Requires lock.json["system"] and TEST_UNSEALED.json (Zhengfei's approval).
set -e -o pipefail
I=/Users/zhengfeili/2026_Fall/11777/11777Project/MMML2026/idea10_integration
R=/Users/zhengfeili/2026_Fall/11777/11777Project/MMML2026
PY() { conda run -n 11777-project python "$@" 2>&1 | { grep -v -i deprecation || true; }; }
M() { conda run -n 11777-project modal run "$@"; }
cd $I
test -f TEST_UNSEALED.json
PY make_lock.py check
if ls results | grep -q '^test_'; then echo "test results already exist (held-out set runs once)"; exit 1; fi
# answer-free payloads (common.split_dir verifies P0's sealed hashes)
PY build_inputs.py vlm test
PY build_inputs.py route test
cd $R
conda run -n 11777-project modal volume put mmml-idea10-integration idea10_integration/payloads/test_vlm /bundles/test 2>&1 | tail -1
# 1) VGGT poses, then VLM arms raw/orig/c (one run each) in parallel with routing
M idea10_integration/modal_vlm.py::poses --split test > $I/logs/test_poses.log 2>&1
M idea10_integration/modal_vlm.py::arms --split test --arms raw,orig,c --tag run1 > $I/logs/test_vlm.log 2>&1 &
M idea10_integration/modal_text.py --job route --qfile payloads/test_route.jsonl --tag test_route > $I/logs/test_route.log 2>&1
cd $I
ROUTE=results/$(ls -t results | grep "^test_route_full" | head -1)
test -f $ROUTE/route.json
# 2) explicit route (extraction + verifier + facing), once
./run_explicit.sh test p1 $ROUTE > logs/test_explicit.log 2>&1
wait
VLM=results/$(ls -t results | grep "^test_vlm_run1_full" | head -1)
for a in raw orig c; do test -f $VLM/$a.json; done
python3 -c "
import json; e=json.load(open('results/test_explicit_p1.json')); e['vlm']='$VLM'; e['vlm_rerun']=None
json.dump(e, open('results/test_runs.json','w'), indent=1); print(e)"
PY score.py report test
echo TEST_DONE
