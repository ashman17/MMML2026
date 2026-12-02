#!/bin/zsh
# P6 explicit route for one pass: SPLIT PASS ROUTE_RUN  (payload files are pass-specific copies)
set -e -o pipefail
SPLIT=$1; PASS=$2; ROUTE=$3
I=/Users/zhengfeili/2026_Fall/11777/11777Project/MMML2026/idea10_integration
cd $I
PY() { conda run -n 11777-project python "$@" 2>&1 | { grep -v -i deprecation || true; }; }
M() { conda run -n 11777-project modal run "$@"; }
rm -f payloads/${SPLIT}_extract.pkl payloads/${SPLIT}_verify.jsonl payloads/${SPLIT}_orient.jsonl; test -f $ROUTE/route.json; PY build_inputs.py extract $SPLIT $ROUTE; cp payloads/${SPLIT}_extract.pkl payloads/${SPLIT}_extract_$PASS.pkl
PY build_inputs.py verify $SPLIT $ROUTE;  cp payloads/${SPLIT}_verify.jsonl payloads/${SPLIT}_verify_$PASS.jsonl
cd ..
M idea10_integration/modal_extract.py --payload payloads/${SPLIT}_extract_$PASS.pkl --tag ${SPLIT}_extract_$PASS > $I/logs/${SPLIT}_extract_$PASS.log 2>&1 &
M idea10_integration/modal_text.py --job verify --qfile payloads/${SPLIT}_verify_$PASS.jsonl --tag ${SPLIT}_verify_$PASS > $I/logs/${SPLIT}_verify_$PASS.log 2>&1 &
wait
cd $I
EXT=results/$(ls -t results | grep "^${SPLIT}_extract_${PASS}_full" | head -1)
VER=results/$(ls -t results | grep "^${SPLIT}_verify_${PASS}_full" | head -1)
PY build_inputs.py orient $SPLIT $ROUTE $EXT; cp payloads/${SPLIT}_orient.jsonl payloads/${SPLIT}_orient_$PASS.jsonl
cd ..
M idea10_integration/modal_text.py --job orient --qfile payloads/${SPLIT}_orient_$PASS.jsonl --tag ${SPLIT}_orient_$PASS > $I/logs/${SPLIT}_orient_$PASS.log 2>&1
cd $I
ORI=results/$(ls -t results | grep "^${SPLIT}_orient_${PASS}_full" | head -1)
echo "{\"route\": \"$ROUTE\", \"extract\": \"$EXT\", \"verify\": \"$VER\", \"orient\": \"$ORI\"}" > results/${SPLIT}_explicit_$PASS.json
cat results/${SPLIT}_explicit_$PASS.json
