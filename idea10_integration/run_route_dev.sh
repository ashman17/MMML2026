#!/bin/zsh
# P6 dev: routing twice (pass1, pass2), identical configuration.
cd /Users/zhengfeili/2026_Fall/11777/11777Project/MMML2026
M() { conda run -n 11777-project modal run "$@"; }
M idea10_integration/modal_text.py --job route --qfile payloads/dev_route.jsonl --tag dev_route_p1 > idea10_integration/logs/dev_route_p1.log 2>&1
M idea10_integration/modal_text.py --job route --qfile payloads/dev_route.jsonl --tag dev_route_p2 > idea10_integration/logs/dev_route_p2.log 2>&1
echo ROUTE_DONE
