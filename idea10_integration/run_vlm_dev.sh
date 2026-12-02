#!/bin/zsh
# P6 dev: VGGT poses, then VLM arms raw/orig/c twice (run1, run2) in the identical job configuration.
cd /Users/zhengfeili/2026_Fall/11777/11777Project/MMML2026
M() { conda run -n 11777-project modal run "$@"; }
M idea10_integration/modal_vlm.py::poses --split dev > idea10_integration/logs/dev_poses.log 2>&1 || exit 1
M idea10_integration/modal_vlm.py::arms --split dev --arms raw,orig,c --tag run1 > idea10_integration/logs/dev_vlm_run1.log 2>&1 &
M idea10_integration/modal_vlm.py::arms --split dev --arms raw,orig,c --tag run2 > idea10_integration/logs/dev_vlm_run2.log 2>&1 &
wait
echo VLM_DONE
