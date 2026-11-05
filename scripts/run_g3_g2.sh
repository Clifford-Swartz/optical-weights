#!/usr/bin/env bash
# G3 then G2, in order. Safe to rerun after a crash: the runner skips finished runs and resumes from checkpoints.
# Keep the calling wsl.exe session open for the whole run (WSL stops the VM when no session is attached):
#   scripts/wsl bash scripts/run_g3_g2.sh > runs/_logs/g3_g2.log 2>&1
set -u
step() { echo "=== $(date '+%F %T') $*"; "$@"; echo "=== exit $? : $*"; }
step python -u -m owc.runner configs/g3_layer.yaml
step python -u -m owc.g3 --layer 15 --sweep g3_layer --per-projection
step python -u -m owc.g3 --layer 15 --sweep g3_layer --noise g2_corner --draws 4
step python -u -m owc.runner configs/noise_g2.yaml
step python -u -m owc.report
echo "=== $(date '+%F %T') ALL_DONE"
