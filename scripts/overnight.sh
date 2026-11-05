#!/usr/bin/env bash
# Overnight driver (Git Bash): run the sweep queue for at most MAX_HOURS hours, then write the morning report.
#
#   scripts/overnight.sh [MAX_HOURS]          # default: $OWC_MAX_HOURS, else 8
#
# 1. python -m owc.queue run --max-hours H --no-report   pending sweeps in configs/queue/ (lexicographic);
#                                                         no new run starts after H hours
# 2. python -m owc.report                                 reports/<YYYY-MM-DD>_summary.md (+ csv, png)
# Both run inside WSL through scripts/wsl (venv, PYTHONPATH). Everything is appended to
# runs/overnight_<timestamp>.log. Killing it at any point is safe: the next run resumes (DONE runs are
# skipped, checkpoints resumed). For a nightly Windows Task Scheduler job use scripts/overnight.ps1 (its header
# shows how to register one; nothing is registered automatically).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
HOURS="${1:-${OWC_MAX_HOURS:-8}}"
mkdir -p runs
LOG="runs/overnight_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[overnight] $(date -Iseconds) $*" | tee -a "$LOG"; }

log "start: queue for at most ${HOURS} h"
scripts/wsl python -m owc.queue run --max-hours "$HOURS" --no-report 2>&1 | tr -d '\r' | tee -a "$LOG"
queue_rc=${PIPESTATUS[0]}
scripts/wsl python -m owc.report 2>&1 | tr -d '\r' | tee -a "$LOG"
report_rc=${PIPESTATUS[0]}
log "done: queue exit ${queue_rc}, report exit ${report_rc}"
if [ "$queue_rc" -ne 0 ]; then exit "$queue_rc"; fi
exit "$report_rc"
