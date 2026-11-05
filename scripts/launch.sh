#!/usr/bin/env bash
# Launch a long job fully detached inside WSL, so it survives the calling wsl.exe / terminal / tool timeout.
#   scripts/wsl scripts/launch.sh <name> <command...>
#   e.g. scripts/wsl scripts/launch.sh g1_point python -u -m owc.runner configs/capacity_smollm_q.yaml --only 24e9d8efd1
# Writes runs/_logs/<name>.log (stdout+stderr), <name>.pid, and <name>.exit (exit code) when the job ends.
# Must be run from the repo root (scripts/wsl does that). Stop a job with: scripts/wsl bash -c 'kill -- -$(cat runs/_logs/<name>.pid)'
set -euo pipefail
name="$1"; shift
mkdir -p runs/_logs
if [ -f "runs/_logs/$name.pid" ] && kill -0 "$(cat "runs/_logs/$name.pid")" 2>/dev/null; then
  echo "job '$name' is already running (pid $(cat "runs/_logs/$name.pid"))" >&2
  exit 1
fi
rm -f "runs/_logs/$name.exit"
nohup setsid bash -c 'n="$1"; shift; "$@"; echo $? > "runs/_logs/$n.exit"' _ "$name" "$@" \
  > "runs/_logs/$name.log" 2>&1 < /dev/null &
echo $! > "runs/_logs/$name.pid"
echo "launched '$name' pid $(cat "runs/_logs/$name.pid") -> runs/_logs/$name.log"
