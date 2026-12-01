#!/bin/bash
# Pause the running queue: every training job saves a checkpoint and exits, and no new jobs start.
# Continue later (also after a reboot) with: bash custom/scripts/resume.sh
FLIP="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$FLIP"
mkdir -p runs/queues
touch runs/queues/STOP
# main training processes only (DataLoader workers share the command line but ignore SIGTERM)
pids=""
for p in $(pgrep -f -- "-m custom.train --config"); do
  pp=$(ps -o ppid= -p "$p" | tr -d ' ')
  ps -o args= -p "$pp" 2>/dev/null | grep -q -- "-m custom.train --config" || pids="$pids $p"
done
if [ -z "${pids// /}" ]; then
  echo "No training job is running."
else
  echo "Asking $(echo $pids | wc -w) training job(s) to save and stop..."
  kill -TERM $pids
  for i in $(seq 1 300); do
    pgrep -f -- "-m custom.train --config" > /dev/null || break
    sleep 1
  done
  if pgrep -f -- "-m custom.train --config" > /dev/null; then
    echo "Still running after 5 min (probably inside a long evaluation); it will stop when that finishes."
  fi
fi
for i in $(seq 1 30); do flock -n runs/queues/runner.lock true 2>/dev/null && break; sleep 1; done
bash custom/scripts/status.sh
