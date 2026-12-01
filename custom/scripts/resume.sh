#!/bin/bash
# Start or continue a training queue in the background. Survives closing the terminal.
#
#   bash custom/scripts/resume.sh                                   # continue the active queue (after pause/reboot)
#   bash custom/scripts/resume.sh custom/queues/e1_dino_ft_screen.txt  # start (or continue) this queue
#
# Starts the MLflow server if needed. Output goes to runs/queues/<queue>.log.
FLIP="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$FLIP"
Q=runs/queues
mkdir -p "$Q"
QFILE=${1:-$(cat "$Q/active" 2>/dev/null)}
[ -z "$QFILE" ] && { echo "No active queue. Usage: resume.sh custom/queues/<name>.txt"; exit 1; }
[ -f "$QFILE" ] || { echo "Queue file not found: $QFILE"; exit 1; }
if ! flock -n "$Q/runner.lock" true 2>/dev/null; then
  echo "A queue runner is already active:"; bash custom/scripts/status.sh; exit 1
fi
bash custom/scripts/mlflow_server.sh || exit 1
LOG="$Q/$(basename "$QFILE" .txt).log"
echo "=== $(date '+%F %T') resume.sh $QFILE ===" >> "$LOG"
nohup setsid bash custom/scripts/run_all.sh "$QFILE" >> "$LOG" 2>&1 < /dev/null &
sleep 3
echo "Queue $QFILE running in the background (log: $LOG)"
echo "  status: bash custom/scripts/status.sh    pause: bash custom/scripts/pause.sh"
