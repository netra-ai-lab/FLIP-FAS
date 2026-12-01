#!/bin/bash
# One-screen status of the active training queue: done / running / paused / pending per run, ETA, MLflow.
#   bash custom/scripts/status.sh [queue.txt]
FLIP="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$FLIP"
exec "$FLIP/../.venv/bin/python" -m custom.status "$@"
