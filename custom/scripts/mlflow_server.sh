#!/bin/bash
# Start the MLflow tracking server (idempotent). UI: http://127.0.0.1:5000
FLIP="$(cd "$(dirname "$0")/../.." && pwd)"
VENV="$FLIP/../.venv"
STORE="$FLIP/mlflow"
mkdir -p "$STORE/artifacts"
if curl -sf http://127.0.0.1:5000/health >/dev/null; then
  echo "MLflow server already running at http://127.0.0.1:5000"; exit 0
fi
cd "$STORE"
nohup "$VENV/bin/mlflow" server \
  --backend-store-uri "sqlite:///$STORE/mlflow.db" \
  --artifacts-destination "$STORE/artifacts" \
  --host 127.0.0.1 --port 5000 --workers 2 > "$STORE/server.log" 2>&1 &
for i in $(seq 1 60); do
  curl -sf http://127.0.0.1:5000/health >/dev/null && { echo "MLflow server up at http://127.0.0.1:5000 (pid $!)"; exit 0; }
  sleep 1
done
echo "MLflow server failed to start; see $STORE/server.log"; exit 1
