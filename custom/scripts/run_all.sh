#!/bin/bash
# Run a queue of training jobs (config x seed) over the GPUs, one job per GPU at a time.
#
#   custom/scripts/run_all.sh custom/queues/e1_dino_ft_screen.txt   # queue file (recorded as the active queue)
#   custom/scripts/run_all.sh cfg.yaml [cfg.yaml ...]               # ad-hoc list; env SEEDS="0 1 2"
#   env GPUS="0 1"
#
# Usually you don't call this directly: use resume.sh (start/continue in the background), pause.sh, status.sh.
# Safe to re-run at any time: finished seeds (results.json) are skipped and started seeds continue from
# their ckpt.pth. A job that exits with code 75 was paused: its GPU worker stops taking new jobs.
set -u
FLIP="$(cd "$(dirname "$0")/../.." && pwd)"
PY="$FLIP/../.venv/bin/python"
cd "$FLIP"
mkdir -p runs/logs runs/queues
Q=runs/queues

exec 9>"$Q/runner.lock"
if ! flock -n 9; then echo "A queue runner is already active. See: bash custom/scripts/status.sh"; exit 1; fi
rm -f "$Q/STOP"
ts() { date '+%F %T'; }

# persistent per-machine settings (survive reboots): GPUS="0 1", MAX_TEMP_<gpu>=75 (thermal cap, degC)
[ -f "$Q/settings.sh" ] && source "$Q/settings.sh"
SEEDS=${SEEDS:-"0 1 2"}
GPUS=(${GPUS:-0 1})
CONFIGS=()
if [ $# -ge 1 ] && [[ "$1" == *.txt ]]; then
  QFILE="$1"
  echo "$QFILE" > "$Q/active"
  s=$(grep -E '^seeds:' "$QFILE" | head -1 | sed 's/^seeds://')
  [ -n "${s// /}" ] && SEEDS=$s
  mapfile -t CONFIGS < <(grep -vE '^\s*(#|seeds:|$)' "$QFILE")
else
  CONFIGS=("$@")
  [ ${#CONFIGS[@]} -eq 0 ] && CONFIGS=(custom/configs/lodo_{C,M,O,L,S}_fp16.yaml custom/configs/production_fp16.yaml)
fi

bash custom/scripts/mlflow_server.sh || exit 1

# build the job list (one MLflow parent run per config, created up-front so seeds can't race)
JOBS=()
for cfg in "${CONFIGS[@]}"; do
  name=$(grep '^name:' "$cfg" | awk '{print $2}')
  proto=$(grep '^protocol:' "$cfg" | awk '{print $2}')
  parent=$("$PY" -m custom.tracking parent --config "$cfg" 2>/dev/null | tail -1)
  for s in $SEEDS; do
    [ -f "runs/$proto/$name/seed$s/results.json" ] && continue
    JOBS+=("$cfg|$s|$parent|$name|$proto")
  done
done
echo "$(ts) ${#JOBS[@]} jobs to run on GPUs ${GPUS[*]} (queue: ${QFILE:-ad-hoc})"
[ ${#JOBS[@]} -eq 0 ] && { echo "$(ts) nothing to do"; exit 0; }

JOBFILE="$Q/.jobs.$$"; printf "%s\n" "${JOBS[@]}" > "$JOBFILE"; LOCK="$JOBFILE.lock"
worker() {
  local gpu=$1
  while [ ! -f "$Q/STOP" ]; do
    job=$(flock "$LOCK" bash -c "head -1 '$JOBFILE'; sed -i '1d' '$JOBFILE'")
    [ -z "$job" ] && break
    IFS='|' read -r cfg seed parent name proto <<< "$job"
    log="runs/logs/${name}_seed${seed}.log"
    out="runs/$proto/$name/seed$seed"
    if [ -f "$out/ckpt.pth" ]; then echo "$(ts) [gpu$gpu] resume $name seed$seed -> $log"
    else echo "$(ts) [gpu$gpu] start  $name seed$seed -> $log"; fi
    maxt_var="MAX_TEMP_$gpu"
    CUDA_VISIBLE_DEVICES=$gpu FAS_MAX_TEMP="${!maxt_var:-}" "$PY" -m custom.train --config "$cfg" --seed "$seed" --parent_run_id "$parent" >> "$log" 2>&1
    rc=$?
    case $rc in
      0)  echo "$(ts) [gpu$gpu] done   $name seed$seed" ;;
      75) it=$("$PY" -c "import json;print(json.load(open('$out/progress.json')).get('iter','?'))" 2>/dev/null)
          echo "$(ts) [gpu$gpu] PAUSED $name seed$seed @ iter $it"
          touch "$Q/STOP"; break ;;
      *)  echo "$(ts) [gpu$gpu] FAIL   $name seed$seed (exit $rc, see $log)" ;;
    esac
  done
}
for g in "${GPUS[@]}"; do worker "$g" & done
wait
rm -f "$JOBFILE" "$LOCK"
if [ -f "$Q/STOP" ]; then
  echo "$(ts) queue paused. Continue with: bash custom/scripts/resume.sh"
else
  echo "$(ts) queue finished"
  "$PY" -m custom.report > /dev/null && echo "$(ts) results/summary_best.md updated"
fi
