#!/usr/bin/env bash
# Supervise sharded full-trainval VGGT static-memory construction.
#
# Existing per-shard summaries make the build resumable: shards without a
# summary are (re)started with --resume until all shards complete, then the
# sidecars are merged and verified. Keep MAX_PARALLEL small because the
# container cgroup memory limit is about 21 GB.
set -u

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT" || exit 1

PY="${NAVSIM_PYTHON:-/root/navsim_venvs/navsim_v1/bin/python}"
ROOT="${STATIC_MEMORY_ROOT:-outputs/memory/trainval_3d_ssm_posterior}"
CONFIG="${STATIC_MEMORY_CONFIG:-configs/memory/build_3d.yaml}"
MEMORY="${STATIC_MEMORY_INDEX:-outputs/memory/trainval_3d_ssm_unified/memory_index.json}"
NUM_SHARDS="${STATIC_MEMORY_SHARDS:-4}"
MAX_PARALLEL="${STATIC_MEMORY_PARALLEL:-3}"
SEGMENT_FILE="$ROOT/sidecar/missing_segments.json"
mkdir -p "$ROOT/logs"

count_pipeline() {
  pgrep -fc "memwam.memory3d.pipeline" 2>/dev/null || true
}

shard_running() {
  pgrep -f "memwam.memory3d.pipeline.*--shard-index $1" >/dev/null 2>&1
}

run_shard() {
  local index="$1"
  nohup env OMP_NUM_THREADS=8 PYTHONPATH="$REPO_ROOT" "$PY" -m memwam.memory3d.pipeline \
    --config "$CONFIG" \
    --memory "$MEMORY" \
    --out-root "$ROOT" \
    --cache-dir "$ROOT/vggt_cache" \
    --segment-file "$SEGMENT_FILE" \
    --num-shards "$NUM_SHARDS" \
    --shard-index "$index" \
    --resume 1 \
    --device cuda \
    >> "$ROOT/logs/shard_${index}.log" 2>&1 &
  echo $! > "$ROOT/logs/shard_${index}.pid"
  echo "[$(date +%H:%M:%S)] started shard $index pid $!" >> "$ROOT/logs/supervisor.log"
}

echo "[$(date +%H:%M:%S)] supervisor started root=$ROOT shards=$NUM_SHARDS parallel=$MAX_PARALLEL" >> "$ROOT/logs/supervisor.log"

while true; do
  all_done=1
  for ((i = 0; i < NUM_SHARDS; i++)); do
    if [ ! -f "$ROOT/summary_shard_${i}.json" ]; then
      all_done=0
      break
    fi
  done
  if [ "$all_done" = "1" ]; then
    break
  fi
  active="$(count_pipeline)"
  if [ "${active:-0}" -lt "$MAX_PARALLEL" ]; then
    for ((i = 0; i < NUM_SHARDS; i++)); do
      if [ ! -f "$ROOT/summary_shard_${i}.json" ] && ! shard_running "$i"; then
        run_shard "$i"
        active=$((active + 1))
        if [ "$active" -ge "$MAX_PARALLEL" ]; then
          break
        fi
      fi
    done
  fi
  sleep 30
done

echo "[$(date +%H:%M:%S)] all shards complete; merging" >> "$ROOT/logs/supervisor.log"
env PYTHONPATH="$REPO_ROOT" "$PY" -m memwam.memory3d.merge merge \
  --out-root "$ROOT" --bands 4 --verify 1 >> "$ROOT/logs/merge.log" 2>&1
echo "done $(date +%H:%M:%S)" > "$ROOT/logs/supervisor_status.txt"
