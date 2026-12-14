#!/usr/bin/env bash
# LIBERO + LIBERO-PRO Position eval on a small-RAM machine (written for the 14 GB RTX 5070 laptop).
#
# Why not plain `eval_all.py --tasks libero_spatial,libero_object --concurrency 8`:
# one process keeps every built robosuite env in a per-task pool and never frees it (about 1.3 GB
# per env), so memory grows with tasks x concurrency until the kernel OOM-kills it.
#
# What this does instead, with identical episodes (same tasks, seeds, greedy decoding):
#   - serves each model once with vLLM (from .venv) and reuses it for both LIBERO runs
#   - runs ONE eval_all.py process PER TASK against that server (--base-url), so all env memory is
#     returned when the task ends; PROCS task-processes at a time, CONC episodes each
#   - every task-process is in its own cgroup with a hard memory cap (only it dies, and the next
#     pass resumes it), and nothing new starts unless MIN_FREE_MB of RAM is available
#   - glibc malloc is limited to one arena, which cuts RSS per extra env from ~1.3 GB to ~0.5 GB
# Shards land in results/_shards/<task>/<run-id>/<label>.jsonl and are merged per model into
# results/<run-id>/<label>.jsonl. Re-running resumes: finished episodes are skipped.
#
#   bash scripts/run_libero_sharded.sh MODEL [MODEL ...]      # HF ids or local checkpoint dirs
set -u
cd "$(dirname "$0")/.."
ROOT=$PWD
PROCS=${PROCS:-2}; CONC=${CONC:-4}; SEEDS=${SEEDS:-50}
CAP=${CAP:-3600M}; MIN_FREE_MB=${MIN_FREE_MB:-4200}; PORT=${PORT:-8123}
# 8192 is too short for LIBERO: prompts grow ~420 tokens per action, so an episode that uses 18+ of its
# 20 actions overflows (seen at 8,183 prompt tokens) and ends with a 400. 12288 covers all 20 actions.
MAXLEN=${MAXLEN:-12288}
PY_SIM=${PY_SIM:-$ROOT/.venv-libero/bin/python}; VLLM=${VLLM:-$ROOT/.venv/bin/vllm}
STD_RUN=sft_libero_50; PRO_RUN=sft_libero_pro_pos_50
log() { echo "[$(date +%H:%M:%S)] $*"; }

jobs_list() {  # "run_id task" lines
  for i in $(seq 0 9); do echo "$STD_RUN libero_spatial_$i"; done
  for i in $(seq 0 9); do echo "$STD_RUN libero_object_$i"; done
  for i in $(seq 0 9); do echo "$PRO_RUN libero_pro_pos_spatial_$i"; done
  for i in $(seq 0 9); do echo "$PRO_RUN libero_pro_pos_object_$i"; done
}
count() { [ -f "$1" ] && wc -l < "$1" || echo 0; }

run_task() {  # model label run_id task
  local model=$1 label=$2 rid=$3 task=$4 out=$ROOT/results/_shards/$4
  [ "$(count "$out/$rid/$label.jsonl")" -ge "$SEEDS" ] && return 0
  while [ "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" -lt "$MIN_FREE_MB" ]; do sleep 5; done
  # CAP=0 (or no systemd user session, e.g. in a container): no cgroup cap, run the process directly.
  local wrap=(env MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=1000000)
  if [ "$CAP" != 0 ] && systemd-run --user --quiet --wait --collect true 2>/dev/null; then
    wrap=(systemd-run --user --quiet --wait --collect --pipe -p MemoryMax=$CAP -p MemorySwapMax=0 -p OOMScoreAdjust=900
          -E MALLOC_ARENA_MAX=1 -E MALLOC_TRIM_THRESHOLD_=1000000 -E HOME="$HOME" --working-directory="$ROOT")
  fi
  "${wrap[@]}" "$PY_SIM" scripts/eval_all.py --models "$model" --base-url "http://127.0.0.1:$PORT/v1" \
      --tasks "$task" --seeds "$SEEDS" --concurrency "$CONC" --run-id "$rid" --out "$out" \
    > "$ROOT/logs/libero_shards/$label.$task.log" 2>&1
  local rc=$? n; n=$(count "$out/$rid/$label.jsonl")
  log "$label $task rc=$rc episodes=$n/$SEEDS ok=$(grep -c '"success": true' "$out/$rid/$label.jsonl" 2>/dev/null)"
}
export -f run_task count log; export ROOT SEEDS CONC CAP MIN_FREE_MB PORT PY_SIM

mkdir -p logs/libero_shards results/$STD_RUN results/$PRO_RUN
for model in "$@"; do
  label=$(basename "$model")
  missing=$(jobs_list | while read -r rid task; do [ "$(count results/_shards/$task/$rid/$label.jsonl)" -ge "$SEEDS" ] || echo x; done | wc -l)
  if [ "$missing" -gt 0 ]; then
    log "== $label: $missing tasks to run; starting vLLM"
    setsid "$VLLM" serve "$model" --port $PORT --max-model-len $MAXLEN --gpu-memory-utilization ${GPU_MEM:-0.85} \
      --served-model-name "$model" --attention-backend TRITON_ATTN --language-model-only \
      > results/$STD_RUN/$label.vllm.log 2>&1 &
    vpid=$!
    for _ in $(seq 180); do curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null && break; kill -0 $vpid 2>/dev/null || break; sleep 5; done
    if ! curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; then log "!! $label: vLLM did not come up, skipping"; kill -- -$vpid 2>/dev/null; continue; fi
    log "$label: vLLM ready"
    for pass in 1 2 3; do
      jobs_list | xargs -P "$PROCS" -L 1 bash -c 'run_task "$0" "$1" "$2" "$3"' "$model" "$label"
      left=$(jobs_list | while read -r rid task; do [ "$(count results/_shards/$task/$rid/$label.jsonl)" -ge "$SEEDS" ] || echo x; done | wc -l)
      [ "$left" -eq 0 ] && break
      log "$label: pass $pass left $left tasks incomplete"
    done
    kill -- -$vpid 2>/dev/null; sleep 8
  fi
  for rid in $STD_RUN $PRO_RUN; do
    jobs_list | awk -v r=$rid '$1==r{print $2}' | while read -r task; do cat results/_shards/$task/$rid/$label.jsonl 2>/dev/null; done > results/$rid/$label.jsonl
    log "$label $rid merged: $(count results/$rid/$label.jsonl) episodes, $(grep -c '"success": true' results/$rid/$label.jsonl) successes"
  done
done
log "ALL_DONE"
