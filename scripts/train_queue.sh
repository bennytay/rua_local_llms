#!/usr/bin/env bash
# Run several sweep configs back to back on one box, then stop the pod so it stops billing.
#
#   bash scripts/train_queue.sh configs/lfm2.5-1.2b.yaml configs/qwen3.5-0.8b.yaml configs/functiongemma-270m.yaml
#   STAGES=setup,data,preflight,sft,push bash scripts/train_queue.sh configs/*.yaml     # SFT only
#   nohup bash scripts/train_queue.sh configs/A.yaml configs/B.yaml > /workspace/queue.log 2>&1 &
#
# Each config runs through scripts/train_h100.sh with the same environment (STAGES, RUA_SET,
# HF_TOKEN, ...). Setup runs once: later runs drop the setup stage. A failed run does not stop the
# queue. Per-run logs go to $WORK/queue/<run_id>.log and a summary to $WORK/queue/summary.txt.
#
# MAX_MINUTES=<n> stops the pod after n minutes even if the queue is still going (spend guard).
# Without a network volume a stop wipes the container disk: set it well above the expected run time.
# AUTO_STOP (default "stop") says what happens to the pod when the queue ends, whatever the outcome:
#   stop       stop the pod: the GPU is released, the volume is kept (and billed at the storage rate)
#   terminate  delete the pod and its volume, but only if every run succeeded and was pushed;
#              otherwise it stops instead, so nothing unpushed is lost
#   none       leave the pod running
# Stopping needs a RunPod pod (RUNPOD_POD_ID is set there) with runpodctl; elsewhere it is skipped.
set -uo pipefail

[[ $# -ge 1 ]] || { echo "usage: bash scripts/train_queue.sh configs/<run>.yaml [more configs]" >&2; exit 2; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK=${WORK:-/workspace/rua}
STAGES=${STAGES:-setup,data,preflight,sft,grpo,merge,push}
AUTO_STOP=${AUTO_STOP:-stop}
DRY_RUN=${DRY_RUN:-0}
QDIR="$WORK/queue"
mkdir -p "$QDIR" 2>/dev/null || QDIR=$(mktemp -d)
SUMMARY="$QDIR/summary.txt"
: > "$SUMMARY"

# MAX_MINUTES is a spend guard: a hung or crawling queue stops the pod instead of billing all night.
if [[ -n "${MAX_MINUTES:-}" ]]; then
  if [[ "$DRY_RUN" == 1 ]]; then
    echo "+ watchdog: stop pod ${RUNPOD_POD_ID:-<RUNPOD_POD_ID>} after $MAX_MINUTES min"
  elif [[ -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null; then
    ( sleep $(( MAX_MINUTES * 60 )); echo "MAX_MINUTES=$MAX_MINUTES reached: stopping the pod" >> "$QDIR/summary.txt"; sync
      runpodctl pod stop "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID" ) &
    WATCHDOG=$!
    trap 'kill "$WATCHDOG" 2>/dev/null || true' EXIT
  else
    echo "MAX_MINUTES ignored: not on a RunPod pod with runpodctl" >&2
  fi
fi

failed=0
pushed_all=1
stages=$STAGES
for cfg in "$@"; do
  name=$(basename "$cfg" .yaml)
  t0=$(date +%s)
  echo "== queue: $name  stages: $stages  ($(date -u +%H:%M:%SZ))"
  STAGES=$stages bash "$REPO/scripts/train_h100.sh" "$cfg" > "$QDIR/$name.log" 2>&1
  rc=$?
  mins=$(( ($(date +%s) - t0) / 60 ))
  if [[ $rc -eq 0 ]]; then
    echo "ok      $name  ${mins} min" | tee -a "$SUMMARY"
    stages=$(sed -E 's/(^|,)setup(,|$)/\1/; s/,$//' <<<"$stages")   # the venv exists now
  else
    echo "FAILED  $name  ${mins} min  exit $rc  (tail: $(tail -n 1 "$QDIR/$name.log" | cut -c1-160))" | tee -a "$SUMMARY"
    failed=$((failed + 1))
  fi
  grep -q "^pushed: " "$QDIR/$name.log" || pushed_all=0
done
echo "== queue done: $(( $# - failed ))/$# ok; summary at $SUMMARY"

action=$AUTO_STOP
if [[ "$action" == terminate && ( $failed -gt 0 || $pushed_all -eq 0 ) ]]; then
  echo "not terminating: a run failed or was not pushed; stopping instead so the volume keeps the results"
  action=stop
fi
case "$action" in
  none) ;;
  stop | terminate)
    if [[ "$DRY_RUN" == 1 ]]; then
      echo "+ $action pod ${RUNPOD_POD_ID:-<RUNPOD_POD_ID>}"
    elif [[ -z "${RUNPOD_POD_ID:-}" ]] || ! command -v runpodctl >/dev/null; then
      echo "AUTO_STOP=$action skipped: not on a RunPod pod with runpodctl. Stop the box by hand." >&2
    else
      sync
      verb=stop; [[ "$action" == terminate ]] && verb=delete
      # runpodctl 2.x is "pod <verb> <id>"; older releases are "<verb> pod <id>" (remove, not delete).
      runpodctl pod "$verb" "$RUNPOD_POD_ID" \
        || runpodctl "${verb/delete/remove}" pod "$RUNPOD_POD_ID" \
        || echo "could not $action the pod: stop it by hand, it is still billing" >&2
    fi ;;
  *) echo "unknown AUTO_STOP=$AUTO_STOP (stop, terminate or none)" >&2 ;;
esac
[[ $failed -eq 0 ]]
