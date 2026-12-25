#!/usr/bin/env bash
# Runs one command while holding BOTH GPU locks of this machine: ours (/tmp/rt-gpu.lock) and the gi project's bench locks, which our runner does not see.
#   bash bench/both-locks.sh "<label>" node bench/runner/run.ts --page trace-timing ...
# Order: ours first, then theirs with a bounded wait. Exit code 5 from bench-lock.ts means theirs was busy: release both and queue again.
# GI_BENCH_LOCK = <gi checkout>/tools/reference/bench-lock.ts; GPU_LOCK_SH = <Denoiser checkout>/tools/gpu-lock.sh. Call it once per step so other projects get their turn.
set -u
label=$1; shift
: "${GI_BENCH_LOCK:?set GI_BENCH_LOCK to <gi checkout>/tools/reference/bench-lock.ts}"
lock=${GPU_LOCK_SH:-$HOME/Developer/Denoiser/tools/gpu-lock.sh}
inner=$(mktemp -d)
trap 'rm -rf "$inner"' EXIT
rc=5
while [ "$rc" = 5 ]; do
  # The runner inside gets a private lock, or it would wait for the one held here.
  bash "$lock" "$label" env RT_GPU_LOCK="$inner/lock" RT_GPU_QUEUE="$inner/queue" node "$GI_BENCH_LOCK" run --timeout-minutes 1 --cpu-timed --what "$label" -- "$@"
  rc=$?
  [ "$rc" = 5 ] && sleep 4
done
exit "$rc"
