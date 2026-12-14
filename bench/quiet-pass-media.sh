#!/bin/bash
# Media quiet pass (issues #13, #14, #15, #26): the timing rows that block the grid-media and homogeneous-media defaults.
# Hard wall-clock budget: BUDGET seconds (default 3300 = 55 min). Before each page run the script adds that run's
# estimate to the elapsed time and skips the run (logged SKIPPED) if it would pass the budget, so the machine is free
# again within the hour even if a run is slower than expected. Rows run in order of value: cap, D38, #14, #13.
#
#   bash bench/quiet-pass-media.sh            # pre-flight (load, GPU lock, foreign Chrome GPU), then the pass
#   FORCE=1 bash bench/quiet-pass-media.sh    # skip the pre-flight refusal (the load is still recorded)
#   SMOKE=1 bash bench/quiet-pass-media.sh    # 2 seeds, tiny spp, no lock: checks every case name in ~5 min, no timings
#
# Output: bench/results/quiet-pass/<stamp>-media/{pass.log,<row>.json}. Analysis and the report are the agent's job
# afterwards (docs/internal/QUIET-PASS.md "What the session does", step 6).
cd "$(dirname "$0")/.." || exit 1
STAMP=$(date +%Y%m%d-%H%M)
OUT="bench/results/quiet-pass/${STAMP}-media"
[ "${SMOKE:-0}" = 1 ] && OUT="bench/results/quiet-pass/${STAMP}-media-smoke"
mkdir -p "$OUT"
LOG="$OUT/pass.log"
BUDGET=${BUDGET:-3300}
T0=$(date +%s)
note() { echo "[$(date +%H:%M:%S) +$(( $(date +%s) - T0 ))s] $*" | tee -a "$LOG"; }
gpu_procs() { ps -axo command | grep -E '(Google Chrome|Chromium|Microsoft Edge).*--type=gpu-process' | grep -v grep | wc -l | tr -d ' '; }

note "media quiet pass, budget ${BUDGET}s, load $(sysctl -n vm.loadavg), foreign Chrome GPU processes $(gpu_procs)"
if [ "${SMOKE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ]; then
  load1=$(sysctl -n vm.loadavg | awk '{print $2}')
  owner=$(cat /tmp/rt-gpu.lock/owner 2>/dev/null)
  if awk "BEGIN{exit !($load1 > 4)}" || [ "$(gpu_procs)" != 0 ] || [ -n "$owner" ]; then
    note "NOT QUIET: load1 $load1, Chrome GPU processes $(gpu_procs), GPU lock '${owner:-free}'. Close apps / wait, or FORCE=1."
    ps -Ao pcpu,command -r | head -6 | cut -c1-150 | tee -a "$LOG"
    exit 2
  fi
fi

# page <tag> <estimate seconds> <page args...>
page() {
  local tag="$1" est="$2"; shift 2
  local now=$(( $(date +%s) - T0 ))
  if [ "${SMOKE:-0}" != 1 ] && [ $(( now + est )) -gt "$BUDGET" ]; then note "SKIPPED $tag (estimate ${est}s, elapsed ${now}s)"; return; fi
  local args=("$@")
  local extra=(--load-wait 0)
  if [ "${SMOKE:-0}" = 1 ]; then
    # tiny: 2 seeds, spp 4, pairs kept; no lock, no timings
    args=("${args[@]/seeds=*/seeds=2}"); args=("${args[@]/spp=*/spp=4}"); extra+=(--no-lock)
  fi
  note "page $tag (est ${est}s) load $(sysctl -n vm.loadavg): ${args[*]}"
  node bench/runner/run.ts --page vol-forced-grid-check --no-csv --timeout 600000 "${extra[@]}" --json "$PWD/$OUT/$tag.json" --args "${args[@]}" >> "$LOG" 2>&1 \
    && note "done $tag" || note "FAILED $tag"
}

# 1. D38 / #15: preview scatter cap 256 vs 1024 on the albedo-1 tau-200 sphere (time ratio; bias is already known).
S=vol-cl-sph-g80-a100-t200
page cap 180 cases=$S:cap256,$S:cap1024 seeds=8 spp=128 pairs=0-1

# 2. D38 / #26: library default (forced + equiangular) vs plain on homogeneous media, equal time
#    (both unbiased: `_eqtime_var` = variance ratio x time ratio; < 1 means the default wins).
for S in vol-cornell-fog vol-cornell-smoke vol-milk-sphere vol-lamp-fog vol-thin-fog-sun; do
  page "d38-$S" 120 cases=$S:plain,$S:default seeds=12 spp=256 pairs=0-1
done

# 3. #14 roulette at equal time (brick-nr vs brick, brick listed twice as the control pair) and #13 on the real grids
#    (plain = global majorant vs brick-nr). spp keeps each render >= ~1 s (2026-11-24 ms/spp: cloud256 10, bunny 2.2, smoke 0.94).
page r14-cloud256 420 cases=vol-cl-cloud256:plain,vol-cl-cloud256:brick-nr,vol-cl-cloud256:brick,vol-cl-cloud256:brick seeds=24 spp=128 pairs=0-1,1-2,2-3
page r14-bunny 300 cases=vol-vdb-bunny-cloud:plain,vol-vdb-bunny-cloud:brick-nr,vol-vdb-bunny-cloud:brick,vol-vdb-bunny-cloud:brick seeds=24 spp=512 pairs=0-1,1-2,2-3
page r14-smoke 300 cases=vol-vdb-smoke:plain,vol-vdb-smoke:brick-nr,vol-vdb-smoke:brick,vol-vdb-smoke:brick seeds=24 spp=1024 pairs=0-1,1-2,2-3

# 4. #13 size sweep: global vs brick on the same cloud at 4 sizes, thin (x1) and thick (x16). Which `auto` rule
#    (bricks / cost) would have picked right comes from `node bench/volume-majorant-proxy.ts` (counters, no GPU).
#    Thick and large first: they are the rows the rules disagree on.
for spec in 256x16:256 256x1:256 128x16:512 128x1:512 64x16:1024 64x1:1024 32x16:2048 32x1:2048; do
  sz=${spec%%:*}; spp=${spec##*:}; S=vol-grid-cloud@$sz
  page "m13-$sz" 240 cases=$S:plain,$S:brick-nr seeds=8 spp=$spp pairs=0-1
done

note "end, load $(sysctl -n vm.loadavg), results in $OUT"
