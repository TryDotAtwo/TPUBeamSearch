#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/s4-parallel-work"
echo preparing > "$RESULTS/s4-parallel-stage"
test "$(cat "$RESULTS/split-local-perf-stage")" = complete || exit 10
test ! -e "$WORK" || exit 11
mkdir "$WORK" || exit 12
cp -a "$ROOT/split-local-perf-work/." "$WORK/" || exit 13
tar xzf "$ROOT/s4-parallel-input.tar.gz" -C "$WORK" || exit 14
cd "$WORK" || exit 15
sha256sum -c S4-PARALLEL-SHA256SUMS > "$RESULTS/s4-parallel-source-check.log" || exit 16
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
echo s4-parallel > "$RESULTS/s4-parallel-stage"
start=$(date -u +%s)
timeout --signal=TERM --kill-after=15s 20m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_s4_parallel.py "$RESULTS/s4-parallel.json" > "$RESULTS/s4-parallel.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$RESULTS/s4-parallel.exit"
printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/s4-parallel-wall-seconds"
echo complete > "$RESULTS/s4-parallel-stage"
