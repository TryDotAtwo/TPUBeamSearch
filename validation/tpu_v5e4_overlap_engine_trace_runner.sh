#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/overlap-engine-trace-work"
echo preparing > "$RESULTS/overlap-engine-trace-stage"
test "$(cat "$RESULTS/integrated-overlap-stage")" = complete || exit 10
test ! -e "$WORK" || exit 11
mkdir "$WORK" || exit 12
cp -a "$ROOT/integrated-overlap-work/." "$WORK/" || exit 13
tar xzf "$ROOT/overlap-engine-trace-input.tar.gz" -C "$WORK" || exit 14
cd "$WORK" || exit 15
sha256sum -c OVERLAP-ENGINE-TRACE-SHA256SUMS > "$RESULTS/overlap-engine-trace-source-check.log" || exit 16
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
echo running > "$RESULTS/overlap-engine-trace-stage"
start=$(date -u +%s)
timeout --signal=TERM --kill-after=15s 15m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_overlap_engine_trace.py > "$RESULTS/overlap-engine-trace.log" 2>&1
rc=$?
echo "$rc" > "$RESULTS/overlap-engine-trace.exit"
echo "$(( $(date -u +%s) - start ))" > "$RESULTS/overlap-engine-trace-wall-seconds"
if [ "$rc" -eq 0 ]; then echo complete > "$RESULTS/overlap-engine-trace-stage"; else echo failed > "$RESULTS/overlap-engine-trace-stage"; fi
exit "$rc"
