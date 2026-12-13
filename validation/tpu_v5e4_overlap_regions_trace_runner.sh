#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/overlap-regions-trace-work"
echo preparing > "$RESULTS/overlap-regions-trace-stage"
test "$(cat "$RESULTS/integrated-overlap-stage")" = complete || exit 10
test ! -e "$WORK" || exit 11
mkdir "$WORK" || exit 12
cp -a "$ROOT/integrated-overlap-work/." "$WORK/" || exit 13
tar xzf "$ROOT/overlap-regions-trace-input.tar.gz" -C "$WORK" || exit 14
cd "$WORK" || exit 15
sha256sum -c OVERLAP-REGIONS-TRACE-SHA256SUMS > "$RESULTS/overlap-regions-trace-source-check.log" || exit 16
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
export LIBTPU_INIT_ARGS="--xla_enable_custom_call_region_trace=true --xla_xprof_register_llo_debug_info=true"
echo running > "$RESULTS/overlap-regions-trace-stage"
start=$(date -u +%s)
timeout --signal=TERM --kill-after=15s 15m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_overlap_regions_trace.py > "$RESULTS/overlap-regions-trace.log" 2>&1
rc=$?
echo "$rc" > "$RESULTS/overlap-regions-trace.exit"
echo "$(( $(date -u +%s) - start ))" > "$RESULTS/overlap-regions-trace-wall-seconds"
if [ "$rc" -eq 0 ]; then echo complete > "$RESULTS/overlap-regions-trace-stage"; else echo failed > "$RESULTS/overlap-regions-trace-stage"; fi
exit "$rc"
