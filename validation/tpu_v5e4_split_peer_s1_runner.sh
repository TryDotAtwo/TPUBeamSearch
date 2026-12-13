#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/split-peer-s1-work"
echo preparing > "$RESULTS/split-peer-s1-stage"
test "$(cat "$RESULTS/integrated-overlap-stage")" = complete || exit 10
test ! -e "$WORK" || exit 11
mkdir "$WORK" || exit 12
cp -a "$ROOT/integrated-overlap-work/." "$WORK/" || exit 13
tar xzf "$ROOT/split-peer-s1-input.tar.gz" -C "$WORK" || exit 14
cd "$WORK" || exit 15
sha256sum -c SPLIT-PEER-S1-SHA256SUMS > "$RESULTS/split-peer-s1-source-check.log" || exit 16
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
export LIBTPU_INIT_ARGS="--xla_enable_custom_call_region_trace=true --xla_xprof_register_llo_debug_info=true"
echo running > "$RESULTS/split-peer-s1-stage"
start=$(date -u +%s)
timeout --signal=TERM --kill-after=15s 8m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_split_peer_s1_probe.py > "$RESULTS/split-peer-s1.log" 2>&1
rc=$?
echo "$rc" > "$RESULTS/split-peer-s1.exit"
echo "$(( $(date -u +%s) - start ))" > "$RESULTS/split-peer-s1-wall-seconds"
if [ "$rc" -eq 0 ]; then echo complete > "$RESULTS/split-peer-s1-stage"; else echo failed > "$RESULTS/split-peer-s1-stage"; fi
exit "$rc"
