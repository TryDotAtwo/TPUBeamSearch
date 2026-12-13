#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/split-dma-mxu-work"
echo preparing > "$RESULTS/split-dma-mxu-stage"
test "$(cat "$RESULTS/integrated-overlap-stage")" = complete || exit 10
test ! -e "$WORK" || exit 11
mkdir "$WORK" || exit 12
cp -a "$ROOT/integrated-overlap-work/." "$WORK/" || exit 13
tar xzf "$ROOT/split-dma-mxu-input.tar.gz" -C "$WORK" || exit 14
cd "$WORK" || exit 15
sha256sum -c SPLIT-DMA-MXU-SHA256SUMS > "$RESULTS/split-dma-mxu-source-check.log" || exit 16
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
export LIBTPU_INIT_ARGS="--xla_enable_custom_call_region_trace=true --xla_xprof_register_llo_debug_info=true"
echo running > "$RESULTS/split-dma-mxu-stage"
start=$(date -u +%s)
timeout --signal=TERM --kill-after=15s 8m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_split_dma_mxu_probe.py --output "$RESULTS/split-dma-mxu.json" --profile-dir "$ROOT/split-dma-mxu-profiles" > "$RESULTS/split-dma-mxu.log" 2>&1
rc=$?
echo "$rc" > "$RESULTS/split-dma-mxu.exit"
echo "$(( $(date -u +%s) - start ))" > "$RESULTS/split-dma-mxu-wall-seconds"
if [ "$rc" -eq 0 ]; then echo complete > "$RESULTS/split-dma-mxu-stage"; else echo failed > "$RESULTS/split-dma-mxu-stage"; fi
exit "$rc"
