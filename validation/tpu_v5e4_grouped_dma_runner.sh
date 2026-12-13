#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/grouped-dma-work"
echo waiting-for-parent-bounds > "$RESULTS/grouped-dma-stage"
while [ ! -f "$RESULTS/parent-bounds-stage" ] || [ "$(cat "$RESULTS/parent-bounds-stage")" != complete ]; do
  if [ -f "$RESULTS/parent-bounds-stage" ] && [ "$(cat "$RESULTS/parent-bounds-stage")" = failed ]; then
    echo blocked-by-parent-bounds > "$RESULTS/grouped-dma-stage"; exit 10
  fi
  sleep 15
done
echo preparing > "$RESULTS/grouped-dma-stage"
test ! -e "$WORK" || exit 11
mkdir "$WORK" || exit 12
cp -a "$ROOT/parent-bounds-work/." "$WORK/" || exit 13
tar xzf "$ROOT/grouped-dma-input.tar.gz" -C "$WORK" || exit 14
cd "$WORK" || exit 15
sha256sum -c GROUPED-DMA-SHA256SUMS > "$RESULTS/grouped-dma-source-check.log" || exit 16
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
PY="$ROOT/tpu-beam-venv/bin/python"
echo grouped-dma-probe > "$RESULTS/grouped-dma-stage"
start=$(date -u +%s)
timeout --signal=TERM --kill-after=15s 25m "$PY" -u validation/tpu_v5e4_grouped_final_dma_benchmark.py \
  "$RESULTS/grouped-dma-probe.json" > "$RESULTS/grouped-dma-probe.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$RESULTS/grouped-dma-probe.exit"
printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/grouped-dma-probe-wall-seconds"
if [ "$rc" != 0 ]; then echo failed > "$RESULTS/grouped-dma-stage"; exit 21; fi
echo complete > "$RESULTS/grouped-dma-stage"
