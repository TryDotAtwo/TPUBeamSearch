#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
WORK="$ROOT/work"
RESULTS="$ROOT/results"
echo preparing > "$RESULTS/histogram-scatter-probe-stage"
printf '%s  %s\n' \
  c72f21d605017d3625e428a5716005acd5aeed22cde991498b5bc87ed0a83380 /tmp/beam_s4_histogram_scatter_experimental.py \
  fc453b8f50de5f2b703ea48b8c91184ce32cbb7cd5e6eb9c6ccff8fbc6660450 /tmp/tpu_v5e4_histogram_scatter_probe.py \
  | sha256sum -c > "$RESULTS/histogram-scatter-probe-source-check.log" || exit 13
cp /tmp/beam_s4_histogram_scatter_experimental.py "$WORK/src/tpu_beam_search/beam_s4_histogram_scatter_experimental.py" || exit 14
cp /tmp/tpu_v5e4_histogram_scatter_probe.py "$WORK/validation/tpu_v5e4_histogram_scatter_probe.py" || exit 15
cd "$WORK" || exit 16
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
echo running > "$RESULTS/histogram-scatter-probe-stage"
start=$(date -u +%s)
timeout --signal=TERM --kill-after=15s 12m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_histogram_scatter_probe.py > "$RESULTS/histogram-scatter-probe.log" 2>&1
rc=$?
echo "$rc" > "$RESULTS/histogram-scatter-probe.exit"
echo "$(( $(date -u +%s) - start ))" > "$RESULTS/histogram-scatter-probe-wall-seconds"
if [ "$rc" -eq 0 ]; then echo complete > "$RESULTS/histogram-scatter-probe-stage"; else echo failed > "$RESULTS/histogram-scatter-probe-stage"; fi
exit "$rc"
