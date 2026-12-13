#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
WORK="$ROOT/work"
RESULTS="$ROOT/results"
echo preparing > "$RESULTS/histogram-depth-benchmark-stage"
test "$(cat "$RESULTS/histogram-scatter-probe.exit")" = 0 || exit 10
"$ROOT/tpu-beam-venv/bin/python" -c \
  "import json; assert json.load(open('$RESULTS/histogram-scatter-probe.json'))['status'] == 'passed'" || exit 11
printf '%s  %s\n' \
  390b7668ae1cf1723a09bd55fbce026c4b2d4dc482f66ec30b3abb2c0ff68d5a /tmp/tpu_v5e4_histogram_depth_benchmark.py \
  | sha256sum -c > "$RESULTS/histogram-depth-benchmark-source-check.log" || exit 13
cp /tmp/tpu_v5e4_histogram_depth_benchmark.py "$WORK/validation/tpu_v5e4_histogram_depth_benchmark.py" || exit 14
cd "$WORK" || exit 15
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
echo running > "$RESULTS/histogram-depth-benchmark-stage"
start=$(date -u +%s)
timeout --signal=TERM --kill-after=15s 13m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_histogram_depth_benchmark.py > "$RESULTS/histogram-depth-benchmark.log" 2>&1
rc=$?
echo "$rc" > "$RESULTS/histogram-depth-benchmark.exit"
echo "$(( $(date -u +%s) - start ))" > "$RESULTS/histogram-depth-benchmark-wall-seconds"
if [ "$rc" -eq 0 ]; then echo complete > "$RESULTS/histogram-depth-benchmark-stage"; else echo failed > "$RESULTS/histogram-depth-benchmark-stage"; fi
exit "$rc"
