#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/work"
echo waiting-for-pipeline-trained > "$RESULTS/pipeline-benchmark-stage"
for i in $(seq 1 180); do
  [ -f "$RESULTS/pipeline-trained.exit" ] && break
  sleep 10
done
if [ ! -f "$RESULTS/pipeline-trained.exit" ]; then exit 10; fi
if [ "$(cat "$RESULTS/pipeline-trained.exit")" != 0 ]; then exit 11; fi
sha256sum -c /tmp/tpu_v5e4_pipeline_benchmark.sha256 > "$RESULTS/pipeline-benchmark-source-check.log" || exit 12
cp /tmp/tpu_v5e4_pipeline_benchmark.py "$WORK/validation/tpu_v5e4_pipeline_benchmark.py" || exit 13
cd "$WORK" || exit 14
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK"
echo benchmark > "$RESULTS/pipeline-benchmark-stage"
timeout --signal=TERM --kill-after=15s 35m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_pipeline_benchmark.py > "$RESULTS/pipeline-benchmark.log" 2>&1
rc=$?
echo "$rc" > "$RESULTS/pipeline-benchmark.exit"
if [ "$rc" -eq 0 ]; then echo complete > "$RESULTS/pipeline-benchmark-stage"; fi
exit "$rc"
