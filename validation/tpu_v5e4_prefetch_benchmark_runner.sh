#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/work"
echo waiting-for-prefetch-trained > "$RESULTS/prefetch-benchmark-stage"
for i in $(seq 1 180); do
  [ -f "$RESULTS/prefetch-trained.exit" ] && break
  sleep 10
done
if [ ! -f "$RESULTS/prefetch-trained.exit" ]; then exit 10; fi
if [ "$(cat "$RESULTS/prefetch-trained.exit")" != 0 ]; then exit 11; fi
cd "$WORK" || exit 12
sha256sum -c /tmp/tpu_v5e4_prefetch_benchmark.sha256 > "$RESULTS/prefetch-benchmark-source-check.log" || exit 13
cp /tmp/tpu_v5e4_prefetch_benchmark.py "$WORK/validation/tpu_v5e4_prefetch_benchmark.py" || exit 14
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
echo benchmark > "$RESULTS/prefetch-benchmark-stage"
start=$(date -u +%s)
timeout --signal=TERM --kill-after=15s 30m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_prefetch_benchmark.py > "$RESULTS/prefetch-benchmark.log" 2>&1
rc=$?
echo "$rc" > "$RESULTS/prefetch-benchmark.exit"
echo "$(( $(date -u +%s) - start ))" > "$RESULTS/prefetch-benchmark-wall-seconds"
if [ "$rc" -eq 0 ]; then echo complete > "$RESULTS/prefetch-benchmark-stage"; fi
exit "$rc"
