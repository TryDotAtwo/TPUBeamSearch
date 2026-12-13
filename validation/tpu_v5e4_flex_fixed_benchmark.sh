#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
cd "$ROOT/work" || exit 1
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$ROOT/work/src:$ROOT/work"
timeout --signal=TERM --kill-after=15s 25m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_flex_fixed_benchmark.py > "$ROOT/results/fixed-benchmark.log" 2>&1
rc=$?
echo "$rc" > "$ROOT/results/fixed-benchmark.exit"
exit "$rc"
