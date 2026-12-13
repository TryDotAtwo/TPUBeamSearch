#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
cd "$ROOT/work" || exit 1
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$ROOT/work/src:$ROOT/work"
timeout --signal=TERM --kill-after=15s 15m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_flex_first_overflow.py > "$ROOT/results/first-overflow.log" 2>&1
rc=$?
echo "$rc" > "$ROOT/results/first-overflow.exit"
exit "$rc"
