#!/bin/bash
set -euo pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
cp /tmp/tpu_v5e4_fixed_depth_large.py "$ROOT/work/validation/tpu_v5e4_fixed_depth.py"
cd "$ROOT/work"
sha256sum validation/tpu_v5e4_fixed_depth.py > "$RESULTS/large-validator.sha256"
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1
set +e
timeout --signal=TERM --kill-after=20s 25m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_fixed_depth.py --parent-capacity=16384 --saturated-scores \
  --require-pressure --output "$RESULTS/fixed-depth-large.json" \
  > "$RESULTS/fixed-depth-large.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$RESULTS/fixed-depth-large.exit"
exit "$rc"
