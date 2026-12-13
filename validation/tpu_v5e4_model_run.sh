#!/bin/bash
set -euo pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
cp /tmp/beam_model_depth.py "$ROOT/work/src/tpu_beam_search/beam_model_depth.py"
cp /tmp/tpu_v5e4_model_depth.py "$ROOT/work/validation/tpu_v5e4_model_depth.py"
cp /tmp/tpu_v5e4_fixed_depth.py "$ROOT/work/validation/tpu_v5e4_fixed_depth.py"
cd "$ROOT/work"
sha256sum src/tpu_beam_search/beam_model_depth.py validation/tpu_v5e4_model_depth.py \
  validation/tpu_v5e4_fixed_depth.py > "$RESULTS/model-depth-v1-sources.sha256"
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1
set +e
timeout --signal=TERM --kill-after=20s 10m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_model_depth.py --model-only --output "$RESULTS/model-only-v1.json" \
  > "$RESULTS/model-only-v1.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$RESULTS/model-only-v1.exit"
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
timeout --signal=TERM --kill-after=20s 30m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_model_depth.py --output "$RESULTS/model-depth-v1.json" \
  > "$RESULTS/model-depth-v1.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$RESULTS/model-depth-v1.exit"
exit "$rc"
