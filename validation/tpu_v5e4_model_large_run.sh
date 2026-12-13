#!/bin/bash
set -euo pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
cp /tmp/tpu_v5e4_model_large.py "$ROOT/work/validation/tpu_v5e4_model_large.py"
cd "$ROOT/work"
sha256sum validation/tpu_v5e4_model_large.py validation/tpu_v5e4_model_depth.py \
  src/tpu_beam_search/beam_model_depth.py src/tpu_beam_search/stream1_cutlass_bf16.py \
  > "$RESULTS/model-large-v1-sources.sha256"
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1
set +e
timeout --signal=TERM --kill-after=20s 15m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_model_large.py --publication --output "$RESULTS/model-large-v1.json" \
  > "$RESULTS/model-large-v1.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$RESULTS/model-large-v1.exit"
exit "$rc"
