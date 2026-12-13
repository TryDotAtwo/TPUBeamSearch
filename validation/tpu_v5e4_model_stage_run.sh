#!/bin/bash
set -euo pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
cp "$ROOT/work/src/tpu_beam_search/beam_model_depth.py" "$RESULTS/model-depth-v3-source.py"
cp "$ROOT/work/validation/tpu_v5e4_model_depth.py" "$RESULTS/model-depth-v3-validator.py"
cp "$ROOT/work/src/tpu_beam_search/beam_final_publication.py" "$RESULTS/model-depth-v3-publication.py"
cp /tmp/beam_model_depth.py "$ROOT/work/src/tpu_beam_search/beam_model_depth.py"
cp /tmp/stream1_cutlass_bf16.py "$ROOT/work/src/tpu_beam_search/stream1_cutlass_bf16.py"
cp /tmp/tpu_v5e4_model_precision.py "$ROOT/work/validation/tpu_v5e4_model_precision.py"
cd "$ROOT/work"
sha256sum src/tpu_beam_search/beam_model_depth.py src/tpu_beam_search/stream1_cutlass_bf16.py \
  src/tpu_beam_search/beam_final_publication.py validation/tpu_v5e4_model_depth.py \
  validation/tpu_v5e4_model_precision.py > "$RESULTS/model-depth-v4-sources.sha256"
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1
set +e
timeout --signal=TERM --kill-after=20s 10m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_model_precision.py --output "$RESULTS/model-precision-v4.json" \
  > "$RESULTS/model-precision-v4.log" 2>&1
precision_rc=$?
printf '%s\n' "$precision_rc" > "$RESULTS/model-precision-v4.exit"
timeout --signal=TERM --kill-after=20s 15m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_model_depth.py --publication --output "$RESULTS/model-depth-v4.json" \
  > "$RESULTS/model-depth-v4.log" 2>&1
depth_rc=$?
printf '%s\n' "$depth_rc" > "$RESULTS/model-depth-v4.exit"
if [ "$precision_rc" -ne 0 ]; then exit "$precision_rc"; fi
exit "$depth_rc"
