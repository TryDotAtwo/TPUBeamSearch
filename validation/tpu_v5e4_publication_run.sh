#!/bin/bash
set -euo pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
# Preserve the exact sources of the failed v2 publication investigation.
cp "$ROOT/work/src/tpu_beam_search/beam_final_publication.py" "$RESULTS/model-depth-v2-publication.py"
cp "$ROOT/work/validation/tpu_v5e4_model_depth.py" "$RESULTS/model-depth-v2-validator.py"
cp /tmp/beam_final_publication.py "$ROOT/work/src/tpu_beam_search/beam_final_publication.py"
cp /tmp/tpu_v5e4_model_depth_publication.py "$ROOT/work/validation/tpu_v5e4_model_depth.py"
cd "$ROOT/work"
sha256sum src/tpu_beam_search/beam_model_depth.py src/tpu_beam_search/beam_final_publication.py \
  validation/tpu_v5e4_model_depth.py validation/tpu_v5e4_fixed_depth.py > "$RESULTS/model-depth-v3-sources.sha256"
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1
set +e
timeout --signal=TERM --kill-after=20s 25m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_model_depth.py --publication --output "$RESULTS/model-depth-v3.json" \
  > "$RESULTS/model-depth-v3.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$RESULTS/model-depth-v3.exit"
exit "$rc"
