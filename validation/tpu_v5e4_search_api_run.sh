#!/bin/bash
set -euo pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
cp /tmp/beam_search_api.py "$ROOT/work/src/tpu_beam_search/beam_search_api.py"
cp /tmp/tpu_v5e4_search_api.py "$ROOT/work/validation/tpu_v5e4_search_api.py"
cd "$ROOT/work"
sha256sum src/tpu_beam_search/beam_search_api.py validation/tpu_v5e4_search_api.py \
  src/tpu_beam_search/beam_model_depth.py src/tpu_beam_search/stream1_cutlass_bf16.py \
  > "$RESULTS/search-api-v1-sources.sha256"
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1
set +e
timeout --signal=TERM --kill-after=20s 15m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_search_api.py --output "$RESULTS/search-api-v1.json" \
  > "$RESULTS/search-api-v1.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$RESULTS/search-api-v1.exit"
exit "$rc"
