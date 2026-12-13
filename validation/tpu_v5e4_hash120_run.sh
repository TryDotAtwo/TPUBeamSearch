#!/bin/bash
set -euo pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
cp "$ROOT/work/src/tpu_beam_search/beam_stream2.py" "$RESULTS/beam-stream2-before-hash120.py"
cp /tmp/beam_stream2.py "$ROOT/work/src/tpu_beam_search/beam_stream2.py"
cp /tmp/tpu_v5e4_hash120.py "$ROOT/work/validation/tpu_v5e4_hash120.py"
cd "$ROOT/work"
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1
set +e
timeout --signal=TERM --kill-after=20s 8m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_hash120.py --output "$RESULTS/hash120-v1.json" \
  > "$RESULTS/hash120-v1.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$RESULTS/hash120-v1.exit"
exit "$rc"
