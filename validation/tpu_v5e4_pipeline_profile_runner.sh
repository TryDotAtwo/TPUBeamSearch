#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/work"
cp /tmp/tpu_v5e4_pipeline_profile.py "$WORK/validation/tpu_v5e4_pipeline_profile.py" || exit 10
cd "$WORK" || exit 11
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK"
echo profiling > "$RESULTS/pipeline-profile-stage"
timeout --signal=TERM --kill-after=15s 15m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_pipeline_profile.py > "$RESULTS/pipeline-profile.log" 2>&1
rc=$?
if [ "$rc" -eq 0 ]; then
  tar -C "$ROOT" -czf "$RESULTS/pipeline-profile.tar.gz.tmp" fixed-depth-profile-d3845e29 || exit 12
  mv "$RESULTS/pipeline-profile.tar.gz.tmp" "$RESULTS/pipeline-profile.tar.gz" || exit 13
  echo complete > "$RESULTS/pipeline-profile-stage"
fi
echo "$rc" > "$RESULTS/pipeline-profile.exit"
exit "$rc"
