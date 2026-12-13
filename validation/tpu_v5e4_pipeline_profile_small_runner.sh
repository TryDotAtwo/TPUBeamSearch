#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/work"
cp /tmp/tpu_v5e4_pipeline_profile_small.py "$WORK/validation/tpu_v5e4_pipeline_profile_small.py" || exit 10
cd "$WORK" || exit 11
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK"
echo profiling > "$RESULTS/pipeline-profile-small-stage"
timeout --signal=TERM --kill-after=15s 15m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_pipeline_profile_small.py > "$RESULTS/pipeline-profile-small.log" 2>&1
rc=$?
if [ "$rc" -eq 0 ]; then
  tar -C "$ROOT" -czf "$RESULTS/pipeline-profile-small.tar.gz.tmp" fixed-depth-profile-small-d3845e29 || exit 12
  mv "$RESULTS/pipeline-profile-small.tar.gz.tmp" "$RESULTS/pipeline-profile-small.tar.gz" || exit 13
  echo complete > "$RESULTS/pipeline-profile-small-stage"
fi
echo "$rc" > "$RESULTS/pipeline-profile-small.exit"
exit "$rc"
