#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/work"
echo waiting-for-benchmark > "$RESULTS/prefetch-profile-stage"
for i in $(seq 1 180); do
  [ -f "$RESULTS/prefetch-benchmark.exit" ] && break
  sleep 10
done
if [ ! -f "$RESULTS/prefetch-benchmark.exit" ]; then exit 10; fi
if [ "$(cat "$RESULTS/prefetch-benchmark.exit")" != 0 ]; then exit 11; fi
cd "$WORK" || exit 12
sha256sum -c /tmp/tpu_v5e4_prefetch_profile.sha256 > "$RESULTS/prefetch-profile-source-check.log" || exit 13
cp /tmp/tpu_v5e4_prefetch_profile.py "$WORK/validation/tpu_v5e4_prefetch_profile.py" || exit 14
cp /tmp/analyze_v5e4_prefetch_model_profile.py "$WORK/validation/analyze_v5e4_prefetch_model_profile.py" || exit 15
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
echo profiling > "$RESULTS/prefetch-profile-stage"
timeout --signal=TERM --kill-after=15s 25m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_prefetch_profile.py > "$RESULTS/prefetch-model-profile.log" 2>&1
rc=$?
echo "$rc" > "$RESULTS/prefetch-model-profile.exit"
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
echo archiving > "$RESULTS/prefetch-profile-stage"
for variant in serial prefetch; do
  tar -C "$ROOT" -czf "$RESULTS/prefetch-model-profile-$variant.tar.gz.tmp" \
    "prefetch-model-profile-$variant-d3845e29" || exit 16
  mv "$RESULTS/prefetch-model-profile-$variant.tar.gz.tmp" \
    "$RESULTS/prefetch-model-profile-$variant.tar.gz" || exit 17
done
timeout --signal=TERM --kill-after=15s 10m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/analyze_v5e4_prefetch_model_profile.py > "$RESULTS/prefetch-model-profile-analysis.log" 2>&1
rc=$?
echo "$rc" > "$RESULTS/prefetch-model-profile-analysis.exit"
if [ "$rc" -eq 0 ]; then echo complete > "$RESULTS/prefetch-profile-stage"; fi
exit "$rc"
