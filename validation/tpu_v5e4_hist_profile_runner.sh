#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/hist-profile-work"
echo preparing > "$RESULTS/histogram-depth-profile-stage"
test "$(cat "$RESULTS/stage")" = complete || exit 10
test ! -e "$WORK" || exit 11
mkdir "$WORK" || exit 12
cp -a "$ROOT/work/." "$WORK/" || exit 13
tar xzf "$ROOT/hist-profile-input.tar.gz" -C "$WORK" || exit 14
cd "$WORK" || exit 15
sha256sum -c HIST-PROFILE-SHA256SUMS > "$RESULTS/histogram-depth-profile-source-check.log" || exit 16
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
echo running > "$RESULTS/histogram-depth-profile-stage"
start=$(date -u +%s)
timeout --signal=TERM --kill-after=15s 25m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_histogram_depth_profile.py > "$RESULTS/histogram-depth-profile.log" 2>&1
rc=$?
echo "$rc" > "$RESULTS/histogram-depth-profile.exit"
echo "$(( $(date -u +%s) - start ))" > "$RESULTS/histogram-depth-profile-wall-seconds"
if [ "$rc" -eq 0 ]; then echo complete > "$RESULTS/histogram-depth-profile-stage"; else echo failed > "$RESULTS/histogram-depth-profile-stage"; fi
exit "$rc"
