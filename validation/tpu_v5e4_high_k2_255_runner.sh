#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
WORK="$ROOT/work"
RESULTS="$ROOT/results"
for n in $(seq 1 12); do
  [ -f "$RESULTS/current-megaminx20.exit" ] && break
  sleep 5
done
if [ ! -f "$RESULTS/current-megaminx20.exit" ]; then
  echo previous-search-not-finished > "$RESULTS/stage-high-k2-255"
  exit 10
fi
cd "$WORK" || exit 11
printf '%s  %s\n' b916bec409726bead5740690ccfe0756926714e48ba06a2a478caf7e95d3b5e4 /tmp/high-k2-255.py | sha256sum -c || exit 12
sha256sum -c SHA256SUMS > "$RESULTS/high-k2-255-source-check.log" || exit 13
cp /tmp/high-k2-255.py validation/tpu_v5e4_high_move_k2_255_search.py || exit 14
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK"
echo running > "$RESULTS/stage-high-k2-255"
timeout --signal=TERM --kill-after=10s 4m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_high_move_k2_255_search.py --output "$RESULTS/high-k2-255-search.json" \
  > "$RESULTS/high-k2-255-search.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$RESULTS/high-k2-255-search.exit"
echo complete > "$RESULTS/stage-high-k2-255"
exit "$rc"
