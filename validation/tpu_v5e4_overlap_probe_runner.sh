#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/overlap-work"
echo preparing > "$RESULTS/overlap-local-transport-stage"
test "$(cat "$RESULTS/stage")" = complete || exit 10
test ! -e "$WORK" || exit 11
mkdir "$WORK" || exit 12
cp -a "$ROOT/work/." "$WORK/" || exit 13
tar xzf "$ROOT/overlap-input.tar.gz" -C "$WORK" || exit 14
cd "$WORK" || exit 15
sha256sum -c OVERLAP-SHA256SUMS > "$RESULTS/overlap-local-transport-source-check.log" || exit 16
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
echo running > "$RESULTS/overlap-local-transport-stage"
start=$(date -u +%s)
timeout --signal=TERM --kill-after=15s 20m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_overlap_probe.py > "$RESULTS/overlap-local-transport.log" 2>&1
rc=$?
echo "$rc" > "$RESULTS/overlap-local-transport.exit"
echo "$(( $(date -u +%s) - start ))" > "$RESULTS/overlap-local-transport-wall-seconds"
if [ "$rc" -eq 0 ]; then echo complete > "$RESULTS/overlap-local-transport-stage"; else echo failed > "$RESULTS/overlap-local-transport-stage"; fi
exit "$rc"
