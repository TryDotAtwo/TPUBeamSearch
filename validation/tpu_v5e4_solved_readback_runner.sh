#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/solved-readback-work"
echo preparing > "$RESULTS/solved-readback-stage"
test "$(cat "$RESULTS/stage")" = complete || exit 10
test ! -e "$WORK" || exit 11
mkdir "$WORK" || exit 12
cp -a "$ROOT/work/." "$WORK/" || exit 13
tar xzf "$ROOT/solved-readback-input.tar.gz" -C "$WORK" || exit 14
cd "$WORK" || exit 15
sha256sum -c SOLVED-READBACK-SHA256SUMS > "$RESULTS/solved-readback-source-check.log" || exit 16
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
echo running > "$RESULTS/solved-readback-stage"
start=$(date -u +%s)
timeout --signal=TERM --kill-after=15s 35m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_solved_readback_probe.py > "$RESULTS/solved-readback.log" 2>&1
rc=$?
echo "$rc" > "$RESULTS/solved-readback.exit"
echo "$(( $(date -u +%s) - start ))" > "$RESULTS/solved-readback-wall-seconds"
if [ "$rc" -eq 0 ]; then echo complete > "$RESULTS/solved-readback-stage"; else echo failed > "$RESULTS/solved-readback-stage"; fi
exit "$rc"
