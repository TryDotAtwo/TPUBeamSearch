#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/bounded-live-work"
echo waiting-for-tied-v2 > "$RESULTS/bounded-live-stage"
while [ ! -f "$RESULTS/tied-v2-stage" ] || [ "$(cat "$RESULTS/tied-v2-stage")" != complete ]; do
  sleep 15
done
echo preparing > "$RESULTS/bounded-live-stage"
test ! -e "$WORK" || exit 11
mkdir "$WORK" || exit 12
cp -a "$ROOT/tied-v2-work/." "$WORK/" || exit 13
tar xzf "$ROOT/bounded-live-input.tar.gz" -C "$WORK" || exit 14
cd "$WORK" || exit 15
sha256sum -c BOUNDED-LIVE-SHA256SUMS > "$RESULTS/bounded-live-source-check.log" || exit 16
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_PIPELINE_TILES=1 TPU_TEST_CAPTURE_TRACE=0
export LIBTPU_INIT_ARGS="--xla_enable_custom_call_region_trace=true --xla_xprof_register_llo_debug_info=true"
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests" TPU_TEST_SCORE_PEER=0 TPU_TEST_SCORE_SPREAD=1
PY="$ROOT/tpu-beam-venv/bin/python"
run_case() {
  name="$1"; limit="$2"; shift 2
  echo "$name" > "$RESULTS/bounded-live-stage"
  start=$(date -u +%s)
  timeout --signal=TERM --kill-after=15s "$limit" "$PY" -u "$@" > "$RESULTS/$name.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$RESULTS/$name.exit"
  printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/$name-wall-seconds"
  return "$rc"
}
for bounded in 0 1; do
  export TPU_TEST_BOUNDED_LIVE="$bounded"
  run_case "bounded-live-pressure-$bounded" 15m validation/tpu_v5e4_bounded_live_pressure.py \
    --parent-capacity 65536 --parent-batch 16 --bank-capacity 2048 --beam-width 1024 \
    --saturated-scores --tied-winner-scores --require-pressure \
    --output "$RESULTS/bounded-live-pressure-$bounded.json" || true
done
for bounded in 0 1; do
  export TPU_TEST_BOUNDED_LIVE="$bounded"
  run_case "bounded-live-trained-$bounded" 25m validation/tpu_v5e4_bounded_live_benchmark.py \
    "$RESULTS/bounded-live-trained-$bounded.json" || true
done
echo complete > "$RESULTS/bounded-live-stage"
