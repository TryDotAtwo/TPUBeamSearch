#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/score-peer-safe-work"
cd "$WORK" || exit 1
test "$(cat "$RESULTS/score-peer-safe-pressure.exit")" != 0 || exit 2
sha256sum -c SCORE-PEER-SAFE-SHA256SUMS > "$RESULTS/score-peer-diagnostic-source-check.log" || exit 3
sha256sum validation/tpu_v5e4_score_peer_pressure_diagnostic.py > "$RESULTS/score-peer-diagnostic-script.sha256"
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_PIPELINE_TILES=1 TPU_TEST_CAPTURE_TRACE=0
export LIBTPU_INIT_ARGS="--xla_enable_custom_call_region_trace=true --xla_xprof_register_llo_debug_info=true"
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
PY="$ROOT/tpu-beam-venv/bin/python"
run_case() {
  name="$1"
  echo "$name" > "$RESULTS/score-peer-diagnostic-stage"
  timeout --signal=TERM --kill-after=15s 5m "$PY" -u validation/tpu_v5e4_score_peer_pressure_diagnostic.py \
    --parent-capacity 65536 --parent-batch 16 --bank-capacity 2048 --beam-width 1024 \
    --saturated-scores --tied-winner-scores --require-pressure \
    --output "$RESULTS/$name.json" > "$RESULTS/$name.log" 2>&1
  echo "$?" > "$RESULTS/$name.exit"
}
export TPU_TEST_SCORE_SPREAD=0 TPU_TEST_SCORE_PEER=0
run_case score-peer-diagnostic-raw-control
export TPU_TEST_SCORE_SPREAD=1 TPU_TEST_SCORE_PEER=0
run_case score-peer-diagnostic-spread-control
export TPU_TEST_SCORE_SPREAD=1 TPU_TEST_SCORE_PEER=1
run_case score-peer-diagnostic-spread-overlap
echo complete > "$RESULTS/score-peer-diagnostic-stage"
