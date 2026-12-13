#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/tied-v2-work"
echo waiting-for-prior-run > "$RESULTS/tied-v2-stage"
while [ ! -f "$RESULTS/stage" ] || [ "$(cat "$RESULTS/stage")" != complete ]; do
  if [ -f "$RESULTS/bootstrap-exit-code" ] && [ "$(cat "$RESULTS/bootstrap-exit-code")" != 0 ]; then
    echo prior-bootstrap-failed > "$RESULTS/tied-v2-stage"
    exit 10
  fi
  sleep 15
done
echo preparing > "$RESULTS/tied-v2-stage"
test ! -e "$WORK" || exit 11
mkdir "$WORK" || exit 12
cp -a "$ROOT/work/." "$WORK/" || exit 13
tar xzf "$ROOT/tied-v2-input.tar.gz" -C "$WORK" || exit 14
cd "$WORK" || exit 15
sha256sum -c TIED-V2-SHA256SUMS > "$RESULTS/tied-v2-source-check.log" || exit 16
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_PIPELINE_TILES=1 TPU_TEST_CAPTURE_TRACE=0
export LIBTPU_INIT_ARGS="--xla_enable_custom_call_region_trace=true --xla_xprof_register_llo_debug_info=true"
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
PY="$ROOT/tpu-beam-venv/bin/python"
run_case() {
  name="$1"; limit="$2"; shift 2
  echo "$name" > "$RESULTS/tied-v2-stage"
  start=$(date -u +%s)
  timeout --signal=TERM --kill-after=15s "$limit" "$PY" -u "$@" > "$RESULTS/$name.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$RESULTS/$name.exit"
  printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/$name-wall-seconds"
  return "$rc"
}
for overlap in 0 1; do
  export TPU_TEST_SCORE_PEER="$overlap" TPU_TEST_SCORE_SPREAD=1
  run_case "tied-v2-fit-$overlap" 15m validation/tpu_v5e4_score_peer_pressure_diagnostic3.py \
    --parent-capacity 65536 --parent-batch 16 --bank-capacity 2048 --beam-width 1024 \
    --saturated-scores --tied-winner-scores --require-pressure \
    --output "$RESULTS/tied-v2-fit-$overlap.json" || true
done
for overlap in 0 1; do
  export TPU_TEST_SCORE_PEER="$overlap" TPU_TEST_SCORE_SPREAD=0
  run_case "tied-v2-wide-$overlap" 15m validation/tpu_v5e4_score_peer_pressure_diagnostic3.py \
    --parent-capacity 65536 --parent-batch 16 --bank-capacity 8192 --beam-width 1024 \
    --saturated-scores --tied-winner-scores --require-pressure \
    --output "$RESULTS/tied-v2-wide-$overlap.json" || true
done
echo complete > "$RESULTS/tied-v2-stage"
