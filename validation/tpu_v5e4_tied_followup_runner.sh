#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/work"
mkdir -p "$RESULTS" "$WORK" "$ROOT/model"
trap 'rc=$?; printf "%s\n" "$rc" > "$RESULTS/bootstrap-exit-code"' EXIT
echo extracting > "$RESULTS/stage"
tar xzf "$ROOT/tpubeam-base.tar.gz" -C "$WORK" || exit 10
cd "$WORK" || exit 11
sha256sum -c SHA256SUMS > "$RESULTS/base-source-check.log" || exit 12
tar xzf "$ROOT/tpubeam-flex-overlay.tar.gz" -C "$WORK" || exit 13
sha256sum -c FLEX-SHA256SUMS > "$RESULTS/overlay-source-check.log" || exit 14
tar xzf .local/megaminx-native-20261114.tar.gz -C "$ROOT/model" || exit 15
echo installing > "$RESULTS/stage"
python3.11 -m venv "$ROOT/tpu-beam-venv" || exit 16
timeout --signal=TERM --kill-after=10s 6m "$ROOT/tpu-beam-venv/bin/python" -m pip install \
  --disable-pip-version-check 'jax[tpu]==0.10.2' 'pytest==8.4.2' || exit 17
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_PIPELINE_TILES=1 TPU_TEST_CAPTURE_TRACE=0
export LIBTPU_INIT_ARGS="--xla_enable_custom_call_region_trace=true --xla_xprof_register_llo_debug_info=true"
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
PY="$ROOT/tpu-beam-venv/bin/python"
run_case() {
  name="$1"; limit="$2"; shift 2
  echo "$name" > "$RESULTS/stage"
  start=$(date -u +%s)
  timeout --signal=TERM --kill-after=15s "$limit" "$PY" -u "$@" > "$RESULTS/$name.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$RESULTS/$name.exit"
  printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/$name-wall-seconds"
  return "$rc"
}
for overlap in 0 1; do
  export TPU_TEST_SCORE_PEER="$overlap" TPU_TEST_SCORE_SPREAD=1
  run_case "tied-fit-$overlap" 15m validation/tpu_v5e4_score_peer_pressure_diagnostic3.py \
    --parent-capacity 65536 --parent-batch 16 --bank-capacity 2048 --beam-width 1024 \
    --saturated-scores --tied-winner-scores --require-pressure \
    --output "$RESULTS/tied-fit-$overlap.json" || true
done
for overlap in 0 1; do
  export TPU_TEST_SCORE_PEER="$overlap" TPU_TEST_SCORE_SPREAD=0
  run_case "tied-wide-$overlap" 15m validation/tpu_v5e4_score_peer_pressure_diagnostic3.py \
    --parent-capacity 65536 --parent-batch 16 --bank-capacity 8192 --beam-width 1024 \
    --saturated-scores --tied-winner-scores --require-pressure \
    --output "$RESULTS/tied-wide-$overlap.json" || true
done
export TPU_TEST_SCORE_PEER=1 TPU_TEST_CAPTURE_TRACE=1 TPU_TEST_PROFILE_SHORT=1
run_case score-peer-early-trace 20m validation/tpu_v5e4_score_peer_early_trace.py \
  "$RESULTS/score-peer-early-trace.json" || true
echo complete > "$RESULTS/stage"
