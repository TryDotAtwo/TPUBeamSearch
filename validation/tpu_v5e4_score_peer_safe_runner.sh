#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/score-peer-safe-work"
echo preparing > "$RESULTS/score-peer-safe-stage"
test "$(cat "$RESULTS/stage")" = complete || exit 10
test "$(cat "$RESULTS/histogram-reuse-stage")" = complete || exit 11
test ! -e "$WORK" || exit 12
mkdir "$WORK" || exit 13
cp -a "$ROOT/split-integration-work/." "$WORK/" || exit 14
tar xzf "$ROOT/score-peer-safe-input.tar.gz" -C "$WORK" || exit 15
cd "$WORK" || exit 16
sha256sum -c SCORE-PEER-SAFE-SHA256SUMS > "$RESULTS/score-peer-safe-source-check.log" || exit 17
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_PIPELINE_TILES=1 TPU_TEST_CAPTURE_TRACE=0
export LIBTPU_INIT_ARGS="--xla_enable_custom_call_region_trace=true --xla_xprof_register_llo_debug_info=true"
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
PY="$ROOT/tpu-beam-venv/bin/python"
run_case() {
  name="$1"; limit="$2"; shift 2
  echo "$name" > "$RESULTS/score-peer-safe-stage"
  start=$(date -u +%s)
  timeout --signal=TERM --kill-after=15s "$limit" "$PY" -u "$@" > "$RESULTS/$name.log" 2>&1
  rc=$?
  echo "$rc" > "$RESULTS/$name.exit"
  echo "$(( $(date -u +%s) - start ))" > "$RESULTS/$name-wall-seconds"
  return "$rc"
}
export TPU_TEST_SCORE_PEER=0
run_case score-peer-safe-before 20m validation/tpu_v5e4_score_peer_safe_benchmark.py \
  "$RESULTS/score-peer-safe-before.json" || exit 21
export TPU_TEST_SCORE_PEER=1
run_case score-peer-safe-after 20m validation/tpu_v5e4_score_peer_safe_benchmark.py \
  "$RESULTS/score-peer-safe-after.json" || exit 22
export TPU_TEST_CAPTURE_TRACE=1 TPU_TEST_PROFILE_SHORT=1
run_case score-peer-safe-trace 8m validation/tpu_v5e4_score_peer_safe_benchmark.py \
  "$RESULTS/score-peer-safe-trace.json" || exit 26
export TPU_TEST_CAPTURE_TRACE=0 TPU_TEST_PROFILE_SHORT=0
run_case score-peer-safe-pressure 20m validation/tpu_v5e4_score_peer_safe_pressure.py \
  --parent-capacity 65536 --parent-batch 16 --bank-capacity 2048 --beam-width 1024 \
  --saturated-scores --tied-winner-scores --require-pressure \
  --output "$RESULTS/score-peer-safe-pressure.json" || exit 23
run_case score-peer-safe-trained 20m -m tpu_beam_search.cli \
  --weights "$ROOT/model/weights" --puzzle-info "$ROOT/model/puzzle_info.json" \
  --scramble='U,F,D,L,B,DR,FR,R,DL,BR,FL,BL,-U,-FR,-B,-R,-L,-BL,-DL,-F' \
  --beam 16384 --max-depth 26 --parent-batch 4 --inference-batch 128 \
  --bank-capacity 8192 --resident-shards 2 --scoring-precision fp16_precise \
  --experimental-ring-slots 4 --experimental-live-schedule --experimental-tiled-transport \
  --experimental-async-history --experimental-pipeline-tiles --experimental-independent-s2 \
  --experimental-prefetch-score-groups --experimental-scatter-histogram \
  --experimental-split-peer-transport --experimental-split-peer-score-overlap --zobrist-scheme numpy --seed 20261115 \
  --output "$RESULTS/score-peer-safe-trained.json" || exit 24
run_case score-peer-safe-compare 5m validation/tpu_v5e4_score_peer_safe_compare.py || exit 25
echo complete > "$RESULTS/score-peer-safe-stage"
