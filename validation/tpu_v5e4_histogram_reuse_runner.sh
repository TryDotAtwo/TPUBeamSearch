#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
BEFORE="$ROOT/histogram-reuse-before-work"
AFTER="$ROOT/histogram-reuse-after-work"
echo preparing > "$RESULTS/histogram-reuse-stage"
test "$(cat "$RESULTS/stage")" = complete || exit 10
test "$(cat "$RESULTS/solved-readback-stage")" = complete || exit 11
test ! -e "$BEFORE" && test ! -e "$AFTER" || exit 12
mkdir "$BEFORE" "$AFTER" || exit 13
cp -a "$ROOT/work/." "$BEFORE/" || exit 14
cp -a "$ROOT/work/." "$AFTER/" || exit 15
tar xzf "$ROOT/histogram-reuse-input.tar.gz" -C "$AFTER" || exit 16
cd "$AFTER" || exit 17
sha256sum -c HISTOGRAM-REUSE-SHA256SUMS > "$RESULTS/histogram-reuse-source-check.log" || exit 18
cp validation/tpu_v5e4_histogram_reuse_benchmark.py "$BEFORE/validation/" || exit 19
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_PIPELINE_TILES=1
PY="$ROOT/tpu-beam-venv/bin/python"
run_case() {
  name="$1"; work="$2"; limit="$3"; shift 3
  cd "$work" || return 2
  export PYTHONPATH="$work/src:$work:$work/tests"
  echo "$name" > "$RESULTS/histogram-reuse-stage"
  start=$(date -u +%s)
  timeout --signal=TERM --kill-after=15s "$limit" "$PY" -u "$@" > "$RESULTS/$name.log" 2>&1
  rc=$?
  echo "$rc" > "$RESULTS/$name.exit"
  echo "$(( $(date -u +%s) - start ))" > "$RESULTS/$name-wall-seconds"
  return "$rc"
}
run_case histogram-reuse-before "$BEFORE" 25m validation/tpu_v5e4_histogram_reuse_benchmark.py \
  "$RESULTS/histogram-reuse-before.json" || exit 21
run_case histogram-reuse-after "$AFTER" 25m validation/tpu_v5e4_histogram_reuse_benchmark.py \
  "$RESULTS/histogram-reuse-after.json" || exit 22
run_case histogram-reuse-pressure "$AFTER" 30m validation/tpu_v5e4_histogram_ring.py \
  --parent-capacity 65536 --parent-batch 16 --bank-capacity 2048 --beam-width 1024 \
  --saturated-scores --tied-winner-scores --require-pressure \
  --output "$RESULTS/histogram-reuse-pressure.json" || exit 23
run_case histogram-reuse-trained "$AFTER" 30m -m tpu_beam_search.cli \
  --weights "$ROOT/model/weights" --puzzle-info "$ROOT/model/puzzle_info.json" \
  --scramble='U,F,D,L,B,DR,FR,R,DL,BR,FL,BL,-U,-FR,-B,-R,-L,-BL,-DL,-F' \
  --beam 16384 --max-depth 26 --parent-batch 4 --inference-batch 128 \
  --bank-capacity 8192 --resident-shards 2 --scoring-precision fp16_precise \
  --experimental-ring-slots 4 --experimental-live-schedule --experimental-tiled-transport \
  --experimental-async-history --experimental-pipeline-tiles --experimental-independent-s2 \
  --experimental-prefetch-score-groups --experimental-scatter-histogram \
  --zobrist-scheme numpy --seed 20261115 --output "$RESULTS/histogram-reuse-trained.json" || exit 24
run_case histogram-reuse-compare "$AFTER" 5m validation/tpu_v5e4_histogram_reuse_compare.py || exit 25
echo complete > "$RESULTS/histogram-reuse-stage"
