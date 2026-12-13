#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/parent-bounds-work"
echo waiting-for-bounded-search > "$RESULTS/parent-bounds-stage"
while [ ! -f "$RESULTS/bounded-search-stage" ] || [ "$(cat "$RESULTS/bounded-search-stage")" != complete ]; do
  sleep 15
done
echo preparing > "$RESULTS/parent-bounds-stage"
test ! -e "$WORK" || exit 11
mkdir "$WORK" || exit 12
cp -a "$ROOT/bounded-search-work/." "$WORK/" || exit 13
tar xzf "$ROOT/parent-bounds-input.tar.gz" -C "$WORK" || exit 14
cd "$WORK" || exit 15
sha256sum -c PARENT-BOUNDS-SHA256SUMS > "$RESULTS/parent-bounds-source-check.log" || exit 16
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_PIPELINE_TILES=1 TPU_TEST_CAPTURE_TRACE=0
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests" TPU_TEST_SCORE_SPREAD=1
export TPU_TEST_BOUNDED_LIVE=1 TPU_TEST_SCORE_PEER=1
PY="$ROOT/tpu-beam-venv/bin/python"
run_case() {
  name="$1"; limit="$2"; shift 2
  echo "$name" > "$RESULTS/parent-bounds-stage"
  start=$(date -u +%s)
  timeout --signal=TERM --kill-after=15s "$limit" "$PY" -u "$@" > "$RESULTS/$name.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$RESULTS/$name.exit"
  printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/$name-wall-seconds"
  return "$rc"
}
run_case parent-bounds-probe 20m validation/tpu_v5e4_parent_bounds_probe.py \
  "$RESULTS/parent-bounds-probe.json" || { echo failed > "$RESULTS/parent-bounds-stage"; exit 21; }
run_case parent-bounds-pressure 20m validation/tpu_v5e4_bounded_live_pressure.py \
  --parent-capacity 65536 --parent-batch 16 --bank-capacity 2048 --beam-width 1024 \
  --saturated-scores --tied-winner-scores --require-pressure \
  --output "$RESULTS/parent-bounds-pressure.json" || { echo failed > "$RESULTS/parent-bounds-stage"; exit 22; }
run_case parent-bounds-trained 30m -m tpu_beam_search.cli \
  --weights "$ROOT/model/weights" --puzzle-info "$ROOT/model/puzzle_info.json" \
  --scramble='U,F,D,L,B,DR,FR,R,DL,BR,FL,BL,-U,-FR,-B,-R,-L,-BL,-DL,-F' \
  --beam 16384 --max-depth 26 --parent-batch 4 --inference-batch 128 \
  --bank-capacity 8192 --resident-shards 2 --scoring-precision fp16_precise \
  --experimental-ring-slots 4 --experimental-live-schedule --experimental-bounded-live-loop \
  --experimental-tiled-transport --experimental-async-history --experimental-pipeline-tiles \
  --experimental-independent-s2 --experimental-prefetch-score-groups --experimental-scatter-histogram \
  --experimental-split-peer-transport --zobrist-scheme numpy --seed 20261115 \
  --output "$RESULTS/parent-bounds-trained.json" || { echo failed > "$RESULTS/parent-bounds-stage"; exit 23; }
run_case parent-bounds-compare 5m validation/tpu_v5e4_parent_bounds_compare.py || {
  echo failed > "$RESULTS/parent-bounds-stage"; exit 24;
}
echo complete > "$RESULTS/parent-bounds-stage"
