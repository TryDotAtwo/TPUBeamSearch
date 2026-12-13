#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/s2-search-work"
echo waiting-for-s2-prefetch > "$RESULTS/s2-search-stage"
while [ ! -f "$RESULTS/s2-prefetch-stage" ] || [ "$(cat "$RESULTS/s2-prefetch-stage")" != complete ]; do
  if [ -f "$RESULTS/s2-prefetch-stage" ] && [ "$(cat "$RESULTS/s2-prefetch-stage")" = failed ]; then
    echo blocked-by-s2-prefetch > "$RESULTS/s2-search-stage"; exit 10
  fi
  sleep 15
done
echo preparing > "$RESULTS/s2-search-stage"
test ! -e "$WORK" || exit 11
mkdir "$WORK" || exit 12
cp -a "$ROOT/s2-prefetch-work/." "$WORK/" || exit 13
tar xzf "$ROOT/s2-search-input.tar.gz" -C "$WORK" || exit 14
cd "$WORK" || exit 15
sha256sum -c S2-SEARCH-SHA256SUMS > "$RESULTS/s2-search-source-check.log" || exit 16
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_PIPELINE_TILES=1
export LIBTPU_INIT_ARGS="--xla_enable_custom_call_region_trace=true --xla_xprof_register_llo_debug_info=true"
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
PY="$ROOT/tpu-beam-venv/bin/python"
run_case() {
  name="$1"; limit="$2"; shift 2
  echo "$name" > "$RESULTS/s2-search-stage"
  start=$(date -u +%s)
  timeout --signal=TERM --kill-after=15s "$limit" "$PY" -u "$@" > "$RESULTS/$name.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$RESULTS/$name.exit"
  printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/$name-wall-seconds"
  return "$rc"
}
for overlap in 0 1; do
  extra=()
  if [ "$overlap" = 1 ]; then extra=(--experimental-split-peer-s2-overlap); fi
  run_case "s2-search-trained-$overlap" 25m -m tpu_beam_search.cli \
    --weights "$ROOT/model/weights" --puzzle-info "$ROOT/model/puzzle_info.json" \
    --scramble='U,F,D,L,B,DR,FR,R,DL,BR,FL,BL,-U,-FR,-B,-R,-L,-BL,-DL,-F' \
    --beam 16384 --max-depth 26 --parent-batch 4 --inference-batch 128 \
    --bank-capacity 8192 --resident-shards 2 --scoring-precision fp16_precise \
    --experimental-ring-slots 4 --experimental-live-schedule --experimental-bounded-live-loop \
    --experimental-tiled-transport --experimental-async-history --experimental-pipeline-tiles \
    --experimental-independent-s2 --experimental-prefetch-score-groups --experimental-scatter-histogram \
    --experimental-split-peer-transport --experimental-split-peer-score-overlap \
    --zobrist-scheme numpy --seed 20261115 "${extra[@]}" \
    --output "$RESULTS/s2-search-trained-$overlap.json" || { echo failed > "$RESULTS/s2-search-stage"; exit 21; }
done
run_case s2-search-compare 5m validation/tpu_v5e4_s2_search_compare.py || {
  echo failed > "$RESULTS/s2-search-stage"; exit 22;
}
export TPU_TEST_PROFILE_SHORT=1 TPU_TEST_CAPTURE_TRACE=1
run_case s2-prefetch-trace 20m validation/tpu_v5e4_s2_prefetch_trace.py \
  "$RESULTS/s2-prefetch-trace.json" || { echo failed > "$RESULTS/s2-search-stage"; exit 23; }
echo complete > "$RESULTS/s2-search-stage"
