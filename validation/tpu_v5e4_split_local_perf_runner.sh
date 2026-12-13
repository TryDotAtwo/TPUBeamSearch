#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/split-local-perf-work"
echo preparing > "$RESULTS/split-local-perf-stage"
test "$(cat "$RESULTS/split-local-stage")" = complete || exit 10
test ! -e "$WORK" || exit 11
mkdir "$WORK" || exit 12
cp -a "$ROOT/split-local-work/." "$WORK/" || exit 13
tar xzf "$ROOT/split-local-perf-input.tar.gz" -C "$WORK" || exit 14
cd "$WORK" || exit 15
sha256sum -c SPLIT-LOCAL-PERF-SHA256SUMS > "$RESULTS/split-local-perf-source-check.log" || exit 16
tar xzf .local/megaminx-native-20261114.tar.gz -C "$ROOT/model" || exit 17
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_S2_OVERLAP=1
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
PY="$ROOT/tpu-beam-venv/bin/python"
run_case() {
  name="$1"; limit="$2"; shift 2
  echo "$name" > "$RESULTS/split-local-perf-stage"
  start=$(date -u +%s)
  timeout --signal=TERM --kill-after=15s "$limit" "$PY" -u "$@" > "$RESULTS/$name.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$RESULTS/$name.exit"
  printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/$name-wall-seconds"
  return "$rc"
}
for overlap in 0 1; do
  export TPU_TEST_SPLIT_LOCAL="$overlap"
  run_case "split-local-benchmark-$overlap" 25m -m validation.tpu_v5e4_split_local_perf \
    benchmark "$RESULTS/split-local-benchmark-$overlap.json" || true
done
for overlap in 0 1; do
  extra=()
  if [ "$overlap" = 1 ]; then extra=(--experimental-overlap-local-transport); fi
  run_case "split-local-search-$overlap" 25m -m tpu_beam_search.cli \
    --weights "$ROOT/model/weights" --puzzle-info "$ROOT/model/puzzle_info.json" \
    --scramble='U,F,D,L,B,DR,FR,R,DL,BR,FL,BL,-U,-FR,-B,-R,-L,-BL,-DL,-F' \
    --beam 16384 --max-depth 26 --parent-batch 4 --inference-batch 128 \
    --bank-capacity 8192 --resident-shards 2 --scoring-precision fp16_precise \
    --experimental-ring-slots 4 --experimental-live-schedule --experimental-bounded-live-loop \
    --experimental-tiled-transport --experimental-async-history --experimental-pipeline-tiles \
    --experimental-independent-s2 --experimental-prefetch-score-groups --experimental-scatter-histogram \
    --experimental-split-peer-transport --experimental-split-peer-score-overlap \
    --experimental-split-peer-s2-overlap --zobrist-scheme numpy --seed 20261115 "${extra[@]}" \
    --output "$RESULTS/split-local-search-$overlap.json" || true
done
run_case split-local-perf-compare 5m validation/tpu_v5e4_split_local_perf_compare.py || true
export TPU_TEST_SPLIT_LOCAL=1 TPU_TEST_PROFILE_SHORT=1 TPU_TEST_CAPTURE_TRACE=1
export LIBTPU_INIT_ARGS="--xla_enable_custom_call_region_trace=true --xla_xprof_register_llo_debug_info=true"
run_case split-local-trace 20m -m validation.tpu_v5e4_split_local_perf \
  trace "$RESULTS/split-local-trace.json" || true
echo complete > "$RESULTS/split-local-perf-stage"
