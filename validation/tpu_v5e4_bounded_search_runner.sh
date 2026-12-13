#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/bounded-search-work"
echo waiting-for-bounded-live > "$RESULTS/bounded-search-stage"
while [ ! -f "$RESULTS/bounded-live-stage" ] || [ "$(cat "$RESULTS/bounded-live-stage")" != complete ]; do
  sleep 15
done
echo preparing > "$RESULTS/bounded-search-stage"
test ! -e "$WORK" || exit 11
mkdir "$WORK" || exit 12
cp -a "$ROOT/bounded-live-work/." "$WORK/" || exit 13
tar xzf "$ROOT/bounded-search-input.tar.gz" -C "$WORK" || exit 14
cd "$WORK" || exit 15
sha256sum -c BOUNDED-SEARCH-SHA256SUMS > "$RESULTS/bounded-search-source-check.log" || exit 16
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_PIPELINE_TILES=1
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
PY="$ROOT/tpu-beam-venv/bin/python"
run_case() {
  name="$1"; limit="$2"; shift 2
  echo "$name" > "$RESULTS/bounded-search-stage"
  start=$(date -u +%s)
  timeout --signal=TERM --kill-after=15s "$limit" "$PY" -u "$@" > "$RESULTS/$name.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$RESULTS/$name.exit"
  printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/$name-wall-seconds"
  return "$rc"
}
for bounded in 0 1; do
  extra=()
  if [ "$bounded" = 1 ]; then extra=(--experimental-bounded-live-loop); fi
  run_case "bounded-search-trained-$bounded" 30m -m tpu_beam_search.cli \
    --weights "$ROOT/model/weights" --puzzle-info "$ROOT/model/puzzle_info.json" \
    --scramble='U,F,D,L,B,DR,FR,R,DL,BR,FL,BL,-U,-FR,-B,-R,-L,-BL,-DL,-F' \
    --beam 16384 --max-depth 26 --parent-batch 4 --inference-batch 128 \
    --bank-capacity 8192 --resident-shards 2 --scoring-precision fp16_precise \
    --experimental-ring-slots 4 --experimental-live-schedule --experimental-tiled-transport \
    --experimental-async-history --experimental-pipeline-tiles --experimental-independent-s2 \
    --experimental-prefetch-score-groups --experimental-scatter-histogram \
    --experimental-split-peer-transport --zobrist-scheme numpy --seed 20261115 \
    "${extra[@]}" --output "$RESULTS/bounded-search-trained-$bounded.json" || {
      echo failed > "$RESULTS/bounded-search-stage"; exit 21;
    }
done
run_case bounded-search-compare 5m validation/tpu_v5e4_bounded_search_compare.py || {
  echo failed > "$RESULTS/bounded-search-stage"; exit 22;
}
echo complete > "$RESULTS/bounded-search-stage"
