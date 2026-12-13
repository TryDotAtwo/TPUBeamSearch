#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/s2-prefetch-work"
echo waiting-for-parent-bounds > "$RESULTS/s2-prefetch-stage"
while [ ! -f "$RESULTS/parent-bounds-stage" ] || [ "$(cat "$RESULTS/parent-bounds-stage")" != complete ]; do
  if [ -f "$RESULTS/parent-bounds-stage" ] && [ "$(cat "$RESULTS/parent-bounds-stage")" = failed ]; then
    echo blocked-by-parent-bounds > "$RESULTS/s2-prefetch-stage"; exit 10
  fi
  sleep 15
done
echo preparing > "$RESULTS/s2-prefetch-stage"
test ! -e "$WORK" || exit 11
mkdir "$WORK" || exit 12
cp -a "$ROOT/parent-bounds-work/." "$WORK/" || exit 13
tar xzf "$ROOT/s2-prefetch-input.tar.gz" -C "$WORK" || exit 14
cd "$WORK" || exit 15
sha256sum -c S2-PREFETCH-SHA256SUMS > "$RESULTS/s2-prefetch-source-check.log" || exit 16
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_PIPELINE_TILES=1 TPU_TEST_CAPTURE_TRACE=0
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests" TPU_TEST_SCORE_SPREAD=1 TPU_TEST_BOUNDED_LIVE=1
PY="$ROOT/tpu-beam-venv/bin/python"
run_case() {
  name="$1"; limit="$2"; shift 2
  echo "$name" > "$RESULTS/s2-prefetch-stage"
  start=$(date -u +%s)
  timeout --signal=TERM --kill-after=15s "$limit" "$PY" -u "$@" > "$RESULTS/$name.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$RESULTS/$name.exit"
  printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/$name-wall-seconds"
  return "$rc"
}
for overlap in 0 1; do
  export TPU_TEST_S2_OVERLAP="$overlap"
  run_case "s2-prefetch-trained-$overlap" 25m validation/tpu_v5e4_s2_prefetch_benchmark.py \
    "$RESULTS/s2-prefetch-trained-$overlap.json" || { echo failed > "$RESULTS/s2-prefetch-stage"; exit 21; }
done
for overlap in 0 1; do
  export TPU_TEST_S2_OVERLAP="$overlap"
  run_case "s2-prefetch-pressure-$overlap" 20m validation/tpu_v5e4_s2_prefetch_pressure.py \
    --parent-capacity 65536 --parent-batch 16 --bank-capacity 2048 --beam-width 1024 \
    --saturated-scores --tied-winner-scores --require-pressure \
    --output "$RESULTS/s2-prefetch-pressure-$overlap.json" || { echo failed > "$RESULTS/s2-prefetch-stage"; exit 22; }
done
run_case s2-prefetch-compare 5m validation/tpu_v5e4_s2_prefetch_compare.py || {
  echo failed > "$RESULTS/s2-prefetch-stage"; exit 23;
}
echo complete > "$RESULTS/s2-prefetch-stage"
