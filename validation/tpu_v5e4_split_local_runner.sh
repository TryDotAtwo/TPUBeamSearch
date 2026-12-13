#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/split-local-work"
echo preparing > "$RESULTS/split-local-stage"
test "$(cat "$RESULTS/stage")" = complete || { echo parent-incomplete > "$RESULTS/split-local-stage"; exit 10; }
test ! -e "$WORK" || exit 11
mkdir "$WORK" || exit 12
cp -a "$ROOT/work/." "$WORK/" || exit 13
tar xzf "$ROOT/split-local-input.tar.gz" -C "$WORK" || exit 14
cd "$WORK" || exit 15
sha256sum -c SPLIT-LOCAL-SHA256SUMS > "$RESULTS/split-local-source-check.log" || exit 16
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_S2_OVERLAP=1 TPU_TEST_BOUNDED_LIVE=1
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
PY="$ROOT/tpu-beam-venv/bin/python"
run_case() {
  name="$1"; limit="$2"; shift 2
  echo "$name" > "$RESULTS/split-local-stage"
  start=$(date -u +%s)
  timeout --signal=TERM --kill-after=15s "$limit" "$PY" -u -m validation.tpu_v5e4_split_local_probe "$@" > "$RESULTS/$name.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$RESULTS/$name.exit"
  printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/$name-wall-seconds"
  return "$rc"
}
for overlap in 0 1; do
  export TPU_TEST_SPLIT_LOCAL="$overlap"
  run_case "split-local-collect-$overlap" 35m collect --s2-overlap 1 \
    --output "$RESULTS/split-local-collect-$overlap.json" || true
done
for overlap in 0 1; do
  export TPU_TEST_SPLIT_LOCAL="$overlap" TPU_TEST_SCORE_SPREAD=1
  run_case "split-local-pressure-$overlap" 20m pressure \
    --parent-capacity 65536 --parent-batch 16 --bank-capacity 2048 --beam-width 1024 \
    --saturated-scores --tied-winner-scores --require-pressure \
    --output "$RESULTS/split-local-pressure-$overlap.json" || true
done
for overlap in 0 1; do
  export TPU_TEST_SPLIT_LOCAL="$overlap" TPU_TEST_SCORE_SPREAD=0
  run_case "split-local-denied-$overlap" 20m denied \
    "$RESULTS/split-local-denied-$overlap.json" || true
done
echo complete > "$RESULTS/split-local-stage"
