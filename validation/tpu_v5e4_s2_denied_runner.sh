#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/s2-denied-work"
echo waiting-for-s2-search > "$RESULTS/s2-denied-stage"
while [ ! -f "$RESULTS/s2-search-stage" ] || [ "$(cat "$RESULTS/s2-search-stage")" != complete ]; do
  if [ -f "$RESULTS/s2-search-stage" ] && [ "$(cat "$RESULTS/s2-search-stage")" = failed ]; then
    echo blocked-by-s2-search > "$RESULTS/s2-denied-stage"; exit 10
  fi
  sleep 15
done
echo preparing > "$RESULTS/s2-denied-stage"
test ! -e "$WORK" || exit 11
mkdir "$WORK" || exit 12
cp -a "$ROOT/s2-search-work/." "$WORK/" || exit 13
tar xzf "$ROOT/s2-denied-input.tar.gz" -C "$WORK" || exit 14
cd "$WORK" || exit 15
sha256sum -c S2-DENIED-SHA256SUMS > "$RESULTS/s2-denied-source-check.log" || exit 16
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_PIPELINE_TILES=1
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests" TPU_TEST_SCORE_SPREAD=0 TPU_TEST_BOUNDED_LIVE=1
PY="$ROOT/tpu-beam-venv/bin/python"
run_case() {
  name="$1"; limit="$2"; shift 2
  echo "$name" > "$RESULTS/s2-denied-stage"
  start=$(date -u +%s)
  timeout --signal=TERM --kill-after=15s "$limit" "$PY" -u "$@" > "$RESULTS/$name.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$RESULTS/$name.exit"
  printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/$name-wall-seconds"
  return "$rc"
}
for overlap in 0 1; do
  export TPU_TEST_S2_OVERLAP="$overlap"
  run_case "s2-denied-$overlap" 20m validation/tpu_v5e4_s2_denied_probe.py \
    "$RESULTS/s2-denied-$overlap.json" || { echo failed > "$RESULTS/s2-denied-stage"; exit 21; }
done
run_case s2-denied-compare 5m validation/tpu_v5e4_s2_denied_compare.py || {
  echo failed > "$RESULTS/s2-denied-stage"; exit 22;
}
echo complete > "$RESULTS/s2-denied-stage"
