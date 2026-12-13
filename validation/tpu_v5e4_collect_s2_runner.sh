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
echo installing > "$RESULTS/stage"
python3.11 -m venv "$ROOT/tpu-beam-venv" || exit 16
timeout --signal=TERM --kill-after=10s 6m "$ROOT/tpu-beam-venv/bin/python" -m pip install \
  --disable-pip-version-check 'jax[tpu]==0.10.2' 'pytest==8.4.2' || exit 17
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1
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
  run_case "collect-s2-$overlap" 35m -m validation.tpu_v5e4_collect_s2 \
    --s2-overlap "$overlap" --output "$RESULTS/collect-s2-$overlap.json" || true
done
for overlap in 0 1; do
  export TPU_TEST_S2_OVERLAP="$overlap" TPU_TEST_SCORE_SPREAD=0 TPU_TEST_BOUNDED_LIVE=1
  run_case "collect-denied-$overlap" 20m -m validation.tpu_v5e4_collect_s2_denied \
    "$RESULTS/collect-denied-$overlap.json" || true
done
run_case collect-compare 2m -m validation.tpu_v5e4_collect_s2_compare "$RESULTS" || true
echo complete > "$RESULTS/stage"
