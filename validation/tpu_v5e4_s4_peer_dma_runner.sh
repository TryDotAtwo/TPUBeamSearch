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
tar xzf .local/megaminx-native-20261114.tar.gz -C "$ROOT/model" || exit 15
echo installing > "$RESULTS/stage"
python3.11 -m venv "$ROOT/tpu-beam-venv" || exit 16
timeout --signal=TERM --kill-after=10s 6m "$ROOT/tpu-beam-venv/bin/python" -m pip install \
  --disable-pip-version-check 'jax[tpu]==0.10.2' 'pytest==8.4.2' || exit 17
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_S2_OVERLAP=1 TPU_TEST_BOUNDED_LIVE=1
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
for enabled in 0 1; do
  export TPU_TEST_S4_PEER_DMA="$enabled"
  run_case "s4-peer-dma-collect-$enabled" 25m -m validation.tpu_v5e4_s4_peer_dma_probe \
    collect --s2-overlap 1 --output "$RESULTS/s4-peer-dma-collect-$enabled.json" || true
done
for enabled in 0 1; do
  export TPU_TEST_S4_PEER_DMA="$enabled" TPU_TEST_SCORE_SPREAD=1
  run_case "s4-peer-dma-pressure-$enabled" 15m -m validation.tpu_v5e4_s4_peer_dma_probe \
    pressure --parent-capacity 65536 --parent-batch 16 --bank-capacity 2048 --beam-width 1024 \
    --saturated-scores --tied-winner-scores --require-pressure \
    --output "$RESULTS/s4-peer-dma-pressure-$enabled.json" || true
done
for enabled in 0 1; do
  export TPU_TEST_S4_PEER_DMA="$enabled" TPU_TEST_SCORE_SPREAD=0
  run_case "s4-peer-dma-denied-$enabled" 15m -m validation.tpu_v5e4_s4_peer_dma_probe \
    denied "$RESULTS/s4-peer-dma-denied-$enabled.json" || true
done
for enabled in 0 1; do
  export TPU_TEST_S4_PEER_DMA="$enabled"
  if [ "$enabled" = "1" ]; then export TPU_TEST_CAPTURE_TRACE=1; else export TPU_TEST_CAPTURE_TRACE=0; fi
  run_case "s4-peer-dma-benchmark-$enabled" 25m -m validation.tpu_v5e4_s4_peer_dma_probe \
    benchmark "$RESULTS/s4-peer-dma-benchmark-$enabled.json" || true
done
run_case s4-peer-dma-compare 2m validation/compare_v5e4_s4_peer_dma.py "$RESULTS" || true
echo complete > "$RESULTS/stage"
