#!/usr/bin/env bash
set -euo pipefail

ROOT=/opt/tpu-beam-run
WORK="$ROOT/work/s2-ready-s2-ready3-20261117-02"
RUN_TAG="${RUN_TAG:-s4-peer-dma-rollback-pressure-20261118-r4}"
RESULTS="$ROOT/results/$RUN_TAG"
GCS="gs://tpubeam-four-464602775770-7d74bf55/flex-s2-ready3-20261117-02/$RUN_TAG"
PY="$ROOT/tpu-beam-venv/bin/python"
RING_ROUND_SHA=cb6713a1107c85e144311be7fc04ac2e931abe8c022f66cb9769fe311c00bcfb
API_SHA=350ee86ad263db2ffc86d960b963a8a051754f0f271906e59dc5b26d262093b0

mkdir -p "$RESULTS" "$WORK/validation"
write_stage() {
  printf '%s\n' "$1" > "$RESULTS/stage"
  gcloud storage cp "$RESULTS/stage" "$GCS/stage" >/dev/null 2>&1 || true
}
finish() {
  rc=$?
  printf '%s\n' "$rc" > "$RESULTS/runner.exit"
  if [ "$rc" -eq 0 ]; then write_stage complete; else write_stage "exit-$rc"; fi
  gcloud storage cp "$RESULTS/runner.exit" "$GCS/runner.exit" >/dev/null 2>&1 || true
}
trap finish EXIT

FILES=(
  beam_ring_round.py
  tpu_v5e4_s4_peer_dma_probe.py
  tpu_v5e4_s2_prefetch_pressure.py
  tpu_v5e4_fixed_depth.py
  tpu_v5e4_s2_denied_probe.py
  compare_v5e4_s4_peer_dma_rollback_pressure.py
)
write_stage installing-probes
for name in "${FILES[@]}"; do
  if [ "$name" = beam_ring_round.py ]; then
    gcloud storage cp "$GCS/inputs/$name" "$WORK/src/tpu_beam_search/$name"
  else
    gcloud storage cp "$GCS/inputs/$name" "$WORK/validation/$name"
  fi
done

echo "$RING_ROUND_SHA  $WORK/src/tpu_beam_search/beam_ring_round.py" | sha256sum -c - || exit 10
echo "$API_SHA  $WORK/src/tpu_beam_search/beam_search_api.py" | sha256sum -c - || exit 11
echo "a6b263a8bbe37e44735528a367da5533233d24594c72c369c4ca872aa4e129b0  $WORK/validation/tpu_v5e4_s4_peer_dma_probe.py" | sha256sum -c - || exit 12
echo "b210ed73cfeb553e2eea99df0b6274890b7c067c346aaccdd2c1c33bfc9972dd  $WORK/validation/tpu_v5e4_s2_prefetch_pressure.py" | sha256sum -c - || exit 13
echo "de878da5ef717655a0c55a9cd78454f99b5f2a54b4613b836ae7928aec88b14c  $WORK/validation/tpu_v5e4_fixed_depth.py" | sha256sum -c - || exit 14
echo "91caa49dc4aa7924d7e703b17dd14975ae893c73a193ec76df2315397e3176b2  $WORK/validation/tpu_v5e4_s2_denied_probe.py" | sha256sum -c - || exit 15
echo "8f49781cddbc755a8918202599566c5e0bb3d2ac955f8a1dac7da8fc9d071153  $WORK/validation/compare_v5e4_s4_peer_dma_rollback_pressure.py" | sha256sum -c - || exit 16
cd "$WORK"
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_S2_OVERLAP=1 TPU_TEST_BOUNDED_LIVE=1
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests"

run_case() {
  name="$1"; limit="$2"; shift 2
  write_stage "$name"
  start=$(date -u +%s)
  if timeout --signal=TERM --kill-after=15s "$limit" "$PY" -u "$@" > "$RESULTS/$name.log" 2>&1; then
    rc=0
  else
    rc=$?
  fi
  printf '%s\n' "$rc" > "$RESULTS/$name.exit"
  printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/$name-wall-seconds"
  if [ -f "$RESULTS/$name.json" ]; then gcloud storage cp "$RESULTS/$name.json" "$GCS/$name.json"; fi
  gcloud storage cp "$RESULTS/$name.log" "$GCS/$name.log"
  gcloud storage cp "$RESULTS/$name.exit" "$GCS/$name.exit"
  gcloud storage cp "$RESULTS/$name-wall-seconds" "$GCS/$name-wall-seconds"
  return "$rc"
}

all_ok=1
for enabled in 0 1; do
  export TPU_TEST_S4_PEER_DMA="$enabled" TPU_TEST_SCORE_SPREAD=1
  run_case "s4-peer-dma-pressure-$enabled" 20m -m validation.tpu_v5e4_s4_peer_dma_probe \
    pressure --parent-capacity 65536 --parent-batch 16 --bank-capacity 2048 --beam-width 1024 \
    --saturated-scores --tied-winner-scores --require-pressure \
    --output "$RESULTS/s4-peer-dma-pressure-$enabled.json" || all_ok=0
done
for enabled in 0 1; do
  export TPU_TEST_S4_PEER_DMA="$enabled" TPU_TEST_SCORE_SPREAD=0
  export TPU_TEST_TRACE_ROLLBACK=1
  run_case "s4-peer-dma-denied-$enabled" 20m -m validation.tpu_v5e4_s4_peer_dma_probe \
    denied "$RESULTS/s4-peer-dma-denied-$enabled.json" || all_ok=0
done

if [ "$all_ok" -ne 1 ]; then
  write_stage case-failed
  exit 20
fi
write_stage comparing
run_case s4-peer-dma-rollback-pressure-comparison 2m \
  "$WORK/validation/compare_v5e4_s4_peer_dma_rollback_pressure.py" \
  "$RESULTS" "$RESULTS/s4-peer-dma-rollback-pressure-comparison.json" || exit 21
gcloud storage cp "$RESULTS/s4-peer-dma-rollback-pressure-comparison.json" "$GCS/s4-peer-dma-rollback-pressure-comparison.json"
exit 0
