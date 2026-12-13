#!/usr/bin/env bash
set -euo pipefail

ROOT=/opt/tpu-beam-run
WORK="$ROOT/work/s2-ready-s2-ready3-20261117-02"
RUN_TAG="${RUN_TAG:-s4-peer-dma-after-commit-rollback-20261118-r9-red}"
RESULTS="$ROOT/results/$RUN_TAG"
GCS="gs://tpubeam-four-464602775770-7d74bf55/flex-s2-ready3-20261117-02/$RUN_TAG"
PY="$ROOT/tpu-beam-venv/bin/python"
RING_ROUND_SHA=320c842acdf073ae110070c2467706a528d86a16b9f676fb065c076aff409a5f
FIXED_DEPTH_SHA=8a0c618e8f57e51cd94ce57c51b460f13562d0a07ef87750161e26498c6d0258
API_SHA=350ee86ad263db2ffc86d960b963a8a051754f0f271906e59dc5b26d262093b0
PROBE_SHA=0c09667c0de1c65509461720485e9fcc4694a573b4b5f140bfbfcac11b01d412
PEER_WRAPPER_SHA=a6b263a8bbe37e44735528a367da5533233d24594c72c369c4ca872aa4e129b0
PRESSURE_SHA=b210ed73cfeb553e2eea99df0b6274890b7c067c346aaccdd2c1c33bfc9972dd
FIXED_PROBE_SHA=de878da5ef717655a0c55a9cd78454f99b5f2a54b4613b836ae7928aec88b14c
DENIED_PROBE_SHA=91caa49dc4aa7924d7e703b17dd14975ae893c73a193ec76df2315397e3176b2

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
  beam_fixed_score_depth.py
  tpu_v5e4_s4_after_commit_rollback_probe.py
  tpu_v5e4_s4_peer_dma_probe.py
  tpu_v5e4_s2_prefetch_pressure.py
  tpu_v5e4_fixed_depth.py
  tpu_v5e4_s2_denied_probe.py
)
write_stage installing-red-source-and-probe
for name in "${FILES[@]}"; do
  case "$name" in
    beam_ring_round.py|beam_fixed_score_depth.py)
      gcloud storage cp "$GCS/inputs/$name" "$WORK/src/tpu_beam_search/$name" ;;
    *)
      gcloud storage cp "$GCS/inputs/$name" "$WORK/validation/$name" ;;
  esac
done

echo "$RING_ROUND_SHA  $WORK/src/tpu_beam_search/beam_ring_round.py" | sha256sum -c - || exit 10
echo "$FIXED_DEPTH_SHA  $WORK/src/tpu_beam_search/beam_fixed_score_depth.py" | sha256sum -c - || exit 11
echo "$API_SHA  $WORK/src/tpu_beam_search/beam_search_api.py" | sha256sum -c - || exit 12
echo "$PROBE_SHA  $WORK/validation/tpu_v5e4_s4_after_commit_rollback_probe.py" | sha256sum -c - || exit 13
echo "$PEER_WRAPPER_SHA  $WORK/validation/tpu_v5e4_s4_peer_dma_probe.py" | sha256sum -c - || exit 14
echo "$PRESSURE_SHA  $WORK/validation/tpu_v5e4_s2_prefetch_pressure.py" | sha256sum -c - || exit 15
echo "$FIXED_PROBE_SHA  $WORK/validation/tpu_v5e4_fixed_depth.py" | sha256sum -c - || exit 16
echo "$DENIED_PROBE_SHA  $WORK/validation/tpu_v5e4_s2_denied_probe.py" | sha256sum -c - || exit 17

cd "$WORK"
export JAX_PLATFORMS=tpu,cpu PYTHONUNBUFFERED=1 TPU_TEST_S2_OVERLAP=1 TPU_TEST_BOUNDED_LIVE=1
export TPU_TEST_TRACE_ROLLBACK=1 TPU_TEST_SCORE_SPREAD=0
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
export TPU_TEST_S4_PEER_DMA=1

name=after-commit-rollback-red
write_stage "$name"
start=$(date -u +%s)
if timeout --signal=TERM --kill-after=15s 20m "$PY" -u -m validation.tpu_v5e4_s4_after_commit_rollback_probe "$RESULTS/$name.json" > "$RESULTS/$name.log" 2>&1; then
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
if [ "$rc" -ne 0 ]; then
  write_stage red-case-detected-rollback-mutation-or-runtime-error
  exit 20
fi
if ! grep -q 'ROLLBACK-PROBE .*inject=True' "$RESULTS/$name.log"; then
  write_stage failed-no-injected-post-commit-refusal
  exit 21
fi
if ! grep -q 'ROLLBACK-PROBE .*rows_unchanged=True' "$RESULTS/$name.log"; then
  write_stage failed-rollback-rows-mutated
  exit 22
fi
if grep -q 'ROLLBACK-PROBE .*rows_unchanged=False .*inject=True' "$RESULTS/$name.log"; then
  write_stage failed-rollback-rows-mutated
  exit 23
fi
write_stage red-probe-passed
exit 0
