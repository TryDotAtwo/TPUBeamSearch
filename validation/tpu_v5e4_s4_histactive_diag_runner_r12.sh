#!/bin/bash
set -u -o pipefail

ROOT=/opt/tpu-beam-run
WORK="$ROOT/work/s2-ready-s2-ready3-20261117-02"
TAG=s4-peer-dma-histactive-diag-20261118-r12
RESULTS="$ROOT/results/$TAG"
GCS="gs://tpubeam-four-464602775770-7d74bf55/flex-s2-ready3-20261117-02/$TAG"
PY="$ROOT/tpu-beam-venv/bin/python"
ORIGINAL_SHA=320c842acdf073ae110070c2467706a528d86a16b9f676fb065c076aff409a5f
DIAG_SHA=__DIAG_SHA__
restored=0
mkdir -p "$RESULTS"

restore_source() {
  gcloud storage cp "$GCS/restore-beam_ring_round.py" "$WORK/src/tpu_beam_search/beam_ring_round.py" >/dev/null 2>&1 || return 1
  echo "$ORIGINAL_SHA  $WORK/src/tpu_beam_search/beam_ring_round.py" | sha256sum -c - >/dev/null 2>&1 || return 1
  restored=1
}

finish() {
  rc=$?
  trap - EXIT
  restore_source || rc=91
  printf '%s\n' "$rc" > "$RESULTS/runner.exit"
  date -u +%FT%TZ > "$RESULTS/finished.utc"
  gcloud storage cp --recursive "$RESULTS"/* "$GCS/outputs/" >/dev/null 2>&1 || rc=92
  printf '%s\n' "$rc" > "$RESULTS/runner.exit"
  gcloud storage cp "$RESULTS/runner.exit" "$GCS/outputs/runner.exit" >/dev/null 2>&1 || true
  exit "$rc"
}
trap finish EXIT

cd "$WORK" || exit 10
gcloud storage cp "$GCS/beam_ring_round_diag.py" src/tpu_beam_search/beam_ring_round.py || exit 11
echo "$DIAG_SHA  src/tpu_beam_search/beam_ring_round.py" | sha256sum -c - || exit 12
gcloud storage cp "$GCS/capture_probe.py" validation/tpu_v5e4_s4_histactive_diag_capture_r12.py || exit 13

export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_S2_OVERLAP=1 TPU_TEST_BOUNDED_LIVE=1
export TPU_TEST_S4_PEER_DMA=1 TPU_TEST_SCORE_SPREAD=0
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
name=denied-1
printf '%s\n' "$name" > "$RESULTS/stage"
start=$(date -u +%s)
timeout --signal=TERM --kill-after=15s 12m "$PY" -u -m validation.tpu_v5e4_s4_histactive_diag_capture_r12 \
  "$RESULTS/$name.json" "$RESULTS/$name-active.json" > "$RESULTS/$name.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$RESULTS/$name.exit"
printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/$name.wall-seconds"
if [ ! -f "$RESULTS/$name-active.json" ]; then exit 20; fi
printf '%s\n' complete > "$RESULTS/stage"
exit "$rc"
