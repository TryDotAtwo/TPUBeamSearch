#!/usr/bin/env bash
set -euo pipefail

ROOT=/opt/tpu-beam-run
WORK="$ROOT/work/s2-ready-s2-ready3-20261117-02"
RUN_TAG="${RUN_TAG:-s4-peer-dma-rollback-isolated-20261118-r7}"
RESULTS="$ROOT/results/$RUN_TAG"
GCS="gs://tpubeam-four-464602775770-7d74bf55/flex-s2-ready3-20261117-02/$RUN_TAG"
PY="$ROOT/tpu-beam-venv/bin/python"
RING_ROUND_SHA=8bd8dedde736f7bdc5a45a5be38ba70b1a81b2b44fe21346ca9fcfdd7f66ef69
PROBE_SHA=4bcbabe99f246e9020838c682eaaa0e488a6a478ae6f3b6fdc896d4f8449cee0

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

write_stage installing-probe
gcloud storage cp "$GCS/inputs/tpu_v5e4_s4_peer_dma_rollback_isolated.py" \
  "$WORK/validation/tpu_v5e4_s4_peer_dma_rollback_isolated.py"
echo "$RING_ROUND_SHA  $WORK/src/tpu_beam_search/beam_ring_round.py" | sha256sum -c -
echo "$PROBE_SHA  $WORK/validation/tpu_v5e4_s4_peer_dma_rollback_isolated.py" | sha256sum -c -

cd "$WORK"
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_S2_OVERLAP=1 TPU_TEST_BOUNDED_LIVE=1
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
write_stage running-physical-controlflow-probe
start=$(date -u +%s)
if timeout --signal=TERM --kill-after=15s 35m "$PY" -u \
    -m validation.tpu_v5e4_s4_peer_dma_rollback_isolated \
    "$RESULTS/rollback-isolated.json" > "$RESULTS/rollback-isolated.log" 2>&1; then
  rc=0
else
  rc=$?
fi
printf '%s\n' "$rc" > "$RESULTS/rollback-isolated.exit"
printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/rollback-isolated-wall-seconds"
gcloud storage cp "$RESULTS/rollback-isolated.log" \
  "$RESULTS/rollback-isolated.exit" "$RESULTS/rollback-isolated-wall-seconds" "$GCS/"
if [ -f "$RESULTS/rollback-isolated.json" ]; then
  gcloud storage cp "$RESULTS/rollback-isolated.json" "$GCS/"
fi
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
