#!/usr/bin/env bash
set -euo pipefail

ROOT=/opt/tpu-beam-run
WORK="$ROOT/work/s2-ready-s2-ready3-20261117-02"
RESULTS="$ROOT/results/s2-ready-beam262144-diagnostic-20261118"
GCS="gs://tpubeam-four-464602775770-7d74bf55/flex-s2-ready3-20261117-02/full-search-beam262144-20261118/diagnostic"
MODEL="$ROOT/model"
MODEL_SHA=07d89f7bf4c7dc368603a9b3852932046655de0d04253d56c1cd4934080bfeb4
API_SHA=350ee86ad263db2ffc86d960b963a8a051754f0f271906e59dc5b26d262093b0
PY="$ROOT/tpu-beam-venv/bin/python"

mkdir -p "$RESULTS"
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

if [ ! -d "$WORK/src/tpu_beam_search" ] || [ ! -d "$MODEL/weights" ]; then
  write_stage missing-inputs
  exit 10
fi

write_stage installing-diagnostic
gcloud storage cp "$GCS/beam_search_api.py" "$WORK/src/tpu_beam_search/beam_search_api.py"
echo "$API_SHA  $WORK/src/tpu_beam_search/beam_search_api.py" | sha256sum -c - || exit 11
echo "$MODEL_SHA  $ROOT/megaminx-native-20261114.tar.gz" | sha256sum -c - || exit 12

cd "$WORK"
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_PIPELINE_TILES=1
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests"

write_stage running-diagnostic-rings-1
start=$(date -u +%s)
set +e
timeout --signal=TERM --kill-after=30s 45m "$PY" -u -m tpu_beam_search.cli \
    --weights "$MODEL/weights" --puzzle-info "$MODEL/puzzle_info.json" \
    --scramble='U,F,D,L,B,DR,FR,R,DL,BR,FL,BL,-U,-FR,-B,-R,-L,-BL,-DL,-F' \
    --beam 262144 --max-depth 26 --parent-batch 4 --inference-batch 128 \
    --bank-capacity 16384 --resident-shards 2 --scoring-precision fp16_precise \
    --experimental-ring-slots 4 --experimental-live-schedule --experimental-bounded-live-loop \
    --experimental-tiled-transport --experimental-async-history --experimental-pipeline-tiles \
    --experimental-independent-s2 --experimental-prefetch-score-groups --experimental-scatter-histogram \
    --experimental-split-peer-transport --experimental-split-peer-score-overlap \
    --experimental-split-peer-s2-overlap --experimental-s2-ready-rings 1 \
    --zobrist-scheme numpy --seed 20261115 \
    --output "$RESULTS/trained-beam262144-rings-1.json" \
    > "$RESULTS/trained-beam262144-rings-1.log" 2>&1
rc=$?
set -e
printf '%s\n' "$rc" > "$RESULTS/trained-beam262144-rings-1.exit"
printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/trained-beam262144-rings-1-wall-seconds"
if [ -f "$RESULTS/trained-beam262144-rings-1.json" ]; then
  gcloud storage cp "$RESULTS/trained-beam262144-rings-1.json" "$GCS/"
fi
gcloud storage cp "$RESULTS/trained-beam262144-rings-1.log" \
  "$RESULTS/trained-beam262144-rings-1.exit" \
  "$RESULTS/trained-beam262144-rings-1-wall-seconds" "$GCS/"
exit "$rc"
