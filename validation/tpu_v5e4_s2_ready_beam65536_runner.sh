#!/usr/bin/env bash
set -e -u -o pipefail

ROOT=/opt/tpu-beam-run
WORK="$ROOT/work/s2-ready-s2-ready3-20261117-02"
RESULTS="$ROOT/results/s2-ready-beam65536-20261118"
GCS="gs://tpubeam-four-464602775770-7d74bf55/flex-s2-ready3-20261117-02/full-search-beam65536-20261118"
MODEL="$ROOT/model"
MODEL_SHA=07d89f7bf4c7dc368603a9b3852932046655de0d04253d56c1cd4934080bfeb4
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

if [ ! -d "$WORK/src/tpu_beam_search" ]; then
  echo 'source package not found' > "$RESULTS/stage"
  exit 10
fi
if [ ! -f "$MODEL/puzzle_info.json" ] || [ ! -f "$MODEL/weights/manifest.json" ]; then
  echo 'verified model bundle not found' > "$RESULTS/stage"
  exit 11
fi

write_stage verifying-inputs
if [ ! -f "$ROOT/megaminx-native-20261114.tar.gz" ]; then
  echo 'verified model archive not found' > "$RESULTS/stage"
  exit 12
fi
echo "$MODEL_SHA  $ROOT/megaminx-native-20261114.tar.gz" | sha256sum -c - || exit 13

cd "$WORK" || exit 13
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_PIPELINE_TILES=1
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests"

run_case() {
  ready="$1"
  name="trained-beam65536-rings-$ready"
  write_stage "running-$name"
  start=$(date -u +%s)
  if timeout --signal=TERM --kill-after=30s 35m "$PY" -u -m tpu_beam_search.cli \
      --weights "$MODEL/weights" --puzzle-info "$MODEL/puzzle_info.json" \
      --scramble='U,F,D,L,B,DR,FR,R,DL,BR,FL,BL,-U,-FR,-B,-R,-L,-BL,-DL,-F' \
      --beam 65536 --max-depth 26 --parent-batch 4 --inference-batch 128 \
      --bank-capacity 8192 --resident-shards 2 --scoring-precision fp16_precise \
      --experimental-ring-slots 4 --experimental-live-schedule --experimental-bounded-live-loop \
      --experimental-tiled-transport --experimental-async-history --experimental-pipeline-tiles \
      --experimental-independent-s2 --experimental-prefetch-score-groups --experimental-scatter-histogram \
      --experimental-split-peer-transport --experimental-split-peer-score-overlap \
      --experimental-split-peer-s2-overlap --experimental-s2-ready-rings "$ready" \
      --zobrist-scheme numpy --seed 20261115 \
      --output "$RESULTS/$name.json" > "$RESULTS/$name.log" 2>&1
  then
    rc=0
  else
    rc=$?
  fi
  printf '%s\n' "$rc" > "$RESULTS/$name.exit"
  printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/$name-wall-seconds"
  gcloud storage cp "$RESULTS/$name.json" "$RESULTS/$name.log" \
    "$RESULTS/$name.exit" "$RESULTS/$name-wall-seconds" "$GCS/" || return 30
  return "$rc"
}

run_case 1 || exit 21
run_case 4 || exit 22
write_stage comparing-and-replaying
"$PY" /tmp/tpu_v5e4_s2_ready_beam65536_compare.py \
  "$RESULTS" "$RESULTS/comparison.json" > "$RESULTS/comparison.log" 2>&1 || exit 23
gcloud storage cp "$RESULTS/comparison.json" "$RESULTS/comparison.log" "$GCS/" || exit 24
exit 0
