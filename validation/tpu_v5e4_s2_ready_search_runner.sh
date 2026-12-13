#!/usr/bin/env bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
WORK="$ROOT/work/s2-ready-s2-ready3-20261117-02"
RESULTS="$ROOT/results/s2-ready-full-search-20261118"
GCS="gs://tpubeam-four-464602775770-7d74bf55/flex-s2-ready3-20261117-02/full-search-20261118"
MODEL_URI="gs://tpubeam-four-464602775770-7d74bf55/flex-s2-ready3-20261117-02/input/megaminx-native-20261114.tar.gz"
MANIFEST_URI="gs://tpubeam-four-464602775770-7d74bf55/flex-s2-ready3-20261117-02/input/megaminx-native-20261114.tar.manifest.json"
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
write_stage downloading-model\ngcloud storage cp /tmp/tpu_v5e4_s2_ready_search_runner.sh /tmp/tpu_v5e4_s2_ready_search_compare.py "$GCS/" || exit 16
mkdir -p "$ROOT/model"
gcloud storage cp "$MODEL_URI" "$ROOT/megaminx-native-20261114.tar.gz" || exit 11
gcloud storage cp "$MANIFEST_URI" "$ROOT/megaminx-native-20261114.tar.manifest.json" || exit 12
echo "$MODEL_SHA  $ROOT/megaminx-native-20261114.tar.gz" | sha256sum -c - || exit 13
tar -xzf "$ROOT/megaminx-native-20261114.tar.gz" -C "$ROOT/model" || exit 14
"$PY" - "$ROOT/model" "$ROOT/megaminx-native-20261114.tar.manifest.json" <<'PY' || exit 17
import hashlib, json, sys
from pathlib import Path
root, manifest_path = Path(sys.argv[1]), Path(sys.argv[2])
manifest = json.loads(manifest_path.read_text())
assert manifest.pop('bundle_sha256') == '07d89f7bf4c7dc368603a9b3852932046655de0d04253d56c1cd4934080bfeb4'
for name, expected in manifest.items():
    path = root / name
    assert path.stat().st_size == expected['bytes'], name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected['sha256'], name
print(f'verified_model_files={len(manifest)}', flush=True)
PY
cd "$WORK" || exit 15
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_PIPELINE_TILES=1
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
run_case() {
  ready="$1"
  name="trained-rings-$ready"
  write_stage "running-$name"
  start=$(date -u +%s)
  timeout --signal=TERM --kill-after=20s 25m "$PY" -u -m tpu_beam_search.cli \
    --weights "$ROOT/model/weights" --puzzle-info "$ROOT/model/puzzle_info.json" \
    --scramble='U,F,D,L,B,DR,FR,R,DL,BR,FL,BL,-U,-FR,-B,-R,-L,-BL,-DL,-F' \
    --beam 16384 --max-depth 26 --parent-batch 4 --inference-batch 128 \
    --bank-capacity 8192 --resident-shards 2 --scoring-precision fp16_precise \
    --experimental-ring-slots 4 --experimental-live-schedule --experimental-bounded-live-loop \
    --experimental-tiled-transport --experimental-async-history --experimental-pipeline-tiles \
    --experimental-independent-s2 --experimental-prefetch-score-groups --experimental-scatter-histogram \
    --experimental-split-peer-transport --experimental-split-peer-score-overlap \
    --experimental-split-peer-s2-overlap --experimental-s2-ready-rings "$ready" \
    --zobrist-scheme numpy --seed 20261115 \
    --output "$RESULTS/$name.json" > "$RESULTS/$name.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$RESULTS/$name.exit"
  printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/$name-wall-seconds"
  gcloud storage cp "$RESULTS/$name.json" "$RESULTS/$name.log" \
    "$RESULTS/$name.exit" "$RESULTS/$name-wall-seconds" "$GCS/" || return 30
  return "$rc"
}
run_case 1 || exit 21
run_case 4 || exit 22
write_stage comparing-and-replaying
"$PY" "/tmp/tpu_v5e4_s2_ready_search_compare.py" \
  "$RESULTS" "$RESULTS/comparison.json" > "$RESULTS/comparison.log" 2>&1 || exit 23
gcloud storage cp "$RESULTS/comparison.json" "$RESULTS/comparison.log" "$GCS/" || exit 24
exit 0
