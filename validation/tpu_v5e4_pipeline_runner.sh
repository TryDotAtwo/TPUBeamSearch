#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/work"
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK"
PY="$ROOT/tpu-beam-venv/bin/python"
mkdir -p "$RESULTS"
echo waiting-for-trained-async > "$RESULTS/pipeline-stage"
for i in $(seq 1 180); do
  [ -f "$RESULTS/trained-async.exit" ] && break
  sleep 10
done
if [ ! -f "$RESULTS/trained-async.exit" ]; then
  echo 'previous series did not finish' > "$RESULTS/pipeline-bootstrap.error"
  exit 10
fi
cd "$WORK" || exit 11
tar xzf /tmp/tpubeam-pipeline-d3845e29.tar.gz -C "$WORK" || exit 12
sha256sum -c PIPELINE-SHA256SUMS > "$RESULTS/pipeline-source-check.log" || exit 13

run_case() {
  name="$1"; limit="$2"; shift 2
  echo "$name" > "$RESULTS/pipeline-stage"
  start=$(date -u +%s)
  timeout --signal=TERM --kill-after=15s "$limit" "$PY" -u "$@" \
    > "$RESULTS/$name.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$RESULTS/$name.exit"
  printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/$name-wall-seconds"
  return "$rc"
}

run_case pipeline-transport 20m validation/tpu_v5e4_flex_transport.py --capacity 4096 \
  --output "$RESULTS/pipeline-transport.json" || exit 21
export TPU_TEST_PIPELINE_TILES=1
run_case pipeline-pressure 25m validation/tpu_v5e4_flex_ring.py --parent-capacity 4096 \
  --parent-batch 16 --bank-capacity 2048 --beam-width 256 --saturated-scores \
  --require-pressure --output "$RESULTS/pipeline-pressure.json" || exit 22
run_case pipeline-large 45m validation/tpu_v5e4_flex_ring.py --parent-capacity 65536 \
  --parent-batch 16 --bank-capacity 2048 --beam-width 1024 --saturated-scores \
  --tied-winner-scores --require-pressure --output "$RESULTS/pipeline-large.json" || exit 23
run_case pipeline-trained 35m -m tpu_beam_search.cli --weights "$ROOT/model/weights" \
  --puzzle-info "$ROOT/model/puzzle_info.json" \
  --scramble='U,F,D,L,B,DR,FR,R,DL,BR,FL,BL,-U,-FR,-B,-R,-L,-BL,-DL,-F' \
  --beam 16384 --max-depth 26 --parent-batch 4 --inference-batch 128 \
  --bank-capacity 8192 --resident-shards 2 --scoring-precision fp16_precise \
  --experimental-ring-slots 4 --experimental-live-schedule --experimental-tiled-transport \
  --experimental-async-history --experimental-pipeline-tiles \
  --zobrist-scheme numpy --seed 20261115 --output "$RESULTS/pipeline-trained.json" || exit 24
echo complete > "$RESULTS/pipeline-stage"
