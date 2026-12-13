#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/work"
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
PY="$ROOT/tpu-beam-venv/bin/python"
echo waiting-for-benchmark > "$RESULTS/independent-model-stage"
for i in $(seq 1 180); do
  [ -f "$RESULTS/independent-r1-benchmark.exit" ] && break
  sleep 10
done
if [ ! -f "$RESULTS/independent-r1-benchmark.exit" ]; then exit 10; fi
if [ "$(cat "$RESULTS/independent-r1-benchmark.exit")" != 0 ]; then exit 11; fi
cd "$WORK" || exit 12
tar xzf /tmp/tpubeam-independent-model-d3845e29.tar.gz -C "$WORK" || exit 13
sha256sum -c INDEPENDENT-MODEL-SHA256SUMS > "$RESULTS/independent-model-source-check.log" || exit 14
run_case() {
  name="$1"; limit="$2"; shift 2
  echo "$name" > "$RESULTS/independent-model-stage"
  start=$(date -u +%s)
  timeout --signal=TERM --kill-after=15s "$limit" "$PY" -u "$@" > "$RESULTS/$name.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$RESULTS/$name.exit"
  printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/$name-wall-seconds"
  return "$rc"
}
run_case independent-trained 35m -m tpu_beam_search.cli --weights "$ROOT/model/weights" \
  --puzzle-info "$ROOT/model/puzzle_info.json" \
  --scramble='U,F,D,L,B,DR,FR,R,DL,BR,FL,BL,-U,-FR,-B,-R,-L,-BL,-DL,-F' \
  --beam 16384 --max-depth 26 --parent-batch 4 --inference-batch 128 \
  --bank-capacity 8192 --resident-shards 2 --scoring-precision fp16_precise \
  --experimental-ring-slots 4 --experimental-live-schedule --experimental-tiled-transport \
  --experimental-async-history --experimental-pipeline-tiles --experimental-independent-s2 \
  --zobrist-scheme numpy --seed 20261115 --output "$RESULTS/independent-trained.json" || exit 21
run_case independent-profile-small 15m validation/tpu_v5e4_independent_profile.py || exit 22
echo archiving-profile > "$RESULTS/independent-model-stage"
tar czf "$RESULTS/independent-profile-small.tar.gz" -C "$ROOT" independent-profile-small-d3845e29 || exit 23
run_case independent-profile-analysis 10m validation/analyze_v5e4_independent_profile.py || exit 24
echo complete > "$RESULTS/independent-model-stage"
