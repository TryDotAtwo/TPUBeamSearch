#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
cd "$ROOT/work" || exit 1
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$ROOT/work/src:$ROOT/work"
PY="$ROOT/tpu-beam-venv/bin/python"
OUT="$ROOT/results"
sha256sum src/tpu_beam_search/beam_search_api.py src/tpu_beam_search/cli.py \
  validation/tpu_v5e4_flex_solved.py validation/tpu_v5e4_solved_capacity.py \
  validation/tpu_v5e4_flex_defaults.sh > "$OUT/defaults-source.sha256"

TPU_TEST_USE_API_DEFAULT=1 timeout --signal=TERM --kill-after=15s 15m "$PY" -u \
  validation/tpu_v5e4_flex_solved.py --parents-per-rank 1024 --solved-capacity 1024 \
  --output "$OUT/solved-api-default.json" > "$OUT/solved-api-default.log" 2>&1
rc=$?
echo "$rc" > "$OUT/solved-api-default.exit"
if [ "$rc" -ne 0 ]; then exit "$rc"; fi

start=$(date -u +%s)
timeout --signal=TERM --kill-after=15s 30m "$PY" -u -m tpu_beam_search.cli \
  --weights "$ROOT/model/weights" --puzzle-info "$ROOT/model/puzzle_info.json" \
  --scramble='U,F,D,L,B,DR,FR,R,DL,BR,FL,BL,-U,-FR,-B,-R,-L,-BL,-DL,-F' \
  --beam 16384 --max-depth 26 --parent-batch 4 --inference-batch 128 \
  --bank-capacity 8192 --resident-shards 2 --scoring-precision fp16_precise \
  --experimental-ring-slots 4 --experimental-live-schedule --experimental-tiled-transport \
  --zobrist-scheme numpy --seed 20261115 --output "$OUT/trained-default.json" \
  > "$OUT/trained-default.log" 2>&1
rc=$?
echo "$rc" > "$OUT/trained-default.exit"
echo "$(( $(date -u +%s) - start ))" > "$OUT/trained-default-wall-seconds"
exit "$rc"
