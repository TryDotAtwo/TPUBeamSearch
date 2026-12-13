#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/work"
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
PY="$ROOT/tpu-beam-venv/bin/python"
if [ "$(cat "$RESULTS/independent-model-stage")" != complete ]; then exit 10; fi
cd "$WORK" || exit 11
tar xzf /tmp/tpubeam-prefetch-d3845e29.tar.gz -C "$WORK" || exit 12
sha256sum -c PREFETCH-SHA256SUMS > "$RESULTS/prefetch-source-check.log" || exit 13
echo prefetch-trained > "$RESULTS/prefetch-stage"
start=$(date -u +%s)
timeout --signal=TERM --kill-after=15s 35m "$PY" -u -m tpu_beam_search.cli \
  --weights "$ROOT/model/weights" --puzzle-info "$ROOT/model/puzzle_info.json" \
  --scramble='U,F,D,L,B,DR,FR,R,DL,BR,FL,BL,-U,-FR,-B,-R,-L,-BL,-DL,-F' \
  --beam 16384 --max-depth 26 --parent-batch 4 --inference-batch 128 \
  --bank-capacity 8192 --resident-shards 2 --scoring-precision fp16_precise \
  --experimental-ring-slots 4 --experimental-live-schedule --experimental-tiled-transport \
  --experimental-async-history --experimental-pipeline-tiles --experimental-independent-s2 \
  --experimental-prefetch-score-groups --zobrist-scheme numpy --seed 20261115 \
  --output "$RESULTS/prefetch-trained.json" > "$RESULTS/prefetch-trained.log" 2>&1
rc=$?
echo "$rc" > "$RESULTS/prefetch-trained.exit"
echo "$(( $(date -u +%s) - start ))" > "$RESULTS/prefetch-trained-wall-seconds"
if [ "$rc" -eq 0 ]; then echo complete > "$RESULTS/prefetch-stage"; fi
exit "$rc"
