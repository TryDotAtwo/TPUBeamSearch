#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
WORK="$ROOT/work"
RESULTS="$ROOT/results"
MODEL="$ROOT/current-megaminx-model"
mkdir -p "$RESULTS" "$MODEL"
echo current-megaminx-setup > "$RESULTS/stage-current-megaminx"
cd "$WORK" || exit 11
sha256sum -c SHA256SUMS > "$RESULTS/current-megaminx-source-check.log" || exit 12
printf '%s  %s\n' 5cb8c4b57bdfa4c953a390fd279db7445c9614817c684932a7ac03decb6d77c7 /tmp/current-megaminx.py | sha256sum -c || exit 13
printf '%s  %s\n' 07d89f7bf4c7dc368603a9b3852932046655de0d04253d56c1cd4934080bfeb4 /tmp/current-megaminx-model.tar.gz | sha256sum -c || exit 14
cp /tmp/current-megaminx.py validation/tpu_v5e4_megaminx.py || exit 15
tar -xzf /tmp/current-megaminx-model.tar.gz -C "$MODEL" || exit 16
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK"
echo current-megaminx-search > "$RESULTS/stage-current-megaminx"
timeout --signal=TERM --kill-after=15s 9m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_megaminx.py --input "$MODEL" \
  --bundle-sha256 07d89f7bf4c7dc368603a9b3852932046655de0d04253d56c1cd4934080bfeb4 \
  --output "$RESULTS/current-megaminx20.json" --stress --beam 16384 \
  --parent-capacity 4096 --bank-capacity 8192 --resident-shards 2 --inference-batch 128 \
  --max-depth 26 --scramble-indices 0,4,2,8,6,10,14,20,22,16,18,12,1,15,7,21,9,13,23,5 \
  > "$RESULTS/current-megaminx20.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$RESULTS/current-megaminx20.exit"
echo complete > "$RESULTS/stage-current-megaminx"
exit "$rc"
