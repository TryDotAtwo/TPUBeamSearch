#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
cd "$ROOT/work" || exit 10
sha256sum -c BITROUND-SHA256SUMS > "$RESULTS/bitround-source-check.log" || exit 11
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$ROOT/work/src:$ROOT/work"
echo bitround-scalar-probe > "$RESULTS/bitround-stage"
timeout --signal=TERM --kill-after=15s 2m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_fp16_rounding_probe.py --output "$RESULTS/bitround-probe.json" \
  > "$RESULTS/bitround-probe.log" 2>&1
probe_rc=$?
printf '%s\n' "$probe_rc" > "$RESULTS/bitround-probe.exit"
if [ "$probe_rc" -ne 0 ]; then echo failed-probe > "$RESULTS/bitround-stage"; exit 12; fi
if ! "$ROOT/tpu-beam-venv/bin/python" -c \
  'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(r["methods"]["bitround"]["mismatches"] != 0)' \
  "$RESULTS/bitround-probe.json"; then
  echo bitround-mismatch > "$RESULTS/bitround-stage"
  exit 13
fi
echo bitround-4096-parents > "$RESULTS/bitround-stage"
timeout --signal=TERM --kill-after=15s 6m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/compare_fp16_bitround.py --platform tpu --count 4096 --batch 1024 \
  --bundle .local/megaminx-native-20261114.tar.gz \
  --bundle-manifest .local/megaminx-native-20261114.tar.manifest.json \
  --parents-dir test_results/native-cuda-megaminx-wide-20261114 \
  --tpu-baseline-dir test_results/v5e4-suite-ecd8fac3 \
  --output-dir "$ROOT/score-bitround" > "$RESULTS/bitround-scoring.log" 2>&1
score_rc=$?
printf '%s\n' "$score_rc" > "$RESULTS/bitround-scoring.exit"
if [ -f "$ROOT/score-bitround/report.json" ]; then cp "$ROOT/score-bitround/report.json" "$RESULTS/bitround-scoring.json"; fi
if [ -f "$ROOT/score-bitround/scores.npz" ]; then cp "$ROOT/score-bitround/scores.npz" "$RESULTS/bitround-scoring.npz"; fi
echo bitround-megaminx-beam-16384 > "$RESULTS/bitround-stage"
timeout --signal=TERM --kill-after=15s 10m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_fp16_bitround_search.py --input "$ROOT/model" \
  --bundle-sha256 07d89f7bf4c7dc368603a9b3852932046655de0d04253d56c1cd4934080bfeb4 \
  --output "$RESULTS/bitround-search.json" --stress --beam 16384 \
  --parent-capacity 4096 --bank-capacity 8192 --resident-shards 2 --inference-batch 128 \
  --max-depth 26 --scramble-indices 0,4,2,8,6,10,14,20,22,16,18,12,1,15,7,21,9,13,23,5 \
  > "$RESULTS/bitround-search.log" 2>&1
search_rc=$?
printf '%s\n' "$search_rc" > "$RESULTS/bitround-search.exit"
echo complete > "$RESULTS/bitround-stage"
if [ "$score_rc" -ne 0 ] || [ "$search_rc" -ne 0 ]; then exit 14; fi
