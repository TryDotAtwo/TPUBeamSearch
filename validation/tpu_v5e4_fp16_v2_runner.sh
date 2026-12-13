#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
mkdir -p "$RESULTS" "$ROOT/work" "$ROOT/model"
trap 'rc=$?; printf "%s\n" "$rc" > "$RESULTS/bootstrap-exit-code"' EXIT
echo extracting > "$RESULTS/stage"
tar xzf "$ROOT/tpubeam-fp16-precise.tar.gz" -C "$ROOT/work" || exit 10
cd "$ROOT/work" || exit 11
sha256sum -c SHA256SUMS > "$RESULTS/source-check.log" || exit 12
tar xzf "$ROOT/tpubeam-fp16-overlay.tar.gz" -C "$ROOT/work" || exit 19
sha256sum -c OVERLAY-SHA256SUMS > "$RESULTS/overlay-check.log" || exit 21
tar xzf .local/megaminx-native-20261114.tar.gz -C "$ROOT/model" || exit 13
echo installing-python-and-jax > "$RESULTS/stage"
if command -v python3.11 >/dev/null 2>&1 && python3.11 -m venv "$ROOT/tpu-beam-venv"; then
  timeout --signal=TERM --kill-after=15s 5m "$ROOT/tpu-beam-venv/bin/python" -m pip install \
    --disable-pip-version-check 'jax[tpu]==0.10.2' || exit 14
else
  timeout --signal=TERM --kill-after=15s 90s bash -o pipefail -c \
    'curl -LsSf --retry 5 https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$1/.local/bin" sh' _ "$ROOT" || exit 15
  timeout --signal=TERM --kill-after=15s 2m "$ROOT/.local/bin/uv" python install 3.11 || exit 16
  "$ROOT/.local/bin/uv" venv --python 3.11 "$ROOT/tpu-beam-venv" || exit 17
  timeout --signal=TERM --kill-after=15s 5m "$ROOT/.local/bin/uv" pip install \
    --python "$ROOT/tpu-beam-venv/bin/python" 'jax[tpu]==0.10.2' || exit 18
fi
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$ROOT/work/src:$ROOT/work"
echo numerical-overflow-edge > "$RESULTS/stage"
timeout --signal=TERM --kill-after=15s 2m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_fp16_overflow.py --output "$RESULTS/overflow.json" > "$RESULTS/overflow.log" 2>&1
overflow_rc=$?
printf '%s\n' "$overflow_rc" > "$RESULTS/overflow.exit"
echo comparing-4096-reachable-parents > "$RESULTS/stage"
timeout --signal=TERM --kill-after=15s 8m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/compare_fp16_precise.py --platform tpu --count 4096 --batch 1024 \
  --bundle .local/megaminx-native-20261114.tar.gz \
  --bundle-manifest .local/megaminx-native-20261114.tar.manifest.json \
  --parents-dir test_results/native-cuda-megaminx-wide-20261114 \
  --tpu-baseline-dir test_results/v5e4-suite-ecd8fac3 \
  --output-dir "$ROOT/score-comparison" > "$RESULTS/scoring.log" 2>&1
score_rc=$?
printf '%s\n' "$score_rc" > "$RESULTS/scoring.exit"
if [ -f "$ROOT/score-comparison/report.json" ]; then cp "$ROOT/score-comparison/report.json" "$RESULTS/scoring.json"; fi
if [ -f "$ROOT/score-comparison/scores.npz" ]; then cp "$ROOT/score-comparison/scores.npz" "$RESULTS/scoring.npz"; fi
echo megaminx-beam-16384 > "$RESULTS/stage"
timeout --signal=TERM --kill-after=15s 14m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_fp16_search.py --input "$ROOT/model" \
  --bundle-sha256 07d89f7bf4c7dc368603a9b3852932046655de0d04253d56c1cd4934080bfeb4 \
  --output "$RESULTS/search.json" --stress --beam 16384 \
  --parent-capacity 4096 --bank-capacity 8192 --resident-shards 2 --inference-batch 128 \
  --max-depth 26 --scramble-indices 0,4,2,8,6,10,14,20,22,16,18,12,1,15,7,21,9,13,23,5 \
  > "$RESULTS/search.log" 2>&1
search_rc=$?
printf '%s\n' "$search_rc" > "$RESULTS/search.exit"
echo complete > "$RESULTS/stage"
if [ "$overflow_rc" -ne 0 ] || [ "$score_rc" -ne 0 ] || [ "$search_rc" -ne 0 ]; then exit 20; fi
exit 0
