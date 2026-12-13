#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
mkdir -p "$RESULTS" "$ROOT/work" "$ROOT/model"
trap 'rc=$?; printf "%s\n" "$rc" > "$RESULTS/bootstrap-exit-code"' EXIT
echo extracting > "$RESULTS/stage"
tar xzf "$ROOT/tpubeam-base.tar.gz" -C "$ROOT/work" || exit 10
cd "$ROOT/work" || exit 11
sha256sum -c SHA256SUMS > "$RESULTS/base-source-check.log" || exit 12
tar xzf "$ROOT/tpubeam-stage-overlay.tar.gz" -C "$ROOT/work" || exit 13
sha256sum -c STAGES-SHA256SUMS > "$RESULTS/overlay-source-check.log" || exit 14
tar xzf .local/megaminx-native-20261114.tar.gz -C "$ROOT/model" || exit 15
echo installing-python-and-jax > "$RESULTS/stage"
if command -v python3.11 >/dev/null 2>&1 && python3.11 -m venv "$ROOT/tpu-beam-venv"; then
  timeout --signal=TERM --kill-after=15s 5m "$ROOT/tpu-beam-venv/bin/python" -m pip install \
    --disable-pip-version-check 'jax[tpu]==0.10.2' || exit 16
else
  timeout --signal=TERM --kill-after=15s 90s bash -o pipefail -c \
    'curl -LsSf --retry 5 https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$1/.local/bin" sh' _ "$ROOT" || exit 17
  timeout --signal=TERM --kill-after=15s 2m "$ROOT/.local/bin/uv" python install 3.11 || exit 18
  "$ROOT/.local/bin/uv" venv --python 3.11 "$ROOT/tpu-beam-venv" || exit 19
  timeout --signal=TERM --kill-after=15s 5m "$ROOT/.local/bin/uv" pip install \
    --python "$ROOT/tpu-beam-venv/bin/python" 'jax[tpu]==0.10.2' || exit 20
fi
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$ROOT/work/src:$ROOT/work"
echo layer-comparison > "$RESULTS/stage"
timeout --signal=TERM --kill-after=15s 4m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/compare_fp16_stages.py --platform tpu \
  --bundle .local/megaminx-native-20261114.tar.gz \
  --bundle-manifest .local/megaminx-native-20261114.tar.manifest.json \
  --fixture test_results/native-cuda-stages-20261115 \
  --cpu-reference test_results/fp16-stage-cpu-20261115/stages.npz \
  --prior-tpu test_results/v5e4-fp16-03b9e6a7/bitround-scoring.npz \
  --output-dir "$ROOT/stage-comparison" > "$RESULTS/layers.log" 2>&1
layers_rc=$?
printf '%s\n' "$layers_rc" > "$RESULTS/layers.exit"
if [ -f "$ROOT/stage-comparison/report.json" ]; then cp "$ROOT/stage-comparison/report.json" "$RESULTS/layers.json"; fi
if [ -f "$ROOT/stage-comparison/stages.npz" ]; then cp "$ROOT/stage-comparison/stages.npz" "$RESULTS/layers.npz"; fi

SCRAMBLE='U,F,D,L,B,DR,FR,R,DL,BR,FL,BL,-U,-FR,-B,-R,-L,-BL,-DL,-F'
run_cli() {
  name="$1"
  shift
  echo "cli-$name" > "$RESULTS/stage"
  timeout --signal=TERM --kill-after=15s 7m "$ROOT/tpu-beam-venv/bin/python" -u \
    -m tpu_beam_search.cli --weights "$ROOT/model/weights" --puzzle-info "$ROOT/model/puzzle_info.json" \
    --scramble="$SCRAMBLE" --beam 16384 --max-depth 26 --parent-batch 4 \
    --inference-batch 128 --bank-capacity 8192 --resident-shards 2 \
    --scoring-precision fp16_precise --output "$RESULTS/cli-$name.json" "$@" \
    > "$RESULTS/cli-$name.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$RESULTS/cli-$name.exit"
}
run_cli numpy --zobrist-scheme numpy --seed 20261115
numpy_rc=$rc
run_cli native --zobrist-scheme native --seed 3235823838
native_rc=$rc
echo complete > "$RESULTS/stage"
if [ "$layers_rc" -ne 0 ] || [ "$numpy_rc" -ne 0 ] || [ "$native_rc" -ne 0 ]; then exit 21; fi
exit 0
