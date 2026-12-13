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
cp -a "$ROOT/work/src" "$ROOT/reference-src" || exit 13
tar xzf "$ROOT/tpubeam-architecture-overlay.tar.gz" -C "$ROOT/work" || exit 14
sha256sum -c ARCHITECTURE-SHA256SUMS > "$RESULTS/overlay-source-check.log" || exit 15
for name in stream1_fp16_precise.py stream1_fp16_bitround.py fp16_rounding.py; do
  cp "$ROOT/work/src/tpu_beam_search/$name" "$ROOT/reference-src/tpu_beam_search/$name" || exit 16
done
tar xzf .local/megaminx-native-20261114.tar.gz -C "$ROOT/model" || exit 17
echo installing-python-and-jax > "$RESULTS/stage"
if command -v python3.11 >/dev/null 2>&1 && python3.11 -m venv "$ROOT/tpu-beam-venv"; then
  timeout --signal=TERM --kill-after=15s 5m "$ROOT/tpu-beam-venv/bin/python" -m pip install \
    --disable-pip-version-check 'jax[tpu]==0.10.2' || exit 18
else
  timeout --signal=TERM --kill-after=15s 90s bash -o pipefail -c \
    'curl -LsSf --retry 5 https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$1/.local/bin" sh' _ "$ROOT" || exit 19
  timeout --signal=TERM --kill-after=15s 2m "$ROOT/.local/bin/uv" python install 3.11 || exit 20
  "$ROOT/.local/bin/uv" venv --python 3.11 "$ROOT/tpu-beam-venv" || exit 21
  timeout --signal=TERM --kill-after=15s 5m "$ROOT/.local/bin/uv" pip install \
    --python "$ROOT/tpu-beam-venv/bin/python" 'jax[tpu]==0.10.2' || exit 22
fi
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1
SCRAMBLE='U,F,D,L,B,DR,FR,R,DL,BR,FL,BL,-U,-FR,-B,-R,-L,-BL,-DL,-F'
run_search() {
  label="$1"
  source_dir="$2"
  echo "search-$label" > "$RESULTS/stage"
  start=$(date -u +%s)
  PYTHONPATH="$source_dir:$ROOT/work" timeout --signal=TERM --kill-after=15s 8m \
    "$ROOT/tpu-beam-venv/bin/python" -u -m tpu_beam_search.cli \
    --weights "$ROOT/model/weights" --puzzle-info "$ROOT/model/puzzle_info.json" \
    --scramble="$SCRAMBLE" --beam 16384 --max-depth 26 --parent-batch 4 \
    --inference-batch 128 --bank-capacity 8192 --resident-shards 2 \
    --scoring-precision fp16_precise --zobrist-scheme numpy --seed 20261115 \
    --output "$RESULTS/search-$label.json" > "$RESULTS/search-$label.log" 2>&1
  rc=$?
  end=$(date -u +%s)
  printf '%s\n' "$rc" > "$RESULTS/search-$label.exit"
  printf '%s\n' "$((end-start))" > "$RESULTS/search-$label-wall-seconds"
}
run_search candidate "$ROOT/work/src"
candidate_rc=$rc
run_search reference "$ROOT/reference-src"
reference_rc=$rc
echo complete > "$RESULTS/stage"
if [ "$candidate_rc" -ne 0 ] || [ "$reference_rc" -ne 0 ]; then exit 23; fi
exit 0
