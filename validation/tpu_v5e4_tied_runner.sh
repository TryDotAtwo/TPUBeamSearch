#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
mkdir -p "$RESULTS" "$ROOT/work"
trap 'rc=$?; printf "%s\n" "$rc" > "$RESULTS/bootstrap-exit-code"' EXIT
echo extracting > "$RESULTS/stage"
tar xzf "$ROOT/tpubeam-tied.tar.gz" -C "$ROOT/work" || exit 10
cd "$ROOT/work" || exit 11
sha256sum -c SHA256SUMS > "$RESULTS/source-check.log" || exit 12
echo installing-python-and-jax > "$RESULTS/stage"
if command -v python3.11 >/dev/null 2>&1 && python3.11 -m venv "$ROOT/tpu-beam-venv"; then
  timeout --signal=TERM --kill-after=15s 4m "$ROOT/tpu-beam-venv/bin/python" -m pip install \
    --disable-pip-version-check 'jax[tpu]==0.10.2' 'pytest==8.4.2' || exit 14
else
  timeout --signal=TERM --kill-after=15s 90s bash -o pipefail -c \
    'curl -LsSf --retry 5 https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$1/.local/bin" sh' _ "$ROOT" || exit 15
  timeout --signal=TERM --kill-after=15s 2m "$ROOT/.local/bin/uv" python install 3.11 || exit 16
  "$ROOT/.local/bin/uv" venv --python 3.11 "$ROOT/tpu-beam-venv" || exit 17
  timeout --signal=TERM --kill-after=15s 4m "$ROOT/.local/bin/uv" pip install \
    --python "$ROOT/tpu-beam-venv/bin/python" 'jax[tpu]==0.10.2' 'pytest==8.4.2' || exit 18
fi
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$ROOT/work/src:$ROOT/work"
run_case() {
  name="$1"
  parents="$2"
  echo "$name" > "$RESULTS/stage"
  timeout --signal=TERM --kill-after=15s 4m "$ROOT/tpu-beam-venv/bin/python" -u \
    validation/tpu_v5e4_fixed_depth.py --parent-capacity "$parents" --parent-batch 16 \
    --bank-capacity 2048 --beam-width 1024 --saturated-scores --require-pressure \
    --tied-winner-scores --output "$RESULTS/$name.json" > "$RESULTS/$name.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$RESULTS/$name.exit"
  return "$rc"
}
large_rc=0
run_case tied-halfmillion 65536 || large_rc=$?
small_rc=0
run_case tied-32768 4096 || small_rc=$?
echo complete > "$RESULTS/stage"
if [ "$large_rc" -ne 0 ] || [ "$small_rc" -ne 0 ]; then exit 1; fi
exit 0
