#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
mkdir -p "$RESULTS" "$ROOT/work"
trap 'rc=$?; printf "%s\n" "$rc" > "$RESULTS/bootstrap-exit-code"' EXIT
echo extracting > "$RESULTS/stage"
tar xzf "$ROOT/tpubeam-correctness.tar.gz" -C "$ROOT/work" || exit 10
cd "$ROOT/work" || exit 11
sha256sum -c SHA256SUMS > "$RESULTS/source-check.log" || exit 12
echo installing-python-and-jax > "$RESULTS/stage"
if command -v python3.11 >/dev/null 2>&1 && python3.11 -m venv "$ROOT/tpu-beam-venv"; then
  timeout --signal=TERM --kill-after=15s 5m "$ROOT/tpu-beam-venv/bin/python" -m pip install \
    --disable-pip-version-check 'jax[tpu]==0.10.2' 'pytest==8.4.2' || exit 14
else
  timeout --signal=TERM --kill-after=15s 2m bash -o pipefail -c \
    'curl -LsSf --retry 5 https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$1/.local/bin" sh' _ "$ROOT" || exit 15
  timeout --signal=TERM --kill-after=15s 3m "$ROOT/.local/bin/uv" python install 3.11 || exit 16
  "$ROOT/.local/bin/uv" venv --python 3.11 "$ROOT/tpu-beam-venv" || exit 17
  timeout --signal=TERM --kill-after=15s 5m "$ROOT/.local/bin/uv" pip install \
    --python "$ROOT/tpu-beam-venv/bin/python" 'jax[tpu]==0.10.2' 'pytest==8.4.2' || exit 18
fi
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$ROOT/work/src:$ROOT/work"
echo fixed-depth-large > "$RESULTS/stage"
timeout --signal=TERM --kill-after=15s 10m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_fixed_depth.py --parent-capacity 4096 --parent-batch 16 \
  --bank-capacity 2048 --beam-width 1024 --saturated-scores --require-pressure \
  --output "$RESULTS/fixed-depth-large.json" > "$RESULTS/fixed-depth-large.log" 2>&1
fixed_rc=$?
printf '%s\n' "$fixed_rc" > "$RESULTS/fixed-depth-large.exit"
echo first-stop-suite > "$RESULTS/stage"
"$ROOT/tpu-beam-venv/bin/python" -u -m validation.tpu_v5e4_first_stop_suite \
  --output "$RESULTS" --case-timeout 105
suite_rc=$?
printf '%s\n' "$suite_rc" > "$RESULTS/suite.exit"
echo complete > "$RESULTS/stage"
if [ "$fixed_rc" -ne 0 ] || [ "$suite_rc" -ne 0 ]; then exit 1; fi
exit 0
