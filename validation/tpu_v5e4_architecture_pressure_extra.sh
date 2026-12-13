#!/bin/bash
# Extra source-bound fixed-score pressure case on the already-running VM.
set -eu -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
trap 'rc=$?; printf "%s\n" "$rc" > "$RESULTS/pressure-fixed.exit"' EXIT
echo waiting-for-searches > "$RESULTS/pressure-fixed-stage"
while [ "$(cat "$RESULTS/stage" 2>/dev/null || true)" != complete ]; do
  if [ "$(date -u +%s)" -ge 1794829470 ]; then
    echo no-time-left > "$RESULTS/pressure-fixed-stage"
    exit 90
  fi
  sleep 3
done
echo preparing > "$RESULTS/pressure-fixed-stage"
echo '1b8b7c5e1308f9a913ec376391ef3cb95f70ec8c56f53479ed5dcc72e5a045aa  /tmp/codex-fixed-b7e6c421.py' | sha256sum -c
echo '566903d43b6684a3757b4c8419f6ad25f7d1982e621b359bdd88ed9ee6691177  /tmp/codex-hash-b7e6c421.py' | sha256sum -c
mkdir -p "$ROOT/work/validation" "$ROOT/work/tests"
install -m 644 /tmp/codex-fixed-b7e6c421.py "$ROOT/work/validation/tpu_v5e4_fixed_depth.py"
install -m 644 /tmp/codex-hash-b7e6c421.py "$ROOT/work/tests/test_beam_hash.py"
timeout --signal=TERM --kill-after=5s 45s "$ROOT/tpu-beam-venv/bin/python" -m pip install --disable-pip-version-check pytest==8.4.2
cd "$ROOT/work"
echo running > "$RESULTS/pressure-fixed-stage"
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$ROOT/work/src:$ROOT/work"
timeout --signal=TERM --kill-after=5s 150s "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_fixed_depth.py --parent-capacity 65536 --parent-batch 16 \
  --bank-capacity 2048 --beam-width 1024 --saturated-scores --require-pressure \
  --tied-winner-scores --output "$RESULTS/pressure-fixed.json"
echo complete > "$RESULTS/pressure-fixed-stage"
