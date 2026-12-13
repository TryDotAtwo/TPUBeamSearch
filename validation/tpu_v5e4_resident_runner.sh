#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
mkdir -p "$RESULTS" "$ROOT/work"
trap 'rc=$?; printf "%s\n" "$rc" > "$RESULTS/bootstrap-exit-code"' EXIT
echo extracting > "$RESULTS/stage"
tar xzf "$ROOT/tpubeam-base.tar.gz" -C "$ROOT/work" || exit 10
cd "$ROOT/work" || exit 11
sha256sum -c SHA256SUMS > "$RESULTS/base-source-check.log" || exit 12
tar xzf "$ROOT/tpubeam-resident-overlay.tar.gz" -C "$ROOT/work" || exit 13
sha256sum -c RESIDENT-SHA256SUMS > "$RESULTS/overlay-source-check.log" || exit 14
echo installing > "$RESULTS/stage"
python3.11 -m venv "$ROOT/tpu-beam-venv" || exit 15
timeout --signal=TERM --kill-after=10s 4m "$ROOT/tpu-beam-venv/bin/python" -m pip install \
  --disable-pip-version-check 'jax[tpu]==0.10.2' || exit 16
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$ROOT/work/src:$ROOT/work"
echo collector > "$RESULTS/stage"
timeout --signal=TERM --kill-after=10s 5m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_resident_collector.py --output "$RESULTS/collector.json" \
  > "$RESULTS/collector.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$RESULTS/collector.exit"
echo complete > "$RESULTS/stage"
if [ "$rc" -ne 0 ]; then exit 20; fi
exit 0
