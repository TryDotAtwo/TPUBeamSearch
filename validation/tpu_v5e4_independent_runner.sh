#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/work"
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
PY="$ROOT/tpu-beam-venv/bin/python"
cd "$WORK" || exit 11
tar xzf /tmp/tpubeam-independent-r1-d3845e29.tar.gz -C "$WORK" || exit 12
sha256sum -c INDEPENDENT-SHA256SUMS > "$RESULTS/independent-r1-source-check.log" || exit 13
run_case() {
  name="$1"; limit="$2"; shift 2
  echo "$name" > "$RESULTS/independent-r1-stage"
  start=$(date -u +%s)
  timeout --signal=TERM --kill-after=15s "$limit" "$PY" -u "$@" > "$RESULTS/$name.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$RESULTS/$name.exit"
  printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/$name-wall-seconds"
  return "$rc"
}
run_case independent-r1-faults 15m validation/tpu_v5e4_independent_faults.py || exit 21
run_case independent-r1-large 30m validation/tpu_v5e4_independent_ring.py --parent-capacity 65536 \
  --parent-batch 16 --bank-capacity 2048 --beam-width 1024 --saturated-scores \
  --tied-winner-scores --require-pressure --output "$RESULTS/independent-r1-large.json" || exit 22
run_case independent-r1-benchmark 25m validation/tpu_v5e4_independent_benchmark.py || exit 23
echo complete > "$RESULTS/independent-r1-stage"
