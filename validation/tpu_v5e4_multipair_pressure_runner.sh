#!/bin/bash
set -u -o pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
WORK="$ROOT/work"
cd "$WORK" || exit 10
echo waiting-for-primary-suite > "$RESULTS/multipair-pressure-stage"
for ((attempt=0; attempt<240; attempt++)); do
  if [[ -f "$RESULTS/stage" ]] && [[ "$(cat "$RESULTS/stage")" == complete ]]; then
    break
  fi
  sleep 10
done
if [[ "$(cat "$RESULTS/stage" 2>/dev/null)" != complete ]]; then
  echo primary-suite-did-not-complete > "$RESULTS/multipair-pressure-stage"
  exit 11
fi
cp validation/tpu_v5e4_independent_s4_multipair_pressure.py "$RESULTS/multipair-pressure-wrapper.py"
cp validation/compare_v5e4_multipair_pressure.py "$RESULTS/multipair-pressure-comparator.py"
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_S2_OVERLAP=1 TPU_TEST_BOUNDED_LIVE=1
export TPU_TEST_SCORE_SPREAD=1 PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
PY="$ROOT/tpu-beam-venv/bin/python"
for enabled in 0 1; do
  export TPU_TEST_INDEPENDENT_S4="$enabled"
  name="multipair-pressure-$enabled"
  echo "$name" > "$RESULTS/multipair-pressure-stage"
  start=$(date -u +%s)
  timeout --signal=TERM --kill-after=15s 18m "$PY" -u \
    -m validation.tpu_v5e4_independent_s4_multipair_pressure pressure \
    --parent-capacity 65536 --parent-batch 16 --bank-capacity 512 --beam-width 1024 \
    --saturated-scores --tied-winner-scores --require-pressure \
    --output "$RESULTS/$name.json" > "$RESULTS/$name.log" 2>&1
  printf '%s\n' "$?" > "$RESULTS/$name.exit"
  printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/$name-wall-seconds"
done
echo comparing > "$RESULTS/multipair-pressure-stage"
"$PY" validation/compare_v5e4_multipair_pressure.py "$RESULTS" \
  > "$RESULTS/multipair-pressure-compare.log" 2>&1
printf '%s\n' "$?" > "$RESULTS/multipair-pressure-compare.exit"
echo complete > "$RESULTS/multipair-pressure-stage"
