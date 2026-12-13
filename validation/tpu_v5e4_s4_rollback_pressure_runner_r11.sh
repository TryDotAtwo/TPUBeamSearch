#!/bin/bash
set -u -o pipefail

ROOT=/opt/tpu-beam-run
WORK="$ROOT/work/s2-ready-s2-ready3-20261117-02"
RESULTS="$ROOT/results/s4-peer-dma-rollback-pressure-20261118-r11"
mkdir -p "$RESULTS"
trap 'rc=$?; printf "%s\n" "$rc" > "$RESULTS/runner.exit"; date -u +%FT%TZ > "$RESULTS/finished.utc"' EXIT

cd "$WORK" || exit 10
cat > "$RESULTS/source-manifest.sha256" <<'EOF'
320c842acdf073ae110070c2467706a528d86a16b9f676fb065c076aff409a5f  src/tpu_beam_search/beam_ring_round.py
20d3467a7f68991a448da9508ee73a8a5b59213cfbf8cd43d273b772540312cf  src/tpu_beam_search/beam_fixed_score_depth.py
350ee86ad263db2ffc86d960b963a8a051754f0f271906e59dc5b26d262093b0  src/tpu_beam_search/beam_search_api.py
a6b263a8bbe37e44735528a367da5533233d24594c72c369c4ca872aa4e129b0  validation/tpu_v5e4_s4_peer_dma_probe.py
b210ed73cfeb553e2eea99df0b6274890b7c067c346aaccdd2c1c33bfc9972dd  validation/tpu_v5e4_s2_prefetch_pressure.py
de878da5ef717655a0c55a9cd78454f99b5f2a54b4613b836ae7928aec88b14c  validation/tpu_v5e4_fixed_depth.py
91caa49dc4aa7924d7e703b17dd14975ae893c73a193ec76df2315397e3176b2  validation/tpu_v5e4_s2_denied_probe.py
EOF
printf '%s\n' 'pressure-0' > "$RESULTS/stage"
sha256sum -c "$RESULTS/source-manifest.sha256" > "$RESULTS/source-check.log" || exit 11

PY="$ROOT/tpu-beam-venv/bin/python"
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 TPU_TEST_S2_OVERLAP=1 TPU_TEST_BOUNDED_LIVE=1
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests"

run_case() {
  name="$1"; mode="$2"; enabled="$3"; spread="$4"
  printf '%s\n' "$name" > "$RESULTS/stage"
  export TPU_TEST_S4_PEER_DMA="$enabled" TPU_TEST_SCORE_SPREAD="$spread"
  start=$(date -u +%s)
  if [ "$mode" = pressure ]; then
    timeout --signal=TERM --kill-after=15s 12m "$PY" -u -m validation.tpu_v5e4_s4_peer_dma_probe \
      "$mode" --parent-capacity 65536 --parent-batch 16 --bank-capacity 2048 --beam-width 1024 \
      --saturated-scores --tied-winner-scores --require-pressure \
      --output "$RESULTS/$name.json" > "$RESULTS/$name.log" 2>&1
  else
    timeout --signal=TERM --kill-after=15s 12m "$PY" -u -m validation.tpu_v5e4_s4_peer_dma_probe \
      "$mode" "$RESULTS/$name.json" > "$RESULTS/$name.log" 2>&1
  fi
  rc=$?
  printf '%s\n' "$rc" > "$RESULTS/$name.exit"
  printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/$name.wall-seconds"
  return "$rc"
}

run_case pressure-0 pressure 0 1 || true
run_case pressure-1 pressure 1 1 || true
run_case denied-0 denied 0 0 || true
run_case denied-1 denied 1 0 || true

printf '%s\n' compare > "$RESULTS/stage"
"$PY" "$RESULTS/compare_r11.py" "$RESULTS" "$RESULTS/comparison.json" \
  > "$RESULTS/comparison.log" 2>&1
compare_rc=$?
printf '%s\n' "$compare_rc" > "$RESULTS/comparison.exit"
printf '%s\n' complete > "$RESULTS/stage"
exit "$compare_rc"
