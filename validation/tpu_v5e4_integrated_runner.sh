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
tar xzf "$ROOT/tpubeam-integrated-overlay.tar.gz" -C "$ROOT/work" || exit 13
sha256sum -c INTEGRATED-SHA256SUMS > "$RESULTS/overlay-source-check.log" || exit 14
tar xzf .local/megaminx-native-20261114.tar.gz -C "$ROOT/model" || exit 15
echo installing > "$RESULTS/stage"
python3.11 -m venv "$ROOT/tpu-beam-venv" || exit 16
timeout --signal=TERM --kill-after=10s 4m "$ROOT/tpu-beam-venv/bin/python" -m pip install \
  --disable-pip-version-check 'jax[tpu]==0.10.2' 'pytest==8.4.2' || exit 17
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$ROOT/work/src:$ROOT/work"
echo fixed-integrated > "$RESULTS/stage"
start=$(date -u +%s)
timeout --signal=TERM --kill-after=10s 5m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_fixed_resident.py --parent-capacity 65536 --parent-batch 16 \
  --bank-capacity 2048 --beam-width 1024 --saturated-scores --require-pressure \
  --tied-winner-scores --output "$RESULTS/fixed-integrated.json" > "$RESULTS/fixed-integrated.log" 2>&1
fixed=$?
printf '%s\n' "$fixed" > "$RESULTS/fixed-integrated.exit"
printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/fixed-integrated-wall-seconds"
echo cli-integrated > "$RESULTS/stage"
start=$(date -u +%s)
timeout --signal=TERM --kill-after=10s 5m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_cli_resident.py --weights "$ROOT/model/weights" \
  --puzzle-info "$ROOT/model/puzzle_info.json" \
  --scramble='U,F,D,L,B,DR,FR,R,DL,BR,FL,BL,-U,-FR,-B,-R,-L,-BL,-DL,-F' \
  --beam 16384 --max-depth 26 --parent-batch 4 --inference-batch 128 \
  --bank-capacity 8192 --resident-shards 2 --scoring-precision fp16_precise \
  --zobrist-scheme numpy --seed 20261115 --output "$RESULTS/cli-integrated.json" \
  > "$RESULTS/cli-integrated.log" 2>&1
cli=$?
printf '%s\n' "$cli" > "$RESULTS/cli-integrated.exit"
printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/cli-integrated-wall-seconds"
echo complete > "$RESULTS/stage"
if [ "$fixed" -ne 0 ] || [ "$cli" -ne 0 ]; then exit 20; fi
exit 0
