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
tar xzf "$ROOT/tpubeam-flex-overlay.tar.gz" -C "$ROOT/work" || exit 13
sha256sum -c FLEX-SHA256SUMS > "$RESULTS/overlay-source-check.log" || exit 14
tar xzf .local/megaminx-native-20261114.tar.gz -C "$ROOT/model" || exit 15
echo installing > "$RESULTS/stage"
python3.11 -m venv "$ROOT/tpu-beam-venv" || exit 16
timeout --signal=TERM --kill-after=10s 6m "$ROOT/tpu-beam-venv/bin/python" -m pip install \
  --disable-pip-version-check 'jax[tpu]==0.10.2' 'pytest==8.4.2' || exit 17
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 PYTHONPATH="$ROOT/work/src:$ROOT/work"
PY="$ROOT/tpu-beam-venv/bin/python"

run_case() {
  name="$1"; limit="$2"; shift 2
  echo "$name" > "$RESULTS/stage"
  start=$(date -u +%s)
  timeout --signal=TERM --kill-after=15s "$limit" "$PY" -u "$@" \
    > "$RESULTS/$name.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$RESULTS/$name.exit"
  printf '%s\n' "$(( $(date -u +%s) - start ))" > "$RESULTS/$name-wall-seconds"
  return "$rc"
}

run_case transport-512 10m validation/tpu_v5e4_flex_transport.py --capacity 512 \
  --output "$RESULTS/transport-512.json" || exit 21
run_case transport-4096 15m validation/tpu_v5e4_flex_transport.py --capacity 4096 \
  --output "$RESULTS/transport-4096.json" || exit 22
run_case ring-pressure 20m validation/tpu_v5e4_flex_ring.py --parent-capacity 4096 \
  --parent-batch 16 --bank-capacity 2048 --beam-width 256 --saturated-scores \
  --require-pressure --output "$RESULTS/ring-pressure.json" || exit 23
run_case ring-large 35m validation/tpu_v5e4_flex_ring.py --parent-capacity 65536 \
  --parent-batch 16 --bank-capacity 2048 --beam-width 1024 --saturated-scores \
  --tied-winner-scores --require-pressure --output "$RESULTS/ring-large.json" || exit 24
run_case trained-search 30m -m tpu_beam_search.cli --weights "$ROOT/model/weights" \
  --puzzle-info "$ROOT/model/puzzle_info.json" \
  --scramble='U,F,D,L,B,DR,FR,R,DL,BR,FL,BL,-U,-FR,-B,-R,-L,-BL,-DL,-F' \
  --beam 16384 --max-depth 26 --parent-batch 4 --inference-batch 128 \
  --bank-capacity 8192 --resident-shards 2 --scoring-precision fp16_precise \
  --experimental-ring-slots 4 --experimental-live-schedule --experimental-tiled-transport \
  --zobrist-scheme numpy --seed 20261115 --output "$RESULTS/trained-search.json" || exit 25
echo complete > "$RESULTS/stage"
exit 0
