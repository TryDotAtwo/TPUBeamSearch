#!/bin/bash
set -euo pipefail
ROOT=/opt/tpu-beam-run
RESULTS="$ROOT/results"
SHA=07d89f7bf4c7dc368603a9b3852932046655de0d04253d56c1cd4934080bfeb4
echo "$SHA  /tmp/megaminx-native-20261114.tar.gz" | sha256sum -c -
mkdir -p "$ROOT/megaminx-native"
tar -xzf /tmp/megaminx-native-20261114.tar.gz -C "$ROOT/megaminx-native"
cp /tmp/tpu_v5e4_megaminx.py "$ROOT/work/validation/tpu_v5e4_megaminx.py"
cd "$ROOT/work"
sha256sum validation/tpu_v5e4_megaminx.py src/tpu_beam_search/beam_search_api.py \
  src/tpu_beam_search/beam_model_depth.py src/tpu_beam_search/stream1_cutlass_bf16.py \
  src/tpu_beam_search/beam_stream2.py > "$RESULTS/megaminx-v1-sources.sha256"
export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1
set +e
timeout --signal=TERM --kill-after=20s 8m "$ROOT/tpu-beam-venv/bin/python" -u \
  validation/tpu_v5e4_megaminx.py --input "$ROOT/megaminx-native" --bundle-sha256 "$SHA" \
  --output "$RESULTS/megaminx-v1.json" > "$RESULTS/megaminx-v1.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$RESULTS/megaminx-v1.exit"
exit "$rc"
