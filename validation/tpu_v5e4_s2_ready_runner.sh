#!/bin/bash
set -u -o pipefail

ROOT=/opt/tpu-beam-run
RUN_ID="${1:?run ID required}"
BUCKET_URI="${2:?result bucket prefix required}"
ARCHIVE_URI="${3:?source archive URI required}"
EXPECTED_ARCHIVE_SHA256="${4:?expected archive SHA256 required}"
RESULTS="$ROOT/results/$RUN_ID"
WORK="$ROOT/work/s2-ready-$RUN_ID"
ARCHIVE="$ROOT/s2-ready-$RUN_ID.tar.gz"
PY="$ROOT/tpu-beam-venv/bin/python"

mkdir -p "$RESULTS" "$ROOT/work"

storage_cp() {
  if command -v gcloud >/dev/null 2>&1; then
    gcloud storage cp "$1" "$2"
  elif command -v gsutil >/dev/null 2>&1; then
    gsutil cp "$1" "$2"
  else
    echo 'no Google Cloud Storage CLI on TPU VM' >&2
    return 127
  fi
}

upload_results() {
  local destination="$BUCKET_URI/results"
  if command -v gcloud >/dev/null 2>&1; then
    gcloud storage rsync --recursive "$RESULTS" "$destination"
  elif command -v gsutil >/dev/null 2>&1; then
    gsutil -m rsync -r "$RESULTS" "$destination"
  else
    echo 'no Google Cloud Storage CLI on TPU VM' >&2
    return 127
  fi
}

finish() {
  local rc=$?
  printf '%s\n' "exit-$rc" > "$RESULTS/stage"
  upload_results > "$ROOT/s2-ready-$RUN_ID-final-upload.log" 2>&1 || true
}
trap finish EXIT

echo downloading-source > "$RESULTS/stage"
storage_cp "$ARCHIVE_URI" "$ARCHIVE" || exit 10
actual_archive_sha256=$(sha256sum "$ARCHIVE" | awk '{print $1}')
printf '%s  %s\n' "$actual_archive_sha256" "$(basename "$ARCHIVE")" > "$RESULTS/archive-sha256.txt"
if [ "$actual_archive_sha256" != "$EXPECTED_ARCHIVE_SHA256" ]; then
  echo 'source archive digest mismatch' > "$RESULTS/stage"
  exit 11
fi
if [ -e "$WORK" ]; then
  echo 'refusing to reuse an existing work directory' > "$RESULTS/stage"
  exit 12
fi
mkdir "$WORK" || exit 13
tar xzf "$ARCHIVE" -C "$WORK" || exit 14
cd "$WORK" || exit 15
sha256sum -c SHA256SUMS > "$RESULTS/source-check.log" || exit 16
cp SHA256SUMS "$RESULTS/SHA256SUMS"

if [ ! -x "$PY" ]; then
  echo installing-python-and-jax > "$RESULTS/stage"
  if command -v python3.11 >/dev/null 2>&1 && python3.11 -m venv "$ROOT/tpu-beam-venv"; then
    timeout --signal=TERM --kill-after=15s 8m "$PY" -m pip install \
      --disable-pip-version-check 'jax[tpu]==0.10.2' || exit 17
  else
    timeout --signal=TERM --kill-after=15s 90s bash -o pipefail -c \
      'curl -LsSf --retry 5 https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$1/.local/bin" sh' _ "$ROOT" || exit 18
    timeout --signal=TERM --kill-after=15s 2m "$ROOT/.local/bin/uv" python install 3.11 || exit 19
    "$ROOT/.local/bin/uv" venv --python 3.11 "$ROOT/tpu-beam-venv" || exit 20
    timeout --signal=TERM --kill-after=15s 8m "$ROOT/.local/bin/uv" pip install \
      --python "$PY" 'jax[tpu]==0.10.2' || exit 21
  fi
fi
echo installing-pressure-oracle-dependencies > "$RESULTS/stage"
timeout --signal=TERM --kill-after=15s 5m "$PY" -m pip install \
  --disable-pip-version-check 'pytest==8.4.2' || exit 26

export JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1
export PYTHONPATH="$WORK/src:$WORK:$WORK/tests"
export TPU_TEST_SCORE_SPREAD=1 TPU_TEST_BOUNDED_LIVE=1

run_pressure() {
  local ready="$1"
  local name="pressure-s2ready-$ready"
  local start rc end
  printf '%s\n' "running-$name" > "$RESULTS/stage"
  start=$(date -u +%s)
  TPU_TEST_S2_OVERLAP=1 TPU_TEST_S2_READY_RINGS="$ready" \
    timeout --signal=TERM --kill-after=15s 90m "$PY" -u \
    validation/tpu_v5e4_s2_prefetch_pressure.py \
    --parent-capacity 65536 --parent-batch 16 --bank-capacity 2048 --beam-width 1024 \
    --saturated-scores --tied-winner-scores --require-pressure \
    --output "$RESULTS/$name.json" > "$RESULTS/$name.log" 2>&1
  rc=$?
  end=$(date -u +%s)
  printf '%s\n' "$rc" > "$RESULTS/$name.exit"
  printf '%s\n' "$((end-start))" > "$RESULTS/$name-wall-seconds"
  upload_results > "$ROOT/s2-ready-$RUN_ID-upload-$ready.log" 2>&1 || return 30
  return "$rc"
}

run_pressure 1 || exit 22
run_pressure 3 || exit 23

echo comparing-pressure-reports > "$RESULTS/stage"
"$PY" -u validation/tpu_v5e4_s2_ready_compare.py \
  "$RESULTS" "$RESULTS/comparison.json" > "$RESULTS/comparison.log" 2>&1 || exit 24
echo complete > "$RESULTS/stage"
upload_results > "$ROOT/s2-ready-$RUN_ID-upload-final.log" 2>&1 || exit 25
