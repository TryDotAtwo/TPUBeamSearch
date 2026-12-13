#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# != 1 ]]; then
    echo "usage: $0 RUN_DIR" >&2
    exit 64
fi
source_root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$1"
root=$(realpath "$1")
cd "$source_root"
runtime=${TORCHTPU_RUNTIME_ROOT:-$HOME/.cache/tpubs-torchtpu-0.3.0}
mkdir -p "$runtime"
export PYTHONPATH="$source_root/src:$source_root"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export UV_INSTALL_DIR="$runtime/bin" UV_PYTHON_INSTALL_DIR="$runtime/python"
export UV_CACHE_DIR="$runtime/wheels" UV_NO_MODIFY_PATH=1
export JAX_PLATFORMS=cpu
python="$runtime/venv/bin/python"
dataset="$root/cube555"
checkpoint="$dataset/model/q555_2k_BEST.pt"

stage() {
    local name=$1 limit=$2
    shift 2
    printf '%s %s start\n' "$(date -u +%FT%TZ)" "$name" | tee -a "$root/status.log"
    local rc=0
    timeout --signal=TERM --kill-after=15s "$limit" "$@" >"$root/$name.log" 2>&1 || rc=$?
    printf '%s %s exit=%s\n' "$(date -u +%FT%TZ)" "$name" "$rc" | tee -a "$root/status.log"
    return "$rc"
}

setup() {
    local uv="$UV_INSTALL_DIR/uv"
    if ! [[ -x "$uv" ]]; then
        curl -fsSL --retry 2 --max-time 120 https://astral.sh/uv/install.sh | sh
    fi
    if ! [[ -x "$python" ]]; then
        "$uv" python install 3.12
        "$uv" venv --python 3.12 "$runtime/venv"
    fi
    "$uv" pip install --python "$python" --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
    "$uv" pip install --python "$python" 'torch_tpu==0.3.0' 'jax==0.10.2' 'numpy==2.5.5'
    "$uv" pip check --python "$python"
}
export runtime python
export -f setup
stage install 1200s bash -c setup

release="$root/cube555-inputs.zip"
stage asset 300s curl -fsSL --retry 2 --max-time 180 \
    https://github.com/TryDotAtwo/MultiGPUBeamSearch/releases/download/cube555-inputs-20261001/cube555-inputs.zip \
    -o "$release"
"$python" - "$release" "$dataset" <<'PY'
import shutil
import sys
import zipfile
from pathlib import Path

with zipfile.ZipFile(sys.argv[1]) as archive:
    for name in ("model/puzzle_info.json", "model/q555_2k_BEST.pt", "competition/test.csv"):
        entries = [entry for entry in archive.namelist() if entry == name or entry.endswith("/" + name)]
        if len(entries) != 1:
            raise ValueError(f"expected exactly one {name}")
        destination = Path(sys.argv[2]) / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(entries[0]) as source, destination.open("wb") as out:
            shutil.copyfileobj(source, out)
PY

launch='import torch_tpu; import torch; from torch.distributed import run; torch.tpu.distributed.set_tpu_launch_env(); run.main()'
runner=("$python" -c "$launch" --standalone --nproc-per-node=4 -m benchmarks.beam_cube555_torchtpu
        --dataset "$dataset" --checkpoint "$checkpoint")

stage row40 850s "${runner[@]}" --row 40 --depth 4 --beam 1000 \
    --parents-per-ring 64 --shards 16 --bank 8192 --dirty-trigger 1024 \
    --final-chunk 256 --output "$root/row40.json"

frontier="$root/cube555-k1048576.u8"
stage input 300s "$python" - "$dataset/model/puzzle_info.json" "$frontier" <<'PY'
import sys
import numpy as np
from benchmarks.layernorm_quality import load_puzzle, make_legal_scrambles

puzzle = load_puzzle(sys.argv[1])
with open(sys.argv[2], "wb") as stream:
    for rank in range(4):
        scrambles = make_legal_scrambles(puzzle, batch=262144, seed=20261122 + rank,
                                          depth_choices=(20,))
        np.pad(scrambles.states, ((0, 0), (0, 10))).tofile(stream)
PY
printf '%s  %s\n' d2a3b30439264f339fe4fc28c6d850b26411dbf47cdb94c625184b9999492bf5 \
    "$frontier" | sha256sum --check
stage paired 2200s "${runner[@]}" --frontier "$frontier" --output "$root/paired-k1048576.json"
