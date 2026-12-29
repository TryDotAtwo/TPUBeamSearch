#!/usr/bin/env bash
# Isolate the notebook stack from the TPU image and the Actions runner.
set -euo pipefail
root=$1
mkdir -p "$root"
uv="$root/tools/bin/uv"
python="$root/venv/bin/python"
export UV_CACHE_DIR="$root/uv-cache"
install_torch() {
    "$uv" pip install --python "$python" --only-binary :all: \
        --index https://download.pytorch.org/whl/cpu torch==2.8.0+cpu
}
if [[ ${2:-} == --torch-only ]]; then
    install_torch
    exit 0
fi
if ! python3 -m pip --version >/dev/null 2>&1; then
    # Minimal accelerator images can omit pip. Install it on this disposable
    # VM only. A pre-existing interpreter and the search environment stay separate.
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-pip
fi
python3 -m pip install --quiet --disable-pip-version-check --target "$root/tools" uv
"$uv" venv --python 3.12 "$root/venv"
"$uv" pip install --python "$python" --only-binary :all: \
    jax==0.10.2 jaxlib==0.10.2 libtpu==0.0.42.1 zstandard==0.25.0 numpy==2.5.5
if [[ ${2:-} != --without-torch ]]; then
    install_torch
fi
