#!/usr/bin/env bash
# This is the same wheel install used by the TPU worker.
set -euo pipefail
root=$1
export UV_CACHE_DIR="$root/uv-cache"
"$root/tools/bin/uv" pip install --python "$root/venv/bin/python" --no-deps .
mkdir -p "$root/installed"
cd "$root/installed"
unset PYTHONPATH
cube=(cube555 --row 40 --beam 1000 --max-steps 4 --cache-dir "$root/data" --check-inputs)
if [[ "${TPUBS_TRY_PACKAGE:-}" == 1 ]]; then
    # Run the user-facing, self-contained install from the immutable archive.
    "$root/tools/bin/uv" tool run --python 3.12 --with 'torch==2.8.0+cpu' \
        --index https://download.pytorch.org/whl/cpu \
        --from "tpu-beam-search[tpu,cube555] @ https://github.com/$GITHUB_REPOSITORY/archive/$GITHUB_SHA.tar.gz" \
        tpubeam "${cube[@]}"
else
    "$root/venv/bin/tpubeam" "${cube[@]}"
fi
cat > graph.json <<'JSON'
{"goal":[0,1,2,3],"start":[1,0,3,2],"generators":{"left":[1,0,2,3],"right":[0,1,3,2]}}
JSON
"$root/venv/bin/tpubeam" solve graph.json --beam 4 --max-steps 2 --cpu --timings --verify-frontier \
    --cache-dir "$root/data" --output result.json
"$root/venv/bin/tpubeam" solve graph.json --beam 4 --max-steps 2 --cpu --timings --plan \
    --cache-dir "$root/data" --output plan.json
"$root/venv/bin/python" - <<'PY'
import json
result = json.load(open("result.json"))
assert result["delivery_observation_saved"]
assert json.load(open("plan.json"))["delivery_selection"]["observed_reference_cases"] == 1
case, = result["searches"]
assert case["status"] == "stop" and case["replayed"] == 1
assert sorted(case["paths"][0]) == ["left", "right"]
assert case["layers"][0]["counts"] == [2]
assert case["verification"]["checked_links"] == case["verification"]["final_rows"] == 2
PY
