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
cli=("$root/venv/bin/tpubeam")
spec="$GITHUB_WORKSPACE/ops/tpu/request.json"
if jq -e '.case.prefix_tree' "$spec" >/dev/null; then
    b=$(jq -er '.case.prefix_tree[0]' "$spec")
    d=$(jq -er '.case.prefix_tree[1]' "$spec")
    k=$(( b**d ))
    jq -e --argjson k "$k" --argjson d "$d" \
        '.case.beam == $k and .case.depth == $d+2 and .case.verify_frontier' "$spec" >/dev/null
    prefix=$(jq -er '.case.parallel_prefix // 0' "$spec")
    root_prefix=$(jq -er '.case.root_prefix // 0' "$spec")
    example=("$root/venv/bin/python" "$GITHUB_WORKSPACE/examples/layered_graph.py" "$b" "$d"
             --parallel-prefix "$prefix" --root-prefix "$root_prefix")
    if jq -e '.case.implicit' "$spec" >/dev/null; then
        first=$(jq -er '.case.first // 0' "$spec")
        solve=("${example[@]}" --implicit --first "$first" --)
    else
        "${example[@]}" graph.npz
        solve=("${cli[@]}" solve graph.npz)
    fi
    "${solve[@]}" --cpu --plan --beam "$k" --max-steps "$((d+2))" \
        --cache-dir "$root/data" --output plan.json
    jq -e --argjson k "$k" --slurpfile spec "$spec" '.geometry.beam_width == $k and
        .graph.vertex_count > $k and
        (if $spec[0].case.implicit then (.graph.layout == "implicit" and .graph.edge_count == null)
         else .graph.edge_count > $k end)' plan.json
    jq '{graph:.graph, physical:.geometry.parents_per_slot, logical:.geometry.logical_parents_per_slot,
         rings:.geometry.work.rings, live_edges:.geometry.work.live_edges_upper_bound,
         certified:.geometry.reserve_certified}' plan.json
    if jq -e '.case.check_compact_csr' "$spec" >/dev/null; then
        # Do not buy this specific comparison if neither branch could differ.
        jq -e '.graph.layout == "csr" and .geometry.logical_parents_per_slot >
            .geometry.parents_per_slot' plan.json
    fi
    exit 0
fi
if n=$(jq -er '.case.star_positions' "$GITHUB_WORKSPACE/ops/tpu/request.json"); then
    k=$(( (n-1)*(n-2)+1 ))
    jq -e --argjson k "$k" '.case.beam == $k and .case.depth == 3 and .case.verify_frontier' \
        "$GITHUB_WORKSPACE/ops/tpu/request.json" >/dev/null
    copies=$(jq -er '.case.star_copies // 1' "$spec")
    "$root/venv/bin/python" "$GITHUB_WORKSPACE/examples/star_transpositions.py" "$n" \
        --copies "$copies" > star.json
    "${cli[@]}" solve star.json --cpu --plan --beam "$k" --max-steps 3 \
        --cache-dir "$root/data" --output plan.json
    jq -e --argjson n "$n" --argjson copies "$copies" '.graph.logical_width == $n * $copies and
        .graph.actions == $n-1 and .geometry.max_live_candidates ==
        .geometry.parents_per_slot * ($n-1) and .geometry.candidate_capacity >=
        .geometry.max_live_candidates' plan.json
    exit 0
fi
if jq -e '.case.export_cache' "$GITHUB_WORKSPACE/ops/tpu/request.json" >/dev/null; then
    "$root/venv/bin/python" "$GITHUB_WORKSPACE/ops/tpu/run_release_notebook.py" --check --revision "$GITHUB_SHA"
    if [[ "${TPUBS_TRY_PACKAGE:-}" == 1 ]]; then
        "$root/venv/bin/python" "$GITHUB_WORKSPACE/ops/tpu/cache_paths.py"
    fi
    # Exercise the actual pinned wheel and the no-compatible-TPU fallback.
    cli=("$root/tools/bin/uv" run "https://raw.githubusercontent.com/$GITHUB_REPOSITORY/$GITHUB_SHA/tpubeam.py")
    cube+=(--cache-seed missing.zip unused incompatible)
fi
if [[ "${TPUBS_TRY_PACKAGE:-}" == 1 ]]; then
    # Use the published script and the same isolated dependencies on every invocation.
    cli=("$root/tools/bin/uv" run "https://raw.githubusercontent.com/$GITHUB_REPOSITORY/$GITHUB_SHA/tpubeam.py")
fi
"${cli[@]}" "${cube[@]}" --output cube.json
jq -e '.status == "inputs_verified"' cube.json >/dev/null
if jq -e '.case.export_cache' "$GITHUB_WORKSPACE/ops/tpu/request.json" >/dev/null; then
    jq -e '.cache_seed.status == "incompatible"' cube.json >/dev/null
fi
if jq -e '.case.score_boundary' "$GITHUB_WORKSPACE/ops/tpu/request.json" >/dev/null; then
    "$root/venv/bin/python" -B "$GITHUB_WORKSPACE/ops/tpu/score_boundary.py" "$root/data"
fi
cat > graph.json <<'JSON'
{"goal":[0,1,2,3,4,5],"start":[1,0,3,2,5,4],"generators":{"left":[1,0,2,3,4,5],"middle":[0,1,3,2,4,5],"right":[0,1,2,3,5,4]}}
JSON
"${cli[@]}" solve graph.json --beam 3 --max-steps 3 --cpu --timings --verify-frontier \
    --cache-dir "$root/data" --output result.json
"${cli[@]}" solve graph.json --beam 3 --max-steps 3 --cpu --timings --plan --cache-stats \
    --cache-dir "$root/data" --output plan.json
if [[ "${TPUBS_TRY_PACKAGE:-}" == 1 ]]; then
    # Size only. The tiny permutation cannot saturate the device budget.
    "${cli[@]}" solve graph.json --beam max --max-steps 3 --cpu --plan \
        --hbm-budget-bytes 1073741824 --forecast-budget-seconds 41400 \
        --cache-dir "$root/data" --output capacity.json
    jq -e '(.status == "estimated") and (.searches == []) and (.hardware_verified == false)
      and (.geometry.beam_width > 8) and (.full_input_layers_upper_bound == 0)
      and (.observed_capacity.largest_replayed.beam == 3)
      and (.observed_capacity.time_budget.status == "no_matching_sample")' capacity.json >/dev/null
fi
"$root/venv/bin/python" - <<'PY'
import json
result = json.load(open("result.json"))
assert result["delivery_observation_saved"] and result["capacity_observation_saved"]
plan = json.load(open("plan.json"))
assert plan["delivery_selection"]["observed_reference_cases"] == 1
assert plan["observed_capacity"]["largest_committed"]["beam"] == 3
assert plan["observed_capacity"]["latest_for_layout"]["status"] == "stop"
assert plan["cache_stats"]["used_keys"] >= plan["cache_stats"]["missed_keys"]
case, = result["searches"]
assert case["status"] == "stop" and case["replayed"] == 1
assert sorted(case["paths"][0]) == ["left", "middle", "right"]
assert case["layers"][0]["counts"] == [3]
assert case["verification"]["checked_links"] == 6 and case["verification"]["final_rows"] == 3
PY
