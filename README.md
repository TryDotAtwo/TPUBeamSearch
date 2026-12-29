# TPUBeamSearch

Pallas/JAX port and TPU validation of the MultiGPUBeamSearch pipeline.

[Remote execution](docs/REMOTE_WORKFLOW.md#hosted-execution) uses GitHub Actions for Google Cloud TPU runs and publishes verified measurements to [Hugging Face](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results).

The [selection audit](docs/research/2026-12-27-selection-audit.md) follows decisions from the graph through TPU memory, communication and publication. See the [profile matrix](docs/TPU_SUPPORTED_PROFILES.md) for CPU, physical TPU and native CUDA comparisons.

## Run a search

**Kaggle.** Import [cube555_portable.ipynb](notebooks/cube555_portable.ipynb), select TPU, enable Internet and use **Run All**. Edit `ROWS` for more puzzles. The first example solves row 40. The notebook discovers all addressable local TPU devices and checks every solution by replay. No manual staging of model files is needed.

**Linux TPU host.** With [uv](https://docs.astral.sh/uv/), run the same release in a fresh environment. This installs the package and fetches the graph and model automatically.

```sh
uv run https://raw.githubusercontent.com/TryDotAtwo/TPUBeamSearch/7e0cd99a6d2052d9fce8078f61e036b80c62584a/tpubeam.py \
  cube555 --row 40 --beam 1048576 --max-steps 111 --cache-stats --timings \
  --cache-seed \
  https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/resolve/cd07af0f3282fe3d77712fbbfc64148eb709fbed/cube555/portable/52428063179/v5e8/tpubeamsearch-xla-cache.zip \
  94e2c92077ffeb594efe4148fd8c79c041dfc459d604277c04df5f005c826a8d \
  aae45be6a898850345788cc65db854d65bcf154d6f641b78c675581c1c77a000
```

The seed is executable code. Use a trusted release. Omit the entire `--cache-seed` option and its three arguments to compile locally. The installer skips a different target and verifies the archive digest before installing entries. Keep the writable cache for later invocations. JAX compiles any missing programs.

**[Google Cloud verification](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/cd07af0f3282fe3d77712fbbfc64148eb709fbed/cube555/portable/52428063179/v5e8).** The eight-chip v5e process found all 73 required keys in the 90-entry archive with zero misses. Row 40 replayed `f1,-f3,f0,d0` to the goal. Search took 84.36 s and the fresh process took 120.97 s with the archive on disk. Allow for the 866 MB download on a new host. This version has not been timed in Kaggle.

On a separate 20-move scramble in this run a ready 1,048,576 → 1,048,576 transition took **393.241 ms**. This is a single sample including history. The subsequent check walked 2,544,321 accepted links and replayed every final state. The short solve alone never filled the beam.

* Repeat `--row` to reuse the same session. `--output result.json` saves
  geometry, devices, paths and independent solution replay results.
* Replace the numeric beam with `--beam max --plan` to estimate the largest
  device-array layout after loading the model. The JSON reports the width,
  history space and whether the graph can rule out filling the beam. The
  estimate cannot establish physical capacity or memory for XLA temporaries.
* `--plan` with a numeric width prepares on the target without running a search. `--timings`
  includes publication and pending history transfers in each depth.
  `--verify-frontier` additionally audits every accepted link, checks surplus
  balancing and replays all final rows. It reads data back and can cost
  substantially more than the solve. It is optional.
* For a general labelled permutation graph create a JSON file such as
  `{"goal":[0,1,2,3],"start":[1,0,3,2],"generators":{"left":[1,0,2,3],"right":[0,1,3,2]}}`.
  Use [the general package](https://github.com/TryDotAtwo/TPUBeamSearch/tree/aa911ecda65020fdace72b4b18bcc2ea0d8ea539) without Torch or Cube555 assets on a TPU host.

  ```sh
  uvx --python 3.12 --from 'tpu-beam-search[tpu] @ https://github.com/TryDotAtwo/TPUBeamSearch/archive/aa911ecda65020fdace72b4b18bcc2ea0d8ea539.tar.gz' tpubeam solve graph.json --beam 4 --max-steps 2
  ```

  For a small interpreted example install from the repository with
  `uv pip install .` in a virtual environment and use
  `tpubeam solve graph.json --beam 4 --max-steps 2 --cpu`.
  Generator order defines action IDs. The general CLI scorer is Hamming Q.
  The [Python API](#ordinary-rank-sharded-search-api) accepts a custom scorer.
* The same `solve` command reads ordered directed graphs. For example, use
  `{"start":0,"goal":2,"adjacency":[[1,1],[2],[]],"scores":[2,1,0]}`.
  An action index is local to its source row. Two parallel edges keep both
  indices. Lower scores win. For sparse inputs use JSON or NPZ with
  `indptr`, `targets`, scalar `start` and `goal`, and optional `scores`.

## Verified scope

| Boundary | Evidence and remaining limit |
| --- | --- |
| Ordinary Cube555 search | Single-host Pallas/JAX search on eight v5e ranks, one paged 96-byte frontier, surplus-only balancing and completed history. Accepted runs retain their own source pins. |
| General graph | A [single Google Cloud v6e](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/3bb87188e7858d54eb1a320e3721ab2f66034f23/permutations/portable/52131440631/v6e1eu) used the automatic Hamming scorer with 256 positions and 255 generators. Both complete layers, all 65,026 accepted links, every 256-byte final state and the three-move solution passed replay checks. |
| Wide permutation graph | [One physical v6e](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/804d3c8c49c08529fc79f3eaa7b24566b41dc20f/permutations/portable/52434666117/v6e1eu) reduced 512 logical positions to 256, checked 65,026 accepted links, reconstructed all 64,771 original 512-byte rows and replayed the shortest three swaps. |
| Directed graph without a table | [Four v5e ranks](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/c7fa32687360069ce4ff9cccc858be36242266fc/directed/portable/52424393607/v5e4) streamed 288 ordered slots per parent. The search used move indices through 287, audited 2,130,976 links, replayed all 1,048,576 final vertices and returned a verified six-move solution. |
| Exact distributed selection | Matched two-rank fixed-key native CUDA/TPU fixtures accepted all 4,097 ordered states, keys, parent/route entries and transition replays. Trained numerical equality is a separate question. |
| Trained short searches | Two T4 and two TPU ranks each solved all 12 inputs on the [fixed quality panel](benchmarks/beam_cube555_trained_quality_panel.py). All 24 paths replayed, 12 lengths matched and 8 move sequences matched. Three inputs are original rows and nine use fixed prefixes. |
| Participant speed comparison | The [ordinary selector](docs/research/2026-12-26-portable-selector.md) on eight v5e chips produced a **385.872 ms** ready median at K=1,048,576, **2.225×** relative to the archived 858.408 ms. The two measurements use the same model and scramble on different dates. The participant uses a different selection and history scheme. |
| Non-divisible beam | [Four v5e chips](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/fa904371c79e834e532ed7169db5461f0b7f1096/cube555/portable/52000933366/v5e4) published 8,388,609 states per full depth. Independent checks covered 42,390,214 accepted links and replayed all final rows. |
| Ordered history and block retirement | [Paired ready latency](docs/REMOTE_WORKFLOW.md#page-retirement-and-pressure-on-the-compact-layout) decreased from 465.122 to 458.973 ms with the four-byte history held fixed. Ordered link digests cover all 5,690,049 entries at depths 1–9. The two processes shared a compilation cache. |
| Earlier offline notebook | On eight Google Cloud v5e chips the [shipped notebook](notebooks/cube555_tpu_beam_q.ipynb) loaded the S32 executable and recorded 72/72 fresh-process cache hits with zero new compilations. Row 40 took 30.26 s in search and 63.02 s for the fresh process. Replay reached the goal via `f1,-f3,f0,d0`. |

The measured search used the ordinary public path. The precompiled notebook
has its own pinned source and cache. The
[port ledger](docs/TPU_PORT_LEDGER.md) preserves the exact source, hardware,
input and validation scope of each result. A local change does not inherit a
physical acceptance from an older bundle.

The earlier [Kaggle notebook run](https://www.kaggle.com/code/trydotatwo/tpubeamsearch-kaggle-tpu-cache-20261212)
used source `00d59e0b`, S64/B262144 and its own 77-key cache. The shipped
input archive contains source `d6931acb` from the S32/B524288 release.
Use its matching AOT archive even if another release also has 72 entries.
Both row 40 replays used a 100-million capacity and published only 17,790
states in the last accepted frontier. These are startup and solution checks.

## Ordinary rank-sharded search API

The public Python entry takes a matrix of permutations, a goal and the
requested search size. Omitting the model uses exact integer Hamming keys.
The mesh defaults to the local TPU devices. A session accepts several starts.

```python
from tpu_beam_search import prepare_permutation_search

moves = [[1, 0, 2, 3], [0, 1, 3, 2]]
goal = [0, 1, 2, 3]
session = prepare_permutation_search(moves, goal, beam_width=4, max_steps=2)
result, solutions = session.search([1, 0, 3, 2])
for solution in solutions:
    print(solution.path.moves, solution.replay.reached_goal)
```

For a large directed graph you can generate arcs on demand. In this
example a binary tree has seven vertices. The second array returned by
`arcs` masks out moves from leaves.

```python
from tpu_beam_search import ImplicitGraph, prepare_graph_search

def arcs(xp, vertex, move):
    child = vertex * xp.uint32(2) + xp.uint32(1) + move
    return child, child < xp.uint32(7)

graph = ImplicitGraph(7, 2, arcs)
session = prepare_graph_search(graph, 6, beam_width=2, max_steps=2)
result, solutions = session.search(0)
for solution in solutions:
    print(graph.vertex_path(0, solution.path.moves), solution.replay.reached_goal)
```

Keep callbacks pure, elementwise and identical for JAX and NumPy.
The graph can have up to 2³²−2 vertices and up to 2³¹−1 ordered move
slots per vertex. These are encoding limits. Every slot still takes
work, even if represented by a masked arc. See the
[graph implementation](src/tpu_beam_search/beam_implicit_graph.py).

For an unfamiliar graph, compare the [structure and selection rules](docs/research/2026-12-27-selection-audit.md)
with `session.structure` and `session.geometry`. The scorer shares equal
inverse goals and can compute differences against a common vector of labels.
Every labelled move remains available for child generation and history.
Hamming distance need not equal the number of moves to the goal.

The [star transposition example](examples/star_transpositions.py) exercises all
256 byte labels. For m = 255 swaps, the first two layer sizes are m and
1 + m(m−1). The second layer fits exactly at K = 64,771. No trained model or
Cube555 data is needed. On an installed TPU host, run

```sh
python examples/star_transpositions.py 256 > star.json
tpubeam solve star.json --beam 64771 --max-steps 3 --verify-frontier --timings --output star-result.json
```

To use a trained scorer, pass the callback and its weights explicitly.

```python
session = prepare_permutation_search(
    generators, goal, score_ring, weights, mesh=mesh,
    beam_width=1000, max_steps=4, touch_bfs_radius=1,
)
result, solutions = session.search(start)
```

With the trained Q scorer the automatic single-arena entry looks like this.

```python
session = prepare_permutation_search(
    generators, goal, score_ring, weights, mesh=mesh,
    beam_width=1_048_576, max_steps=111, reuse_frontier=True,
)
print(session.geometry)
result, solutions = session.search(start)
```

The [planner](docs/REMOTE_WORKFLOW.md#geometry-and-ordinary-search-costs)
selects the shard count, A/B depth, ring size, communication windows and
final transfer width. It checks the packed move table against the chosen
device and available storage. The illustrative step limit is a request input.
When reproducing a particular ordered result keep that run's geometry and
scoring shape. Changing shards can change tie traversal.

The mesh has one local axis named `core`. A generator row gives the input
position of each output byte, so move `m` applies as `state[generators[m]]`.
The `score_ring(parents, weights)` callback takes device-resident logical
byte rows and returns one score or `uint32` key per parent and move. The
session binds the graph, weights, geometry and total move budget. Each start
must have the same byte multiset as the goal and gets fresh history.
Returned solutions have replayed to the logical goal.
For a scalar model, pass `score_mode="scalar_children"`: the callback then
receives the ordered children from one parent ring and returns `[children]`
or `[children, 1]`. Preparation uses the session's own generators and restores
the parent-by-move tile before the ordinary quantizer and S2. The default
`"parent_q"` passes parents directly, preserving the existing split Q scorer.
Set `touch_bfs_radius=0` for direct goal checks. Positive radius uses the
prepared K1 neighborhood and supports up to 32 moves. Its full inverse
move tree must fit `touch_bfs_max_entries`. Direct checks also support
`sparse_s2=True`. Direct permutation delivery fits 508 logical bytes
in the response tile after the destination index. The packed page codec
accepts up to 150 positions. Built-in Hamming can remove fixed positions,
collapse synchronised actions and weight the retained coordinates. When
both forms fit, preparation compares them on the same logical ring and
shard schedule before staging any parameters. With no matched timings
it prefers a narrower row only if the modelled peak, scores, hash work
and table size do not grow. A checked pair of whole requests can reverse
that choice. On blocked first-solution Hamming searches the [selector](docs/research/2026-12-27-selection-audit.md#exact-coordinate-projection-and-automatic-recovery) also compares complete layouts with different numbers of rings per call when the ordered history matches. User scorers keep the declared input shape.

Use `--coordinates full` or `--coordinates projected` with `tpubeam solve`
to pin a representation for comparison. The Python argument is
`coordinate_layout`. The default is `auto`. For a projected result,
`result.published.read_rank(rank, indices)` expands the requested logical
rows. The requested beam and window must fit the A/B plan.

### Width under a time budget

For a trained Cube555 search from a TPU host, use the [installed CLI launcher](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/52439259466/job/162217953727) with the pinned model loader. The first invocation below measures one full layer and verifies the history. The second reads compatible observations without running another search.

```sh
launcher=https://raw.githubusercontent.com/TryDotAtwo/TPUBeamSearch/00e8601c6f512afd749b96dd6bc2c65fac734941/tpubeam.py
uv run "$launcher" cube555 --scramble 20 --seed 20261122 --beam 1048576 --max-steps 111 --measure-full-layer --verify-frontier --forecast-budget-seconds 41400 --cache-dir ./cache
uv run "$launcher" cube555 --scramble 20 --seed 20261122 --beam max --max-steps 111 --plan --forecast-budget-seconds 41400 --cache-dir ./cache
```

The launcher uses its own revision. Allow for a cold compile when no compatible executable is cached. The [Kaggle notebook](notebooks/cube555_portable.ipynb) retains the source paired with its tested precompiled archive.

On a TPU host with the general package, keep the same private cache and
ordered inputs between a measurement and a planning query. For example,
41,400 seconds is 11 h 30 min. The graph needs to reach a full beam for
the measurement to supply a usable sample.

```sh
tpubeam solve graph.json --beam 1048576 --max-steps 111 --measure-full-layer --cache-dir ./cache
tpubeam solve graph.json --beam max --max-steps 111 --plan --forecast-budget-seconds 41400 --cache-dir ./cache
```

The first command stops at the first ready full-input to full-output
publication, or earlier on a terminal result. The second runs no search.
`observed_capacity.time_budget` shows the largest previously measured width
whose projected costs all fit the budget and whose memory and history
requirements still fit. The replayed result requires an observed full
frontier check. Use `--verify-frontier` on the measurement for that check.
The projection charges elapsed CLI time once, then extends each sample
by its own ready-layer time for each missing step. External installation
and queue time are outside this interval. Allow for them separately.
The reported range covers observations only. A fresh cache can have no
matching prices. The named-buffer estimate stays separate and the planner
never silently changes K.

### History storage

Both the CLI and `session.search(start)` account for the host space visible at
the beginning of a request. The CLI reports its choice under `history_budget`.

* `ram` retains the ordinary asynchronous path, including four-byte links on
  meshes where the complete device record fits in one word.
* `packed_ram` keeps five bytes per accepted record when wide links exceed
  available RAM and the packed horizon fits. It retains every parent, source,
  owner and move. The three-word device export stays unchanged. Each rank is
  validated and packed in chunks before publication. This mode requires the
  source-local parent to fit 27 bits, both ranks to fit three bits each and
  the move to fit five bits. Sparse replay decodes only requested records.
* The CLI can fall back to `temporary` files if memory is insufficient.
  An explicit `--history-dir` or Python directory selects `persistent`.
  The Python API never creates temporary spill files by itself.

```python
result, solutions = session.search(start, history_directory="/path/to/history")
print(result.published.history.directory)
```

Explicit storage creates a unique directory per search. Each accepted
depth survives a later failed write. The caller owns retained files.
The recorded S64/K470M diagnostic layer spent 24.253 s in synchronous
publication including checks, transfer, packing and writes.

The pinned notebook includes the [host-memory policy](https://github.com/TryDotAtwo/TPUBeamSearch/commit/ed2f19112ebfd582d3fc23778d4f02a10b38c63d). To estimate capacity on a TPU host, run

```sh
uv run https://raw.githubusercontent.com/TryDotAtwo/TPUBeamSearch/7e0cd99a6d2052d9fce8078f61e036b80c62584a/tpubeam.py \
  cube555 --row 40 --beam max --max-steps 111 --plan
```

An earlier [clean Linux check](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/52135281351/job/161211300743)
installed the previous launcher outside the checkout, verified the Cube555 inputs, ran a
small CPU search through replay and read its observations in a fresh process.
The [measured sizing inputs](docs/research/2026-12-27-selection-audit.md#host-history-under-memory-pressure)
show how the host and device limits differ.

For one donor-ordered solution pass `solution_mode="first"`. Multi-rank
search finishes the hit depth before choosing one winner. The ordering
includes the K1 suffix length, parent index, packed route, hash, suffix ID
and rank. A fatal error or raw hit overflow suppresses the result.

For donor-style bounded collection, select the mode when preparing a session.

```python
session = prepare_permutation_search(
    generators, goal, score_ring, weights, mesh=mesh,
    beam_width=1000, max_steps=8,
    solution_mode="collect", collect_extra_depths=1,
    max_collected_solutions=2000,
)
result, solutions = session.search(start)
```

Paths are replayed and deduplicated by their complete move sequence. The
donor's hit ordering chooses which paths fit the limit. The search stops
before publishing its terminal attempted layer, returning
`collection_capacity` or `collection_window`; `depths_completed` counts only
published layers. A device fatal or raw solved-buffer overflow takes priority.
`solved_capacity` separately bounds raw hits per rank within one forward depth
(default 1024 with either explicit solution mode). Overflow returns `solved_overflow`, rather
than silently dropping paths to meet the unique-solution cap. Explicit
`solution_mode` takes precedence over `stop_on_found`. Leaving it unset
preserves the existing first-stop or full-budget diagnostic collect behavior.
The bounded policy passed on two physical v5e ranks: both stop reasons, exact
replay, a remote-rank solution and two starts in the same prepared session.
This is separate from the archived legacy collect results.

If a paged finalization is interrupted after donating the old arena, the
original interruption exposes `recover_accepted_depth()`. Calling it explicitly
rebuilds the prior accepted frontier from its history. Cancellation itself
does not start that potentially expensive replay. Ordinary write exceptions
still attempt recovery automatically and expose `recovered_depth` on success.
Recovery follows backpointers in bounded batches through
`history.read_many(rank, layer, indices)`. Compact layers stay packed while
only requested entries are decoded; file-backed recovery does not create
full `.wide` copies of compact layers. Accepted transfers still complete
before readable old arena storage is consumed. The current wide paged history
format and its transfer volume are unchanged.

For capacity planning with the installed graph, model and mesh, see
[capacity and host storage](docs/research/2026-12-26-portable-selector.md#capacity-and-host-storage).
For independent storage calculations, `plan_permutation_search_geometry` accepts
`beam_width="max"` with an explicit per-rank `hbm_budget_bytes`. It finds the
largest width under the named-array and source-phase estimates, including padded
frontiers, publication, resident A/B, local/peer reserve and supplied weight
bytes. Fixed shard and parent-window settings remain fixed. The search covers
each storage layout separately: a larger width can use less memory when
indexed finalization replaces a full DMA staging arena.
`known_device_bytes_per_rank` retains the historical named-buffer total;
`estimated_device_peak_bytes_per_rank` also checks explicit live arrays during
large-bank S4/request2 and split paged freeze, selection, routing and staging.
`device_memory_phases` exposes these estimates. Frozen metadata is retired
before routing and the reused request carrier is counted once. A 64-to-65
shard change can double that carrier even when resident storage barely grows.

A rejected numeric beam remains an error; it is never reduced silently. With
an explicit memory budget, a resident/ring refusal also reports the named-array
bound for the same pinned and automatic geometry settings. Changing an
automatic ring size can admit a width that a fixed ring size rejects.

This is a planning limit. XLA temporaries, allocation peaks and full-layer
execution remain separate measurements. `prepare_permutation_search` still
requires a numeric width; it rejects `"max"` before preparing device calls
because a donor-style working maximum also requires full-layer verification
and a throughput comparison. The planner does not label an unexecuted width
as that verified working maximum.

The largest verified ordinary width is K=521,142,272 on eight v5e ranks:
one compile-free K-to-K layer took 777.765 s with ready history and all 32 ring
slots Free. Its frozen source is `3f9486de…`, S32/P256/B2097152, one 96-byte
frontier. One sampled eight-link path exactly reconstructed the selected
state; all links stayed on rank 0. This is not exhaustive replay, a remote
backpointer check, a solution or an absolute hardware maximum. The later
S17/B4M K562M candidate failed consumer-program loading before publishing
depth 1. Its guarded request2 repair-sort removal has six focused CPU checks;
the physical memory/runtime effect is not yet verified. Further incremental
capacity tuning is on hold while full-layer speed and delivery are completed.

The accepted K521M ordinary prefix plus its single full-layer sample projects
about 22 hours 54 minutes for 111 depths, exceeding the 11.5-hour target.
This is an extrapolation, not 111 executed depths or a proven Cube555 diameter.
The documented
[Kaggle TPU session limit](https://www.kaggle.com/docs/notebooks) is separately
nine hours. The 521M profile has not run on Kaggle. These measurements
and their exact scopes are recorded in [the port ledger](docs/TPU_PORT_LEDGER.md).

On the same eight-chip class, the S32/B1048576 run at K=236,978,176
completed a full layer in 253.144 s with file-backed history. Its six
ramp layers plus one full measurement and 104 extrapolated layers give
7 h 34 min for 111 depths including setup. History payload alone would
reach 125.65 GB. Check available space on the actual host before relying
on the time budget. The measured run used Google Cloud.

At **K=300,000,000**, two eight-v5e Google Cloud runs with S64/B1048576
took 358.28 s at P448 and 412.39 s at P256 for one compile-free full
layer each. The projections for 111 depths including their cold starts
are 10 h 38 min and 12 h 12 min. Retaining history needs about 159 GB.
Among tested profiles, the time estimates fit 236,978,176 in nine hours
and 300,000,000 in 11.5 hours. Neither is a proven limit. The 300M run used
`parents_per_slot=448`, `shard_count=64`, `rings_per_consume=16` and
`final_chunk_width=4096`. Pin these axes for reproduction. The shipped
notebook ZIP pins its own precompiled K100M release.

A separate physical check of the current tiled TPU initializer allocated the
same arena capacity in 0.748 s, including 0.527 s backend compilation, with
no host-upload fallback. Root, padding and metadata samples matched on all
eight ranks. Import and device discovery were timed separately. The initializer
has focused CPU equivalence checks and this physical boundary check.
See the dated [port ledger](docs/TPU_PORT_LEDGER.md) for separate source scopes.

With `history_directory`, checked wide device history can retain five bytes
per Cube555 record on disk when parent indices fit 27 bits and source/owner
fit three bits each. Publication validates the actual previous-rank counts
before packing; unsupported bounds keep the wide format. Sparse replay and
recovery decode only requested records. Existing 26-bit layers retain their
original bytes; each new layer records its selected 26/27-bit layout. This
host-storage codec does not change the device-history transport. The scale CLI exposes the same store through
`--history-directory`; its reports distinguish transport, retained payload
and actual file bytes. Public search/replay and paged recovery/retry passed
the focused CPU checks. The physical S127 run retained 5,995,415,345 bytes
across its eight accepted depths, exactly five bytes per accepted state.

The ordinary Cube555 scale runner can measure a working width on an already
allocated TPU. It loads the actual scorer before sizing the first candidate,
then runs numeric searches in sequential fresh processes using the same
device, source, cache and fixed geometry:

```bash
PYTHONPATH=src:. python -m benchmarks.beam_cube555_scale_physical_gate \
  --dataset "$DATASET" --artgor-source "$ARTGOR" --output "$OUT" \
  --chips 8 --beam max --parents 256 --shards 64 --rings 16 \
  --final-chunk 4096 --s3-peer-batch-size 4 \
  --reuse-frontier --packed-frontier-moves \
  --scramble-seed 20261204 --scramble-depth 4096 \
  --full-layers 1 --deadline-seconds "$APPROVED_SECONDS"
```

It compares at most three adjacent halvings. A width qualifies only after
a full, compile-free K-to-K layer, completed history transfer, exact sampled
replay and all ring slots Free. Its per-parent throughput must retain at
least 80% of that measured at half the width. The JSON separates
`named_beam_width` from `verified_working_beam_width`; underfill, a deadline
or an unrelated runtime error cannot establish the latter. Only a typed
accelerator HBM allocation failure permits an OOM fallback. An optional
`--hbm-budget-bytes` caps the smallest discovered per-device allocator limit.
This procedure verifies the supplied geometry and workload; it does not
search every geometry or establish a universal maximum.
Timing projections preserve the actual contiguous ordinary search prefix,
including cold compilation, and extrapolate only missing depths from complete
untraced warm K-to-K layers. Profiled/retried layers cannot supply that
baseline. Reports distinguish measured coverage and prediction; a future
suffix without a qualifying warm sample has no numeric forecast.

The four-rank Cube555 geometry used for the full-width K=1,048,576
benchmark can be requested explicitly. For the exact split Artgor scorer,
prepare its input for the logical 150 bytes accepted by this API:

```python
from tpu_beam_search import ArtgorExactConfig, prepare_artgor_exact_inference

score_ring, weights, _ = prepare_artgor_exact_inference(
    params, mesh=mesh, config=ArtgorExactConfig(prefix_bm=256), state_storage_len=150,
)
session = prepare_permutation_search(
    generators, goal, score_ring, weights, mesh=mesh,
    beam_width=1_048_576, max_steps=12, parents_per_slot=448,
    rings_per_consume=16, final_chunk_width=4096, shard_count=64,
    sparse_s2=True, zobrist_seed=0x555E4,
)
result, solutions = session.search(start)
```

`max_steps` is the total move budget fixed for this session. The start can
change between searches. Both this configuration and the benchmark use
160-byte engine rows and the same seeded hash table for Cube555's labels
0 through 149. The public scorer sees 150-byte input rows. The benchmark
passes all 160 bytes to the scorer, which slices them internally. The
benchmark timings apply to its compiled scorer boundary.

`ArtgorExactConfig(precision="cuda_fp16_reference")` is an optional numerical
reference for the donor's FP16 body and FP32 readout. Prepare it from original
FP32 checkpoint parameters: it rounds weights through FP16 and retains those
values for the existing two-dispatch scorer, with explicit body rounding and
FP32 readout. Already-BF16 parameters and the staged BF16 assembly are rejected.
This mode uses FP32 operations to emulate the boundaries; it is not direct FP16
MXU execution. On four physical v5e with the fixed K1M corpus, pre-Hash128 flat
top-K overlap with native CUDA rose from 94.24% to 99.65%; exact keys still
differ. Warm scoring through keys took 0.574 s versus 0.144 s for BF16.
The existing isolated scorer accepts `--scorer-only --scorer-precision
cuda_fp16_reference` for this comparison. The default remains BF16; the
published BF16 full-search timings and Kaggle cache profile do not apply to
this mode. See the [physical precision report](docs/TPU_PORT_LEDGER.md#2026-12-12-physical-precision-reference-on-the-paired-native-corpus).

### Explicit buffers and call sets

The package-level API exposes the normal search driver, state allocation and
host replay. Build the compiled calls with `make_sharded_search_calls`, then
create the rank-sharded scratch once for their fixed geometry:

```python
from tpu_beam_search import (
    initialize_candidate_round_state,
    make_sharded_search_state_templates,
    prepare_sharded_search_session,
    replay_sharded_search_result,
)

templates = make_sharded_search_state_templates(
    mesh,
    shard_count=shard_count,
    bank_capacity=bank_capacity,
    histogram_width=histogram_width,
    frontier_capacity=frontier_capacity,
    state_width=state_width,
)
round_state = initialize_candidate_round_state(templates.round_state)
session = prepare_sharded_search_session(
    calls,
    ring_count=ring_count,
    round_state_template=round_state,
    final_state_template=templates.final_state,
    weights=weights,
    generators=device_generators,
    central=device_goal,
    zobrist=device_zobrist,
    beam=beam,
    force=force,
    neutral=neutral,
    parents_per_slot=parents_per_slot,
    slot_count=slot_count,
)
result = session.search(initial_frontiers, initial_counts, max_depth=max_depth)
checks = replay_sharded_search_result(
    result, initial_state, logical_generators, goal_state
)
```

`calls` comes from `make_sharded_search_calls`; search inputs are one already
device-resident `uint8 [capacity, state_width]` frontier per mesh rank and one
live count per rank. A session reuses its compiled calls and bounded ring pool,
while each `search` starts with fresh solved/error state and history. Calls on
one session are serial. Finalization keeps selected children on their parent
rank up to its quota and sends surplus children to ranks with free slots.
If the sole initial state already equals the goal, `search` returns
`already_at_goal` and replay checks an empty move sequence. A zero move budget
leaves the initial frontier in place without expanding it.
Replay reconstructs stored history and checks final
state bytes; inspect each returned item's `replay.reached_goal` before counting
a path as a solution. Frontier publication remains single-host; this API does
not claim a multi-host search contract.

Ordinary calls number candidate payloads within each logical ring. Parent
indices remain absolute uint64 values within their source rank, so a depth
with more than 2^32 generated candidates does not overflow a payload counter.
Explicit ingest keeps its checked uint32 payload ABI. Diagnostic callers of
`make_sharded_search_calls` can select `ring_relative_payload=False` when
their capture format requires depth-wide IDs.

`max_depth` counts forward expansions. For the donor's total move limit,
call `plan_sharded_search_budget(max_steps, touch_bfs_radius)` before building
the search calls. Its effective K1 radius is `min(touch_bfs_radius, max_steps - 1)`
for a positive budget, and zero for a zero budget. For a positive effective
radius, build a `K1Neighborhood` with `prepare_k1_neighborhood` from
`tpu_beam_search.beam_k1_neighborhood`. Supply its `table.words` as the
`k1_table_example` and its `table.bucket_count` as the `bucket_count` when
building `calls`. At radius zero, build immediate-child calls.

Pass `max_steps` and the requested `touch_bfs_radius` to
`prepare_sharded_search_session`. For a positive effective radius, also pass
the host `k1_neighborhood`. The worst-case neighborhood size must fit
`touch_bfs_max_entries`, which defaults to 1,048,576. Call
`session.search(initial_frontiers, initial_counts)` with one live start.
The session can run multiple starts with that budget. It checks the total
length and replays solutions against the goal bytes.
Pass `k1_neighborhood=session.k1_neighborhood` to `replay_sharded_search_result`
to inspect the reconstructed moves. The public total-budget mode uses K1.
The low-level `max_depth` mode also accepts a K2 suffix table and replays its
moves before the K1 route to the goal.

## Kaggle TPU notebook

For a new session, import [the portable notebook](notebooks/cube555_portable.ipynb), select the TPU accelerator and enable Internet. The notebook retrieves the compatible public release automatically. The following instructions apply to the older offline package.

### Earlier offline release

[Cube555 TPU notebook](notebooks/cube555_tpu_beam_q.ipynb) uses the public
session API, eight local TPU chips by default, the pinned ResMLPQ loader and
exact replay. Attach `cube555_tpu_beam_q_inputs.zip` as a Kaggle dataset file.
When uploading via Kaggle Datasets, append `.bin` to this filename and to
`tpubeamsearch-xla-cache.tar.gz` to prevent recursive extraction. The
notebook accepts either spelling and rejects ambiguous duplicates.
The checkpoint and puzzle data download when internet is enabled. Offline
inputs can be attached separately. Configure the beam, depth and disk-history
directory in the first cell.

With current source, `TPUBS_PACKED_FRONTIER_MOVES=1` enables packed local
materialization and `TPUBS_S3_PEER_BATCH_SIZE=4` selects the eight-chip peer
waves used in the measured 235M run. These options are recorded in the search
JSON and executable-cache profile. Missing fields in an old cache mean its
original defaults; that cache is not reused for different execution options.
For the older Kaggle-tested K100M profile, use the matching S64 notebook and inputs
from the verified kit. Attach the output of
[`trydotatwo/tpubeamsearch-kaggle-tpu-cache-20261212`, version 1](https://www.kaggle.com/code/trydotatwo/tpubeamsearch-kaggle-tpu-cache-20261212)
as a notebook input. Its archive lives under `tpubeamsearch-cache-20261212/`.
The notebook discovers the single attached archive and adopts its geometry.
The warm process replayed row 40 with 77 cache hits on eight Kaggle chips.

To package current code from a checkout, without depending on old run folders:

```bash
python notebooks/run_cube555_tpu_cache.py --package-source dist/cube555_tpu_beam_q_inputs.zip
```

The command includes `notebooks/wide-artgor.tar.gz` and the current Python
sources. Omitting the path after `--package-source` refreshes the shipped ZIP.
The `k1m` and `k100m` presets set the geometry explicitly. The default
`auto` adopts a compatible seed and otherwise uses K=1000.

For precompiled startup on a compatible TPU, use the same launcher to build
a cache and verify its hits in a fresh process:

```bash
python notebooks/run_cube555_tpu_cache.py \
  --inputs-zip notebooks/cube555_tpu_beam_q_inputs.zip \
  --profile k100m --owned-aot --dataset /path/to/cube555-data \
  --output /path/to/verified-cache
```

Attach its `tpubeamsearch-xla-cache.tar.gz` alongside the input ZIP. The
notebook checks source, model, geometry, runtime, TPU topology and XLA flags.
The S32 AOT archive with 72 hits was verified on Google Cloud v5e-8 only.
Each archive is specific to its frozen source and profile.
Missing or incompatible caches compile once into writable storage.
`TPUBS_REQUIRE_PRECOMPILED=1` instead
requires matching executables and their observed hits. These choices do not
make an oversized beam or retained history fit the Kaggle host or TPU memory.

## Native TorchTPU comparison

`tpu_beam_search.torch_beam.TorchBeamSearch` provides a separate ATen search
path for the immediate-child Cube555 profile. Each TPU worker prepares one
session with its device-local model, frontier and A/B banks. S3 sends
counted rows to hash owners. Request 2 deduplicates the logical A/B union
to refresh the global cutoff, then checks room for local and incoming rows.
Ordinary S5 updates read the histograms published with completed S4 jobs.
The multi-rank period counts physical A/B banks.
Finalization applies selected moves at their parent ranks and sends full
state bytes with history only for the balance surplus. Stripes without
surplus skip the full-state response exchange. The paired runner checks the
actual balance movement against the minimum implied by published backpointers
after timing. S1–S5 follow CUDA main `dfa62e9` and placement follows the CUDA
branch `3afd74a`. The distributed Torch path checks credit, then plans the
local append, the S4 claim and the aggregate receive in CUDA order. Torch
schedules rings and completes S4 jobs serially on the host. The search
covers the single-host, direct-goal Cube555 profile.

For a complete single-start search call `TorchBeamSearch.search(start,
max_steps=...)` on all ranks, with a uint8 state on rank zero and `None`
elsewhere. It returns a byte-replayed move sequence, or a terminal status.
The accepted parent/route pages stay on their devices during the search.
After a hit, the host reads one backpointer per depth for replay.

`TorchBeamSearch.run_collecting_depth(..., solved_capacity=N)` runs through
publication while collecting up to `N` direct hits per rank. It returns the
depth result and rank-local solved metadata with the attempted count and
overflow flag. The timed runner uses `run_depth` with hit collection disabled.

Run the physical series on a Linux v5e-4 TPU VM. The script installs native
`torch_tpu` in a separate virtual environment, runs competition row 40
with byte replay, then measures the same frozen K=1,048,576 input as the
Pallas comparison. The first call, one separate warmup, and each measured
host-history-ready layer are reported separately.

```bash
bash benchmarks/run_cube555_torchtpu_v5e.sh /tmp/cube555-torchtpu
```

For existing weights, the individual entry point is
`python -m benchmarks.beam_cube555_torchtpu --help`. Use `--device cpu`
for local verification. The archived physical v5e-4 run for the frozen
input recorded a median of 30.401 s over three repetitions after the
104.923 s first layer with compilation. The Pallas build measured on the
same VM took 2.960 s per warm layer on the same input, or 10.27× the
TorchTPU throughput. The later Pallas build with packed history, sparse
S2, native S4 sorting and packed final provenance measured 0.931 s on
v5e-4. Its complete frontier and history matched the earlier Pallas
control on the frozen input.
The participant's Kaggle implementation took 1.650 s on the same input
and uses a per-peer quota and owner-local Hash64 selection. Pallas uses
exact global selection after Hash128 A/B deduplication. Both comparison
endpoints include host-ready history. The trained comparison uses each
backend's own BF16 scores.
Use the default dense ATen mode compiled by OpenXLA as the TorchTPU
baseline. Use `--sparse-s2` on
the same input to test exact per-move hash and goal corrections through
the native Torch compiler.
Pass the launcher’s `paired-k1048576.json` as `--paired-torch-tpu-report`
to `benchmarks.beam_cube555_model_search_physical_gate` with
`--paired-frontier` to include the warm ratio in subsequent Pallas reports.

For the matching Pallas run, use the current checkout on the same v5e-4
and the Torch runner's frozen `cube555-k1048576.u8`. The command uses 448
parents per ring per rank and 16 rings per consume window. Pass the
participant's matched-input `kaggle-paired.json` to verify the Kaggle ratio.
On the current same-VM comparison, both engines started each measured
depth from identical frozen K1M parents. The medians through host-ready
history were 0.716 s for Pallas and 1.651 s for Kaggle, a 2.30× throughput
ratio. Pallas used the public preparation and ordinary depth executor.
That comparison used the nonpaged 160-byte frontier with four-byte host
history and surplus-only balancing. It does not establish a 2× ratio for
the newer paged 96-byte frontier.
See [the physical run details](docs/TPU_PORT_LEDGER.md#current-same-frontier-k1m-comparison).

```bash
PYTHONPATH=src JAX_PLATFORMS=tpu python -m benchmarks.beam_cube555_model_search_physical_gate \
  --dataset "$CUBE555_DATASET" --artgor-source "$ARTGOR_SOURCE" \
  --checkpoint "$CUBE555_DATASET/model/q555_2k_BEST.pt" \
  --paired-frontier "$FROZEN_FRONTIER" --paired-torch-tpu-report "$TORCH_REPORT" \
  --paired-kaggle-report "$KAGGLE_REPORT" \
  --beam-count 1048576 --parents-per-slot 448 --rings-per-consume 16 \
  --sparse-s2 --final-birth-placement --final-materialize-chunk-candidates 4096 \
  --paired-repetitions 3 --paired-compiled-memory --output "$PALLAS_OUTPUT"
```

For up to four ranks, 32 moves and 2²² parent slots per rank, Pallas writes
each history entry as one `uint32` in the final target slot. It retains this
representation on the host and decodes the entries needed for replay. Larger
configurations use the wide format with a 64-bit parent index. Use
`--wide-history` to measure the wide format on the same matched input.

Run the same four-worker module with
`--fixed-key-frontier INPUT.npz --expected-publication ORACLE.npz` in place
of `--frontier` and `--checkpoint` to check exact selection and delivery.
For the archived row-37 oracle, use `--beam 4097 --parents-per-ring 256
--shards 64 --bank 32768 --receive 8192`. The oracle
contains the selected states and their history in the original donor
selection order. The verifier applies birth placement and compares every
published slot, including the cutoff and the number sent for balance.
The check passed on four physical v5e chips at width 4,097. Five rings
published with cutoff 1181. All state bytes and history records matched.

## Public collaboration

TPUBeamSearch is a public open-source project. The maintainer explicitly
authorizes publishing its code, benchmark results, useful technical logs,
research and the `tpu-coding` plugin in this repository, and sharing
relevant project material with the selected project experts. Public technical
material does not need a separate confidentiality approval for each discussion.

This authorization covers this project, not credentials, access tokens,
unrelated private data or materials we do not have redistribution rights for.
Existing third-party licenses and tool-level safety checks still apply.
Publish scoped changes with sources and preserve the distinction between
measurements, expert recommendations and hypotheses.

See the [TPU coding research](docs/research/2026-08-31-tpu-coding-research.md)
and [detailed expert follow-up](docs/research/2026-08-31-tpu-expert-followup.md).

## TPU coding plugin

[TPU Coding](plugins/tpu-coding/README.md) packages the audited JAX/Pallas
knowledge as one routed Codex skill. It includes runtime/layout guidance,
numerical and ranking controls, benchmarking methodology, scoped BN/LN case
studies and a versioned evidence-maintenance procedure. It does not change
inference defaults or launch experiments automatically.

## Stream1 inference contract

`Stream1Architecture` is the immutable, compile-time model description.
`Stream1Weights` is a JAX PyTree whose arrays remain dynamic arguments to the
compiled executable. `stream1_weights_from_pytorch_state_dict` folds inference
BatchNorm parameters and converts PyTorch `[output, input]` matrices to the
Pallas `[input, output]` layout.

```python
architecture = Stream1Architecture.from_pytorch_state_dict(
    state_dict,
    STATE_LEN=120,
    STATE_STORAGE_LEN=128,
    NUM_CLASSES=120,
)
weights = stream1_weights_from_pytorch_state_dict(state_dict, architecture)
infer = make_jitted_stream1_inference(architecture, backend="pallas")
logits = infer(states, weights)  # [batch, MOVE_COUNT]
```

The current Pallas path fuses virtual-one-hot input and the first dense hidden
layer. Residual matrices and the output head use reusable aligned dense Pallas
kernels. This is the correctness baseline for later residual fusion experiments.

## Exact eight-TPU LayerNorm inference

For the Artgor-family embedding + LayerNorm ResMLP, the validated fast path is
the opt-in two-dispatch API in `stream1_layernorm_exact`.  It uses a prepacked
Pallas banked embedding, keeps the unchanged JAX residual body, materializes the
final hidden matrix on TPU, and compiles the 1024x30 head separately.

```python
import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from tpu_beam_search.stream1_layernorm_exact import (
    make_sharded_exact_layernorm_inference,
    prepare_exact_layernorm_inference_weights,
)

mesh = Mesh(np.asarray(jax.devices()[:8]), ("core",))
prepared = prepare_exact_layernorm_inference_weights(weights, architecture)
infer = make_sharded_exact_layernorm_inference(
    architecture, mesh=mesh, weights_example=prepared,
)
states = jax.device_put(host_states, NamedSharding(mesh, P("core", None)))
prepared = jax.tree.map(
    lambda value: jax.device_put(value, NamedSharding(mesh, P())), prepared,
)
q_values = infer(states, prepared)
```

Call `infer` directly from Python.  Do not wrap the composed call in another
`jax.jit`: the device-resident dispatch boundary is part of the measured
compiled program.  On eight Kaggle TPU v5 lite devices this path is exact versus
the original BF16 model and reaches 1.58-1.63x speedup at local batches 16K and
32K.  See the [terminal A/B report](test_results/kaggle_final_residual_ab_v1/report.md)
for the frozen gate, full matrix, HLO attribution and runtime pins.
