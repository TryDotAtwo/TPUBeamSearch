# TPUBeamSearch

Pallas/JAX port and TPU validation of the MultiGPUBeamSearch pipeline.

The current upstream refresh was rechecked on 2026-11-18: MultiGPUBeamSearch
`main` resolves to `9bbf23d17ac05a70d0d854e409f6d646bcc4fa51`. Since the
previous pin, the permutation CUDA core is unchanged; the CUDA change is in the
separate CNOT bridge. See the [upstream refresh](docs/research/2026-11-18-upstream-refresh.md)
for the exact source comparison and remaining architecture gaps. The earlier
compatibility reports and [2026-11-14 audit](docs/research/2026-11-14-current-multigpu-audit.md)
are historical snapshots.
The logical A/B union was also compared against CUDA built from
`df696b736099330a83e5c2802a7e9bb959cdf3ff` in seven one-rank cases; see
`tests/fixtures/cuda_logical_union/df696b7_one_rank.json`. This covers neither
multi-rank CUDA equivalence nor physical TPU execution of those cases.
The [reference refresh](docs/research/2026-11-15-multigpu-reference-refresh.md)
also records the separate four-v5e checks and their limits.

The implementation is developed here first. Kaggle launchers clone an exact
Git commit; published run reports preserve source pins. New result JSON should
also include the SHA explicitly (some historical artifacts do not).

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

## Bounded search on four v5e devices

`beam_search_api.search_model_frontiers` connects BF16 folded-BatchNorm or
native folded-input LayerNorm MLP inference, candidate expansion, cross-rank exchange, A/B admission and pressure
handling, global selection, frontier publication and solution replay. It runs
on four distinct v5e chips of one host. Input arrays are:

* `parents`: uint8 `[4, parent_capacity, storage_width]`, padded with zero bytes;
  `counts` is uint32 `[4]` with the number of live parents per rank.
* `generators`: int32 `[MOVE_COUNT, storage_width]`, ordered permutations of the logical
  positions with padding fixed; `central` is the zero-padded uint8 goal.
* `zobrist`: shared uint32 `[4, storage_width * NUM_CLASSES]`; rows belonging to padded
  positions are zero. Use the same table on every rank.
* `weights`: a `Stream1Weights` tree with BF16 arrays and either one score per
  move or one scalar per child; `architecture.MOVE_COUNT` is the puzzle's
  move count in both cases.

```python
from tpu_beam_search.beam_search_api import search_model_frontiers

result = search_model_frontiers(
    parents=parents, counts=counts, generators=generators, central=central,
    zobrist=zobrist, weights=weights, architecture=architecture,
    beam_width=80, max_depth=20, parent_batch=4, bank_capacity=512,
)
if result.solution:
    print(result.solution.moves, result.solution.origin_rank,
          result.solution.origin_parent)
```

`max_depth` limits the complete solution, including K1 and K2 suffix moves.
The implementation reserves the requested radii before choosing the number of
forward expansions, retaining at least one forward expansion for a nonzero
limit. If the radii cannot both fit, K1 is retained first and K2 is reduced.
The CLI report includes the effective radii and forward limit. This full-path
contract replaces the earlier forward-only interpretation of `max_depth`.

In `first` mode, all ranks complete the depth containing a hit and select the
shortest replay-valid solution. `depth` is the depth where the hit was found,
while `counts` and `published` describe the previous complete depth. This
default depth-boundary mode has passed local interpreter and four-rank abstract
lowering checks, including a later K1 hit with a shorter path, but has not yet
run on physical TPUs. `experimental_depth_stop=False` restores the older
batch-level stop; the physical v5e first-stop suite tested that older mode.

`experimental_ring_slots=N` enables the serialized whole-ring S3 prototype:
it groups N parent batches before deduplication, reserves local and incoming
capacity together, and keeps all ranks in the exchange. It is off by default
and has not run on physical TPUs. The padded ring is limited to 4096 records;
in `first` mode it requires depth-boundary stopping. Set `inference_batch` to
bound model workspace independently of ring size. `experimental_live_schedule`
can restrict all ranks to the agreed live ring count. Both options remain
serialized, without overlapping S1, S2, S3 or S4. These restrictions are
prototype limits, not MultiGPU or TPU hardware limits.

`experimental_tiled_transport=True` additionally sends occupied 128-record
tiles instead of every full nonempty peer slot. It requires the whole-ring
mode and remains untested on physical TPU. The CLI exposes the same settings as
`--experimental-ring-slots`, `--experimental-live-schedule` and
`--experimental-tiled-transport`; its JSON report records all three.

Set `solution_mode="collect"`, `collect_extra_depths=1`, and
`max_collected_solutions=2000` to collect replayed paths through one further
beam expansion after the first hit. `result.solutions` contains the accepted
paths in collection order and `result.solution` is the shortest accepted path.
The collection status reports whether the window, capacity, frontier
exhaustion or depth limit ended the run. Each initial frontier entry is a
distinct root when deduplicating paths; an initial goal returns immediately.
One four-v5e fixture exercised two depths and replayed six collected paths;
see `test_results/v5e4-suite-ecd8fac3/suite-collect.json` for its scope.

For a single initial root and an inverse-closed generator set,
`reflect_mode="after_original"` runs a second search using the first verified
solution as its reflection source. `reflect_mode="only"` instead requires an
explicit `reflection_source` sequence of move indices. Returned reflected
solutions include both the searched path and the converted original-frame path;
the latter is replayed against the original root before publication. With
repeated colors a reflected path can fail this check, in which case the search
raises rather than reporting it as a solution. `reflection_runs` describes each
run; the top-level depth, counts and frontier belong to the last run. Both
`after_original` passed a four-v5e two-orientation replay on a small fixture;
`only` has host validation but no separate physical gate in that suite.

Native MultiGPU `ResMLPDistance` exports with two LayerNorm input stages and
residual LayerNorm blocks are also admitted. Their embedding is folded into the
position/class input table by the native exporter. The TPU implementation
preserves its BF16 GEMM and FP32 bias/LayerNorm boundaries, but accumulated
scores and global rankings can vary with hardware and reduction order. This
LayerNorm path has run on four v5e chips with 8,192 candidate slots for both
per-move and scalar heads. The fixture records score-key differences versus its
CPU oracle and replays all 8,192 selected rows; it is not a general numerical
equivalence or performance guarantee.

Experimental Cube555 `ResMLPQ` and `PieceTransformerQ555` paths accept portable
artifacts converted from the corresponding MultiGPU native exports. A ResMLP
state dict can also be passed through `cube555_mlp_from_state_dict`. FP16 body
and Q-head weights are converted to BF16; Q-head accumulation and the
FP16-rounded Q-head bias remain FP32. Ordered, explicitly weighted ensembles
sum the FP32 model logits before a single score clamp and rounding. Conversion
can change scores and rankings. Synthetic ResMLP and Transformer/ResMLP
ensemble searches ran on four v5e chips with 491,520 candidate slots and full
replay of 16,384 selected states. They have not been tested with a trained
Cube555 checkpoint. The Transformer currently
requires at least one attention block.

On a machine with PyTorch installed, convert both upstream exports once:

```sh
python -m tpu_beam_search.cube555_transformer_artifacts --source /path/to/export/cube555_transformer --output /path/to/portable-transformer
python -m tpu_beam_search.cube555_artifacts --source /path/to/export/cube555_mlp --output /path/to/portable-mlp
python -m tpu_beam_search.cli --weights /path/to/portable-transformer --ensemble-member /path/to/portable-mlp --ensemble-coefficients 0.8 0.2 --puzzle-info /path/to/puzzle_info.json --scramble move1,move2 --output /path/to/report.json
```

Each conversion output directory must not exist. Conversion checks the source
manifest, file hashes, graph and layout, and keeps the separately exported Q-head files
as the authoritative readout. It extracts parameters from `features.ts`; it
does not validate arbitrary TorchScript behavior or prove a checkpoint's
historical training provenance. Use a bundle produced by the MultiGPU exporter.
The Transformer converter also checks the script's serialized layout indices.
Torch is not needed to load the converted artifact on the TPU host. The CLI
checks the graph hash and ordered move names of every member against the
original `puzzle_info.json` before searching. Coefficients are required for
an ensemble, are not normalized, and follow the order of `--weights` and
repeated `--ensemble-member` arguments. The run report records coefficients,
source hashes and portable hashes. The older programmatic state-dict entry
point still requires the caller to validate graph and checkpoint provenance.

The baseline is intentionally bounded: `STATE_LEN <= 150`, 1–64 resident shards
per rank, at most 32 moves, and banks of 128–16384 rows. The found-record
capacity defaults to 128 per rank and depth and can be configured in multiples
of 128 up to 4096. A synthetic four-v5e case used a capacity of 384 per rank
and independently replayed 1,024 distinct roots. Set `--resident-shards 2` to select two partitions;
more than one is experimental. Synthetic four-v5e searches have executed a
one-depth ensemble and a two-depth search with two shards per rank; a separate
pressure test exercised full A/B banks on those shards. Each shard has its own A/B banks, but final selection uses a single
global cutoff and beam. The API reserves a local candidate batch plus three
incoming batches in one bank of every shard and rejects insufficient reserve.
When `parent_batch` or `bank_capacity` is omitted, the API and CLI choose the
missing value from the frontier, move count, beam width, and optional inference
batch. Automatic bank sizing leaves room beyond one all-rank reserve; an
explicitly supplied value is validated instead of being silently enlarged.
The sizing rule cannot prevent overflow under arbitrary rank or shard skew.
The global beam is bounded by both `4 * parent_capacity` and
`8 * resident_shards * bank_capacity`, subject to uint32 limits. A skewed hash
distribution or score ties can still exhaust an individual shard before the
global bound; the depth then fails rather than silently discarding records.

Resident state alone uses `64 * resident_shards * bank_capacity` bytes for
A/B metadata and `16 * resident_shards * padded_score_bins` bytes for the two
histogram versions per rank. This excludes frontier, model, sorting and
materialization scratch, JAX runtime and compiler workspace; it is not a peak
memory plan or a guarantee that a configuration fits on TPU.
Output frontier and history arenas now use as many 128-row tiles as needed;
the archived four-v5e validation replayed up to 8192 output rows per rank over
two depths with a synthetic model and input states.
States through 124 bytes use 128-byte storage; lengths 125–150 use 256-byte
storage so that the four-byte final target also fits. The 256-byte path ran a
one-depth, 491,520-candidate synthetic Hamming search on four v5e chips and
replayed all 16,384 selected rows. Its 150-position synthetic
Hamming case does not validate Cube555's trained Transformer/ResMLP models.
Optional `k1_radius` builds a bounded inverse neighborhood of the goal, and
`k2_radius` enables a bounded suffix scan; both default to zero and K2 can be
used without K1. The API checks
every hit by reconstructing and replaying the complete path. Hash collisions,
table overflow and solved-record overflow are reported, not treated as solved.
The default `loop_tiled` K2 implementation bounds compiled graph size; the
optional `unrolled` implementation expands one dispatch per suffix. K2-only
and combined K1/K2 loop-tiled searches at radius three passed and replayed
their solutions on four v5e chips with 8,192 candidate slots. The unrolled K2
and K1/K2 paths also passed corresponding radius-one search fixtures after the
projection and composition fixes. These are
correctness fixtures, not throughput measurements.

The one-output child-scoring path includes the native +3 score offset and an
FP32 head. A four-v5e synthetic search with this path replayed 16,320 rows.
By default it materializes children for
the padded frontier. Set `inference_batch=128` (or `--inference-batch 128` on
the CLI) to score at most 128 parents at a time and feed their score batches
directly into candidate processing. The value must be a positive multiple of
`parent_batch`. This bounded inference option also works for per-move models;
the synthetic first-stop and solved-capacity fixtures ran with
`inference_batch=128` on four physical v5e chips. Its execution remains
serialized and does not implement the asynchronous CUDA pipeline.

The solved-record arena defaults to 1024 records per rank and depth, matching
MultiGPUBeamSearch. In `first` mode, an overflow returns the best replayed
solution among the records retained and reports `solved_overflow_ranks` and
`solved_attempted_counts`. In `collect` mode, overflow raises `BeamDepthError`.
CUDA's concurrent append and this TPU path's serialized append need not retain
the same records when the arena overflows.

Other Transformer model families, multi-host execution, and scalable production
buffers are not connected to this API. It reports capacity or collective
failures rather than exposing a partially published depth.

The model follows CUDA CUTLASS BF16 intermediate-rounding stages, but TPU MXU
accumulation order may differ from GPU arithmetic. Converting FP16 checkpoint
weights to BF16 also changes the model. Neither source-level stage matching nor
small fixture runs establish exact ranking parity on arbitrary trained models.
Physical test artifacts record hardware, inputs, source hashes and scope in
`test_results/v5e4-depth2-20261114/`.

### Native exports and command line

On a four-v5e host with this package installed, a native MultiGPU unnormalized,
folded-BN or folded-input LayerNorm FP16 or BF16 export and `puzzle_info.json`
can be used directly (unnormalized Hamming and LayerNorm are awaiting physical
validation):

```sh
python -m tpu_beam_search.cli --weights ./stream1_weights \
  --puzzle-info ./puzzle_info.json --scramble=U,F,D,L,B,DR,FR,R \
  --beam 80 --max-depth 12 --parent-batch 4 --bank-capacity 512 \
  --output ./result.json
```

`--start-json` accepts a JSON array of logical state bytes instead of a
scramble; move names in `--scramble` follow the graph's generator order.
If the model manifest declares a `graph_hash`, the CLI checks it against the
MultiGPU fingerprint of the ordered generators and goal. It rejects a
mismatch before search; reports record both the raw puzzle file hash and the
graph-contract hash.
Use `--reflect-mode after_original` to enable reflection after the first search,
or `--reflect-mode only --reflection-source=U,F` with a known solution path in
generator names. The source path must solve the original start state.
To enable the bounded neighborhood, add `--k1-radius 1`. The experimental
`--k2-radius 1` suffix scan has the physical compiler failure described above;
`--k1-buckets`, `--k1-max-entries` and `--k2-max-count` set admission limits.
The saved report
records these settings, and its `depth` counts beam expansions rather than the
length of a solution that also contains K1/K2 moves.
The command records input hashes, seed, capacities, status and a replayed
solution when found. The default `--zobrist-scheme native` and seed
`0xC0DEC0DE` reproduce the current MultiGPU table for the same logical state
and alphabet. Use `--zobrist-scheme numpy --seed 20261115` to reproduce the
previous default TPU table; both scheme and seed are recorded in the report.
Complete tables for two geometries and two seeds match a separately compiled
MultiGPU C++ oracle on CPU. This does not establish identical GPU/TPU scoring
or search trajectories. By default, the command converts FP16 weights to BF16, so values and rankings
can differ from the native model. Native BF16 exports are read without a
precision conversion; their loader has local validation only, and identical
input weights do not establish GPU/TPU ranking parity. The CLI itself solved the eight-move
Megaminx fixture on four v5e chips; its exact source and results are retained in
`test_results/v5e4-wide-20261114/`.

An experimental alternative, `--scoring-precision fp16_precise`, retains the
values of a native FP16, multi-output, unnormalized or folded-BN MLP in FP32
and explicitly rounds intermediate results to FP16. It does not support the
scalar head, LayerNorm, Cube555 families, or ensembles. A four-v5e search using
the same scorer solved a trained 20-move Megaminx example and its solution was
independently replayed. The physical search used a test driver that supplied
the scorer directly; this does not constitute physical acceptance of the CLI
option itself. The scorer still differs numerically from CUDA, and its speed,
memory use and general search parity are not established. Details and retained
inputs are in `docs/research/2026-11-15-fp16-rounding-v5e.md`.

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
