# TPU K=1M scale plan

The four-chip v5e port published a full Cube555 depth at K=1,048,576 in
0.812330 s median across three warm synchronized calls. The same frozen
input took 1.650439 s in the participant's Kaggle implementation. Both
timers include host-ready backpointers. The participant uses owner-local
quotas and the TPU port uses the donor's exact global cutoff. The Pallas
optimization preserved both ordered publication digests and replayed eight
sampled parent links. See the December 3 measurements in the
[port ledger](TPU_PORT_LEDGER.md) for the exact bundles and native traces.

## Eight-chip scale check

The Cube555 notebook selects eight local TPU devices by default. The
public search planner rounds local frontier slots to a 128-row tile, sizes
the banks for resident plus local and peer reservations, and checks known
buffers against the per-device memory budget before allocating. This
includes the extra final source frontier when the final DMA path aligns
the full source. At larger capacities, indexed delivery aligns parents
within the current request chunk.
For larger banks the planner compares shard count, bank width and aligned
ring size jointly. Each candidate must cover one resident reserve plus the
whole local and incoming wave. It prefers the power-of-two hash fast path
and the packed S3 directory (at most 512 rank/shard entries), then ranks
feasible shapes by estimated S2 padding, peer count exchanges and S3/S4
control work per ring, S4 merge work, the final bank scan and power-of-two
delivery staging. The S4
estimate assumes balanced occupancy across owners and A/B and uses the
unpruned candidate count. It ranks shapes and does not predict wall time
or peak HBM. The existing small-bank profiles still use their
established geometry. Set `shard_count` and `parents_per_slot` to reproduce
a measured profile.

For example, K=100,000,000 is eligible for both 32×524,288 and 64×262,144
on eight chips. The banks occupy the same amount of record storage, but
the wider shard changes the live S4 merge width and leaves room for more
parents per ring. The named-array memory estimate excludes XLA program
allocations and peak liveness. The production session stores bank and
publication templates as shapes and allocates final scratch after S3–S5.

On eight physical v5e chips, the first synchronized full K=32,000,000
layer took 79.406 s with 8 shards and 64 parents per ring, and 68.335 s
with 16 shards and 256 parents. Both used 524,288-record A/B banks,
the same trained model and the same initial scramble. The full layer
used 62,500 and 15,625 rings respectively. The planner now includes
per-peer count tiles and chooses the measured 16-shard geometry at
K=32,000,000. At K=24,000,000 it keeps 8 shards and 256 parents.

On a single v5e-8 host, launch the scale check with the source directory
and its `src` directory in `PYTHONPATH`:

```sh
timeout --kill-after=15s 12h python -m benchmarks.beam_cube555_scale_physical_gate \
  --dataset "$CUBE555_DATASET" --artgor-source "$ARTGOR_SOURCE" \
  --output "$OUTPUT" --chips 8 --beam 8388608
```

Each accepted sample has the requested live beam on input and after
publication. The JSON records allocations, search warmup, compile timing,
each synchronized layer, terminal status and replay of sampled history.
By default it measures one saturated layer and projects the cost at depth
120 if the sample has no compilation events. Use `--projection-depth` for
a different cap. The projection includes measured setup and growth layers.
History payload retained in host RAM is reported separately from TPU HBM.

K=63,000,000 completed a full layer in 113.311 s with 16 shards,
524,288 records per bank, and 128 parents per ring. The peak JAX
allocation was 10.29 GiB per chip. The sampled parent chain replayed to
the exact published state. The measured setup and ramp plus 114 full
layers project to 3 h 44 min 40 s at depth 120, retaining 81.09 GiB of
history payload in host RAM.

Releasing the owned A/B banks and histograms before the private output
allocation moved the physical run beyond the earlier 90M finalization
OOM. K=90,000,000 completed a full layer in 131.756 s at 32 shards,
524,288 records per bank, and 256 parents per ring. Peak live JAX
allocation was 9.61 GiB per chip. A sampled seven-edge parent chain,
including a cross-rank handoff in the measured layer, replayed to the
exact published state. Setup and ramp plus 114 full layers project to
4 h 13 min 38 s at depth 120, with 115.79 GiB of host-RAM history payload.

K=95,000,000 and K=99,000,000 published the requested width during growth
and failed to load the final executable on the first layer starting at
that width. The 95M reservation was 8.74 GiB with 8.04 GiB reservable.
The 99M reservation was 8.88 GiB with 7.74 GiB reservable.
K=100,000,000 failed at depth 1 with that executable requesting
9.18 GiB and 9.16 GiB reservable, at both 4,096- and 2,048-row delivery
chunks. These are runtime placement limits for the tested executable
shapes and layer sequence. A completed growth layer alone does not
establish that the full-to-full loop fits.

### Reusing frontier storage after exact selection

The Cube555 move table divides the 150 labelled positions into one orbit
of size 6 and six of size 24. Every position can store an orbit-local
label in five bits. A row of 150 values fits in 24 uint32 words (96
bytes), reducing two resident frontier buffers from 320 to 192 bytes
per state pair. The host check decoded all 1,035 competition starts
exactly and decoded each of their 30 compactly permuted children to
the same labelled state. Preflight orbit membership of the initial
state and use the byte path when the invariant fails. Decode one ring
for the existing scorer and hash path, and pack the retained rows at
final write. A 96-byte state also leaves room for the target and
provenance in a 128-byte balance wire row, subject to physical DMA layout.
Measure the TPU bandwidth and unpack cost, including the current Move/Hash
input layout, before making this the default. This change can preserve the
current rollback path.

S1–S5 and the donor cutoff are unchanged. The old state for a winning
parent must remain readable after the ring drain. Until the cutoff is
frozen the pipeline has no complete list of those parents. Group the
selected requests by birth rank and parent page after freezing. Keep each
request's logical destination, index and provenance from the existing
plan. A page can be recycled after the last DMA read has completed.
An outbound payload needs its own lifetime through destination ACK.
The existing birth-first rule keeps ordinary children local and sends
state bytes only for balance moves.

With one rank and reusable row slots, retire parents with zero selected
children first. Staging one remaining parent with `s >= 1` children and
replacing it changes arena occupancy by `s - 1`. Occupancy then increases
monotonically to the selected count, so the ideal arena needs room for
the larger frontier plus staging.

Birth-first placement makes the distributed plan acyclic. A rank either
keeps all of its own winners and receives a deficit, or fills its quota
locally and sends a surplus. In the first pass, deficit ranks finish their
local births and advertise the resulting receive credits. In the second
pass, surplus ranks process parents with zero local children first, then
the others, sending only the excess children into known free slots.
The argument for peak occupancy uses the number of local children per
parent. No rank needs to receive a row before it can make room for its
outbound rows. Stage outbound chunks through destination ACK.

The page allocator can avoid fragmentation. For page width `B`, count
the selected local children `c[i]` of each physical old page. Process
pages with `c[i] <= B` first, then expansion pages. Stage one complete
old page, release it, and append its children to new-only pages with
at most one partial output page open. After `m` pages, the number of
live pages is `old_pages - m + ceil(sum(c[:m])/B)`, bounded by the
larger endpoint page count. The unrounded occupancy first decreases
and then increases, and rounding only restores the endpoint page
granularity. The input page and outbound batch still need bounded
transient storage. Allow incoming balance rows to use the same output
append cursor after the receiving rank completes its local pages.

Publish the logical index-to-physical-slot map and checked backpointers
only after global success. Keep the next S1/S2 input in logical ring order
through that map so tied candidates and provenance retain their current
order. Page grouping alone cannot change that order. Measure the cost of
the resulting gather against the contiguous baseline.

There is also an in-place schedule that retains the current contiguous
frontier ABI. After validating exactly one request per live destination,
make an edge from the old parent slot to each new destination slot. The
remaining outgoing edge count is the old row's read count. A destination
with zero remaining reads can be overwritten. Read the old parent, apply
the move, write the destination, and retire that edge. Old-only slots
can remain readable until their last use; previously empty slots start
with zero reads. Leave padding alone until all reads are done. After
draining ready destinations, each remaining vertex has at least one
outgoing edge and at most one incoming edge. Therefore the remaining
components are disjoint cycles. Save one original row per active cycle,
walk backward and write the last child from the saved row. The next
S1/S2 sees the exact former logical layout without a locator. This
schedule was checked against an out-of-place CPU reference with fanout,
cycles, and growing and shrinking frontiers.

On the mesh, finish the deficit ranks' local dependencies before
advertising their incoming slots. Surplus ranks can then stage and send
their balance moves, retire those source reads after completion, and
finish their local graph. No cycle crosses a rank boundary. In Pallas,
batch independent ready destinations by output tile, stage parent rows
before any tile write, and use one writer per touched tile. Run short
device loops over batches, with a separate path for cycles and long
chains. A naive ready wave can take a whole chain's length, so measure
ready tiles, dependency depth, source staging and read-modify-write
traffic on a real saturated frontier before choosing this over fixed-size
pages with an index map. One uint32 read count and one uint32 work-queue
slot per frontier row add about 95 MiB per chip at K=100M on eight chips.

Destructive reuse changes failure recovery. Preserve the old frontier in
recoverable storage, or rebuild it from a committed checkpoint and its
history before returning or retrying a failed depth. Validate all counts,
routes, indices and moves before the first overwrite. For retry after a
late exchange failure, checkpoint the frontier in host backing storage
at an interval and restore the intervening committed layers from
backpointers. The current immediate old-frontier return cannot share
the destructively updated arena. Keep the two-arena path where that
recovery latency is required.

First remove the full-width byte scatter from the final materializer.
For each bounded balance batch, group remote rows by output tile and
assign one writer per touched tile. The writer reads, overlays and
writes the tile, and waits before reuse in the next epoch. After the
remote drain, fill local children from their checked history in
contiguous output tiles, retaining the already delivered remote lanes.
This preserves logical indices and limits temporary row data to the
transport chunk and active tiles. Check physical layout and aliasing:
the 100M word-scatter experiment generated two 7.45 GiB temporary
regions on each chip. It was reverted.

Release frozen A/B scratch after exact selection and before allocating
output arenas on the owned search path. Retain the diagnostic snapshot
for callers that request it. Measure parent fanout, retained old pages,
incoming credits, ICI wait, and peak HBM before enabling paged reuse.

## Four-chip reference geometry

The capacity tables below describe the original 192-parent scale-up.
The profiled path uses 448 parents per rank per logical ring, a 16,384-slot
candidate pitch, 65,536 records per A/B sibling, and the same 4,096-record
final materialization chunk. Periodic S5 runs every 128 completed S4 jobs
for the 64 logical shards with two physical siblings each. The extended
period requires an explicit pressure-only diagnostic flag.

## Target and fixed geometry

The donor is MultiGPUBeamSearch `e6c41b6dc6bb3a839f6338f3cfe9eaadf8608d5a`.
Its default requested beam is 1,000,000. Its local frontier storage rounds to
1,048,576 globally for four ranks. The TPU gate rounds `ceil(K/4)` per-rank
frontier storage to a power of two, so K=1,000,000 gives 262,144 slots/rank.
This matches the donor's padded global frontier count. It does not make the
current TPU one-host publication path a multi-host implementation.

Use four TPU ranks, 64 logical shards/rank, 32,768 records per A/B sibling
bank, 8,192 padded candidate slots/ring, one 192-parent ring/rank, four outer
ring slots, and 4,096-record final materialization chunks. The scorer still
generates all 30 Cube555 moves. At K=1M:

| Quantity | Per rank | Four-rank total |
| --- | ---: | ---: |
| Requested beam | — | 1,000,000 |
| Padded frontier capacity | 262,144 | 1,048,576 |
| A/B local+incoming live envelope | 23,040 | 92,160 |
| A/B resident reserve | 4,096 per owner shard; 262,144 across 64 shards | 1,048,576 across 256 shard buckets |
| S3 unused bank space after worst-case envelope+reserve | 5,632 per bucket | — |
| Live S1/S2 candidates per ring | 5,760 | 23,040 |
| Aggregate incoming S3 limit per ring | 17,280 | — |
| Padded candidate capacity per ring | 8,192 | 32,768 |
| Parent rings for a balanced 250,000/rank input | 1,303 | 1,303 synchronized epochs |
| Padded S1/S2 score slots over those epochs | 10,674,176 | 42,696,704 |
| Useful S1/S2 score keys per saturated depth | — | 30,000,000 |

The A/B envelope is `5,760 local + 3*5,760 incoming = 23,040`. The 4,096
reserve is `ceil(262,144/64)` resident records per owner shard. Thus
`23,040 + 4,096 = 27,136 <= 32,768`, leaving 5,632. This is an intentionally
conservative all-to-one-shard envelope; runtime must still report per-shard
resident counts, request-2 reasons, and any fatal. It is not a claim that
typical Cube555 ownership is balanced.

The existing `tests/test_beam_stream3_capacity.py::test_capacity_plan_exact_local_incoming_reserve_boundary`
checks the boundary directly: with bank 32,768 and local+incoming 30,720,
reserve 2,048 fits exactly and 2,049 rejects. The existing model-gate geometry
test covers K=4,097, 16,384, and 1,000,000 without allocating the frontier.

The next frontier-capacity step is also explicit: K=1,048,576 still uses
262,144/rank and reserve 4,096/shard. K=1,048,577 raises the padded local
frontier to 524,288/rank and reserve 8,192/shard; the same worst-case ring
envelope then leaves only 1,536 records in each A/B bucket. Reject any larger
configuration when the immutable geometry plan fails before model loading or
TPU compilation.

## S5 chunk schedule

`final_chunk_width=4,096` is a compile-time multiple of the existing 128-record
Pallas DMA tile. The ordinary search factory, final depth, request/history
materialization, response exchange, receive compaction, and model gate now
carry this one value. The 128-wide value remains the default for existing
callers. An ordinary four-rank run with a timed `--profile-dir` does not start
XPlane capture or export full frontier/history unless those options are
requested separately.

For a balanced K=1M selection, history has about 250,000 records/rank, or
62 epochs of 4,096. Request routing is to the original parent source and may
be skewed; the checked worst case is 1,000,000 records on one source, or 245
epochs. Each request epoch can return at most four source chunks to one
destination, so response materialization still executes four synchronized
response subepochs per request epoch, including empty ranks.

The request snapshot is 4 ranks x 4 planes x 4,096 u32 = 256 KiB/rank; its
input and output together are 512 KiB. The history snapshot is 4 x 5 x 4,096
u32 = 320 KiB/rank; its input and output together are 640 KiB. Cube555's
materializer pads each state row to 256 bytes (64 u32 planes), so a response
snapshot is 4 x 64 x 4,096 u32 = 4 MiB/rank, plus a 4 MiB input tile. A
four-source receive compaction has 16,384 rows. Its 4 MiB input snapshot,
4 MiB dense output, and 64 KiB scatter-index vector are linear-size shape
estimates; compiler fusion and peak liveness remain unmeasured.

The transport performs count exchange once and payload exchange over a
32-program tile grid. Each rank and tile follows the same Pallas collective
sequence. This reduces outer S5 epoch count; it does not reduce bytes or the
number of 128-record DMA tiles. CPU interpret checks the single-rank byte
contract and the 8-rank JAXPR shape, but cannot validate physical ICI semaphore
behavior. Physical acceptance still needs a v5e run. The implementation uses
Pallas distributed TPU remote DMA and rank-synchronous program grids as
described by the [JAX Pallas distributed TPU guide](https://docs.jax.dev/en/latest/pallas/tpu/distributed.html).

## Per-rank storage to budget before compile

These are shape-derived backing sizes, not HBM measurements. MiB uses
1 MiB = 1,048,576 bytes.

| Allocation | Bytes/rank | MiB/rank | Scope |
| --- | ---: | ---: | --- |
| Current + next frontier, 160 bytes/state | 83,886,080 | 80.0 | Both frontiers at 262,144 rows |
| A and B banks, 64 shards x 8 planes x 32,768 x u32 each | 134,217,728 | 128.0 | Persistent per-depth A/B |
| Two exact score histograms, 128 rows x 307,328 bins x u32 | 314,703,872 | 300.125 | Padded from 307,201 score bins |
| Frozen A/B union metadata, 128 x 8 x 32,768 x u32 | 134,217,728 | 128.0 | Final-selection view; source banks remain live |
| Bounded selected records, 11 x 1,048,576 x u32 | 46,137,344 | 44.0 | Selection output |
| Pre-change full-bank record tensor, 11 x 8,388,608 x u32 | 369,098,752 | 352.0 | Historical estimate; absent from the tested bounded-compactor JAXPR |
| Final history arena, 5 x 262,144 x u32 | 5,242,880 | 5.0 | Private output before publication |
| Four-slot candidate pool, 4 x 8,192 x 32 bytes | 1,048,576 | 1.0 | Candidate-record storage only |
| Request + history source payloads, (7+8) x 1,048,576 x u32 | 62,914,560 | 60.0 | Inputs to stable rank grouping |
| Grouped request + history records, (10+11) x 1,048,576 x u32 | 88,080,384 | 84.0 | Grouped outputs including rank, source ordinal, and validity |
| One route's ordinal, destination, scatter index, and rank-tile counts | 12,713,984 | 12.125 | `(3 x 1,048,576 + 4 x 8,192) x u32`; four-rank shape estimate |
| Concatenated request + history scatter inputs, (10+11) x 1,048,576 x u32 | 88,080,384 | 84.0 | JAX scatter update arrays before compiler fusion or reuse |
| Expanded materializer parent rows, 262,144 x 256 bytes | 67,108,864 | 64.0 | Shape-derived; alias/liveness must be confirmed |
| Receive snapshot + compact output + scatter indices, (64+64+1) x 16,384 x u32 | 8,454,144 | 8.0625 | Per response subepoch; excludes small source-count/prefix controls |

The six core allocations—both frontiers, A/B, score histograms, frozen union,
bounded selected output, and history arena—sum to 718,405,632 bytes
(685.125 MiB) per rank if all are live together. Additional rows are separate
shape estimates, not a combined peak. Final request/history grouping no longer
builds bitonic pass buffers; it scans the full validity/rank inputs and uses
linear-size count, prefix, index, and scatter arrays. Receive compaction scans
the at-most-128 source counts and scatters only count-valid slots into a dense
prefix. The local JAXPR test at selection capacity 8,192 checks that neither
the `8 x 8,388,608` metadata
expansion nor the `11 x 8,388,608` packed tensor is present. These source shapes
do not establish compiler fusion, aliasing, temporary size, or physical
allocator peak. Do not mark K=1M as fitting until HLO `memory_analysis` and a
physical allocator/HBM high-water are measured with the actual model; report
those measures separately.

## Physical series after the existing v5e-4 is available

Use the existing v5e-4 and the same JAX/libtpu/toolchain. Keep compilation
cache on persistent VM storage outside the one-run bundle. Set
`JAX_COMPILATION_CACHE_DIR`, `JAX_LOG_COMPILES=1`, and
`JAX_EXPLAIN_CACHE_MISSES=1`. First establish a cache hit for an unchanged
program in the same profile; HLO, toolchain flags, device topology, or source
changes legitimately invalidate entries.

Use the ordinary model gate with `--beam-count 1000000`,
`--parents-per-slot 192`, and
`--final-materialize-chunk-candidates 4096`. A timed profile uses
`--profile-dir` without `--capture-xplane` and without
`--dump-full-frontier-history`. Keep one targeted XPlane only for a specific
first failure or a question that the warmed timing cannot answer. Warm at
least two saturated input depths, then record three untraced saturated depth
times. If the model solves or stops before that, report the actual depths and
do not label the series complete.

The short report must include requested/admitted K, beam and padded capacities,
parent rings, live and padded score slots, cold lowering/compile/first-sync,
warmed per-depth times, max per-rank/per-shard live and receive counts,
request-2 counts with causes, fatal/rollback status, selection and history
counts, measured HBM/allocator high-water with its source, and time spent in
S3, S5 and host waits. Preserve ordinary atomic publication and exact replay
for any returned path. Do not rerun K=4,097 just because a later capacity or
chunk parameter changed; use its existing physical fixed-key receipt unless
the changed contract reaches that gate.

## Same-input full-depth comparison

Use four v5e chips for both runs, the same model source, `q555_2k_BEST.pt`,
and a shared binary with 262,144 rows per rank. Each row has 150 Cube555
labels and ten zero bytes. The local fixture
`.tmp/cube555-paired-k1048576-s20261122.u8` has 1,048,576 distinct legal
states and contains neither the goal nor any one-move predecessor of the
goal. Recreate it from the same puzzle and NumPy runtime by concatenating
`make_legal_scrambles(puzzle, batch=262144, seed=20261122 + rank,
depth_choices=(20,)).states` from `benchmarks.layernorm_quality` in rank
order, with ten zero bytes appended to each row. Its SHA-256 is
`d2a3b30439264f339fe4fc28c6d850b26411dbf47cdb94c625184b9999492bf5`.
Set `ARTGOR_SOURCE` to `kaggle-cube555-speed-20261122/baseline-engine`
in the archive of the [Kaggle Cube555 reference](https://www.kaggle.com/code/kamilla1158/cayleypy-cube555-tpu-beam-q).
Use its unmodified `jax_beam_spmd_v_only.py` for the comparison. The paired
report checks the engine SHA-256 recorded by the Kaggle runner against the
pinned archive digest. The archived `jax_model.py` has SHA-256
`93955759e1c36031ab983a41249d10406d77eae52b9daee058421a2cde0e86d6`.

```bash
CHECKPOINT="$DATASET/model/q555_2k_BEST.pt"
KAGGLE_ENGINE="$ARTGOR_SOURCE/jax_beam_spmd_v_only.py"
python -m benchmarks.beam_cube555_kaggle_depth \
  --engine "$KAGGLE_ENGINE" --model-source "$ARTGOR_SOURCE/jax_model.py" \
  --checkpoint "$CHECKPOINT" --puzzle-info "$DATASET/model/puzzle_info.json" \
  --frontier "$FRONTIER" --output kaggle-paired.json
python -m benchmarks.beam_cube555_model_search_physical_gate \
  --dataset "$DATASET" --artgor-source "$ARTGOR_SOURCE" \
  --checkpoint "$CHECKPOINT" --paired-frontier "$FRONTIER" --beam-count 1048576 \
  --paired-kaggle-report kaggle-paired.json \
  --parents-per-slot 448 --final-materialize-chunk-candidates 4096 \
  --rings-per-consume 16 --final-birth-placement --sparse-s2 --output tpu-paired
```

Both commands restart each sample from the same full frontier and empty prior
history and run one synchronized depth. The first execution and one additional
warmup are excluded. `--paired-compiled-memory` adds memory estimates from
the executable handles first observed during the run. It reads these after
timing and leaves the separate allocator peak fields intact. The TPU report
records the 2× result in
`paired_full_depth.kaggle_2x_comparison` after validating the shared inputs,
published counts and warm samples. `--paired-kaggle-report` enables the
donor's birth-aware final placement. The report checks that the number of
children transferred between ranks equals the sum of the source ranks'
surpluses. Request and history metadata can also cross ranks. Both medians
include host-ready backpointers. The comparison checks the two timing
endpoints and the recorded replay checks, and requires the Kaggle total to include device,
backpointer and control intervals. Custom Kaggle engines can still produce standalone timing
reports. The Kaggle report includes a separate
artifact-write time and flush. The Kaggle baseline
uses owner-local quotas and top-K. TPUBeamSearch uses the donor's exact global
cutoff and ordered publication. Record that difference alongside throughput.
The TPU command selects the birth-local placement from the donor's
[`codex/beam-final-placement` revision](https://github.com/TryDotAtwo/MultiGPUBeamSearch/blob/3afd74a7354c0922546bbf9c2582063db5e14529/src/final_placement.hpp).
After timing, the runner derives the source-to-destination matrix from
committed history and checks that moved children equal the sum of source
surplus over target quotas. The count covers logical child states. Measure
request, history and response wire bytes separately in a trace.
The TPU command reserves two windows for candidate staging. It preserves
serial S3–S5 consumption and can submit the next S1/S2 window before waiting
for the current consumer. The depth-owned consumer donates the two candidate
banks and the two histogram-version arrays across windows. At K1M these
four arrays total 160.125 MiB per rank. Use a physical trace to measure the
resulting HBM allocation and device overlap.
Its depth reset initializes unused A/B records to neutral values. The normal
S4 commit then updates only the 128-aligned span covering the old and new
live records, including slots retired by deduplication or thresholding.
Each committed histogram version stores a sorted live score prefix and an
aligned count tile. Periodic S5 takes the per-ordinal minimum of the active
score prefixes from A and B. At each cutoff this counts the larger of the two
CDFs, as with the dense layout. The exact Hash128 union used for request 2 and
final selection still reads the resident banks. At K1M, the two sets of
histogram versions occupy 32.125 MiB per rank with the score-prefix layout.
Exact request 2 accumulates one dense histogram per rank while scanning the
logical shards. The K1M lowering has no `64 x 307328` intermediate for the
per-shard histograms (75 MiB per rank in the previous layout). Request 2 and
final selection merge the sorted clean A/B prefixes one logical shard at a
time, with the original sort fallback for unordered inputs.
The final path drains both siblings at the active threshold and computes the
final histogram and selection from the same frozen union. Underfill uses
`UINT32_MAX` as the final cutoff, matching CUDA. The second online
request-2 clean pass is needed for renewed admission and is retained there.
When the existing clean run is strictly Hash128-ordered and the dirty tail
fits a smaller static span, S4 sorts the dirty span and merges it into the
clean run. It selects the same winner by score, parent index and route. S4
uses the full-span sort when the smaller merge is inapplicable.

Final history writes scatter all five wire fields into checked unique target
slots in the tiled arena. At publication, the device verifies coverage, route,
and the full parent index against the original source's live count. The host
starts an asynchronous transfer of the parent low/high words and packed route
in target order (at most 12 MiB across four ranks at K1M). One accepted depth
can have a pending transfer. Reads or the next publication resolve that layer.
The paired single-layer comparison explicitly waits for host history before
stopping its timer. Multi-depth samples can overlap the history copy and the
next compute depth.

S3 writes each DMA payload directly to its final peer snapshot. It copies
power-of-two groups of 128 records covering the live prefix and fills the
untouched suffix locally before acknowledging the peer. The local/remote
split uses one stable owner-prefix pass and two scatters. The remaining S3
bitonic network receives only the threshold-admitted hash, score, payload ID
and input ordinal. At capacity 8192, the device chooses a span of 1024, 4096
or 8192 slots and gathers the winners' metadata once by input ordinal.
The four-rank probe
exercises asymmetric send and receive counts, an empty peer, and live data
spanning more than one tile. Run it on the same allocated TPU when validating
the transport change:

```bash
python -m benchmarks.beam_rdma_ring_probe --mode variable-direct \
  --output s3-variable-direct.json
```

## Frozen full depth on the native CUDA donor

The shared TPU fixture is a single rank-major file. The donor's
`BEAM_BENCHMARK_FRONTIER_FILE` loads an exact rank-local file and reloads
it before each measured depth. Split the original bytes and bind the rank
geometry to the TPU receipt before handing the files to the native runner.

```bash
python -m benchmarks.prepare_cube555_native_frontier \
  --frontier "$FRONTIER" --tpu-report "$TPU_REPORT" \
  --beam-count 1048576 --ranks 4 --output cuda-frontiers
```

Use the donor's Linux `production_runner_libtorch_stream1` build for 150
logical bytes, 160 storage bytes and 30 moves. Point `BEAM_BLEND_DIR` at the
prepared single-member ResMLPQ ensemble with coefficient 1.0,
`BEAM_WEIGHT_DIR` at its member's weights, and `BEAM_PUZZLE_INFO_JSON`,
`BEAM_GENERATOR_PATH` and `BEAM_TEST_CSV` at the same Cube555 inputs. Use
`BEAM_ENSEMBLE_BACKEND=libtorch`, `BEAM_STREAM1_EXECUTOR=libtorch_eager`,
and set both `BEAM_SOLVED_NEIGHBORHOOD_RADIUS` and
`BEAM_STREAM2_SUFFIX_RADIUS` to zero.

Run the donor's `NativePipelineProbe` in its frozen-fixture mode with
`fixtures=[cuda-frontiers/frontier-rank-{rank}.bin]` in rank order,
`physical_bytes=160`, `world_size=4`, `puzzle_id=40`, and six repeats.
Its existing launcher sets the collective ID and per-rank fixture path,
checks that the CUDA plan admits the requested beam, and discards the first
repeat. Require every measured rank to consume and publish all 262,144
states. Use the slowest rank for each sample. The native timer includes
asynchronous history submission and a nonblocking pump. The TPU paired
timer waits for host-ready history. Report these boundaries separately
until the CUDA timer covers the same completion event.

The physical one-rank CUDA row-40 replay confirms a full trained solve
and the isolated scorer run provides useful-FLOP throughput. A four-rank
frozen CUDA run still needs Linux CUDA/NCCL hardware and a receipt from
that run. Counts in the timing run do not prove ordered publication parity.

## Isolated scorer utilization

Use the retained `cube555-scorer-calibration-k131072.bin` on both backends.
The four rank-major partitions contain 32,768 zero-padded states each. The
single ResMLPQ checkpoint performs 49,377,280 useful dense FLOPs per parent.
The TPU report includes both resident raw Q and a second scope through
the production score keys and numeric status. With the timed CUDA key
capture, `with_score_keys.native_cuda_performance` checks the padded corpus,
checkpoint, puzzle, action order, complete key shape, LibTorch backend and
useful dense work before comparing warm, host-synchronized medians. The
CUDA event timer remains in the source capture. Key differences are
reported independently.

```bash
python -m benchmarks.beam_cube555_model_search_physical_gate \
  --dataset "$DATASET" --artgor-source "$ARTGOR_SOURCE" --checkpoint "$CHECKPOINT" \
  --scorer-only --scorer-frontier "$CORPUS" --diagnostic-parents 131072 \
  --native-scorer-keys "$CUDA_KEYS" --native-cuda-driver-max-sm-clock-mhz 2100 \
  --dump-scorer-keys --output tpu-scorer
```

`scorer_keys.u32le` stores the complete `[131072, 30]` key matrix in the
original corpus and move order. Its host copy and write occur after all timed
samples. Match the padded corpus and checkpoint digests before comparing the
matrix with CUDA. Use key and ranking discrepancies as scorer diagnostics.
Use the clock option with `nvidia-smi --query-gpu=clocks.max.sm --format=csv`
from the GPU that produced the capture. The example uses the retained
RTX 3070 Laptop driver's reported 2100 MHz maximum. With no driver
maximum, the report leaves the CUDA peak share and relative peak share
unset. The TPU reference is 788 dense BF16 TFLOP/s for four v5e chips.
These shares use useful dense operations and complete scorer wall time.
The GPU denominator uses the dense FP16 Tensor Core reference with FP32
accumulation. The capture records permission for reduced FP16 accumulation
in the body separately from the FP32 readout.

The probe can be prepared on CPU with the donor's Python dependencies. On
Windows, use a relative `--out` under the checkout for TorchScript export.
At donor ref `dfa62e9d05f514b45139bca45498f316a7c48c02` the Cube555 CUDA source
matches the pinned `7a64b795` reference.

### Windows CUDA LibTorch

The [S1 build](../benchmarks/cube555_native_s1_windows/CMakeLists.txt) compiles
the donor benchmark and readout sources against CUDA and LibTorch. The runtime
selects the donor's LibTorch FP32 head, quantization and numeric guard after
its FP16 Cube555 feature body.

Run from the TPUBeamSearch checkout in an x64 Visual Studio Developer
PowerShell. Use absolute paths for the donor checkout `$Donor`, prepared
artifact directory `$Prepared`, retained corpus `$Corpus`, CUDA toolkit
`$Cuda`, and CUDA PyTorch interpreter `$Python`. Choose a writable ASCII path
for `$Scratch` to build with NVCC. A Windows short path alias works for a
workspace with a non-ASCII path. Use `$CudaArch = 86` for the tested RTX 3070
Laptop GPU.

```powershell
$TorchCmake = & $Python -X utf8 -c 'import torch; print(torch.utils.cmake_prefix_path)'
$TorchLib = & $Python -X utf8 -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "lib")'
New-Item -ItemType Directory -Force -Path $Scratch | Out-Null
$env:TMP = $Scratch
$env:TEMP = $Scratch
$Build = Join-Path $Scratch 'cube555-s1-build'
cmake -S benchmarks/cube555_native_s1_windows -B $Build -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release `
  "-DCMAKE_CUDA_ARCHITECTURES=$CudaArch" "-DDONOR_ROOT=$Donor" `
  "-DCMAKE_CUDA_COMPILER=$Cuda/bin/nvcc.exe" "-DCUDAToolkit_ROOT=$Cuda" `
  "-DCMAKE_PREFIX_PATH=$TorchCmake"
cmake --build $Build --target stream1_ensemble_benchmark -j2

$env:PATH = "$TorchLib;$Cuda/bin;$env:PATH"
$env:BEAM_ENSEMBLE_BACKEND = 'libtorch'
Remove-Item Env:BEAM_ENSEMBLE_INFERENCE_MICRO -ErrorAction SilentlyContinue
Push-Location (Split-Path -Parent $Corpus)
try {
    & "$Build/stream1_ensemble_benchmark.exe" "$Prepared/probe" 32768 131072 0
} finally {
    Pop-Location
}
```

The RTX 3070 Laptop run used LibTorch 2.8.0+cu128 and NVCC 12.5.82. Seven
CUDA-event samples for the complete retained corpus gave a median of 0.39620 s
(0.39207–0.40491 s), or 16.335 useful TFLOP/s. The run reported one ResMLPQ,
zero numeric errors and exact agreement with the FP32 readout oracle for the
first batch. This measures S1 through production score keys. The 40 SMs and
the driver's maximum reported SM clock of 2.100 GHz give a computed ceiling
of 43.008 dense TFLOP/s at 512 FLOPs per SM per clock for FP16 tensor operations
with FP32 accumulation. The useful rate is 38.0% of that ceiling. The clock
was not sampled during the run. [NVIDIA Ampere GA102 whitepaper, Appendix A](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf#page=49)

The retained
[raw Windows result](../.tmp/native-cube555-s1-win/run-libtorch-k131072-b32768.json)
is in the local worktree.

Use the resident key endpoint for comparison with the TPU scorer. Copying
keys back and writing files take place after the samples:

```powershell
cmake --build $Build --target cube555_native_key_dump -j2
& "$Build/cube555_native_key_dump.exe" "$Prepared/probe" $Corpus 32768 0 `
  "$Scratch/cuda-scorer-keys.u32le" --timed |
  Set-Content -Encoding utf8 "$Scratch/cuda-scorer-keys.json"
```

Both GPU and TPU comparisons use the host-synchronized samples through
device-resident score keys and numeric status. The CUDA event samples are
also recorded. The retained RTX 3070 Laptop run has a first synchronized
call of 0.735317 s, followed by five warmups and a 0.366455 s median across
twelve samples. This is 17.66 useful dense TFLOP/s for 131,072 parents.
It is 41.1% of the computed 43.008 TFLOP/s ceiling for FP16 with FP32
accumulation using the driver's 2100 MHz maximum. The CUDA runtime reports
1290 MHz separately. Neither clock value was a measurement during the run.
Use the [timed CUDA result](../.tmp/native-cube555-s1-win/keys-libtorch-k131072-timed.json)
for this timing scope. It records the actual backend, precision settings,
corpus and checkpoint digests, move order and full key digest.

The [retained key capture](../.tmp/native-cube555-s1-win/keys-libtorch-k131072.json)
and the timed capture have identical key bytes and zero numeric errors.
A physical comparison after permuting the rank
partitions and reversing each partition reproduced all original keys in the
corresponding row order. Match its `corpus_sha256` to the TPU report's
`input.padded_file_sha256` and verify the checkpoint before using the dumps
for numerical comparison.

### Linux CUDA CUTLASS

Set `CUDA_ARCH` for the actual GPU and build the full donor benchmark target
with the CUTLASS and NCCL dependencies.

```bash
PYTHONPATH="$DONOR:$DONOR/integrations/cayleypy_native" \
  python -m benchmarks.prepare_cube555_native_scorer \
  --donor "$DONOR" --assets "$DATASET/model" --corpus "$CORPUS" --out "$PREPARED"
cmake -S "$DONOR" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBEAM_STATE_LOGICAL_BYTES=150 -DBEAM_STATE_ALIGNMENT=16 -DBEAM_MOVE_COUNT=30 \
  -DBEAM_CUDA_ARCHITECTURES="$CUDA_ARCH" -DBEAM_ENABLE_LIBTORCH_STREAM1=ON \
  -DCUTLASS_DIR="$CUTLASS" -DNCCL_INCLUDE_DIR="$NCCL_INCLUDE" -DNCCL_LIBRARY="$NCCL_LIBRARY" \
  -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build "$BUILD" --target stream1_ensemble_benchmark -j2
(cd "$(dirname "$CORPUS")" && env -u BEAM_ENSEMBLE_INFERENCE_MICRO \
  BEAM_ENSEMBLE_BACKEND=cutlass "$BUILD/stream1_ensemble_benchmark" \
  "$PREPARED/probe" 32768 131072 0)
```

Require `full_frontier_file`, one model, a passing self-check, and the
resolved CUDA backend. Save the raw CUDA event times and hardware used.
Report `6.47197884416 / median_seconds` as useful CUDA TFLOP/s. Run the same
corpus on TPU with its ordinary BF16 scorer. Track exact ranking and replay
on a separate paired result because the native FP16 scorer can differ.

## Limits

The physical scale check covers a single TPU host. NCCL parity and
multi-host TPU publication require separate verification. The current
packed Cube555 path reuses one 96-byte frontier through pages; one billion
states would require 89.4 GiB for that arena alone, before A/B, history,
weights or scratch. This arithmetic does not establish a supported beam
width. The earlier 149/298 GiB estimate describes the historical 160-byte
single/double-frontier layout.
