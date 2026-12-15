# Whole-architecture TPU port acceptance ledger

The user's completion condition is the whole architecture plus a GPU/TPU
comparison, not isolated kernels. No complete-port or performance claim yet.

2026-11-19 physical gate v11 passed on the existing four-device v5e-4 VM in
`us-west4-a`; no replacement instance was created. The archive is pinned by
SHA256 `374c8dd0689976f99fffb581fce06b3de62c297bbc581a184e2af3392196d642`
(committed source `7097303db205bdfb9f799d1795e3a76b1fb7316a`, donor
`616f026eac013826deb85f94e52acc886093f82b`). Production S5 histogram exchange
now uses device-side `lax.all_gather`; the old multi-rank Pallas remote-copy
path produced zero wire values on hardware. At the maximum gate geometry
(4 ranks, 16,384 bins, 8,192-entry banks, request-2 candidate capacity 2,048,
aggregate receive capacity 6,144), request-2 selected threshold 2,047 and
admitted exactly 2,048 clean A entries per rank with no errors. The integrated
pressure round matched the pre-reserved control exactly. The overflow round
set sticky-fatal and a common error on all four ranks, and launched no S4 jobs.
The report and compiled HLO are preserved under
`.tmp/flexstart-physical-gate/recovered-v11/beam-stream-round-v5e4-20261119-v11/`
and packed in `v11-artifacts.tar.xz` (SHA256
`c5290895fb7f7ee2761dbd68219b7edf981d01558b6dd7f10bc3dc2eedec6411`). This
accepts the request-2/S5 round and overflow contract only; no full-search,
outer-ring lifetime, eight-chip, replay, or performance acceptance follows.

The current donor `TryDotAtwo/MultiGPUBeamSearch` main is now
`30570243a19b59da0ca1a7bd0e379aeb1b0a92f8`, 14 commits beyond the donor SHA
embedded in v11. A GitHub compare of those revisions shows changes to Rust
resident-session ownership/metadata persistence, its Python bridge, tests, and
documentation; no CUDA beam stages, scorer kernels, NCCL exchange, or search
ordering sources changed. The v11 algorithmic reference therefore remains
valid, while the next full-search acceptance should identify the donor as
`30570243a19b59da0ca1a7bd0e379aeb1b0a92f8`.

The solution path now decodes the packed K2 suffix, joins it to the exact
history prefix, and replays source-index moves against the complete goal-state
bytes. Six targeted local tests passed (27 total across solution, depth driver,
suffix-table and adjacent K2 modules); this closes only the local reconstruction
contract. Model/checkpoint loading, physical outer-ring lifetime, and full-search
acceptance remain open.

Collector V2 is now terminal ERROR, not pending. Single and grouped append are
exact on eight TPU v5 lite devices; full collector fails compilation at dynamic
VMEM offsets[0,shard_id] (E2003 alignment). Complete outputs are retained in
`test_results/beam_collector_v2/`; see report.md for scoped timings and hashes.
A failing structural regression catches the exact scalar load; aligned vector
selection/reduction fixes it locally. Six gather/scatter tests pass in8.81 s.
Physical full-collector confirmation is still required before the integrated
S3/RDMA/collector gate. The earlier full run completed704 tests with zero
failures/errors/skips in1227.68 s; it predates this correction. The corrected
full run completed712 tests in1033.87 s with zero failures/errors/skips:
`test_results/local_collector_v3_regression.xml`.
Collector V3 is terminal ERROR (source12aae5b085a58ff81eec60ac1eb73009cae927c0,
launcher7c54e20fd1c68135a888ec0dcf1d54f3accdd701). Its recovery coordinator runs
full first and integrated S3 only after exact success. Outputs are downloaded
into `test_results/beam_collector_v3/`: full compile rejects8x256->8x128 gather
across multiple source vregs; integrated was not started, no timings exist.
Candidate128-column banked gather passes7 local tests; full regression82378
completed764 tests in1066.95 s with zero failures/errors/skips:
`test_results/local_collector_v4_regression.xml`. Physical V4 remains pending.

The next standalone physical S4 gate is prepared in `benchmarks/beam_s4_probe.py`,
not submitted. It checks a reserved128 job across eight devices, including both
histogram slots and empty/nonempty outputs, before diagnostic3/21 timing. Four
fixture/operator interpreter tests pass in59.79 s (missing-module tests were
red first); XML: `test_results/local_s4_probe_regression.xml`. It intentionally
does not claim ready-queue integration, production307201-bin scalability,
global S5, concurrent snapshot safety or beam performance.

Post-da90c64 local work (not yet physically accepted): external S4 dedup retains
score/parent64/route winners without a shard cap; CPU source comparisons pass.
Sorted-score histogram and explicit DMA publication primitives pass interpreter
checks. One reserved physical S4 job composes clean+dirty count, threshold,
dedup, histogram and aliased record/histogram/control commit. Two sequential
jobs verify empty-result clearing and histogram flip-back. It still needs
logical A/B scheduler integration, bounded production scratch, full source
replay and compiled alias/memory/profile evidence. Local committed-histogram
snapshot returns uint32 low/high pairs and passes a carry test; concurrent
snapshot ownership and coordinated S5 request/reduce epochs are not implemented.
Details and individual test scopes are in
`docs/research/2026-09-05-resident-s4-publication-contract.md`.

The bounded128 S3/snapshot-exchange/collector composition now has a saved
eight-rank source-backed fixture and a physical TPU gate harness. Local replay
checks every A/B/control/fatal element with a simulated network and passes
(with its ABI test: 2 passed in 353.12 s). Remote snapshots are assembled in
ascending source order and admitted as one batch, separately from local input,
matching the audited CUDA dispatcher boundary. Functional copies, retained
snapshots, coordinated stop and physical composition remain open. This is not
CUDA execution, real RDMA, overlap or full-beam performance evidence. See
`docs/research/2026-09-05-collector-transport-integration.md`.

Full composition regression: 675 passed in 921.58 s, with source and route CPU
oracles enabled; `test_results/local_stream3_collector_regression.xml`.
The later S4 ready selector has 21 separate passing tests in 8.95 s, recorded
in `test_results/local_s4_ready_regression.xml`; it was not collected in that
full run. See the resident S4 publication audit for remaining residency,
histogram completion, queue integration and physical validation requirements.

Collector V1 terminated with a Mosaic gather lowering rejection on eight TPU
v5 lite devices: `Only take_along_axis-like gathers supported`. No device
correctness or timing was produced; see `test_results/beam_collector_v1/report.md`.
The concrete JAXPR index-shape mismatch is reproduced for append/scatter and
fixed with broadcast indices plus take_along_axis. Fifteen related local tests
pass. The next sequential single/group/full collector bundle is prepared.
Final regression including scatter, gather correction and harness: 664 passed
in 435.19 s, zero skips/errors/failures, with source CPU oracle enabled; XML
`test_results/local_collector_bundle_regression.xml`. Private collector V2
submitted and confirmed QUEUED: source `bad92c169a1001878ccb625f609c6cb634585b53`,
launcher `7743d33`. It runs isolated single/group/full checks sequentially.
Download terminal output to `test_results/beam_collector_v2/`; inspect bundle
and every nested JSON/log. Pending is not physical acceptance.

Hash-to-shard collector grouping now has an interpreter baseline: stable
metadata partition, counts/offsets, and actual independent Hash128 shard salt.
Three supplied-ID cases and one independent uint64 hash-composition case pass.
Physical compilation and resident scatter/publication remain unverified.
Full regression: 654 passed in 466.33 s, no skips, with original source CPU
oracle enabled; XML in `test_results/local_collector_routing_regression.xml`.
The subsequently added all-shard preflight passed its two separate interpreter
tests. See the collector/transport integration note for CUDA batch-fatal scope.

Variable-count snapshot transport has been extracted from the diagnostic
benchmark into `beam_remote_exchange.py`. The function body is unchanged
(at extraction, compared directly with the prior Git version); the benchmark imports it.
Eleven related local tests pass (1.70 s), including a new traced output-ABI
test that was red before extraction. This is not fresh physical execution.
Nonzero copies still transfer full capacity and keep one snapshot per epoch;
neither direct collector integration nor count-proportional traffic is proved.

The next full suite reported 651 passed / 1 failed: RDMA `lax.rem(epoch,2)`
mixed an int32 program ID with an int64 Python literal when x64 was enabled.
A two-mode ABI trace reproduced that failure only with x64 enabled. Explicit
int32 remainder constants fix it without changing the DMA ordering; 12 related
tests now pass. The full 654-test regression above also passes after this fix.

Multi-tile collector extension is under local validation:
`pallas_collector_append_group` preflights the entire group against one sibling
before any per-tile append, so insufficient whole-group capacity cannot produce
a partial write or distribute the group across siblings. Three red tests then
passed (10.09 s), including 256/257 records and exact-full. All sixteen related
collector/adapter tests pass (17.27 s). This still uses functional buffer copies
and a whole-tuple completion boundary, not resident aliasing or concurrent
count publication. Physical collector V1 remains pinned to the prior single-tile
source; this extension is not included in that pending result.
Full local regression for this extension: 647 passed in 412.75 s, with the
original CPU C++ oracle enabled. Physical multi-tile confirmation remains open.

Serialized collector work in progress: `beam_collector.py` now has a Pallas
functional append for one A/B pair and a group of at most 128 records. Five
initial interpreter tests passed (6.63 s); physical lowering is unverified.
It preserves other records, uses clean+dirty offset, prefers writable current
then sibling, and latches fatal instead of dropping a group. This is NOT the
final resident collector: it returns whole buffers, has no proven donation,
and requires waiting for the entire tuple before publishing control. The
control call has no record-store dependency on its own; a concurrent consumer
must not observe it independently. Production integration needs explicit
commit ordering, grouped multi-tile reservations, shard selection and DMA
lifetime checks. No overlap or allocation-efficiency claim is made.
Full local run: 642 passed in 540.06 s. Additional repeated-arrival/sticky-fatal
coverage passes with all six collector tests (21.93 s), and the later physical
harness adapter test passes (4.88 s). Those additions were checked separately
from the already running full suite. No physical collector result yet.

Composed external S3 V1 is physically exact at N256/512 on eight TPU v5 lite,
source `bb6c38a`, launcher `9619cdc`; see
`test_results/beam_external_stream3_v1/report.md`. Threshold/dedup/actual owner/
split match recorded original CPU C++ fixture outputs for all five arrays.
Diagnostic medians 0.77270/0.83023 ms are not beam speedups. Source fixture
checkout was dirty, with actual file hashes retained; CPU parity is not CUDA.
Collector/RDMA and ring payload restoration remain outside this gate.

Composed external S3 now executes threshold/dedup -> actual Hash128 owner ->
external split in `pallas_external_stream3`. An original C++ Stream3 oracle
fixture (N256, world8, rank3, threshold5, reverse payload tie priority and
nonzero parent high words) was red before implementation, then passed in
35.11 s. It checks local/remote metadata, counts, offsets and neutral tails.
Full local regression: 629 passed in 428.54 s with CPU C++ oracle enabled.
This is interpreter/source parity, not physical composed TPU or CUDA evidence.
Metadata must already correspond to payload IDs; ring payload restoration,
collector and transport are not implemented by this composition wrapper.

External S3 split V1 is physically exact at N256/512/1024 on eight TPU v5 lite;
see `test_results/beam_external_split_v1/report.md`. All five output arrays
match independent partition expectations and hashes. Diagnostic medians are
0.73925/0.75874/0.82799 ms. Supplied-owner split and its whole count scratch
are validated at these shapes only; real owner-after-dedup composition and
collector/RDMA integration remain pending. Source `c73f601`, launcher `fc6a7f5`.

External Stream3 dedup V3 is physically exact at N=256 and N=512 on all eight
TPU v5 lite devices, source `5e08ff60f3d470cef6ccdf0fc173510a827aecd3`.
See `test_results/beam_external_dedup_v3/report.md`: zero metadata/count
mismatches and equal output hashes, diagnostic medians 0.72310/0.76190 ms.
This closes the external dedup scratch-layout gate only. Routing after dedup,
collector integration, larger-N efficiency and whole GPU/TPU replay remain open.

External S3 split now has a diagnostic Pallas implementation in
`beam_external_sort.py`, using tiled external sorts instead of whole-N gather.
It consumes supplied owners and aligned `[1,128]` counts, preserving stable
local/owner-grouped remote order, route fields, parent high words and neutral
tails. Four N256 tests were observed red before implementation and then passed
in 64.17 s. Full local suite including original CPU C++ oracle: 626 passed in
422.43 s. This is not physical split evidence or composed source-owner parity.
The `(world_size+1,N)` count scratch still uses a whole-window reduction and
must be checked for physical lowering/VMEM limits; it is not an efficiency claim.
After the full run, coverage was extended to mixed N512: all five split tests
passed in 75.84 s. No production code changed after that full run.

| Contract | Implementation/evidence | Remaining acceptance |
|---|---|---|
| Logical types / uint32 SoA | beam_types.py; high-word and padding tests | all consumers, physical TPU |
| Local pipelined transport | beam_transport.py, 2/3 input buffers; race simulation | physical DMA trace and throughput |
| S1 MOVE_COUNT score producer | existing inference engines; `beam_score.py` converts float outputs to CUDA-compatible keys inside candidate-round production | full selected-model/depth caller, TPU compile and parity |
| S2 immediate hash / exact goal | beam_stream2.py; independent C++ source oracle | real TPU compile, valid-input launcher, K1/K2, bounded solved collection |
| Hash128 owner/shard arithmetic | beam_hash.py uint32 pairs; edge/random modulo tests and C++ oracle | physical TPU lowering, fingerprint and K1 bucket salts |
| S3 threshold/sort/dedup | beam_dedup.py plus beam_stream3.py bounded Pallas split; source differential tests | physical split compile, HBM-scale sort and collector integration |
| S4 threshold/sort/dedup | same primitive with score/parent64/route tie-break; C++ oracle | resident A/B collector, independent capacity/trigger, committed histogram |
| S5 | beam_dma_ring.py host ordering oracle; readiness/send/recv/consume/ack, zero-count and wrap tests | Pallas remote DMA, coordinated threshold, race and physical TPU tests |
| Three scratch overlays | design only | explicit arena plan, alias report, drain gates |
| Final | source read, design only | exact global cap/ties, balance, request/response, padding, history, replay |
| Stop | design only | bounded solved records, no collective deadlock, multi-rank stop |
| Whole depth / multi-depth | not implemented | original CUDA replay and 8-TPU replay on identical fixtures |

`beam_dma_ring.py` now makes the S5 slot-lifetime contract executable before
introducing remote DMA: destination readiness precedes a nonzero start, source
reuse follows send completion, destination reuse follows receive, consumption
and acknowledgement, and a zero-count rank participates without waiting for a
DMA that was never started. Four tests cover two-slot reuse across four epochs.

The first physical Pallas RDMA gate is exact on eight TPU v5 lite devices; see
`test_results/beam_rdma_ring_v1/report.md`. A 32 KiB/device right-neighbor push
with distinct DMA send/receive semaphores and explicit start/send-wait/recv-wait
matched the independent rotation oracle with zero mismatches. Median diagnostic
call time was 0.521 ms, but this is neither a variable-count S5 exchange nor
overlap proof. Readiness, two-slot ack/reuse and zero-count physical gates remain.

The two-slot physical gate now passes on eight TPU v5 lite devices; see
`test_results/beam_rdma_ring_v2/report.md`. Four epochs exercise one wrap of
both HBM destination slots with readiness, separate per-slot DMA semaphores,
receiver consumption and acknowledgement before reuse. Both all-active and
alternating zero-count cases are exact with zero mismatches; zero-count epochs
start and wait on no remote DMA. Next is a real per-edge variable-count Stream3
exchange with explicit capacity and count metadata, not a synthetic fixed-size
ring.

Variable-count RDMA V3 failed before execution; see
`test_results/beam_rdma_ring_v3/report.md`. Root cause is direct predicate
loads from `pl.ANY` count references, which Mosaic correctly rejects because
HBM must be accessed through async copies. The local send count is now scalar
prefetched and the received count is staged into per-slot VMEM before branching.
V4 physical confirmation is required; no Stream3 correctness claim is made yet.

Variable-count RDMA V4 compiled but the benchmark then failed in its shared
warmup loop; see `test_results/beam_rdma_ring_v4/report.md`. Its four-input
compiled executable was called with one tuple argument. Invocation is now
centralized so tuple placements are splatted while legacy single-input probes
retain their existing call shape. V5 still requires physical correctness and
timing confirmation.

Variable-count RDMA V5 is physically exact on eight TPU v5 lite devices; see
`test_results/beam_rdma_ring_v5/report.md`. Across all seven peer offsets it
matches independent payload and count hashes with zero mismatches, including
zero-count epochs, a capacity-128 boundary, neutral fixed-slot tails and
two-slot reuse. The isolated diagnostic median is 0.6545 ms over 21 samples
after three warmups. This validates transport only; the next gate is one
compiled `pallas_stream3_split` output-layout to variable-exchange boundary.

Integrated split-to-RDMA V6 failed during Mosaic lowering; see
`test_results/beam_rdma_ring_v6/report.md`. The wire adapter used advanced
integer indexing directly on a Pallas Ref, which TPU rejects. It now loads the
whole aligned `[8,128]` block before permuting the local value. No integrated
correctness claim is made until V7 physically compiles and matches the oracle.

Integrated V7 reached the next lowering boundary: array advanced indexing
became a general gather, while Mosaic supports only take-along-axis-shaped
gathers for this layout. See `test_results/beam_rdma_ring_v7/report.md`. The
wire adapter now broadcasts the index to `[8,128]` and explicitly uses
`take_along_axis(axis=1)`. V8 physical confirmation remains required.

Integrated V8 accepted the payload gather and then failed on the dynamic
`count_ref[0, peer]` tiled-VMEM scalar load with Mosaic E2003 unproven
128-lane alignment; see `test_results/beam_rdma_ring_v8/report.md`. Count and
offset control vectors are now loaded as aligned blocks and device-dynamic
peer values are selected by a one-hot mask reduction. V9 physical confirmation
is required.

Integrated V9 passed aligned control selection but Mosaic rejected reduction
over `uint32`; see `test_results/beam_rdma_ring_v9/report.md`. The bounded
count/offset masks now reduce as `int32` and cast back to `uint32`, matching the
already compiled Stream3 count pattern. V10 physical confirmation is required.

Integrated V10 passed control reductions but Mosaic could not legalize the
unsigned vector minimum used to clamp gather indices; see
`test_results/beam_rdma_ring_v10/report.md`. The bounded index arithmetic and
minimum now run as `int32`, without changing selected lanes. V11 physical
confirmation is required.

Integrated V11 is physically exact on eight TPU v5 lite devices; see
`test_results/beam_rdma_ring_v11/report.md`. One compiled program executes
bounded N=128 Stream3 split, device-rank route formation, ring-ordered wire
packing and seven-epoch variable RDMA. Local, wire and received payload/count
outputs match the independent oracle with zero mismatches, including a
capacity-128 edge, zero edges and neutral tails. Median diagnostic latency is
0.80834 ms over 21 samples after three warmups. This closes bounded
split-plus-transport correctness only; HBM-scale Stream3 remains open.

This is a host race oracle, not a Pallas implementation or TPU evidence.

## Evidence boundaries

External dedup V2 passed shape validation, then TPU lowering rejected the
count output block (1,128) over (2,128). See
`test_results/beam_external_dedup_v2/report.md`. Tile count scratch is now
[1,tiles*128] with aligned column blocks; external count/storage semantics
remain unchanged. V3 physical acceptance is required; V2 has no timings.

External dedup V1 failed before TPU lowering: the benchmark passed [1,1]
count/threshold controls to the primitive's [1] contract. See
`test_results/beam_external_dedup_v1/report.md`. A failing per-shard eval_shape
regression reproduces the error; the adapter now removes both singleton axes.
Production Pallas is unchanged; physical V2 acceptance remains open.

External S3 threshold/dedup now has a tiled Pallas candidate implementation in
`beam_external_sort.py`: inclusive threshold, Hash128/score/payload sorting,
predecessor comparison across tiles, stable compaction and neutral/count output.
Routing remains after dedup. It retains parent high words and applies no cap.
Eight focused interpreter tests pass; physical TPU acceptance is pending.
Full regression: 614 passed, 5 skipped in 360.46s; the five optional original
C++ checks passed separately with BEAM_SOURCE_ORACLE set. A subsequently added
256-record original Stream3 C++ comparison also passed (four new-file tests).
The compiled C++ adapter is a CPU oracle, not CUDA execution evidence.
The temporary N<=16384 bound limits count scratch; 36/45-pass sorts at N256/512
and a second compaction sort are diagnostic, not the final scalable algorithm.

External HBM sort V1 is physically exact on eight TPU v5 lite devices; see
`test_results/beam_external_sort_v1/report.md`. N=256 with 128-column tiles
matches all 11 uint32 planes and output SHA256. Median diagnostic latency is
0.48990 ms (3 warmups, 21 samples; p10/p90 0.46301/0.53411 ms). This is a
36-pass bitonic correctness baseline, not an efficient large-N implementation
or a beam speedup. The JSON `runs=2` means tiles, not independent correctness
trials. Threshold/cross-tile dedup/compaction/count and larger-N gates remain.

2026-09-03 local verification: 535 tests passed in 158.84 s with
BEAM_SOURCE_ORACLE enabled, including both original C++ differential tests.
No skips in this run. JAX 0.10.1 CPU interpretation; no physical TPU or CUDA
execution evidence for these new primitives yet.

The adapter `tests/beam_source_oracle.cpp` links original `src/hash.cpp`,
`src/state.cpp`, `src/stream4.cpp`, `src/stream3.cpp` from D:/100XH100 read-only. It executes on the
CPU. It is stronger than a reimplemented Python oracle, but not CUDA execution.
Run from repo root:

```powershell
cmd /c tests\build_beam_source_oracle.cmd
$env:BEAM_SOURCE_ORACLE = (Resolve-Path .local/beam_source_oracle.exe).Path
python -m pytest tests/test_beam_source_parity.py -q
```

GPU source identities inspected 2026-09-03 (SHA256):

- src/hash.hpp: 361756fe2de60ae9393f0e60f6be80c697e9b84c58fbaedbc75d1c5d8162016c
- src/hash.cpp: 369b34d3eaa526b002b553ee4bf2e9ee1eccd69861c6cac7f1d06a5162b65136
- src/state.cpp: 7094caed55c9876eb496a4e5c705b814309b5d3807b7e935712b78d09614406c
- src/stream4.cpp: d233acefb23c030057de8a92f6de1fda55617ef925d757a49d7742b736bb72f2
- src/stream3.cpp: 584d37e0c96d581174359932a2fe04df76cbfdfca12b44b0a5df75c3aec1d2b5
- cuda/stream2.cu: d52252daba39fc913a31c7ded25f08721b8b58aa8c5ca0e09872bf7a6e61f126

## Next execution order

V4 COMPLETE, all_exact=false. See `test_results/beam_primitives_v4/report.md`.
Five exact cases. Isolated hash120 abort no longer blocks hash150/dedup. Hash150
identifies unsupported uint8 flatten; dedup identifies unsupported uint32 sum.
The count <=4096 permits int32 sum with uint32 output unchanged. Hash kernels
are not modified speculatively. New split uses separate local/remote buffers,
stable owner grouping and padded uint32 control planes, but is bounded bitonic
diagnostic code, not an HBM-scale partition or remote DMA implementation.
Final local verification after the split and signed-count changes: 556 passed
in 280.73 s, original C++ oracle enabled. Two split cases join the next physical
bundle (13 total cases); local tests do not establish TPU lowering success.
V5 source b469a6863a6ca3472c71022245d7d3ef4f86be65. Download into
`test_results/beam_primitives_v5/`; inspect all ten groups / thirteen cases.
Unchanged hash errors remain expected unresolved failures, not accepted cases.

V5 COMPLETE, all_exact=false; report: `test_results/beam_primitives_v5/report.md`.
Five exact controls. Signed count reduction moved dedup to its next compiler
boundary: scalar VMEM store; both split cases expose the same issue. V6 stores
logical counts in lane [0,0] of padded [1,128] uint32 control planes, with all
other lanes zero. Structural tests reject scalar stores; interpreter and source
oracle parity remain exact. Physical confirmation is outstanding.
Full local verification: 559 passed in 220.01 s with original C++ oracle enabled.
V6 source 9f2d083aa51bfe240ebaae3243d0fff20112dbc9; new output directory
`test_results/beam_primitives_v6/`. Same thirteen cases isolate physical effect.

V6 COMPLETE, all_exact=false; report: `test_results/beam_primitives_v6/report.md`.
The scalar stores are gone. Six dedup/split cases now share Invalid input layout
at select_n, specifically i1->i8 vector extension. V7 removes only control-plane
boolean selects, using uint32 indicator multiply/add while leaving data sorting
unchanged. Structural regression was red for all three representative cases and
is green after the change; physical confirmation remains required.
Full local verification after the V7 change: 562 passed in 290.50 s with the
original C++ oracle enabled.
V7 source 2eb6aa7b40c9b56456c4bfc1627504904b4dc851; download into
`test_results/beam_primitives_v7/`. Same thirteen cases isolate the select change.

V7 COMPLETE, all_exact=false; report: `test_results/beam_primitives_v7/report.md`.
Five controls remain exact and both hash failures are unchanged. All four dedup
and both split cases retain the identical V6 `select_n` i1-to-i8 invalid-layout
compile failure. The control-plane hypothesis is therefore falsified: the next
step is a minimal physical selector probe for the shared survivor data path,
not another broad production rewrite.

Selector probe V1 COMPLETE; report:
`test_results/beam_selector_probe_v1/report.md`. All five plain `[8,128]`
selector forms are physically exact, including broadcast/full boolean `where`
and boolean/uint32 arithmetic masks. Thus no isolated selector form reproduces
V7: the rejected layout is created by interaction with an earlier full-pipeline
operation. The next physical probe bisects the actual dedup stages before any
production change.

Dedup stage probe V2 COMPLETE; report:
`test_results/beam_selector_probe_v2/report.md`. Initial 11-plane construction
is exact; the first bitonic sort is the first invalid-layout boundary. Thus the
failure precedes uniqueness, second sort, final selection and count storage.
The next probe isolates one real compare/exchange (partner gather, predicate,
and alternative gathered-data selection) before changing production `_sort`.

Compare/exchange probe V3 COMPLETE; report:
`test_results/beam_selector_probe_v3/report.md`. Partner gather is exact, while
emitting the swap predicate alone reproduces the invalid-layout failure. Thus
the root expression is the conditional `where(want_min, ~less & ~equal, less)`;
the downstream data selector is not reached. V4 tests its equivalent pure
boolean formula and one complete compare/exchange before production changes.

Compare/exchange probe V4 COMPLETE; report:
`test_results/beam_selector_probe_v4/report.md`. The pure boolean swap identity
and a complete gather/compare/select using it are physically exact, while the
conditional boolean `where` remains rejected. Production `_sort` now uses the
proven identity. The new regression was red on dedup and both split cases and
green after the one-expression change. Targeted source parity passes; full
local verification: 581 passed, 5 skipped in 264.60 s. The next full physical
primitive bundle must confirm all four dedup and both split cases.

V5 previous-index probe completed on all eight TPU v5 lite devices; see
`test_results/beam_selector_probe_v5/report.md`. At the full
`sort -> previous hash -> uniqueness` boundary for `N=128`, the existing
`maximum(indices,1)-1` reproduces the `arith.maxui` compile failure, while both
`where` and branchless subtraction are physically exact with zero mismatches.
Production now uses `indices - (indices != 0).astype(uint32)`, with a structural
regression that was observed failing before the change. This removes only the
V8 `N=128` blocker; the independent `N=256` multi-source-vreg gather remains.

V9 full primitive gate compiled and executed both `N=128` dedup modes, proving
the `arith.maxui` blocker is removed; see
`test_results/beam_primitives_v9/report.md`. Both were labelled structural
mismatches because the benchmark oracle retained the pre-alignment count shape
`[1]`, while the production ABI and TPU output are `[1,128]` with lane-zero
semantics. A new regression reproduced this host-oracle defect and the oracle
now uses the aligned plane. V10 must confirm value-level exactness. `N=256`
and both hash compiler failures are unchanged and remain separate workstreams.

V10 closes the bounded `N=128` dedup gate on physical eight-device TPU; see
`test_results/beam_primitives_v10/report.md`. Stream3 and Stream4 compile,
execute and match their independent aligned oracles with zero element
mismatches, including the `[1,128]` count plane. Diagnostic medians are
0.661 and 0.672 ms respectively, but are cross-process measurements and not a
matched A/B or complete beam claim. `N=256` still needs an HBM-scale staged
sort/merge that avoids a two-vreg gather; the two hash lowering failures remain
independent.

Primitive gate V8 COMPLETE, all_exact=false; report:
`test_results/beam_primitives_v8/report.md`. Both Stream3 split cases are now
physically exact on eight TPU, proving the swap-predicate fix through complete
split execution. Dedup also passes that boundary: N=128 next fails at unsigned
`maximum(indices,1)` for previous-hash addressing, while N=256 exposes a
separate multi-vreg gather limitation. Hash failures remain unchanged. Split
success is bounded local partition evidence, not HBM-scale or remote DMA.

V5 COMPLETE, all_exact=false; see `test_results/beam_primitives_v5/report.md`.
The signed reduction passed its prior lowering boundary, then all dedup and
split cases reached `Cannot store scalars to VMEM`. V6 represents logical counts
as aligned `[1,128]` uint32 control planes and writes whole vectors. This is a
storage-layout change only: logical value remains `[0,0]`, unused lanes zero.

Stream3 source adapter added while V4 remains QUEUED. All five source-oracle
tests pass (18.57 s), including three new Stream3 cases: world=8 with payload
ties opposed to parent order, world=1 with UINT32_MAX threshold, and empty input.
Pallas CPU interpretation reproduces survivor metadata; host test partition
matches original C++ local/remote ordering, counts and offsets. This does not
implement or validate TPU partition/DMA. No production primitive changed.
See `test_results/beam_stream3_source_parity.md` for the scope and reproduction.

V10 prefix session completed; see
`test_results/artgor_reduction_geometry_v10/report.md`. Transposed JAX reduction
on fixed Dense/mean reproduces original prefix exactly, normal geometry does not.
This is a useful S1 clue, not a completed Pallas inference path. No automatic
standalone inference sweep is restarted.

Physical primitive gate completed as private Kaggle V1:
`trydotatwo/tpu-beam-primitive-compile-and-correctness-gate`, source
`c05b269a09edc38c846840d2fb433848b83a7986`, launcher `f24db82`.
Kaggle assigned the title-derived slug on first creation; metadata was then
corrected to the actual slug without resubmitting. Download into
`test_results/beam_primitives_v1/` and inspect every case, even if kernel status
is COMPLETE (compile errors are retained per case and do not abort the bundle).
V1 result: five exact cases (packing and routing), six gather compile rejections;
no timings collected. See `test_results/beam_primitives_v1/report.md`. Gather
fixes have structural regression and unchanged CPU/source parity; physical
confirmation is required in V2, which also adds eligible-case timing.
V2 source: ef7512627d1ba9c58c5c444391107d1887d2ee84. Local verification:
540 tests passed in 146.41 s with original-source C++ oracle enabled. Output
destination for the new run is `test_results/beam_primitives_v2/`. Pack timing
uses 65536 candidates/device, three warmups and 21 alternating synchronized
samples; only exact cases are eligible. Completed results follow below.

V2 is now COMPLETE; report: `test_results/beam_primitives_v2/report.md`.
Five exact cases; six compile failures moved past gather to scalar uint8 extract
(Stream2) and sentinel scatter (dedup). Packing medians serial/pipeline:
b2 1.347320/0.670960 ms (2.008x), b3 1.335930/0.632890 ms (2.111x), at 65536
candidates/device. These are primitive-call measurements, not beam/inference
speed or profiler-confirmed overlap. V3 fixes passed 542 local tests in 159.72 s,
including original-source C++ parity and both new failing-before-fix regressions.
V3 source e9c90a9ef3f132fce651218f20b62707d741e21e; download new outputs into
`test_results/beam_primitives_v3/`. Physical confirmation remains outstanding.

V3 ended ERROR: five exact cases, native VectorLayout::join compiler abort at
hash_goal_120_24, remaining five cases not attempted; no timings. See
`test_results/beam_primitives_v3/report.md`. The next bundle isolates each
non-packing case in a sequential process, retaining partial JSON and full logs.
The failing source expression is not yet identified; primitives stay unchanged.

V4 source ea3eaa09822777e47c65101299fac7093bb8d952 uses the isolated coordinator.
Local full suite: 544 passed in 157.05 s with source oracle enabled; the expanded
isolation file separately passed all three tests. New output directory:
`test_results/beam_primitives_v4/`. Inspect `beam_primitives/isolated_bundle.json`
and each group's nested report/log; native process failures may coexist with a
COMPLETE Kaggle status. Cross-process results are not matched latency ratios.

1. Validate these primitives on physical TPU before propagating their lowering
   choices. Preserve any QUEUED/RUNNING current gate; never run a second TPU job.
2. Add a standalone remote-DMA ring test: readiness, send/receive wait, slot
   acknowledgement, zero-count and multiple-wrap cases, serialized control.
3. Validate Pallas Stream3 grouping physically; expand source oracle to final request/response. Build
   HBM-scale sort/merge and preallocated A/B collector with fatal overflow.
4. Integrate K1/K2, histogram epochs, final phases and stop, one tested subsystem
   at a time. Keep every row above explicit until its acceptance evidence exists.
5. Compare discrete search with identical score tensors first. Then compare actual
   inference separately; FP16/BF16 differences cannot excuse a search logic defect.
6. Compare whole GPU/TPU depths, selected identities, hashes, parents/routes,
   history replay, overflows, ties, valid counts and solutions; separately measure
   runtime and overlap. Record any allowed layout/scheduling changes explicitly.

### Stream2 K1 composition — local only, 2026-09-06

`beam_stream2_k1.pallas_hash_k1_goal` preserves immediate-child hashes and
validity, then replaces exact-central flags with full-Hash128 K1 membership.
Parent-to-child count conversion is a Pallas dispatch. The existing Stream2
default remains unchanged. Caller supplies an enabled K1 table containing the
central state; K2 projections and solved-record collection are not included.

Regression: `local_stream2_k1_regression.xml`, 14 passed in 19.94 s, covering
zero/partial/full parent counts plus lookup and neighborhood preparation.
This is CPU TPU-interpreter evidence, not physical TPU compilation or speed.
Collector V4 remains QUEUED at this checkpoint and was not restarted.

### K2 first-hit selection — local only, 2026-09-06

`beam_suffix_hit.pallas_merge_suffix_hit` selects the first successful suffix
when called in ascending BFS suffix order. An immediate/K1 hit (suffix zero)
has priority. Projected solution hashes are separate from unchanged beam
hashes; invalid candidates do not acquire hits. This follows the control order
in read-only `cuda/stream2.cu` (`!found` guard and ascending suffix loop).
It is not yet the full K2 hashing/lookup loop or bounded solved collector.

`local_suffix_hit_regression.xml`: 5 targeted tests passed in 11.37 s, including
the Stream2/K1 composition. CPU interpreter only; no physical compilation,
CUDA execution, whole-suite regression, or performance claim for this addition.

### K1/K2 diagnostic Stream2 composition — 2026-09-06

`beam_stream2_k2.pallas_hash_k2_goal` now composes suffix source indices with
each immediate generator, hashes the resulting child without materializing its
state, performs K1 membership, and merges first-hit metadata. Return values
keep immediate beam hashes separate from solution hashes and suffix IDs.
The enabled K1-table contract includes central. Bounded solved collection is
still absent; K1-disabled exact-central mode is not this wrapper's interface.

`local_stream2_k2_regression.xml`: 10 targeted tests passed in 44.10 s.
The independent state-permutation oracle covers noncommuting radius-two
suffixes, no solution, immediate priority, zero parents, K2 radius zero and
padding. Only CPU TPU-interpreter evidence; no CUDA/physical-TPU acceptance.
The Python static suffix loop expands dispatches and loads projection in VMEM;
it is a diagnostic baseline, not a scalable production K2 implementation.
Next integration must replace it with bounded device iteration and connect the
solved-capacity/overflow/stop protocol before claiming full Stream2 acceptance.

### Solved collection functional baseline — 2026-09-06

`beam_solved_collect.pallas_collect_solved` accepts ten prepared record planes
(eight CandidateMeta, depth, suffix ID) and found flags. It preserves existing
arena entries, increments attempted count even after capacity exhaustion,
sets sticky overflow and solved flags, and sets stop only on the first solved
transition when enabled. Caller guarantees the uint32 counter does not wrap.
This follows inspected `cuda/stream2.cu` control semantics, not CUDA execution.

`local_solved_collect_regression.xml`: 4 targeted tests passed in 6.73 s.
Empty, partial/full/over-capacity counts, stop disabled, and preexisting solved
flag are covered. CPU interpreter only. Deterministic candidate-order append
is a serialized baseline (CUDA atomics do not promise ordering). Full arenas
are in VMEM and outputs are functional, not aliased publication: caller awaits
the whole call before exposing results. HBM-scale compaction, metadata wiring,
concurrent publication and coordinated stop remain outstanding. No timing or
full-suite/physical acceptance claim is made for this addition.

### Solved metadata and integration — local regression passed, 2026-09-06

`beam_solved_records.pallas_solved_records` assembles full parent low/high
words, goal score zero, local/local/move route, depth and suffix ID. Explicit
uint32 lane/addition prevents losing the carry before parent high-word update.
The boundary-crossing test initially failed and passed after this fix; test
coverage now explicitly includes both JAX x64 modes.

The integrated K1/K2 -> metadata -> bounded solved collector test compares
records against independently replayed state permutations and Python uint64
parent arithmetic. Eight targeted tests passed in 40.71 s before adding the
second explicit x64 parameter. Full regression is terminal: 785 passed in
1102.53 s, zero failures/errors/skips, including both explicit x64 modes.
Artifact: `local_solved_path_full_regression.xml`. Physical TPU/CUDA and
concurrent publication remain unverified; defaults unchanged.

### Collector V4 physical result — 2026-09-06

V4 is COMPLETE and both nested processes returned0/exact=true on eight TPU
v5 lite devices. Full collector and bounded S3/snapshot-RDMA/collector output
hashes match their references, with zero mismatches. Expected fatal ranks3/5
also match. See `research/2026-09-06-collector-v4-results.md` and complete
`test_results/beam_collector_v4/` artifacts. Medians0.718910/0.913981 ms are
different diagnostic workloads, not matched A/B or full-beam throughput.
Do not rerun V4; next physical gate is the prepared S4/S5 isolated bundle.

### S5 local epoch state — 2026-09-06

`beam_s5_epoch_state` forms forced/periodic request from completed jobs and
updates counters only when passed a publication-complete flag. Zero preserves
state; successful publication increments updates and clears jobs/requests.
Six targeted interpreter tests passed in4.09 s (`local_s5_epoch_state.xml`).
This is not a DMA fence or full coordinated epoch: caller must establish common
publication completion and exclusive ownership. These tests postdate the785
test full regression. Physical S4/S5 V1 is queued at source c357340; this new
local helper is not part of that remote run. No defaults changed.

### Serialized S5 composition — local acceptance only, 2026-09-06

`make_s5_epoch_call` connects request MAX, committed histogram snapshot,
global pair SUM, periodic choice, aliased A/B publication and counter update.
Only the common request result controls the JAX conditional. Local state
completion consumes the published active-slot output. Caller must drain S4
writers/readers, freeze inputs and serialize ownership; no overlap claim.

Eight targeted tests passed in8.33 s (`local_s5_epoch_integration.xml`): local
no-request preservation, forced publication, repeated A/B flips with tighter
threshold, state helpers and eight-rank JAXPR shape/conditional trace. The
trace does not prove branch uniformity or distributed execution. Physical
S4/S5 V1 contains primitives only, not this composition. Full regression785
predates these additions. The multi-rank epoch and pre-final caller wiring
remain pending physical acceptance.

### Prepared state-carrying S5 epoch probe — 2026-09-06

`benchmarks.beam_s5_epoch_probe` executes20 epochs on one eight-TPU executable:
zero, each singleton requester, all requesters, repeated. Only rank5 has a
nonzero committed histogram. Actual device threshold slots/active/counters
feed the next call; host expected state is used only for comparison. Partial
JSON records each input/expected/output hash and mismatch; runtime, source,
device inventory and compiled HLO are retained. Non-TPU execution is rejected.

Three local fixture/integration/trace tests passed in7.91 s
(`local_s5_epoch_probe.xml`). This probe is prepared but not submitted and is
not part of queued S4/S5 V1. It tests frozen/serialized epochs, not concurrent
S4 writers, reader lifetime overlap, final drain wiring or whole-beam speed.

S5 composition supplement: `local_s5_epoch_versions.xml`,10 tests passed
in13.25 s. Three successive epochs switch committed histogram A -> B -> A;
the selected threshold changes20 ->3 ->3. Two UINT32_MAX shard contributions
and beam2**32 exercise local snapshot carry through threshold selection.
This rejects stale-version reads and periodic relaxation locally, not actual
concurrent writer races or distributed TPU behavior.

### Final request wire assembly — 2026-09-06

`beam_final_request.pallas_final_requests` creates four uint32 request planes
matching FinalRequest's parent64/target32/return16/move8/pad8 fields and a
separate source-rank plane for grouping. It retains parent high words and
does not confuse source, owner and return ranks. Inputs require validated
targets/parents/return ranks and a separate valid count before sending.
One targeted two-tile interpreter test passed in3.15 s
(`local_final_request.xml`). This is wire assembly only, not validation,
cap/ties/balance, request exchange, response generation or final acceptance.
The source types and ARCHITECTURE_NEED final section were read-only inspected.

`beam_final_validation.pallas_validate_final_requests` now emits per-request
parent1/target2/move4/local-slot8 reason bits, matching the inspected CUDA debug
validator. Parent bounds compare both uint32 words. Local-slot checking is
optional because grouped remote requests need not target their input position.
Padding is excluded by count. Two targeted interpreter tests passed in3.46 s
(`local_final_validation.xml`). Error aggregation, return-rank validation and
gating materialization remain caller responsibilities; no invalid-batch stop
or physical/CUDA acceptance is claimed.

`pallas_final_error_summary` aggregates masked reason tiles into invalid count
and first index (UINT32_MAX for none) with bounded128-lane reads and shared
ordered output state. Four targeted summary/validation tests passed in4.29 s
(`local_final_error_summary.xml`), including errors across tile127/128 and255.
This CPU-interpreter evidence does not validate physical ordered scheduling or
wire up the materialization gate; no parent memory is read by this primitive.

`beam_final_response` packs target_local_idx little-endian at logical STATE_LEN
and decodes it while clearing all state padding. Tests cover120/128 and150/256
logical/tile widths and targets with high bits set:2 passed in3.23 s
(`local_final_response.xml`). These are uint8 TPU tile-padded rows; transport
compaction to persistent16-byte-aligned width remains separate. Parent move
materialization, response exchange and indexed frontier scatter are absent.
Only CPU interpreter evidence, not a physical byte-layout compile acceptance.

`pallas_materialize_final` connects validation/summary to conditional parent
HBM DMA, move application and target-byte response packing. Any invalid request
blocks parent reads for the entire batch and returns zero wire plus errors.
Local parent capacity fits signed32; comparison still rejects nonzero high
parent words before indexing. Eight targeted final tests passed in8.49 s
(`local_final_materialize.xml`), including race-interpreted valid output and
invalid-high-parent rejection. Caller still validates return ranks and count
bounds, gates sending, and owns parent lifetime. One DMA/request and tile-padded
responses are diagnostic; no physical compile, exchange, frontier scatter or
whole final acceptance is claimed.

S4/S5 V1 is terminal ERROR; all outputs are saved under beam_s4_s5_v1.
S4 exact on eight TPU (median0.667710 ms), request fails unsigned MAX lowering,
histogram zero case passes but mixed case returns all zeros (4096 mismatches).
See research/2026-09-06-s4-s5-v1-results.md. No active TPU session remains;
do not rerun accepted S4 or launch integrated epoch before S5 recovery.

S5 recovery preparation: request unsigned MAX now uses sign-bit remapping and
signed MAX (red structural test reproduced the rejected dtype). Histogram
factory can expose raw wire without reduction; driver isolates wire, synthetic
reduction and combined modes with nonzero/zero/nonzero/singleton inputs twice.
Recovery coordinator runs request/wire/reduction/combined separately and does
not repeat accepted S4. Nine targeted checks passed in3.15 s. Full regression
passed: 808 tests in1056.62 s (`local_s5_recovery_full.xml`, session59539,
exit0). Recovery is ready for scoped publication and a pinned TPU V2 run;
no new TPU run submitted yet. Histogram source cause remains unknown.

`pallas_scatter_final_responses` decodes/clears response padding, checks target
bounds, then writes aliased HBM frontier rows by target index with DMA waits.
Any overflow rejects all writes. Caller must guarantee unique targets, valid
count and exclusive frontier lifetime; duplicates/missing targets are not yet
diagnosed. Four local race-interpreter/final-response tests passed in11.98 s
(`local_final_scatter.xml`), including materialization -> response -> frontier
integration and out-of-capacity rejection. No remote response transport or
physical TPU byte-DMA acceptance; this is not completed final search.

S5 recovery V2 submitted and observed QUEUED, public source0382393 and
launcherb0d60f7. Full local regression808 passed before submission. Monitor
now targets four recovery groups, not the accepted S4 case.

`pallas_final_balance` assigns exact uint64 global indices (two uint32 words)
to agreed ceil(rank*keep/world) boundaries from final_materialize.cu. Four
local interpreter cases passed in4.80s (`local_final_balance.xml`): zero,
underfilled world, uneven count, and count above2^32. Invalid indices >=keep
return zero validity/rank/local; modulo low-word subtraction is exact only
under the explicit per-target uint32 capacity contract. Boundary construction,
global cap/prefix collectives and integration remain separate unfinished work.
This primitive supports up to127 ranks and has no physical TPU acceptance yet.

`pallas_final_plan` composes balance and request construction without JAX
arithmetic. Six local tests passed in4.49s (`local_final_plan.xml`), including
a JIT composition with distinct source6/owner4/variable return rank and
nonzero high parent word. Validity is explicit: inactive request words must
not be sent; compaction/exchange and upstream exact-cap indices remain
caller responsibilities, not implemented by this composition.

Final-cap source audit is recorded in
`research/2026-09-06-final-cap-source-contract.md` with source hashes. The
required order is phase -> rank -> shard/slot, not score-sort order. The
dispatcher requires L<=K; integration must fail explicitly if threshold
violates it. Stable phase compaction and collective pair-word prefixes remain
the next missing inputs to final_plan; no source execution claim is added.

`pallas_final_phase_masks` marks less/equal phases over clean shard prefixes,
preserving shard/slot layout and unsigned score comparisons. One local test
with three thresholds passed in3.55s (`local_final_phase.xml`), including
dirty padding and UINT32_MAX keys. Counts/scan/compaction are still pending;
no physical TPU acceptance is claimed. S5 recovery V2 observed RUNNING.

S5 V2 subsequently terminal ERROR, full output downloaded to beam_s4_s5_v2.
Request20/20 and synthetic reduction8/8 exact; raw wire first nonzero input
32704 mismatches, combined4096. Wire output matches all-zero fixture SHA.
Failure isolated before pair reduction, not yet a concrete source cause.
See research/2026-09-06-s4-s5-v2-results.md. No active TPU session remains;
do not rerun accepted groups before planning the next transport isolation.

Pending local transport isolation: histogram factory `own_only=True` returns
the unchanged local tile-copy path with remote transfers/reduction omitted.
Four local tests passed in2.41s (`local_s5_own_copy.xml`) after a failing API
test. Driver now supports own-copy identity fixtures and saves input/expected/
actual NPZ on failure. Coordinator --transport runs own and wire separately,
continuing after failure, without accepted request/reduction/S4 repeats.
Eleven targeted checks passed in2.93s (`local_s5_transport_bundle.xml`). Full
regression session33177 passed817 tests in1119.25s, exit0 and zero skips
(`local_s5_transport_full.xml`). This is diagnostic, not a fix; no new kernel
has been submitted yet. Publish and pin V3 launcher to new source SHA
with --transport instead of --recovery.

V3 transport diagnostic submitted, source63cd100 and launcher196a9d1,
observed QUEUED; monitor updated. Full33177 terminal817passed, do not poll.

`pallas_final_phase_scan` supplies stable local phase ordinals/counts over
ordered phase/shard/tile grids. Two local tests passed in5.07s
(`local_final_scan.xml`), including empty masks, full masks, shard gaps and
tile boundaries. Counts are uint32 with explicit capacity bound; unselected
ordinals UINT32_MAX. This serialized scan is not scalable parallel-prefix
acceptance or physical TPU evidence. Global prefixes and compaction remain.

`pallas_final_prefixes` computes exact less/equal rank prefixes and global
totals from an already agreed uint32 count snapshot using pair-word scans.
One local test passed in4.22s (`local_final_prefix.xml`) across carry and
nonzero padded lanes. Equal prefix includes global-less offset. Snapshot
exchange, cap gate, boundaries and compaction remain unintegrated; no physical
TPU acceptance or complete distributed-final claim.

`pallas_final_cap` computes pair-word K=min(beam,L+E) and explicit L>K error.
Six cap/prefix local tests passed in4.89s (`local_final_cap.xml`), covering
zero, underfilled beam, carry and invalid threshold. Caller must stop on error;
this gate is not yet wired into materialization. Sum-fit-uint64 is required.
No physical TPU or complete final-selection acceptance is claimed.

`pallas_final_indices` adds rank prefixes to local phase ordinals with carry,
applies exact K and rejects every output-valid lane on cap error. Seven local
indices/cap/prefix tests passed in6.29s (`local_final_indices.xml`). UINT32_MAX
ordinal is invalid; invalid zero index words MUST NOT be sent to balance
without validity compaction. This closes the arithmetic selection mask, not
metadata compaction/materialization or collective epoch integration.

Eight logical-rank local interpreter selection-chain test passed in11.75s
(`local_final_selection_chain.xml`): masks->scan->host assembled count
snapshot->prefix->cap->indices, exact selected identities in phase/rank/shard/
slot order, with an empty rank and dirty padding. No actual collective or
metadata compaction is exercised; this does not constitute GPU/8TPU replay.

V3 terminal ERROR, complete output in beam_s4_s5_v3. Own-copy8/8 exact;
wirefirstcase32704mismatch. NPZ actualallzero atallrankrows, includingown.
Own-only outputshape differs, so remoteDMA vs full-outputlayout remains
confounded. Next probe must hold fullshape fixed withoutremote, initialized
allregions. See research/2026-09-06-s4-s5-v3-results.md. NoactiveTPUsession.

Pending local diagnostic: `local_replicate=True` keeps the full wire output
shape but locally fills every pair with the immutable own input, without
remote DMA. Five interpreter tests passed in3.36s
(`local_s5_full_shape_copy.xml`) after a failing API test. Not a production
fix or TPU result. Driver `replicate` now expects own input repeated in all
eight pair slots; coordinator --layout-control runs only this new group.
Fourteen targeted checks passed in3.33s (`local_s5_layout_control.xml`). Full
regression session62209 passed829 tests in1124.00s, exit0
(`local_s5_layout_full.xml`). Publish scoped changes/results, pin V4
launcher with new public SHA and --layout-control, then submit same private
slug. V3 is already terminal/downloaded; do not repeat it.

V4 layout-control submitted: source89b4d3c, launcherd364d4c, observedQUEUED.
Full62209 terminal829passed; do not poll that completed handle.

`pallas_final_compact` is an HBM bitonic baseline preserving metadata8 and
global-index2 plus validity. No 16K wrapper bound; signed32 tile indexing bound
remains. Scratch capacity is nextpow2(2*shards*capacity), with O(N log^2 N)
passes, not a linear compactor. Two local tests passed in29.39s
(`local_final_compact_extended.xml`): high-word indices, three shards,
power-of-two padding and empty output. Whole frontier is not staged in VMEM.
No physical compilation/performance, source CUDA replay or integrated final
transport acceptance. Unique global indices and same-epoch inputs required.

V4 is terminal COMPLETE and downloaded to `test_results/beam_s4_s5_v4`.
Replicate subprocess returned 0; all eight cases exact on eight TPU v5 lite
devices, source89b4d3c. Full-shape local replication works. Remote-path cause
is still unresolved; next isolate full initialization followed by unchanged
remote transfers. See research/2026-09-06-s4-s5-v4-results.md. No timing claim.

Packed final-plan adapter now maps invalid compacted rows to terminal index K
inside Pallas before balancing. This prevents zero-filled padding from becoming
global index 0. Seven targeted interpreter tests passed in6.02s after the new
API test failed. This is not TPU validation or request transport acceptance.

Pending initialized-remote control: `initialize_wire=True` fills every full
wire slot using local DMA, then runs the unchanged readiness/remote transfers.
Production default remains false. Driver `initialized` compares peer-offset
wire identities; coordinator `--initialized-control` runs only this group.
18 targeted checks passed in2.98s after failing API/coordinator tests.
Full regression session99562 remains active, XML local_s5_initialized_full.xml.
Its environment omitted source-oracle variables: skipped checks are covered
separately by session63030, terminal20passed158.09s, XML
local_s5_initialized_source.xml, with both explicit local C++ oracle paths.
Do not count this CPU source differential result as CUDA execution.
Do not launch V5 until regression is terminal and reviewed.

HLO distinction and distributed history caller audit are recorded in
research/2026-09-06-s5-wire-hlo-difference.md and
research/2026-09-06-final-history-handoff.md. The latter resolves prior-layer
lookup to source_rank/local parent index, not the balanced record owner.

Session99562 terminal exit0:818passed16skipped in1071.97s. XML contains834
tests, zero failures/errors. All16 skipped classname::name identities are
present and passing in separate source XML (20passed,zero skips/errors).
Thus all834 collected identities have passing local coverage across the two
runs, not a single zero-skip run. No physical remote acceptance yet.

V5 submitted and observed QUEUED: sourcecf66f40, launcherfa9391c, only
initialized remote-wire group. No running local regression handles remain.

Host `beam_history.reconstruct_history` follows source-rank/previous-layer/
uint64-parent through a supplied reader; immutable compact HistoryEntry stores
parent and route only. Nine focused tests passed1.81s after initial missing
module failures (`local_history_reconstruction.xml`): cross-rank chain, high
parent word, root/empty, invalid move/rank/word ranges. No distributed history
transport, storage integration, suffix replay or actual puzzle replay yet.

RankHistoryStore now stores rank-local layers as host uint64/uint32 arrays
(12 payload bytes/entry, excluding containers and transient validity bitmap).
It reorders records by target-local index, rejects duplicate/missing/out-of-range
targets before appending a layer, and bounds-checks reads. Eleven focused
history tests passed1.68s (`local_history_store.xml`), including reconstruction
across three relocated rank histories. This host component is not wired to
TPU FinalHistory transport, has no concurrent writers or dead-branch GC, and
does not establish complete solution replay. No changes to V5 pinned source.

V5 terminalERROR downloaded completely to beam_s4_s5_v5. Initialized remote
firstcase still32704mismatch/allzero NPZ, later7notrun, runtime8TPUv5lite
sourcecf66f40. See research/2026-09-06-s4-s5-v5-results.md. No restart yet.
Initialization alone is not sufficient; exact source cause remains unknown.

Explicit HBM output diagnostic ready: pltpu.HBM out_shape constrains custom-call
out_avals independently of BlockSpec. hbm/hbm_initialized groups compare the
same eight wire fixtures with/without initialization; production default stays
unchanged.31targetedpassed3.61s; full session25104 terminal849passed1225.65s
with both C++ oracle variables set, zero skips/failures/errors (local_hbm_full.xml).
See research/2026-09-06-s5-explicit-hbm-protocol.md. Pin and submit V6 only
after scoped publication. No TPU acceptance for this new variant yet.

Pallas final history projection emits parent low/high, original route,
target-local index and validity; all invalid records zeroed. Included in the
849-test run. Still not connected to inter-rank FinalHistory transport or host
completion/lifetime handling; the scalar host history service does not imply
the entire beam has been integrated.

V6 submitted sourceb2d6f8b launcher42c3659, observedQUEUED. Full25104terminal
849passed; do not poll that completed handle.

`pallas_final_history_plan` shares one balance calculation between requests
and history. Requests retain source routing, history destination routing;
target-local and validity agree. Fifteen focused tests passed6.17s
(`local_final_history_plan.xml`), including interpreter outputs transferred
explicitly to host and inserted into two rank-local histories. No remote DMA,
actual CUDA/TPU replay or integrated asynchronous lifetime acceptance yet.

Two-logical-rank final replay fixture now connects plan->source-routed request
->Pallas materialize->destination response->Pallas scatter->host history.
Expected states are independently permuted from parent/source/move; metadata
history points to the exact resulting frontier indices and padding is zero.
14 focused checks passed12.26s (`local_final_logical_replay.xml`). Host routing
and Pallas interpretation are explicit: no actual inter-device DMA, multi-depth
beam selection, CUDA oracle, or performance evidence is claimed.

V6 terminalCOMPLETE: hbm8/8exact and hbm_initialized8/8exact,8TPUv5lite,
sourceb2d6f8b. Output/log/HLO downloadedbeam_s4_s5_v6; no failedarrays.
Explicit custom-call HBM output removes the tested allzero failure without
requiring initialization; rootcopy still exists. See V6report. Full reduction
and coordinated epochs remain next physical gates, no throughput measured.

Stable final rank grouping now uses tiled HBM bitonic sort with original
ordinal tie-break. Two tests passed20.31s (local_final_group.xml), including
cross-tile sparse/empty; final logical replay using Pallas-grouped requests
passed10.33s (local_final_group_replay.xml). Still host transport adapter,
O(Nlog^2N) baseline and power-of-two capacity; no DMA/performance acceptance.

S5 explicit-HBM composition is prepared as `--epoch-control`: combined
exchange/reduction plus twenty state-carrying serialized epochs. Thirteen
focused tests pass; full regression `local_s5_epoch_hbm_full.xml` is still
running, so no new physical launch or acceptance is recorded here.

Final rank intervals now have a separate Pallas ordered tiled reduction:
exclusive per-rank starts/counts and a live-invalid-rank error count. Input
must be the grouped valid prefix; invalid padding is ignored. Two interpreter
tests initially passed6.74s, covering129 records across a tile
boundary, empty ranks/all-empty and invalid live rank. These new tests were
added after the in-flight full suite collected; they are separate evidence,
not part of that suite's count. Physical compile, chunk packing and actual
request/response/history transport remain unverified.

Full S5 composition regression has now terminated:855passed1210.77s, zero
failures/errors/skips in local_s5_epoch_hbm_full.xml, both CPU C++ oracle paths
enabled. Handle89961 is terminal; do not poll it again. Separate final interval
tests remain additional3passed14.12s. This authorizes source publication and
the next pinned physical gate, not a claim that S5 already works on TPU.

The interval suite now also consumes actual Pallas-grouped sparse records:
all three tests pass14.12s (`local_final_intervals.xml`), preserving payload
identity/high parent word and empty-rank intervals. This is interpreter
composition, still not remote exchange or target-hardware acceptance.

V7 source6c3fc5936616b7c22bf502030477eead523c356b, launcher e68300f,
submitted successfully and observedQUEUED. Do not restart it.

`pallas_pack_final_chunk` now packs one dynamic128-record chunk per recipient
from grouped HBM payload plus rank intervals. At most two aligned source tiles
cover an unaligned interval; waits precede scratch reads; tails are zero.
Any local invalid range/rank error blocks all peer payload DMA in this call.
Six focused tests pass5.99s (`local_final_chunk.xml`): nonaligned/tail/empty,
chunkUINT32_MAX and bounds/rank failures. This module postdates the855-test
regression and is not in V7. Collective error agreement, remote transport,
physical compile and profiling remain required; no overlap claim.

Separate `make_final_chunk_exchange` now has destination-major input and
source-major retained snapshots, capacity128 and configurable uint32 planes.
A common request-MAX error gate precedes payload exchange; count controls
still execute for zero peers, payload send/receive are conditional. Two
semaphore slots are reused only after waits/ACK; snapshots are distinct and
remain live for the caller. S3 transport is unchanged. Thirteen focused tests
pass20.55s (`local_final_exchange_foundation.xml`): packing/interval composition,
single-rank race-checked exchange, zero count/error gating and eight-rank
JAXPR output placement. No multi-rank DMA was executed; physical readiness,
zero-peer agreement, cross-rank error handling and final caller integration
are still pending. This is a serialized snapshot baseline, not overlap.

`beam_final_exchange_probe` prepares16 physical cases (two rounds of empty,
self, one-to-all, all-to-one, uneven, full128, bad count, single-rank error).
Expected snapshots transpose destination/source ownership; common failures
must zero every payload/count and report error on every rank. JSON/HLO and
failure NPZ are retained. Fourteen local foundation/fixture tests pass20.94s
(`local_final_exchange_probe.xml`); the actual eight-TPU probe has not run.
V7 S5 is stillQUEUED, so no additional TPU session was started.

`pallas_compact_final_received` removes holes between source snapshots before
the dense request materializer. It preserves source/slot order, masks tails,
zeroes invalid output and carries total/error controls. Two interpreter tests
pass19.01s (`local_final_receive.xml`), including three-source power-of-two
padding and common-error suppression. This additional module/test pair was
added after collection of the in-flight `local_final_exchange_full.xml` suite
(handle94947); it is separate evidence. Physical compile/transport composition
and performance are pending; compaction currently uses HBM bitonic sorting.

Receive composition now feeds the packed requests/device count directly into
validated parent materialization. It returns the packed requests too, preserving
return-rank/move for later response routing. Three local tests pass25.39s
(`local_final_receive.xml`), comparing generated states and target bytes without
host filtering. Validation first-index UINT32_MAX is the no-error sentinel;
the gate is invalid-count lane0, not `any(summary)`. This composition still
needs collective error gating and response exchange before frontier publication.

V7 is now terminalERROR, downloaded/published868bbaa. Combined histogram
exchange+sum is8/8exact on8TPUv5lite, matching SHA. Epoch compilation rejected
uint32[0] produced by tuple associative_scan at beam_threshold.py:30; no epoch
executed. Local JAXPR reproduces empty slices. Candidate fixed-width carry scan
passes13focusedtests17.85s including randomized uint64/bin boundaries.
`--epoch-only` coordinator mode avoids rerunning accepted combined work;
10 coordinator tests passed. V8 is not submitted. Full94947 remains live but
predates these changes; a fresh unchanged-snapshot full run is required after
it terminates before publishing the candidate/new pinned physical launch.

The fresh unchanged Python snapshot regression91546 has TERMINATED:
878passed1151.33s, zero failures/errors/skips (`local_s5_v8_full.xml`). Both
source C++ oracle paths were enabled. Previous94947 also terminated869passed;
neither handle should be polled again. The878-run includes final chunk,
exchange/probe/receive composition and fixed-width threshold scan/epoch-only
mode. Actual single-GPU original final smoke and six full-byte CUDA-vs-Pallas
interpreter fixtures are separately publishedfd5e649; not physical TPU replay.

V8 source b8e063d / launcher 6a0e770 is submitted and currently QUEUED.
The old pre-submission note above is superseded; no duplicate session launched.
Shared CUDA fixture loader and physical eight-TPU materialization probe are
published c7934bf. Prepared `beam_final_bundle` runs six materialization cases
then sixteen exchange cases in separate sequential subprocesses. It preserves
return codes and nested reports, rejects incomplete case sets, and continues
the independent group after a native abort. Ten focused loader/coordinator
tests pass (0.49s). These new benchmark tests are not part of the earlier
878-test production regression. Physical final gates remain pending V8 terminal;
no full-beam correctness, performance or overlap claim follows from preparation.

V8 has now terminated ERROR (superseding QUEUED above). All returned files are
in `test_results/beam_s4_s5_v8`; source/runtime/eight TPU IDs match. Epoch cases
empty, subprocess rc1. Compiler rejects scalar VMEM store in publication
dependency at beam_s5_epoch.py:35. No timing or epoch acceptance. See
`docs/research/2026-09-06-s4-s5-v8-results.md`. Local83193 remains running on its
unchanged Python snapshot; fix and new launch follow its terminal result.

Local83193 has TERMINATED successfully: 891 passed, zero failures/errors/skips,
11934.15s wall time, `local_final_transport_full.xml`. This snapshot includes
the response byte/SoA adapter but predates the following fixes. Do not poll it.
The much longer wall time is not a TPU performance measurement.

Candidate V9 fixes are now local: publication dependency stores a vector[1]
instead of a scalar; a nested-JAXPR regression failed on scalar swap shape()
before the change. Final request validation adds TPU capacity bit16 at index0;
scatter rejects an oversized batch before any frontier DMA. Overflow tests
failed before the fix. Count0/128/129/UINT32_MAX and serialized epoch checks
pass (`local_v9_boundaries.xml`:9passed16.12s; `local_v9_fixes.xml`:9passed16.97s).
New full regression85379 is RUNNING with both C++ oracle paths enabled,
output `local_v9_full.xml`. Its Python snapshot is frozen. No V9 TPU submission
yet; physical compilation and all20epoch acceptance remain unverified.

Regression85379 has TERMINATED: 896 passed1367.89s, zero failures/errors/skips
(`local_v9_full.xml`), both C++ oracle paths enabled. The snapshot includes
the S5 vector-store fix, final count guards and response transport adapter.
Do not poll or repeat this completed run. V9 physical epoch acceptance remains
pending; interpreter/JAXPR checks do not establish TPU compilation.

V9 source f9a8bee57b8d3bd075d78ff2d37cab2fdd300b94 / launcher8bf352d is now
submitted and QUEUED. No duplicate session. Independent local response routing
composition passes: byte pack -> uint32 SoA -> stable return-rank grouping ->
byte restore -> response unpack preserves logical state, high-bit target_idx,
rank and valid prefix (`local_final_response_grouping.xml`,1passed14.19s).
This adds test-only evidence after the896-run; production code is unchanged.
Actual request/response exchange and complete final publication remain pending.

Response composition now extends through rank intervals and peer-chunk DMA
packing: ten logical destinations include two empty peers; all valid response
words retain original stable order, count controls match, tails are zero, and
the following empty chunk has zero payload/control. One interpreter test passes
16.41s (`local_final_response_chunks.xml`). These are local logical peers, not
ten TPU devices or remote communication. Production kernels are unchanged.

Local final target coverage and agreement modules are now added, not yet
published or physically accepted. Coverage sorts all local targets and checks
the exact expected range, including duplicate/missing pairs; seven tests pass
53.98s. Agreement maps local summary to the existing collective MAX; three
tests pass13.82s, including eight-rank JAXPR tracing, not TPU execution.
See `docs/research/2026-09-06-final-coverage-gate.md`. Fresh full regression98963
is RUNNING with both C++ oracle paths, `local_final_coverage_full.xml`.
Do not duplicate or change its Python snapshot. V9 remains QUEUED separately.

Full98963 has TERMINATED:907passed1522.85s, zero failures/errors/skips,
`local_final_coverage_full.xml`, both C++ oracle paths enabled. Coverage and
agreement modules are locally regression-verified, not physically TPU-accepted.
Do not poll the completed handle. Full final drain/publication remains open.

Prepared final bundle now has three isolated sequential groups: CUDA byte
materialization6, snapshot exchange16, coverage agreement6. Coverage fixtures
include empty/uneven ranks and one-rank duplicate/missing/extra/overflow; all
ranks must see the same error while only the offending local summary is bad.
Four coordinator/fixture tests pass3.25s (`local_final_bundle_expanded.xml`).
This benchmark-only change follows the907 production regression. None of
these new physical groups has run yet; V9 remains the sole queued session.

Pending final agreement extension now preserves accumulated transport/history
errors through optional uint32[1,128] prior_error lane0, normalized before MAX.
Valid target coverage must not hide a prior high-bit error. Focused checks:
4passed16.04s (`local_final_prior_error.xml`) and expanded seven-case coverage
fixture/bundle checks 8passed16.42s (`local_final_prior_bundle.xml`). Prepared
bundle expects 6+16+7 cases; the launcher still pins the older six-case source
and must be refreshed after verified publication. Full regression95887 is
RUNNING (`local_final_prior_full.xml`) with both C++ oracle paths; do not
duplicate it or alter its Python snapshot. V9 is still QUEUED; no restart.
Complete final drain/publication, scratch reuse and physical acceptance remain
open; this common error flag does not establish any of those obligations.

Latest authoritative Kaggle status for S5 V9 is RUNNING (supersedes QUEUED
above). Pinned source remains f9a8bee57b8d3bd075d78ff2d37cab2fdd300b94.
No restart or second session; all20 epoch results remain unverified until
terminal output inspection. Local regression95887 is also still live.

S5 V9 is now COMPLETE and accepted within its serialized scope. All20 epochs
on eight TPU v5 lite devices have four zero mismatches and matching expected/
actual SHA256; nested exact and bundle all_exact true, subprocess rc0.
Source/runtime match. Full output is `test_results/beam_s4_s5_v9`; report
`docs/research/2026-09-06-s4-s5-v9-results.md`. No timing/overlap or concurrent
writer proof. Do not rerun V9. Final gate awaits verified seven-case source pin;
local regression95887 remains running and its Python snapshot is unchanged.

Regression95887 has TERMINATED:909passed1166.12s, zero failures/errors/skips,
`local_final_prior_full.xml`, both C++ oracle paths enabled. This accepts the
prior-error extension locally and the seven-case physical fixture preparation.
Do not poll or repeat that handle. Physical final29-case acceptance is pending.

Final gate V1 submitted: private trydotatwo/tpu-beam-final-gate, source
0e98b90310bc897a941f61bbd5e5bf2cbccfc9c7, launcher308e156, latest QUEUED.
Do not restart or run a second TPU session. Independent test-only history
composition passed26.10s (`local_final_history_transport.xml`): projection,
destination grouping, intervals, chunk packing, simulated source-major links,
Pallas receive compaction and host rank-layer publication. Two senders and
three destinations include an empty receiver, sparse valid slots, high-bit
64-bit parents and reversed target/receive order. Literal expected records
check original route preservation. No production changes, physical DMA,
multi-rank atomic publication or consumer-drain claim.

Local host history publication candidate adds append_all_rank_layer: validate
all rank records in staged storage, check a common expected depth, then replace
all rank-layer lists at once. Three tests failed before the missing API was
implemented;14 focused history tests now pass1.55s (`local_history_publication.xml`).
Late-rank duplicates, generator failure, stale depth and missing ranks cannot
partially publish; retry works. This is single-host/single-writer atomicity,
not DMA completion or distributed agreement. Existing layer arrays are shared,
rank lists copied. Full regression36041 is RUNNING with both C++ oracles,
`local_history_publication_full.xml`; keep this Python snapshot unchanged.
Final TPU gate V1 remains the sole queued session with its older pinned source.

Full36041 has TERMINATED:913passed988.01s, zero failures/errors/skips,
`local_history_publication_full.xml`, both C++ oracles enabled. The host atomic
publication change is locally regression-verified. Do not poll/repeat36041.
It still requires the integrated caller to establish distributed acceptance,
completed history transfers and frontier/scratch ordering before invoking it.

Next local candidate: beam_scratch.plan_scratch calculates three exclusive
layouts with common selection/materialization prefix. Stream persistent offset
is max(final_budget,stream_temp), not merely final_budget: streams may exceed
that reserved prefix. All regions use a chosen512-byte uint32x128 arena granule,
not an asserted universal TPU alignment rule. Six tests failed before the
missing module and pass after implementation (`local_scratch_layout.xml`,1.62s).
No full regression for this candidate yet. No HBM allocation, physical alias,
Pallas region access or lifetime enforcement is established by this host plan.
The previous full36041=913pass is terminal and must not be polled again.

Scratch candidate now includes pallas_write_scratch_region: explicit HBM
input/output alias, serialized128-word row DMA with waits, preserve untouched
arena. Five missing-API tests failed first; combined11 layout/access tests pass
2.91s (`local_scratch_access.xml`). Invalid offsets/sizes/bounds are rejected.
Two sequential exclusive-region writes preserve the common prefix and stream
persistent tail. Full regression and physical donated-buffer evidence pending;
helper does not enforce phase lifetimes or integrate production stage refs.

Pallas scratch read adapter added after five missing-API failures;16 combined
layout/read/write tests pass3.12s (`local_scratch_read_write.xml`). Explicit HBM
DMA copies the selected region into a separate output. This is NOT zero-copy
stage integration and must not be used as evidence for a single physical pool.
No full regression is currently running. Scratch candidate remains unpublished.

Scratch boundary coverage now18passed5.05s (`local_scratch_boundaries.xml`):
zero-size read/write is empty/noop without empty DMA grid; mismatched payload
capacity is rejected. New full regression has been started with both C++ oracle
paths, output `local_scratch_full.xml`. Keep its Python snapshot unchanged.
New full session is87992. Previous history full36041 is terminal913passed,
not this new run; do not poll or restart36041.

Full87992 has TERMINATED:931passed920.50s, zero failures/errors/skips,
`local_scratch_full.xml`, both C++ oracle paths enabled. Scratch layout and
diagnostic Pallas read/write adapters are locally regression-verified. Do not
poll/repeat87992. Production refs, physical donation and phase-drain enforcement
remain missing; the copy-reading adapter does not establish a single HBM pool.

Pending beam_history_arena now computes history directly between nonoverlapping
CandidateMeta8xN and History5xN regions of one aliased HBM arena. No intermediate
HBM history output; uint32x128 VMEM row stages are reused only after DMA waits.
Two missing-module tests failed first;2passed2.50s (`local_history_arena.xml`)
after implementation. N256 plane-major offsets, high parent bits, sparse masks
and untouched canary regions checked; overlapping regions rejected. This is
an isolated operator integration, not yet a depth caller or physical alias proof.
No full regression for this new operator yet; previous931full is terminal.

Expanded history-arena focused run17passed3.70s
(`local_history_arena_expanded.xml`): N128/256/512, nonboolean nonzero validity
normalizes to1, parent high bits and all canary regions preserved. New full
regression started with both C++ oracle paths, `local_history_arena_full.xml`.
Full session60619 is active; do not change its Python snapshot. Physical final
gate remains QUEUED. Previous87992 is terminal931passed and must not be polled.

Recovery update:60619 lost its process handle, no Python process or final XML
remained; its outcome is unverified, NOT a pass. Replacement34655 ran the same
snapshot with both C++ oracles and TERMINATED:935passed1274.33s, zero
failures/errors/skips (`local_history_arena_full.xml`). Do not poll either handle.

Final gate V1 is terminal ERROR; output downloaded to `test_results/beam_final_v1`.
Nested reports identify source0e98b90310bc897a941f61bbd5e5bf2cbccfc9c7,
JAX/jaxlib0.10.2, libtpu0.0.42.1, eight TPU v5 lite devices.
Exchange16/16 and coverage7/7 cases are exact, both subprocesses return0.
CUDA-fixture materialization returns1 during compilation of count0_remote:
`beam_final_materialize.py:49` output BlockSpec(1,128) for array(128,128)
violates TPU block dimensions (first must divide by8 or equal full dimension).
No materialization case executed; remaining five were not reached. This is
a lowering rejection, not numerical mismatch or native abort. No timings or
full-beam claim. No restart yet; regression test and minimal layout correction
are next, followed by full checks and a new public source SHA.

V1 materialization layout regression now reproduced locally via traced actual
output block mapping: assertion failed on(1,128). Minimal candidate changes only
the output to whole-HBM BlockSpec and explicit serialized one-row DMA, reusing
the parent staging buffer after its read wait; output store is waited before
the next grid iteration. Invalid rows are explicitly zeroed and stored.
Focused materialization tests2passed7.32s including race-detecting interpreter
and invalid-whole-batch behavior. This removes the structural rejected window;
it is NOT physical TPU compilation acceptance. Full regression started with
both C++ oracles, `local_final_dma_output_full.xml`; keep Python snapshot frozen.

Full13332 TERMINATED:936passed1210.32s, zero failures/errors/skips, both C++
oracles enabled (`local_final_dma_output_full.xml`). Do not poll or repeat.
This includes history-arena and materialization output-DMA candidate. Physical
acceptance remains pending; V1 report is `docs/research/2026-09-06-final-v1-results.md`.

Final V2 terminal ERROR, downloaded completely to `test_results/beam_final_v2`.
Source cec9e41940a95c2388fc84446a9bdd6d32649244. Exchange16 and coverage7
remain exact, return0. Materialization count0_remote fails compilation at
parent DMA `copy.start()` (line38), return1; remaining5 cases not reached.
Mosaic rejects dynamic row slicing of uint8 parent memref7x128 tiled(8,128):
row offset is not proven divisible by8. V1 output BlockSpec error is no longer
the reported failure; this is a distinct DMA alignment constraint. Do NOT use
assume_multiple on arbitrary parent indices: the precondition would be false.
No materialization execution or speed measurement. Need a real aligned layout
or aligned-tile read plus row extraction, including the seven-parent tail,
and aligned output stores. No restart yet. All previous local full runs terminal.

V3 candidate moves the independently addressed record axis outside the two
minor dimensions: internal parent/output ABI [records,1,width], VMEM stage
[1,1,width]. External [records,width] API retained. No assume_multiple and no
invented valid parent padding. New structural regression failed on old7x128
input before change; three focused tests passed4.85s including existing
race-detecting interpreter. This is a physical-layout hypothesis, not TPU
acceptance: singleton-axis reshape may require layout conversion/padding and
must not be called zero-copy or a speedup. Full local regression started with
both C++ oracles, `local_final_record_axis_full.xml`; freeze Python snapshot.

Full96346 TERMINATED:937passed750.09s, zero errors/failures/skips. Do not poll
or repeat. V3 record-axis candidate locally validated, physical gate pending.
V2 report: `docs/research/2026-09-06-final-v2-results.md`.

Final V3 terminal ERROR, all output downloaded to `test_results/beam_final_v3`.
Mosaic now rejects `tpu.dynamic_gather(vector<128xi8>,vector<128xi32>)`:
"Gather indices and result have different bitwidths". The prior row-DMA
alignment rejection is no longer reported, but this does not prove execution
or physical memory cost. Materialization still fails before any case executes.
Next candidate should widen gathered state values to32bits, gather with32bit
indices and narrow losslessly to uint8 afterwards, with a regression test.
No restart yet; physical acceptance and full beam remain outstanding.

V4 candidate widens only the permutation gather data to int32 and narrows
back to uint8. Structural recursive JAXPR regression failed on8/32bit mismatch
before implementation. Byte-exact reverse permutation uses width512/state508
and all256 byte values, with seven parents and zero response tail. Test's
initial zero-error-summary expectation was corrected to documented no-error
first-index UINT32_MAX. Four focused tests passed7.60s. Full83939 started with
both C++ oracles, `local_final_gather_width_full.xml`; freeze Python snapshot.
This remains CPU/structural evidence, not physical TPU compilation acceptance.

Full83939 terminal XML:938tests,1failure,0errors (937passed). Failure is the
new structural gather check: full collection enables global x64 from
test_artgor_staged_beam.py, yielding int64 indices vs int32 data. Pinned TPU
launcher explicitly disables x64. The test now locally scopes tracing and
execution with jax.enable_x64(False), restoring the previous setting on exit.
Combined staged-beam plus materialization run10passed12.81s. New full run uses
`local_final_gather_width_x64_scope_full.xml`; no production change for this
test-isolation fix. Previous83939 must not be polled or called a full pass.

Full76339 TERMINATED938passed1231.27s, zero failures/errors/skips, both C++
oracles. Do not poll/repeat. V4 gather-width candidate ready for physical gate;
report `docs/research/2026-09-07-final-v3-results.md`. No TPU acceptance yet.

Final V4 terminal ERROR, all outputs downloaded to `test_results/beam_final_v4`.
Sourceb4beacd95d5de126ef3ad6ac503e44b72585ca60. CUDA group returncode-6,
SIGABRT during first-case compilation: layout.h:341 checks arr.size() >=
layout_rank(implicit_dim), reports(1 vs2). No materialization case executed.
Exchange16/16 and coverage7/7 exact, return0. This is a native layout abort,
not the prior recoverable gather-bitwidth error. The responsible source
expression has NOT been isolated; stack assertion alone does not establish
whether gather, conversion, singleton layout or another operation causes it.
Need isolated compile probes before another production change. No restart.

Pending isolation coordinator `benchmarks/beam_final_isolation_bundle.py`
implements six sequential subprocess modes, partial JSON and native returncode
preservation. Missing-module test failed first, then1passed0.17s verifies an
abort in the first case does not skip the other five. Probe implementation
`benchmarks/beam_final_isolation_probe.py` is NOT written yet: bundle is not
runnable on TPU and must not be launched. No full regression of coordinator
yet; no production changes. Protocol: final-v4-isolation-plan research document.

Isolation probe core now implemented (six modes; zero/two valid rows selecting
parents6/0; explicit NumPy expected permutation/packing). Missing-module test
failed first, then12passed7.07s in CPU interpreter. Physical CLI, eight-device
sharding, runtime/source/hash metadata, precompile IR and partial JSON saving
are STILL MISSING; do not launch coordinator yet. Production unchanged.

Physical CLI now implemented: requires8TPU, disablesx64, shard_map identical
fixtures, source/runtime/device/input/expected/output hashes, pending JSON
before compile, lowered MLIR before backend compilation, compiled HLO after.
Gate requires both count0/2 and eight zero mismatch counts. Missing-gate test
failed first;14 focused tests passed7.37s. No physical execution yet. Full
regression started with both C++ oracles, `local_final_isolation_full.xml`;
freeze Python snapshot. Private launcher/publication still pending.

Full23569 TERMINATED952passed1290.92s, zero failures/errors/skips with both
C++ oracles. Do not poll/repeat. Isolation diagnostic ready for scoped
publication and private physical launch; native abort cause still unknown.

V5 isolation terminal ERROR downloaded fully `test_results/beam_final_v5_isolation`.
DMA and cast both count0/2 execute exact on all8devices, rc0 and hashes match.
Gather1D first count0 compile aborts rc-6 with the same layout.h341(1vs2).
Packing and production also abort rc-6. Gather2D instead fails lowering rc1:
Only take_along_axis-like gathers supported; it is NOT a successful alternative.
This isolates a sufficient reproducer to the added rank-one gather path versus
working DMA/cast scopes; do not claim all production issues are solved.
Precompile MLIR and logs retained, no timings. Next isolate supported gather
representation or a permutation alternative, leaving production unchanged until
physical diagnostic evidence. No restart yet.

V5 artifacts/report published821c556. Added diagnostic-only select_reduce
permutation: integer equality mask and sum, O(width squared), no dynamic gather.
Missing-mode test failed first;16focusedpassed7.05s (zero/two valid records).
Production unchanged; this is not a performance recommendation. New full run
`local_final_select_reduce_full.xml` started with both C++ oracles; freeze Python.

Full78129 TERMINATED954passed1253.04s, zero failures/errors/skips, both C++
oracles. Do not poll/repeat. Select-reduce diagnostic ready for physical test;
no production change or speed claim. Next launcher runs only this new mode.

V6 select_reduce COMPLETE, downloaded test_results/beam_final_v6_select_reduce:
sourcebe93929, JAX/jaxlib0.10.2 libtpu0.0.42.1 eightTPUv5lite. Bothcount0/2
execute with eight zero mismatch counts and matching output/expected hashes.
Isolated permutation accepted; no full-materialization or performance claim.
Next TDD integration followed by full physical CUDA-fixture validation.

Materialization candidate now uses V6 equality/reduction permutation instead
of dynamic gather, retaining explicit clipping to[0,width-1] and uint8 output.
Structural no-gather regression failed before change, then4focusedpassed9.46s
including all byte values. O(width squared), not an optimization claim. Full
`local_final_select_integrated_full.xml` started with both C++ oracles; freeze
Python snapshot. Full production TPU compilation/bytes remain unverified.

Full96430 TERMINATED954passed1272.55s, zero errors/failures/skips with both
C++ oracles. Do not poll/repeat. Integrated select-reduce candidate ready for
full physical final gate; no speed claim or end-to-end acceptance yet.

V7 COMPLETE: downloaded bundle reports all29exact, all3subprocesses rc0,
source7c5f5854b2d73f1f90a574dd8c2a35192ed8760a eightdevices. Six CUDA
materialization cases count0/1/127/128/129remote and127local each have zero
byte mismatches/invalid counts and per-device SHA matching actualCUDA oracle.
Exchange16 and coverage7 exact. This accepts the separate final components,
not full final publication or multi-depth beam. No speed measurements. Output
download session47812 was still active at this note; verify terminal before
publishing all artifacts. Destination `test_results/beam_final_v7`.

Download47812 TERMINATED0, all JSON/log/HLO present. Runtime verified across
the three groups; report `docs/research/2026-09-07-final-v7-results.md` records
separate component acceptance and explicit missing integration/performance.
Do not redownload/re-run V7 as a substitute for the integrated final gate.

New local integration tests materialize->unpack/scatter:5passed43.23s with
race-detecting interpreter, counts0/1/127/128/129, seven parents, reverse
permutation, unique non-eight-aligned targets and unchanged frontier canaries.
Literal NumPy expected frontier includes zeroed index tail. No production
change, no remote execution, and no full regression yet for these added tests.
Physical scatter remains unaccepted; see final-integration-boundaries plan.

Full64741 started with both C++ oracles for the new integration tests,
`local_final_materialize_scatter_full.xml`. Freeze Python snapshot until
terminal; this is not a repeat of the earlier materialization-only regression.

Full64741 TERMINATED959passed1301.59s, zero failures/errors/skips with both
C++ oracles. Do not poll/repeat. Local integration tests ready for publication;
physical scatter/integrated gate still needs a benchmark runner and execution.

New benchmark fixture module added with count0/1/127/128/129 and separate
scatter count-overflow/target-overflow inputs; literal wire bytes, target tail
and unchanged-frontier expected result on failure. Missing module failed
first, then7passed0.13s. Physical runner still pending, no production changes.
Invalid fixtures are for scatter-only: do not silently pass a failed
materialization's zero wire into scatter with a nonzero original count.

Scatter probe runner now implements eight-device scatter-only and valid
materialize->scatter modes, pending JSON/precompile IR/HLO/runtime/source/hashes.
Scatter-only has5valid+2invalid cases; integrated has5valid cases only.
Missing-module test failed first, then11focusedpassed7.33s with fixture tests.
This is a diagnostic, not a safe publication caller; error outputs are retained.
Full regression started `local_final_scatter_probe_full.xml` with both C++
oracles. Python snapshot frozen. Isolated two-process coordinator/launcher
still pending; no remote execution or production change.

Full6194 TERMINATED0:970passed1456.83s, XML confirms zero failures/errors/skips
with both C++ oracles. `test_results/local_final_scatter_probe_full.xml`.
Do not poll/repeat this completed run. Fixture/probe are locally validated;
two-process coordinator and physical scatter/chain acceptance remain pending.

New no-JAX scatter bundle coordinator implemented after22missing-module RED
failures;22tests now pass0.45s. It reconstructs hashes/error counts from local
fixtures, rejects incomplete/forged reports, preserves native abort partial
JSON/logs, runs the other child, requires matching runtime and a fresh output
directory. Physical execution and full regression for this coordinator remain
pending; the previous970pass result does not cover this new code.

Full66601 TERMINATED0:992passed1471.96s. XML
`test_results/local_final_scatter_bundle_full.xml` confirms zero failures,
errors and skips with both C++ oracles. Coordinator local regression accepted;
physical scatter/chain still unverified. Do not poll/repeat66601.

Coordinator published580a05c6f651eb685698fb49a9b5a9065d628292.
Launcher1f36ce2 switches to scatter bundle, passes pinned SHA and leaves fresh
output creation to coordinator. Behavioral launcher RED observed first;
23launcher/coordinator tests passed0.70s after fix. Source full992 remains
the source gate; launcher-only change has focused validation.
Kaggle accepted private final-gate V8 push on2026-09-07. Previous final/S5,
external stream3/split/sort, RDMA/selector/primitive gates all COMPLETE before
submission. Output root is beam_final_scatter. Do not restart QUEUED/RUNNING.
V8 must validate scatter7 + integrated5 and each nested process report;
submission is not physical acceptance or performance evidence.

While V8 QUEUED, added local response-routing preparation from packed requests,
receive control and materialization validation. Preserves low16 return-rank,
masks poisoned tails, rejects reserved byte/rank/count and either upstream
error; whole batch invalid on error. Seven missing-module RED cases then
7passed6.95s. Module `beam_final_response_routing.py` is not wired to transport
yet, not physically accepted and not covered by full regression. Every rank
must still execute common error agreement/zero-count epochs and DMA drains;
destination-specific target capacity remains a separate required check.

Response preparation now composes routing, wire-to-SoA, stable rank grouping
and send intervals. Two missing-function RED cases observed, then combined
9tests passed18.98s. Literal byte/order oracle checks nontrivial return-rank
order and zero send intervals on materialization failure. This prepares data
only: common error agreement, transport, destination capacities and publication
remain outstanding. Full regression started for this snapshot with both C++
oracles, `test_results/local_final_response_prepare_full.xml`; freeze Python
until terminal. V8 source/launcher unchanged and still awaiting physical gate.

V8 terminal ERROR, artifacts downloaded beam_final_v8_scatter. Both children
rc1 at count0 compile, zero executed cases. Compiler explicitly rejects dynamic
load row offset in uint8 tiled(32,128)(4,1); see final-v8-scatter-results report.
Full53469 handle/XML lost; escalated OS process inspection found only unrelated
main.py/radio_carpet processes, no pytest. Prior partial run is unverified,
not a pass. A fresh regression is required, not a duplicate of a live process.

V8 structural DMA-axis regression failed first (2D versus record-axis). Scatter
candidate now uses internal [records,1,width] HBM and [1,1,width] staging for
both load/store, retaining external 2D ABI. Focused run44973 in progress;
physical compile and full regression remain pending. No assume_multiple added.

Full35960 TERMINATED0:1003passed1343.97s; XML confirms zero failures/errors/
skips with both C++ oracles. Includes response preparation and V8 DMA-axis fix.
Previous53469 partial progress remains unverified; this new run supplies full
local coverage. Physical acceptance of the fix still requires a new TPU gate.

V9 COMPLETE:12/12cases accepted independently on eightTPUv5lite, sourceef293af,
launcher1299461. Scatter7 + integrated5, both childrc0. Zero byte mismatches
and expected SHA on every device; overflow fixtures preserve full frontier
and return error1. Runtime matches JAX/jaxlib0.10.2 libtpu0.0.42.1. Artifacts
beam_final_v9_scatter; report2026-09-08-final-v9-scatter-results.md. Do not
repeat V9. This is replicated local-chain acceptance, not routed exchange,
full publication/multi-depth beam or performance evidence.

Response-to-chunk integration in progress: chunk packing accepts upstream
prior_error lane0 and emits normalized error on every peer control, including
empty chunks, while suppressing payload. This preserves preparation failures
that otherwise look like successful empty intervals to exchange preflight.
Six missing-argument RED cases observed; focused chunk/preparation suite
16passed34.76s including literal grouped response bytes through packing.
Full regression started with both C++ oracles, output
test_results/local_final_chunk_prior_error_full.xml. Source snapshot frozen
pending terminal; no new TPU launch or physical acceptance claimed.

Full76695 terminated0: 1009passed1776.41s; XML independently confirms zero
failures/errors/skips. Covers upstream-error chunk controls and response
preparation-to-packing integration with both C++ oracles enabled. This is local
regression evidence, not physical multi-rank response exchange acceptance.

Next response epoch composition added locally: prepared grouped payload ->
chunk pack with prior error -> common-error-gated exchange -> receive compact
-> wire bytes. Returned frontier data is private; no scatter/publication or
destination-capacity claim. Two missing-module RED cases observed. New tests
exercise actual single-rank interpreter transport and upstream failure, not
physical remote DMA. Multi-rank fixtures and full regression remain required
before publication or a new physical gate.

Response epoch tests now cover 129 records across three sequential epochs
(128,1,0), preserving errors through the empty epoch and all payload bytes.
Focused response/exchange 4passed65.88s; eight-rank ABI JAXPR test separately
1passed3.50s. The trace proves shapes/no host readback only, not TPU execution.
Full regression started for this snapshot with both C++ oracles, XML
test_results/local_final_response_chunk_full.xml. Freeze Python until terminal.

Full53207 terminated0:1012passed1422.19s. XML confirms zero failures/errors/
skips. Response epoch composition is locally regression-valid; no physical
eight-rank routing run yet. Next gate protocol and coverage/destination-count
integration constraints: docs/research/2026-09-08-response-epoch-gate-protocol.md.

Physical response gate preparation: independent host expected_epoch oracle
added from original request order, without production sort/group/pack helpers.
Literal source0/source7 -> destination3 test covers 129-record boundary,
source-major receive order and failure at an otherwise empty source. Missing
module RED then 1passed0.12s. Fixture matrix, physical runner and independent
report validation still pending; no new TPU job submitted.

Response fixture matrix added:11 cases for eight distinct sources, poisoned
request tails, counts0/1/127/128/129, self/cycle/fanout/fanin/uneven and four
failure types followed by new recovery bytes. Missing-function RED observed;
fixture/oracle tests2passed0.47s. Physical runner still pending; fixtures alone
do not prove TPU routing or compilation.

Response gate runner now prepares runtime inputs once per case then executes
three coordinated dynamic epochs, retaining grouped buffers between calls.
Saves pending JSON before compile/execution and MLIR/HLO. Independent report
validator reconstructs expected bytes and checks all33epochs, eight unique TPU
devices, source/input/output hashes and per-rank integer mismatch arrays.
RED missing modules/functions observed; focused suite10passed10.16s.
Input records are shuffled together with bytes to exercise real grouping.
Full regression started with both C++ oracles; XML target
test_results/local_response_epoch_gate_full.xml. Freeze Python until terminal.
No physical gate submitted; source publication and launcher still pending.

Full67329 terminated0:1022passed1527.22s; XML confirms zero failures/errors/
skips. Response gate source is locally regression-valid; physical execution
and independent report acceptance remain unverified. Next: pin public source
in launcher with durable child log/returncode, then submit only with free TPU.

Response epoch gate V1 submitted after the previous final gate was COMPLETE.
Private slug: trydotatwo/tpu-beam-response-epoch-gate. Published source:
8dc27ca763764c8485988c06210fddfc7c0f5854; launcher:1ec87f5.
Launcher tests:2passed, including durable child log/returncode on failure.
Current checked status:QUEUED; no restart. Monitoring now targets this gate.
Terminal acceptance requires process returncode0 and independent validation
of all11cases/33epochs, runtime/eight TPU devices and reconstructed hashes;
Kaggle COMPLETE alone is insufficient. Expected download directory:
test_results/beam_response_epoch_v1. No physical response result or speed
claim yet. Whole-response coverage, destination-specific capacities and
atomic candidate publication remain separate integration work.

Local routed-bound implementation in progress (not published/TPU-accepted):
validator optionally accepts per-return-rank logical counts, preserving scalar
callers and reason bits; new rank32/reserved64 bits reject malformed routes.
Static table selection avoids indexing by an unchecked rank. RED missing
return_counts argument observed before implementation. Materialization now
passes this table into the pre-DMA whole-batch validation summary. Four RED
integration cases then GREEN; validation/materialization suite10passed15.44s,
including valid wire bytes and whole-wire rejection with race-detect interpreter.
Snapshot caller propagation, additional boundary tests and full regression are
still pending. Do not treat this local interpreter result as physical DMA proof.

Snapshot caller now propagates return_counts through compaction to the same
pre-DMA validator. Three missing-argument RED cases then GREEN cover mixed
return ranks, destination counts2/1/0, poisoned tails and retained request
order; invalid destination rejects the entire output wire. Combined receive/
validation/materialization suite16passed52.01s. Full regression and physical
TPU compilation of this new path remain pending; source changes stay local.

Full routed-bound regression started with BEAM_SOURCE_ORACLE and
BEAM_ROUTE_ORACLE resolving existing .local executables; XML target
test_results/local_routed_bounds_full.xml. Python snapshot frozen until
terminal. This run must complete before scoped source publication; prior
16-test success is not full regression acceptance.

Full1759 terminated0:1032passed1480.22s. XML independently confirms zero
failures/errors/skips with both C++ oracles enabled. Routed destination bounds
through snapshot compaction and materialization are locally regression-valid.
Physical TPU compilation/execution of this new path remains unverified.
Response epoch V1 remains QUEUED on its unchanged earlier source SHA.

Post-regression integration characterization (no production changes): actual
snapshot materialization -> response grouping -> chunk controls now tested
with valid/invalid destination bounds. Literal full payload/control arrays
prove rejection flags persist on both peers in the subsequent empty epoch;
valid bytes go only to destination1 in epoch0. Response preparation suite:
4passed42.44s. These are local composition checks, not physical transport.

Whole-response decode/coverage characterization added without production
changes:129 literal little-endian target records across128+1 chunk boundary,
poisoned inactive tails, duplicate replacing the last target and late prior
transport error. Decoded targets feed existing common coverage agreement;
duplicate fails local coverage, late error fails common agreement despite
valid local coverage. Combined coverage/agreement suite14passed68.42s.
No frontier scatter/publication or eight-device execution is claimed here.

Scatter common-error gating in progress: optional prior_error lane0 enters
the pre-DMA summary and suppresses every write, including count0. Six RED
missing-argument tests preceded implementation; isolated scatter8passed12.82s.
Decoded whole-response coverage now feeds the real scatter prior_error in
composition tests; duplicate-across-chunks and late error preserve all private
candidate bytes. Combined agreement/scatter15passed46.25s. No publication,
history transaction or physical multi-rank acceptance is implied.
Full regression started with both C++ oracles, XML target
test_results/local_scatter_prior_error_full.xml. Freeze Python until terminal;
source remains local pending full acceptance. Active response V1 stays QUEUED.

2026-09-09 recovery: session8437 handle expired, but completed JUnit XML
test_results/local_scatter_prior_error_full.xml is present and parses as
1043 tests, zero failures/errors/skips, elapsed10746.940s. Terminal process
exit code was not recovered; suite success is established by its final XML,
including scatter prior-error and coverage-to-scatter cases. Long elapsed
time includes the interrupted observation period, not a benchmark result.
Response V1 is terminal ERROR (published38ffb90), not still queued.

V1 lowering fix in progress: interval hit/bad sums now explicitly int32 with
uint32 result conversion (per-tile bound128). Receive total clamps raw counts
to128 before int32 sum; raw overflow detection remains unchanged. Maximum
legal sum is128 sources*128 records=16384. JAXPR regression first failed on
actual uint32 reduce_sum operands in each path, then passed with signed32.
Focused intervals/receive/reduction suite14passed39.38s, including malformed
counts129/0x80000000/UINT32_MAX. This is not physical TPU compile evidence.
Full regression started with both C++ oracles, session2065, XML target
test_results/local_response_signed_reductions_full.xml. Freeze Python until
terminal; publish source and pin successor launcher only after acceptance.
No new Kaggle session has been submitted.

Full2065 terminated0:1048passed1693.22s. Final JUnit XML confirms zero
failures/errors/skips. Signed reduction repair is locally regression-valid;
V1 TPU rejection is not yet cleared by physical execution. Next: publish this
source, pin its SHA in the response gate launcher and submit V2 after checking
the prior session remains terminal. Preserve V1 evidence and identical cases.

Response epoch V2 submitted successfully on 2026-09-09 after observing V1
ERROR. Published source 7c62221c19343dc385539755476cfb0484a43f43;
launcher 677a69a; launcher regression 2 passed. Immediate status QUEUED:
do not restart or start another TPU session. The 11-case/33-epoch workload
is unchanged. On terminal download all output to test_results/beam_response_epoch_v2,
validate process returncode, source/runtime/eight devices, every case and
epoch independently; status COMPLETE alone is not acceptance. V1 logs remain
preserved. Hardware lowering and exactness of the signed repair are pending.

Local final-chain integration added while V2 remains QUEUED:
tests/test_beam_final_materialize_coverage.py feeds actual materialized wire
through unpack, whole-target coverage/common error and private scatter.
Cases valid/repeated target/high parent word/late prior error verify exact
candidate bytes and unchanged source device array; inactive requests are
poisoned. Existing production code unchanged. Combined agreement/integration
suite 11 passed in 92.07s. This is interpreter component-chain evidence only,
not remote exchange, history publication, scratch aliasing or physical TPU.

History host adapter in progress: decode_history_soa consumes completed NumPy
uint32 [5,N] projection and yields target/HistoryEntry without parent64 loss
or source/destination substitution. Strict live validity and source/move bounds
reject malformed late records through append_all_rank_layer's staging barrier.
Four new tests first failed for missing adapter; focused history suite now
22 passed 5.92s, including real Pallas projection -> host decode -> rank2
publication preserving source6. No transfer or distributed commit is claimed.
Full regression started with both C++ oracles, session70434, JUnit target
test_results/local_history_decode_full.xml. Freeze Python edits until terminal;
publish this source only after full acceptance. Response V2 remains QUEUED.

Later status check: response V2 is now terminal ERROR. Cause unknown until
artifacts are retrieved; do not attribute it to the previous unsigned sum.
First output download timed out; retry session81952 is still live, destination
test_results/beam_response_epoch_v2. No successor submitted. Local full70434
remains live after95% output; lack of new output is not a terminal condition.

Full70434 terminated successfully: 1060 passed in1862.33s, exit0; JUnit
local_history_decode_full.xml confirms zero failures/errors/skips. History
decoder is locally regression-valid. V2 artifact download81952 still pending;
hardware failure cause remains unknown, and no successor has been submitted.

V2 artifacts retrieved after DNS recovered, in beam_response_epoch_v2_retry.
rc1, correct source7c62221/runtime/eight TPUv5lite devices, zero epochs.
New failure: intervals.py:40 associative_scan lowers a size0 vector slice,
rejected by Mosaic during prep.lower. See 2026-09-09-response-epoch-v2-error.md.
No native abort, timings or exact execution. Next fix must target this scan
with a failing regression and retain the full response gate workload.

V2 scan repair pending full acceptance: regression reproduced two size0
slices and one size0 add in the actual nested Pallas JAXPR. Replaced fixed128
exclusive scan with lower-triangular masked signed32 sum, uint32 output;
sum bound is input capacity<2**31. No zero-sized intermediates remain in the
traced path. Seven focused tests passed11.84s, including rank127 and cross-tile
prefix, empty/bad ranks, actual grouped payload and signed reductions.
This is not TPU lowering acceptance or a performance measurement.
Full regression with both C++ oracles is live session41373, XML target
test_results/local_interval_prefix_full.xml. Freeze Python changes until
terminal; then publish source, pin successor launcher and submit only one V3.

Full41373 exit0:1062 passed1790.97s; final XML confirms zero failures/errors/
skips. Prefix repair is locally accepted, not yet TPU validated. Proceed to
published source pin and response epoch V3 with unchanged 11-case workload.

Response epoch V3 submitted successfully after confirming V2 terminal ERROR.
Source3fb2250f94c6f6f5a81e174572f4226a8144b466, launcher e34117c (2 tests
passed0.21s). Current observed state QUEUED. Do not restart; one TPU session.
On terminal retrieve to test_results/beam_response_epoch_v3, check process,
source/runtime/eight devices and every one of11cases/33epochs. COMPLETE alone
is not acceptance. V1/V2 artifacts are already published; do not fetch them again.

V3 terminal ERROR; all output downloaded to beam_response_epoch_v3. Correct
source3fb2250/runtime/eightdevices. Prepare compiled/executed empty input,
but epoch0 step.lower rejects dynamic_slice at beam_final_chunk.py:39
(starts[peer],counts[peer]). No completed response epochs or timings. See
2026-09-10-response-epoch-v3-error.md. Diagnose/fix this expression via TDD
before a successor; no V4 submitted yet.

V3 peer-selection regression first failed on two actual nested dynamic_slice
primitives. Replaced value-array indexing with one-hot selected signed32 sums,
converted back to uint32; only one contributor preserves every bit including
invalid sentinels. Focused chunk/lowering suite18passed15.07s. Full regression
with both C++ oracles is live; XML local_chunk_peer_selection_full.xml.
Freeze Python until terminal and publish only after full acceptance; V4 pending.

Original full68075 lost its handle and produced no final XML; process inventory
confirmed no pytest remained. Retry98332 completed exit0:1063passed1480.53s,
XML local_chunk_peer_selection_full_retry.xml verifies zero failures/errors/
skips. V3 peer-selection fix is locally accepted; hardware V4 remains pending.

2026-09-12: V4 source2a7f7f594cf44c5756c18465df649028ee06e822,
launcher b898282 was published and submitted after V3 terminal ERROR.
V4 is terminal ERROR, returncode -6. Complete available artifacts are in
test_results/beam_response_epoch_v4_diagnostic (earlier v4 download is partial).
Runtime JAX/jaxlib0.10.2, libtpu0.0.42.1, eight distinct TPU v5 lite IDs0..7.
Prepare executed empty input; epoch lowering saved MLIR, but epoch compilation
aborted in VectorLayout::join: arr.size() >= layout_rank(implicit_dim), 1 vs2.
No completed epochs or timings; pending exact=false is not a mismatch result.
Specific source expression is unproven. Next: isolated subprocess compilation
of packing/exchange/receive/byte conversion and unchanged composition before
minimal TDD repair. See docs/research/2026-09-12-response-epoch-v4-error.md.
Old monitor instructions about V1 and live8437 are stale; do not repeat them.

2026-09-14: response isolation coordinator and compile-only stage runner added
locally for packing/exchange/receive/planes-to-wire/unchanged composition.
Inputs retain V4 sizes and dynamic replicated epoch index. Coordinator continues
after native abort, preserves per-stage logs, and requires MLIR plus compiled
HLO for compile success; this is never an exactness or speed gate. Seven focused
tests passed. Full regression session18868 completed exit0: 1070 passed1260.76s
with both CPU C++ oracles; local_response_isolation_full.xml has zero failures,
errors and skips. No physical TPU isolation results yet; launcher pending.

2026-09-15: stage isolation V1 terminal ERROR, complete output downloaded to
test_results/response_stage_isolation_v1. Source739ab3d, launcher0876c66.
All five subprocesses attempted on expected runtime/eight TPU v5 lite devices:
packing -6; exchange0 with compiled HLO; receive1 (unsigned min at receive.py26);
planes_to_wire1 (uint8 column-store reshape at transport.py39); composition-6.
Packing reproduces native VectorLayout::join abort but exact expression remains
unproven. Three independent compile blockers; no execution/timing acceptance.
See docs/research/2026-09-15-response-stage-isolation-v1.md. No successor yet.

Receive unsigned-min repair: RED JAXPR regression detected the uint32 min;
replaced it with unsigned compare/select before bounded signed summation.
Raw count overflow and prior-error checks remain unchanged. Focused receive
and lowering suite completed exit0: 14 passed84.62s, XML
test_results/local_receive_unsigned_min_focused.xml. This is local evidence,
not physical TPU compile acceptance. Full regression with both CPU C++ oracles
is running in session24082, XML local_receive_unsigned_min_full.xml; freeze
Python changes until terminal. Packing and byte-store blockers remain open.

Full session24082 completed exit0:1073passed1997.20s. Final XML
local_receive_unsigned_min_full.xml confirms1073 tests, zero failures/errors/
skips with both CPU C++ oracles configured. Receive fix is locally accepted;
physical compilation remains unverified. Python freeze lifted. Proceed with
byte-store TDD repair and finer packing probes; do not claim response acceptance.

Byte-store candidate replaces rank-one uint8 column writes with full128x128
stores. Extraction remains uint32 until the complete rectangle is narrowed;
32-word tiles cover arbitrary aligned wire widths. RED actual nested JAXPR
test detected128 rank-one stores. GREEN focused transport/response/isolation
suite16passed65.35s, XML local_byte_store_focused.xml, including independent
little-endian checks over32/64/96 words and384 rows. TPU compile/execution are
still unverified; the new uint32 transpose/broadcast must pass physical gate.
Full regression with both CPU C++ oracles started, XML local_byte_store_full.xml.
Freeze Python until terminal. Packing source-expression isolation remains next.

Byte-store full regression session18934 completed exit0:1077passed1290.75s.
Final local_byte_store_full.xml confirms1077 tests with zero failures/errors/
skips. Local acceptance only; physical transpose/broadcast/store compilation
and execution remain pending. Python freeze lifted for packing isolation work.

Packing prefix diagnostics added without production changes: packing_control
retains interval/prior-error expressions; packing_selection adds the original
runtime offset and one-contributor peer selection. Diagnostic control lanes
expose start/count/offset to prevent dead-code elimination; these are not valid
transport controls. Same V4 input/output shapes and replicated chunk argument.
Coordinator now attempts seven sequential subprocesses, retaining original
packing and composition controls. RED missing-stage and omitted-subprocess
tests observed; GREEN13passed6.81s (local_packing_prefix_focused.xml).
Production last full suite remains1077passed on dd69e9a; this later benchmark
change has targeted evidence only. These prefixes do not isolate DMA/gather
yet; if both compile and packing still aborts, split those remaining operations.
No new TPU run submitted yet.

Response stage isolation V2 submitted after fresh V1 terminal ERROR.
Source5cba03c052f07ae35d75aa57b74304d3fb5e4197, launcher0220108;
launcher tests2passed0.12s. Observed QUEUED; do not restart. On terminal
download all output into test_results/response_stage_isolation_v2 and inspect
all seven subprocesses, source/runtime/eight devices, MLIR/HLO and returncodes.
Prefix success only narrows diagnosis; compile-only does not establish exactness.

V2 terminal ERROR: all seven stage reports and their MLIR/logs downloaded into
test_results/response_stage_isolation_v2, including full Kaggle log. Source,
runtime and eight distinct v5 lite device IDs verified in each nested report.
Five compile: packing_control, packing_selection, exchange, receive,
planes_to_wire. Packing and composition remain native abort returncode -6,
VectorLayout::join rank1 vs2. Both V1 receive/byte-store compiler failures are
cleared at compilation only. No execution or timing acceptance. Next isolate
packing conditional/DMA/gather with observable cumulative prefixes; do not
attribute an exact source expression from the stack. See V2 research report.

Next diagnostic increment: optional guard prefix in benchmark make_probe,
retaining the production predicate and length/begin/aligned/shift arithmetic.
All four geometry values are observable only for live intervals; error and
empty/exhausted peers leave geometry zero. RED: two missing-guard API tests;
GREEN: all11 packing probe tests pass9.33s, local_packing_guard_focused.xml.
This is interpreter evidence only. Not yet registered in the physical bundle;
first/second DMA and gather prefixes still to add before the next TPU launch.
Production unchanged, no successor submitted and no compiler-cause conclusion.

Transfer prefixes now implemented in benchmark make_probe: first aligned DMA,
conditional second DMA and production per-plane gather/mask. Each transfer
starts/waits before observation. First/second probes expose their respective
aligned scratch tile (second stays zero if unused); gather exposes selected
live rows. Diagnostic geometry controls remain observable and are not transport
controls. RED6 missing-transfer tests; GREEN17passed11.19s including prior
prefixes (local_packing_transfer_focused.xml). Cases include unaligned crossing,
exact tile edge, zero count, final HBM tile and upstream error. Interpreter only.
Still needs stage registration/sharding and coordinator tests before source
pin and one sequential physical TPU bundle. No new launch; production unchanged.

V3 bundle now registers packing_guard/packing_first_dma/packing_second_dma/
packing_gather with the original runtime input ABI and replicated chunk index.
Eleven sequential subprocess stages retain original packing/composition controls.
RED5 missing stages/coordinator omissions; GREEN32passed19.12s across probe,
bundle and packing interpreter tests (local_packing_bundle_v3.xml). No production
changes. Compile-only still; aligned-tile diagnostic output is not wire payload.

V3 terminal ERROR: all11 nested reports verified against source6b8b4e2,
runtime0.10.2/libtpu0.0.42.1 and eight distinct TPU IDs. Eight compiled;
packing/gather/composition abort with VectorLayout::join1vs2. Full artifacts
in test_results/response_stage_isolation_v3; report2026-09-16-response-stage-isolation-v3.md.
Follow-up adds row_copy, positions, clipped_positions and unmasked_gather to
the isolated bundle (15 stages). Local TDD validation46passed22.81s; no
production changes or physical acceptance. Position probes may lose unused
DMA/clip operations; inspect retained IR before attributing a source cause.
Earlier publication was denied due to usage limit. Fresh account check now
reports ordinaryUsageAllowed=true and25percent weekly usage, permitting a
new approval review after this external-state change.

V4 submitted and observed QUEUED: source57e45ca790ac185ebe77fa0a5a4c766e44070540,
launcheraffb74e; fifteen sequential compile-only stages. Do not restart.
On terminal use fresh test_results/response_stage_isolation_v4 and inspect all
subprocess reports and retained IR before any production fix.

Independent history integration test strengthened in0d33d09: actual Pallas
projection/grouping/intervals/chunk packing/receive compaction now feeds
decode_history_soa and append_all_rank_layer, replacing manual decode and
rank-local publication. Four local tests passed19.19s; XML
test_results/local_history_transport_publication.xml. Links remain simulated;
this does not prove physical history DMA or coupled frontier/history commit.
Next integration gate must retain private responses until all epochs finish,
carry late errors into collective coverage agreement, finish history transfers,
then publish frontier/history under the same successful depth decision.
Scratch reuse requires explicit DMA and consumer completion evidence, not only
a zero error flag. These full-caller requirements remain outstanding.

V4 terminal ERROR, downloaded once to response_stage_isolation_v4 (60 files).
All15 nested reports match source57e45ca, runtime0.10.2/libtpu0.0.42.1,
eight distinct TPU IDs; MLIR/log present for every stage and compiled HLO
present exactly for the11 successful stages. Row-copy and both position
variants compile; unmasked gather still aborts, as do masked gather, packing
and composition (rc-6). Mask is not necessary for the failure; exact lowering
expression remains unproven. See research/2026-09-16-response-stage-isolation-v4.md.
No response execution, correctness or timing acceptance. Production unchanged.

V5 terminal ERROR, all17 nested reports/artifacts downloaded and checked
in response_stage_isolation_v5, sourcec173fbaf974b6ed048f5b6d11a2e3cfd589aca17.
Eleven stages compile. Bounded rank1 gather still aborts(-6); rank2 gather
returns1 with explicit unsupported multiple-source-vregs dynamic_gather
from32x256 to32x128 along dimension1. This does not prove the cause of the
rank1 assertion. Next diagnostic: two separate128-column gathers and selection.
See research/2026-09-16-response-stage-isolation-v5.md. Production unchanged;
no correctness/timing acceptance.

Split-gather physical execution V2 is COMPLETE and exact on one unsharded TPU
call, with eight TPU v5 lite devices merely inventoried by JAX. The output's
leading eight is the peer grid, not a device axis. JSON reports shape[8,32,128], uint32, exact=true, max_abs=0; output
is finite and matches the independent host oracle. Artifacts are in
test_results/split_gather_execution_v2 and report
research/2026-09-18-split-gather-execution-v2.md. This is an isolated
execution gate, not production response correctness or speed evidence.

V6 terminal ERROR, all18 nested reports/artifacts downloaded and checked in
response_stage_isolation_v6, source830389d9567d4398ad583a5a85b58a36dee9b4d2.
The split-gather candidate (two separate 128-column rank-2 gathers plus half
selection) compiles; the other gather variants retain prior failures. This is
the first viable physical-execution candidate, not a production fix or speed
claim. See research/2026-09-17-response-stage-isolation-v6.md.

The next production packing candidate applies the accepted rank-2 split gather
to all planes in `beam_final_chunk.py`, retaining peer controls, bad-interval
zeroing, chunk offsets and DMA waits. A new eight-way sharded execution gate
checks the actual 32-plane response payload and an additional 35-plane layout
stress case. The caller's 35 grouped planes include three routing planes that
are not passed to packing. Each shape
executes mixed/error fixtures and an all-live fixture covering every device
and peer with full-range uint32 values. It compares
both wire and controls with a direct host oracle. Local focused checks:
20 final-chunk/split tests, 25 response-composition/isolation tests and six
gate-fixture/shard-map tests pass. This is still a local candidate: the
production call has not yet compiled or executed on eight physical TPU cores,
and no response-epoch correctness or speed claim follows from it.

Production packing execution V1 was submitted to private Kaggle on 2026-09-26
from source e71c92261811961307d3f2c13d93f36ad45d6a06, launcher 1f0f0f5.
First status QUEUED. It checks the actual production call on eight sharded TPU
inputs with 32 planes, plus a 35-plane stress case, for mixed/all-live fixtures. No hardware result or
timing has been accepted; do not restart a queued/running version. Protocol:
research/2026-09-26-production-packing-gate.md.

The existing private response-epoch launcher is prepared, not submitted, for
source d5c8a45f02a9a71e05da2f5584c887fbf968bda3. It verifies a clean
pinned checkout, then runs sequential subprocesses: isolated packing compile,
isolated composition compile, then the 11-fixture/33-epoch sharded gate only
if both compiles pass. The coordinator keeps separate logs, return codes,
partial JSON, MLIR and HLO. Three local coordinator tests pass. Launch
only after the current production 32-plane packing gate reaches terminal and
passes correctness; one TPU session at a time. No response acceptance is
implied by preparing the launcher.
The full response probe now rejects shape/dtype/byte-hash mismatches as well
as unequal values on each epoch; three negative validator tests and ten
focused response tests pass. This is local acceptance, not yet physical TPU
execution.

Host final/history and remote-DMA protocol oracles received two fail-closed
repairs after red tests. `reconstruct_history` now validates the source rank
of every entry, including the last/root entry, without reading a previous
layer at depth one. `RemoteDmaRingModel` now tracks completed epochs with compact
intervals and a retirement watermark independent of mutable slot reuse. A free
acknowledged slot may advance past another unfinished slot; duplicate starts,
duplicate epoch publication and stale operations after reuse are rejected. The
21 focused ring
and history tests pass. These are host oracle checks, not physical TPU DMA or
full final publication acceptance.

The compact-width/final-tile mismatch is now explicit for `STATE_LEN=150`:
`BeamStorage` gives 160-byte persistent rows and 256-byte final TPU tiles.
`beam_state_width_bridge.py` supplies Pallas conversion for uint8 state rows
and int32 move tables, clearing all padding beyond the logical state and
response index. An interpreter integration fixture passes a 150/30 compact
parent and generator through final materialization and back to 160-byte wire;
30 related tests passed locally. This is not physical Mosaic compilation,
resident A/B scatter, or the full final request/response transaction. The
current Kaggle production-packing gate does not cover this new bridge.
An independent eight-device physical width-bridge gate is now staged in
`benchmarks/beam_state_width_bridge_execution.py`: eight distinct 150/30
inputs, compact parent and generator conversion, final materialization,
direct Pallas response scatter into aliased 160-byte frontier, exact per-device
wire/frontier/error oracle, source/runtime/device and input/output hashes,
and saved MLIR/HLO. The direct compact scatter clears the four-byte response
index and preserves unselected rows. Thirty related final/bridge tests pass
locally, including the sharded composed interpreter path. It is not yet
submitted because the one allowed Kaggle TPU
session is occupied by production packing; queueing another session would
violate the active-session contract. Physical compilation and execution are
unverified.
Private launcher `kaggle_beam_state_width_bridge` pins source
`4bd9090b6a0ad8e0f83b8166fd1811b9d072673f`; local tests cover rejection
of the wrong checkout and invocation from a clean pinned checkout. The launcher
is prepared, not submitted. This job should follow the production packing and
response-epoch gates when the single Kaggle TPU slot is free.

Full local suite from the pre-width-gate snapshot finished with 1136 passed,
16 skipped and two failures in `test_beam_response_launcher` (29m29s).
Both failures were the obsolete test harness: it expected the old child module
and did not supply the launcher's pinned-checkout readback. The production
launcher was unchanged; the updated two-case test passes locally. A new full
suite on the later snapshot was started separately; its result must be read
from its own JUnit/log, not inferred from the targeted repair.

Single-host final publication now returns one replacement frontier/history
handle only after returned device results are ready and every rank's host
history validates. Functional history staging leaves the previous snapshot
unchanged on late malformed records or common device error. Local validation:
36 publication/history tests plus a separate second-depth failure/retry test
pass. Integration uses actual Pallas materialize, coverage, compact scatter
and history projection in interpreter mode for 120/24 and 150/30 geometry.
This is not physical TPU execution or a distributed commit: the producer must
include all DMA/consumer dependencies and all final errors in its completion
contract, keep candidate storage private, and not donate the old frontier.
The concurrent full local suite finished with 1145 passed, 16 skipped and two
width-bridge test failures. Its loaded tests expected five inputs/two outputs,
but the source was updated during execution to six inputs/four outputs. This
mixed-snapshot run is not accepted as validation of any commit. The current
three width-bridge execution tests pass without another code repair. Future
full validation uses an isolated unchanged checkout. Kaggle production packing
remains QUEUED, not restarted.

S4 ready admission now checks the sticky fatal lane before claiming a new
physical sibling. Force-clean/force-dirty flags do not override fatal; existing
busy flags are preserved for the separate completion path. The new regression
first reproduced four failures (all idle-sibling force combinations); after
the one-predicate repair, 40 ready/commit/collector tests pass locally. This
implements the source event loop's stop-admission rule, not a distributed stop
or full depth drain. Hardware and integrated caller validation remain open.

`beam_s4_service.py` now joins logical-pair ready reservation, physical S4
dedup/histogram commit, sibling control release and S5 completed-job accounting.
Runtime selection stays on device; Python does not read candidate counts.
The job increment consumes the physical commit's returned control (after its
record/histogram DMA waits). A saturated completed-job counter rejects the
claim, preserves resident/histogram state and sets sticky fatal. Seven local
integration tests pass across both siblings, fatal/busy/counter rejection,
empty saturated state, and a second commit that flips histogram generation
before triggering an S5 request. These tests use the actual Pallas primitives
in interpreter mode, not mocked stage outputs. This is a serialized pair
service, not yet the complete depth caller or a physical residency/overlap
claim; existing diagnostic sort/histogram capacity limits still apply.

`beam_s4_s5_service.py` composes a fixed-order round over up to 64 logical
pairs, then unconditionally agrees rank fatal flags. Only this common decision
can skip S5, uniformly; healthy ranks with no local S4 job still enter the S5
request protocol. Committed histogram rows/versions are packed by Pallas,
without host reads of counts or flags. Four tests pass: actual local S4-to-S5
threshold publication, pre-existing fatal in a later pair blocking all local
admission, an eight-rank JAXPR ABI trace, and forced S5 publication without a
new local job. The trace is not physical distributed execution. This defines
an explicit serialized service-round schedule; CUDA parity for that schedule,
full depth orchestration, S5 update-counter bounds and physical residency still
need validation. The separate full-suite run remains pinned to 4cbdf38 and
does not include these newly added service modules.

`beam_runner.py` now exposes an array-backed `StreamRoundState` and one actual
S3 -> local collector -> (multi-rank snapshot RDMA/remote collector) -> S4 -> S5
round. Runtime counts/thresholds/fatal admission remain device-side. Existing
fatal admits zero fresh S3 records while retaining the collective sequence.
The real one-rank path supports interpretation; multi-rank interpretation is
explicitly rejected, while the physical eight-rank path traces successfully.
Seven focused runner/legacy-transport tests pass, including a successful round,
overflow with no partial group admission, three consecutive rounds using the
published threshold and alternating writable siblings, and fatal admission.
The repeat test preserves cross-sibling duplicates until the still-separate
final merge; it does not impose eager A/B dedup or shard top-k.
This is not a complete depth: S1/S2/solved handling, final selection/publication,
scratch transitions and production capacities remain outside this round. It
still has bounded128 S3 inputs, snapshot transport and functional state copies.
No physical eight-TPU execution, residency, overlap or beam speed is claimed.

`beam_candidate_metadata.py` assembles single-slot S2 hashes and supplied
uint32 score keys into S3 meta8 plus payload IDs. Parent-major/move-minor
identities match the read-only CUDA Stream3 restoration formula; parent64
uses explicit low/high carry. Invalid prefix/count or identity overflow
rejects the entire batch through zero admitted count and an error summary.
Solved flags remain outside ordinary candidate pruning. Fourteen local tests
across metadata and immediate S2 pass, including actual S2 output spanning
two candidate tiles at MOVE_COUNT=24/30. This is interpreter evidence, not
TPU compilation, K1/K2 integration, a full depth caller or CUDA execution.

The isolated 944478f full-suite rerun is in progress. Reusing the verification
checkout retained old CRLF bytes despite new LF attributes, so hash tests
still fail there; files are not refreshed while pytest is running. The Git
checkout-filter check and main-checkout focused tests pass. A byte-refreshed
immutable full run remains required before claiming full-suite success.

`beam_stream2_batch.py` now composes immediate/K1/K2 S2 with checked candidate
identity assembly. Immediate child hashes feed S3 metadata; projected solution
hashes and first suffix IDs remain a separate channel. UINT_MAX score keys do
not suppress solved flags. Invalid parent counts are bounded before lookup;
the original count is retained for error diagnosis, and a failed identity
batch admits neither candidates nor solved flags. Consumers must propagate
the returned error into collective fatal agreement, not just skip the batch.
This is a diagnostic composition using the existing static K2 suffix loop,
not a scalable suffix scan, solved collector/global stop integration, or
hardware result. The combined batch/metadata/K2 regression run passes all 17
tests (107.50 seconds); K1/K2 use the TPU interpreter with race detection.
Full-suite validation remains separate and pending.

`beam_solved_service.py` now builds solved records from the checked S2 batch
identities and separate projected hashes/suffix IDs, appends them through the
existing bounded collector, and unconditionally performs common error then
common stop agreement. An actual hit-count bound prevents uint32 attempted
counter wrap before any write; empty saturated counters are allowed. Existing
results survive rejected batches. Storage-capacity overflow retains the source
sticky overflow/attempted-count semantics; already in-flight results can still
append after local stop, while the caller must block new admission.
Fourteen solved-service/collector/request tests pass locally. The eight-rank
JAXPR check establishes only the output ABI, not distributed execution.
The service still uses the diagnostic VMEM collector and must be attached to
the full stream caller with accumulated errors, job admission and DMA drains.
It does not itself establish scalable solved storage or scratch lifetimes.

`beam_candidate_round.py` joins checked S2/K1/K2, solved append/common
error-stop, and the real serialized S3/collector/S4/S5 round using supplied
uint32 score keys. Prior common stop rejects new parents; an already-admitted
batch finishes its accounting. Common solved errors mark resident controls
fatal before S3 admission. All ranks retain the collective schedule even on
empty/rejected input. Multi-rank solved metadata now derives source/owner rank
from `core`, while the true one-rank interpreter path uses rank zero.
Ten candidate-round/solved-service tests pass (197.17 seconds), including two
successive rounds with stop, identity failure preserving old arrays, and an
eight-rank JAXPR ABI trace. This is not physical distributed correctness.
The integrated round is still limited to128 candidates and supplied scores;
final A/B merge, global cap/balance, frontier/history publication, scratch
lifetime and actual inference integration remain separate requirements.

Source audit correction: earlier references here to a final cross-A/B merge
were assumptions, not CUDA behavior. At source b5fcf6b the final path processes
physical prefixes independently; see research/2026-09-27-final-physical-sibling-parity.md.
The architecture now preserves A0,B0,A1,B1 traversal and cross-physical hash
multiplicity for source parity. `beam_final_resident.py` connects frozen
resident buffers to final phase/scan inputs with dirty/busy/fatal/count gates.
Nine local tests pass, including duplicate hashes with distinct parents and
cap-dependent tie traversal. No CUDA execution or physical TPU gate is claimed.

`beam_final_count_exchange.py` reuses the serialized S5 wire transport without
its histogram sum. Each wire pair carries independent less/equal phase counts;
offset d comes from (rank-d) modulo world. A Pallas reorder produces absolute
rank-major counts before final prefixes. Padding is ignored and cleared.
Eleven count-exchange/prefix tests pass, including all eight offset layouts,
high unsigned counts, actual single-rank exchange and eight-rank JAXPR ABI.
Synthetic remote-wire fixtures do not prove physical multi-rank transport.
The caller must still supply one frozen epoch and agree errors separately.

`beam_final_selection.py` now joins resident prefix validation, unconditional
common-error agreement, phase masks/scan, actual count exchange, rank prefixes,
exact cap, dynamic-rank indices and HBM bitonic compaction. Dirty/busy/fatal
prefixes or L>K reject every output record. Five selection/index tests pass
(54.83 seconds): less-before-equal ordering, physical tie order, invalid-state
and impossible-cap rejection, and eight-rank JAXPR ABI. A matching globally
agreed threshold/beam is still an explicit caller precondition; threshold
derivation, destination boundaries and request/response/history publication
are not supplied by this function. No hardware or speed claim follows.

`beam_final_boundaries.py` supplies exact `ceil(rank*K/world)` destination
boundaries and target counts from the agreed keep pair. It uses uint32
restoring division and split16 multiplication, with no float or uint64 JAX
arithmetic. Local intervals exceeding UINT32_MAX or prior selection failure
reject all outputs. Seventeen boundary/balance tests pass (54.21 seconds),
including K above2^32, uneven/empty ranks, world127 at the allowed maximum,
and full uint64 overflow inputs. This is interpreter correctness, not TPU
compile or throughput evidence; caller wiring into materialization remains.

`beam_final_delivery.py` now joins packed capped records, exact boundaries,
request construction and history projection through one destination/local-index
calculation. Source rank, old owner and new return rank remain distinct;
parent64 and original history route are preserved. Prior errors and K=0
cannot revive zero-index padding. Five delivery/plan/history tests pass
(18.21 seconds). The output is a routing plan, not completed delivery: source
request grouping, chunk exchange, responses, target coverage and publication
still must be connected and physically validated.

`beam_final_delivery_exchange.py` groups requests by parent source and history
by new destination, computes separate intervals and combines preparation
errors. Each common epoch executes request exchange followed by history
exchange; request failure gates the latter. The final returned common error
also invalidates request snapshots received before a late history failure.
Three primary tests pass (104.43 seconds):129-record tails, empty epochs,
invalid source blocking both routes and eight-rank ABI tracing. A separate
late-history-error test passes (15.83 seconds). These are local interpreter/
JAXPR results, not physical remote transfers. Caller still owns a common epoch
schedule, materialization/response consumption and final coverage/publication.

`beam_final_response_plan.py` consumes the final paired-delivery error,
compacts received requests, materializes children with per-destination logical
bounds and prepares grouped responses. Both receive and validation errors
suppress all send intervals. The destination capacity vector must cover every
rank; received chunk counts cannot substitute for it. One request epoch can
require up to world-size response chunks, which the caller must schedule
uniformly, including empty/error ranks.
The response-plan/receive/routing run passed21 tests in213.63 seconds; the
additional eight-rank JAXPR interface test passed in12.30 seconds. These are
local interpreter/trace results, not physical TPU proof. The complete suite
at2044dac is still running and excludes this later addition. Response transport,
cross-epoch coverage/history accumulation and final publication remain to be
integrated; production defaults and the BN path are unchanged.

`beam_final_streaming_coverage.py` adds private uint32 target marks across
epochs (4 bytes per allocated target), accepted count and sticky error. Each
sequential grid program DMA-loads one aligned128-mark tile, detects duplicates,
and waits for its write before reuse. This forbids concurrent writers; it is
not an atomic or overlapped implementation. Invalid chunks can leave a private
marked prefix which must be discarded with the failed depth. A final tiled
scan checks exact logical prefix coverage and count agreement without retaining
all response bytes or sorting every target. Transport errors, collective error
agreement and frontier/history publication still require caller integration.
Streaming plus existing coverage tests passed15 cases in103.98 seconds;
a separate same-tile duplicate test with interpreter race detection passed
in14.70 seconds. Physical alias/layout/DMA acceptance and speed remain unproven.
The ongoing full suite at2044dac does not cover this later module.

`beam_final_response_consumer.py` now connects receive status, persistent target
marks, collective error agreement and compact private-frontier scatter. A
duplicate discovered after earlier valid records blocks the entire current
chunk's stores; any marked prefix remains private and the depth stays failed.
Receive errors also poison empty epochs. A second unconditional agreement
retains scatter failures across ranks and future epochs. All ranks must invoke
the same schedule. Old published frontiers are forbidden as this consumer's
input. Consumer/streaming coverage/scatter tests passed21 cases in136.42 seconds,
including the eight-rank JAXPR shape path; physical collectives and aliasing
remain pending. Final mark scan, history consumption and publication are not
yet integrated, and this commit is newer than the running full-suite snapshot.

`beam_final_history_consumer.py` validates live history source/move/validity,
marks targets across epochs and agrees errors before sequential tiled history
stores. Storage is private [tile,5,128]; parent low/high and original route
are preserved. Parent bounds against the previous source frontier remain a
publication obligation. `pallas_history_tiles_to_soa` explicitly copies to the
existing host publication ABI; no zero-copy claim is made.
`beam_final_streaming_agreement.py` checks response and history coverage
independently and agrees their errors plus prior error on every rank. Its flag
is not a substitute for awaiting actual consumers before publication.
Ten history/agreement tests passed in53.22 seconds; the export test passed
separately in29.20 seconds. Physical multi-rank DMA/layout acceptance remains
pending. The full suite at2044dac excludes these newer components.

`beam_final_materialization_round.py` joins paired request/history exchange,
checked history consumption, request materialization, response grouping,
world-size uniform response subepochs and checked frontier consumption.
Local target count is selected on-device from the agreed destination vector.
Every rank must execute the same request epoch schedule; final selection,
global epoch count, final coverage and host publication remain caller-owned.
Three integration tests passed in50.24 seconds: hand-checked states/history,
late history failure preserving the private frontier, and eight-rank JAXPR.
The initial fixture supplied [1,128] counts instead of the declared [world]
vector; correcting its slice to [0,:world] resolved that harness failure.
The old process handle disappeared without a terminal XML; the verified rerun
saved stdout/stderr and JUnit under local_final_materialization_round_retry2.
No physical eight-rank exchange, CUDA replay or beam performance is implied.

The isolated full suite at2044dac completed with1255 passed and16 skipped
in3560.81 seconds. That snapshot predates these streaming-consumer additions;
it is not their full-suite validation.

## 2026-09-27: production packing physical gate passed

V1 source e71c922 completed: production32 and stress35, mixed/all_live,
all eight distinct TPU v5 lite devices exact; shape/dtype/SHA match and
wire/control max_abs=0. JSON, log, MLIR and HLO preserved in
test_results/production_packing_execution_v1. No speed or RDMA claim.
See docs/research/2026-09-27-production-packing-result.md.
Prepared response gate submitted as V5, source d5c8a45, and confirmed QUEUED.
Do not restart it; state-width bridge remains pending its terminal result.

The paired final request/history epoch scheduler now computes one bounded
round count from both channels and performs unconditional rank-wide error
and count agreements. Malformed intervals or a prior error force zero rounds
on every rank. Its eight local interpreter cases pass; multi-rank physical
execution and integration with the final depth caller remain pending.

The private final-materialization epoch loop now uses that uniform scheduler,
invokes the paired delivery round for every common epoch, then agrees on
response and history target coverage. A pre-existing state error joins the
plan error before scheduling; a regression test catches loss of this flag.
The focused local interpreter/scheduler suite passes 11 tests. Publication,
multi-rank TPU execution and end-to-end replay are still separate gates.

The private epoch result now feeds the existing atomic host publication
boundary through `commit_final_epoch_states`: it exports tiled Pallas history,
awaits every returned state, and stages frontier and history as one new depth.
Late error retains the old handle. Focused local tests include the actual
single-rank epoch loop followed by publication. Multi-rank device execution
and cross-implementation replay remain pending.

The frozen final-depth graph now composes resident A/B selection, capped
delivery planning, prepared request/history routes, the uniform epoch loop,
and independent response/history coverage. It returns a private state and
controls to `commit_final_epoch_states`; caller-owned arenas and actual frozen
S4/S5 completion remain preconditions. An eight-rank JAXPR shape trace passes.
This is graph construction, not physical eight-TPU execution or GPU parity.
The single-rank interpreter now also runs that entire path with two tied
physical A/B candidates, materializes their states in A0/B0 order, verifies
both coverage streams, and publishes matching history in one new depth.
The test passes; it is not an eight-rank hardware or CUDA replay.

The immutable full-suite run at source `5758c1c` finished in the separate
verification worktree: 1320 collected, 1304 passed, 16 skipped, zero failures
or errors in 3065.82 seconds. JUnit and stdout/stderr are preserved under
`test_results/local_isolated_5758c1c.*`. This covers the final depth code
through that SHA, but predates the later physical-gate benchmark and launcher.

Response epoch V5 ended ERROR on eight TPU v5 lite devices. Isolated packing
and composition compiled, and all three empty epochs were exact. The first
nonempty `self` epoch 0 had exact controls but wrong response bytes on every
rank; later fixtures were not run. Complete output, logs and HLO/MLIR are
preserved in `test_results/beam_response_epoch_v5/`. The approximate byte
mismatch fraction does not identify the culprit. A local 129-shuffled-record
interpreter regression passes, so the next run instruments physical
preparation, packet and output boundaries without changing production code.
See `docs/research/2026-09-27-response-epoch-v5-failure.md`. No response
correctness or beam-throughput claim follows from this failed gate.

Response epoch V6 also ended ERROR on eight TPU v5 lite devices at source
`415ae3524aad20f8f82c7b4247be608af2681234`. The first nonempty `self`
epoch has exact controls but wrong bytes. Grouped live words already differ
before exchange; the mismatch is concentrated at byte columns 2 mod 4.
The original interval diagnostic was a false positive from its oracle and
has a local red/green regression. Complete physical artifacts are preserved
under `test_results/beam_response_epoch_v6/`; see
`docs/research/2026-09-28-response-epoch-v6-failure.md`. The first defective
primitive remains unproven; an isolated physical adapter/grouping gate is
next. No full-response or throughput claim is warranted.

## Bulk candidate capacity plumbing (2026-11-18)

`make_candidate_round_call` exposes separate `produce` and `consume` callables
and accepts a static power-of-two `candidate_capacity`. Smaller S2 batches are
padded with neutral metadata, payload, solved flags and identity tails. The
candidate and optional aggregate-receive capacities now flow through the
serialized Stream3 round. The physical producer ring is not attached.

The active donor at
[`04d99cba`](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/04d99cba55a4d65dea2d3785da12d5dc2c8c0d74)
uses `required = stream3_batch_candidates + stream5_recv_slot_capacity` before
S3. On capacity pressure it enters the request MAX as level 2; with two A/B
buffers, it drains S4 before and after the exact threshold update, then checks
the same reservation again. After S3, local candidates use one collector
invocation; the full received aggregate uses a separate single invocation.
These are the semantics the TPU path now follows at the collector boundary.

The TPU production composition no longer combines local candidates and peer
snapshots into one A/B selection. It collects local survivors first, exchanges
the full per-peer slots, restores ascending sender-rank order, and makes one
aggregate remote preflight/scatter. `receive_capacity` separately limits the
sum over incoming peers; use `30,720` to match the donor's default 2x receive
slot when the padded per-source shape is 16,384. `pallas_stream3_wire_slots`
keeps count controls at `[epochs,128]` for payload capacities through 16,384.
The new `pallas_stream3_has_writable_buffer` computes the donor-style
all-shard capacity predicate but does not reserve space or connect to the
request/update scheduler yet.

The donor's regular threshold update uses the conservative A/B union
`max(CDF_A,CDF_B)` per logical shard; summing physical bank histograms can
double-count hashes shared by A and B. The TPU S5 periodic path now builds the
same conservative lower-bound histogram from active committed A/B histogram
versions before the rank all-gather. The exact clean-bank union histogram is
also implemented as a bounded primitive: it compacts each A/B clean prefix,
sorts by Hash128 then score, retains the minimum-score record once per hash,
and bins those survivors. It requires `2 * bank_capacity <= 16,384` and has not
yet been wired to request level 2. The two pressure drains, pre-S3 collective,
and retry are not integrated.

Addressed tests: the first corrected remote-group ABI, total receive bound,
large wire count ABI, and donor receive-capacity cases failed before the fixes.
The combined collector/exchange/Stream3/histogram/threshold suite passes 61
tests in 52.85 s. It includes byte-level wire interpretation at capacities
128, 256 and 16,384; JAXPR shapes for the wire and RDMA exchange through
capacity 16,384; whole-remote-group sibling/overflow checks; the writable-
capacity predicate; conservative max-CDF counting across active A/B banks;
exact cross-bank Hash128 dedup with min-score selection; and exact histogram
rejection when clean counts exceed capacity. No physical TPU lowering,
multi-rank RDMA run, request-2 pressure update, resident outer-ring, full-depth
replay, or CUDA parity was run. Pyreadline may still emit its ignored Windows
teardown warning on separate pytest processes.

Next: integrate pre-S3 collective request level 2, exact A/B threshold
recomputation with the two S4 drains, and capacity retry. Then run one large
overflow/recovery series on the existing v5e-4 before claiming the ring path.

## Stream3 pressure admission follow-up (2026-11-19)

The current donor branch was rechecked at
`686ba9169976f14afc1659dacab6ae7c99b840df`, 24 commits ahead of the earlier
TPU audit pin `6e1c2d422e0cd1ea9e5b9769c7e8e2616d4f18ad`. The GitHub compare
lists no changes to `cuda/dispatcher.cu`, either CUDA Stream1 implementation,
or `src/config.cpp`; the new commits concern CNOT/Rust session work and docs.
Its CUDA dispatcher is unchanged from the earlier pressure-schedule pin
`04d99cba55a4d65dea2d3785da12d5dc2c8c0d74`; later changes do not affect the
Stream3/4/5 pressure flow. The TPU preflight now has common request levels
0/1/2 before S3. Request 1 performs the conservative A/B CDF-union threshold
update when the configured S5 period is due. Request 2 drains dirty buffers,
computes the exact Hash128 union threshold, publishes it, drains both siblings
under the new threshold, resets completed-job accounting, rechecks the full
local-plus-incoming reservation and either reserves a sibling or returns a
common sticky fatal. `beam_runner` passes its configured period into preflight.

Local evidence on this source: `compileall` and `git diff --check` pass;
`test_beam_stream3_admission.py` passes 6 tests (241.99 s), including periodic
request 1, exact pressure success, and fail-closed pressure overflow;
`test_beam_stream_round_physical_gate.py` passes its large-fixture/routing
check (1 test, 5.72 s); the ordinary integrated S3/collector/S4/S5 round also
passes after period plumbing (1 test, 116.76 s). The isolated periodic
request-1 test also passed before the full file run (1 test, 79.82 s). The
physical v5e-4 compile and execution
gate has been prepared but not run. It covers a 8,192-entry A/B bank, 2,048
local candidates plus 6,144 aggregate receives, the full serialized local and
remote collector round, equality with a pre-reserved control, and sticky
overflow. This does not validate a full beam search, resident ring, eight-chip
execution, CUDA parity, or throughput.

The TPU Builders award email dated 2026-11-16 confirms $1,000 credit applied
for 365 days and says a pool of Flex-start TPUs was reserved for builders. Its
guide says Flex-start shares zone capacity and can guarantee up to seven days
after provisioning; Spot draws on the same pool but can be preempted without
notice. The guide also notes v5e backend quota/stockout issues. The prior
queued resource `tpu-s2ready3-20261117-01` is SUSPENDED and cannot be resumed;
the fresh 2026-11-19 inventory found no live TPU VM. The read-only queue
inventory this turn again returned only that SUSPENDED resource. Google
previously rejected a new v5e-4 QR with HTTP 429 because the zone's four-chip
quota is fully consumed by it. Current Google Flex-start docs list v5e only
in `us-west4-a`, with a maximum seven-day run; current v5e pricing there is
$0.60/chip-hour, or $2.40/hour for four chips before any non-TPU charges
([Flex-start docs](https://docs.cloud.google.com/tpu/docs/request-using-flex-start),
[pricing](https://cloud.google.com/tpu/pricing)). No replacement resource was
created. Deleting the old QR to free quota remains pending explicit user
approval; local source bundling is ready. Do not create one replacement
resource per test.

### Stream1 score-key handoff — local regression passed, 2026-11-19

`beam_score.pallas_score_keys` accepts parent-major floating Stream1 outputs,
including BF16, casts to float32, clamps to `[0,300]`, multiplies by 1024, and
uses nearest-even rounding as in the current CUDA `rintf` conversion. It emits
a padded uint32 score tensor which S2 metadata packs into candidate records;
it does not introduce an additional float-Q tensor or host transfer.
`beam_candidate_round.produce` now accepts either these float matrices or the
existing uint32 replay keys. Padded candidates use `SCORE_MAX_KEY`. Live
nonfinite scores fail closed: the batch count is zero, the common fatal summary
propagates through `consume`, and A/B collector state remains unchanged.

Local evidence: the new helper tests pass (3 tests, 3.69 s), the integrated
float-to-S2/fatal-no-write regression passes (1 test, 118.47 s), and the uint32
replay padding regression passes (1 test, 3.88 s). `compileall` and
`git diff --check` pass. These use Pallas interpretation only. A full selected
model/depth caller, real TPU lowering, numerical parity on v5e, and end-to-end
beam replay remain open.

### Donor-style completed candidate ring — local path integrated, 2026-11-19

`beam_candidate_ring` now derives a fixed S3 validity mask from one lane-0
parent count per slot and checks each S2-reported child count against
`parents * MOVE_COUNT`. Inactive slot tails never take part in thresholding or
global Hash128 dedup. Invalid lane controls, oversized parent counts, geometry
overflow, S2 count mismatch, and payload-ID wrap fail closed before A/B
admission. `produce_scored_ring` invokes the supplied compiled Stream1 scorer
for each slot; `produce_slot` runs S2; `produce_ring` assigns the donor-style
slot payload offset and assembles one full ring input; `consume_outer_ring`
submits that input and mask through one existing candidate round while the
outer-ring pool retains its JAX arrays. The same validity mask gates solved
flags. Candidate payload IDs and solved metadata stay aligned to original
slot positions.

Local evidence: the pool-backed completed-ring consumer passes under Pallas
interpretation (1 test, 129.55 s); the real tiny Pallas Stream1 -> S2 -> ring
test matches reference-derived score keys (1 test, 8.00 s); ring
validity/assembly and outer ring lifetime tests pass (12 tests, 33.86 s), and
per-slot producer tests pass (2 tests, 9.41 s). The legacy single-slot
producer/consumer regressions pass (2 tests, 236.83 s). The combined
collector/exchange/Stream3/S4 regression remains 4 passed, 3 skipped (27.53 s).
These are Pallas interpreter/local control-plane results; they do not
establish physical TPU compilation/execution, stable buffer identity, full
model/depth behavior, or throughput. No cloud TPU was created or used for this
local continuation.

`CandidateOuterRingPool` now holds `RING_COUNT` independent logical owners in
the donor states. A completed ring stays referenced while its consumer's
updated state/jobs are pending; `jax.Array.is_ready()` gates reuse without
blocking the submitter or reading candidate values. JAX allocates the backing
arrays, so this establishes the lifetime protocol but not stable physical
allocation reuse or concurrent TPU streams.

The remaining local integration work is a repeated multi-depth loop with
selected-model and checkpoint wiring, plus solved-record extraction/replay.
Physical Flex-start v5e-4 validation remains blocked until the user approves
deleting the suspended queued resource to free quota; no TPU instance is
running.

### Rank-local frontier ring input — local integration, 2026-11-19

`gather_frontier_ring` uses a device-side dynamic slice of one rank's padded
frontier to create the fixed parent slots for a ring. Published parent counts
form independent slot prefixes; each slot keeps its local parent base, and the
payload base advances by the logical candidate capacity of one ring. Invalid
frontier counts, ring indices, or uint32 payload ranges zero all slot counts
and return a common producer error before S2/S3 admission. No candidate data
is read on the host. `produce_frontier_ring` composes that gather with the
compiled per-slot Stream1 scorer, S2, and completed-ring assembly.

Local evidence: the new gather tests pass (2 tests, 3.63 s); the producer
adapter's partial-slot/payload-base test passes (1 test, 7.00 s). The existing
pool-backed integration test now starts from a rank-local frontier of 129
parents, gathers a full first ring plus a one-parent second-ring tail, runs tiny
Pallas S1 -> S2 -> two completed rings -> S3/S4/S5 through a one-slot pool,
waits before reusing that slot, and passes (1 test, 255.22 s). These remain local
Pallas interpreter results. Multi-ring scheduling and final flush are recorded
in their follow-up sections below. A separate single-host atomic frontier/
history publication boundary exists; its one-depth composition is recorded
below. Physical v5e compilation, full search replay, and CUDA parity remain
open.

The scorer rounding was checked against the latest branch: production CUDA
MLP and Transformer paths use `rintf` after clamping and scaling. TPU's
nearest-even score-key conversion matches that runtime path. The separate host
helper `q_to_score_key` uses `std::lround`, so it is not the runtime oracle for
half-integer ties.

### Exact final A/B threshold flush — local path integrated, 2026-11-19

`make_stream_round_call.flush_final_threshold` enters the existing coordinated
request-2 path unconditionally, drains dirty work from both physical siblings,
computes the exact Hash128 union histogram, publishes the global beam threshold,
and drains both siblings under that threshold. It requests zero candidate
capacity and skips the post-flush S3 reservation, leaving a quiescent resident
prefix for final selection. The caller must first wait for all submitted ring
producers and S3 consumers. `make_final_depth_call.from_stream_round` performs
this flush, captures the published threshold, merges any flush error, and then
runs frozen selection and both materialization streams.

Local evidence: the exact A/B fixture publishes threshold 0, retains exactly
the 200 beam-eligible records in A, empties B, and leaves the pair unreserved
(1 test, 77.82 s). The final-depth entrypoint contract test passes (1 test,
1.53 s). Both use Pallas interpretation. The combined request-2/ordinary-
stream/final-materialization run passed 14 tests; one existing fatal-admission
test double initially rejected its `valid_mask` keyword, then passed after the
double was corrected (isolated rerun 1 test, 80.20 s). These tests use Pallas
interpretation; no physical TPU compilation or execution has been performed.

### Common multi-ring depth schedule — rank-sharded local trace, 2026-11-19

The earlier `run_frontier_depth` host method was only a single-rank local
path, despite accepting a multi-rank-shaped count tuple. It now rejects
multi-rank use. `beam_frontier_scheduler.make_sharded_frontier_calls` wraps
the existing local frontier producer and collective consumer in `shard_map`.
Each rank selects its count from the replicated published count vector using
`axis_index('core')`. The wrapper removes the local size-one mapped axis before
calling local kernels and restores it on rank-sharded ring/state/job outputs.
`run_sharded_frontier_depth` derives the common epoch count from host-published
counts, submits rank-local producer calls and sequential stateful consumers,
and retains the global ring arrays until all consumer leaves are ready. No
candidate values return to the host. This specifies a valid sharded call
boundary but does not establish TPU compilation, RDMA completion, or overlap.

Local evidence: on four logical CPU devices, the mocked ring scheduler handles
published counts `(257,129,0,255)` over three common epochs and returns the
per-rank count through the mapped output. A separate `jax.eval_shape` test
traces the real candidate-round producer and consumer through four-device
`shard_map`; both scheduler-file tests pass. The trace has output shapes `words=(4,8,128)`,
`count=(4,1)`, state A `(4,1,8,256)`, and jobs `(4,1,2,128)`. The prior
two-ring tiny Pallas S1/S2 -> S3/S4/S5 integration remains a one-rank
interpretation run (1 test, 255.22 s). These checks do not execute TPU kernels
or the multi-rank remote exchange.

The v5e-4 physical gate's preflight and Stream3 wrappers now also strip the
mapped rank axis before local calls and restore it in outputs. Its jobs output
spec now carries the additional rank dimension. This structural correction has
not yet been compiled on TPU.

`make_sharded_final_depth_call` now wraps the existing forced request-2 flush,
frozen selection, final request/history exchange, and materialization in the
same rank-leading `shard_map` ABI. Its `publish` adapter splits only the final
rank-local result views and passes them to `commit_final_epoch_states`, which
waits declared outputs and atomically stages frontier plus host history.
`tests/test_beam_sharded_final_depth.py` traces these shapes on four logical CPU
devices (1 passed, 7.61 s). It does not execute TPU Pallas kernels or remote DMA.

### Latest MultiGPUBeamSearch donor audit — current pin 9ccbe37, 2026-11-19

The donor advanced six commits past `686ba9169976f14afc1659dacab6ae7c99b840df`.
The compare shows those commits touch Rust session identity/lifetime code,
its Python integration and tests, the Rust test workflow, and restored
architecture documentation. They do not touch CUDA dispatcher, Stream1–5,
configuration, or final-materialization source. The donor contract is now
pinned to `9ccbe373739e995de8620678ec8dd10c5adcc6fb`; the previous pin remains
the last audited CUDA pipeline source pin.

The restored donor architecture documents the dispatcher outside CUDA Graph as
an event-driven host loop. It advances a small frontier cursor/count, launches
bounded ring jobs, and checks CUDA-event readiness. Candidate/frontier arrays
stay device-resident in the hot path; solved metadata is copied on early stop,
and history has a separate per-depth host transfer. The TPU sharded scheduler
uses the same host-control boundary: published rank counts choose a common
number of ring epochs, while candidate bytes, scores, hashes, A/B state, and
frontier arrays remain JAX device values. This does not establish physical TPU
overlap or CUDA parity.

The single-host `commit_final_publication` boundary and
`commit_final_epoch_states` adapter already validate and stage one frontier and
history depth together after waiting for their declared result arrays. They
are exercised with local Pallas outputs. The remaining local integration gap
was a host depth driver that composes this publication adapter with the
rank-sharded candidate scheduler and performs correct per-depth scratch reset.
That one-depth driver and a bounded repeated-depth loop are now present in
`beam_depth_driver.py`; selected-model/checkpoint loading, physical v5e
compilation, multi-rank RDMA execution, puzzle-specific suffix decoding/replay,
and measured overlap remain open. No TPU instance was created or resumed.

### Donor stop/fatal scheduling — local control path, 2026-11-19

`run_sharded_frontier_depth` now checks only asynchronous lane-zero `error` and
`stop` outputs before submitting another ring. It leaves unresolved controls
pending so independent producer work can continue while ring slots are free;
when a ring slot wraps, the existing completion wait bounds the number of
already launched rings. Once a ready solved/fatal flag is observed, it stops
new S1/S2 submissions and drains every consumer already in flight. No frontier,
score, hash, payload, or candidate record is transferred for this decision.

On four logical CPU devices, the new stop-control regression stops after the
first completed ring and drains its consumer; the existing three-epoch mocked
rank-count scheduling regression still passes (2 tests, 2.94 s). This checks
host scheduling and array readiness only, not TPU event timing, overlap, RDMA,
or physical solved/fatal propagation.

### Single-depth orchestration and per-depth reset — local host driver, 2026-11-19

`beam_depth_driver.run_sharded_beam_depth` composes the rank-sharded ring
scheduler, exact final request-2 flush and frozen materialization, and the
single-host atomic frontier/history publication boundary. It resets A/B bank
contents to the neutral score sentinel, clears collector/histogram/threshold
state and private final-materialization outputs, and preserves the solved
arena, solved control, and run-level error/stop flags. It assembles the
rank-leading frontier from rank-local device shards without stacking candidate
bytes through host memory. After ring consumers drain, it reads only lane-zero
error/stop controls.

The combined targeted suite passes (24 passed, 20.71 s), covering host reset
boundaries, stop bypass, final publication handoff, bounded-depth loop control,
solved metadata extraction/overflow, one-based solution depth, history prefix
reconstruction, scheduler behavior, and final ABI tracing. The orchestration
test mocks the scheduler and final call; it does not execute candidate rings or
final Pallas/RDMA. Selected-model/checkpoint loading remains open. K2 suffix
decoding and puzzle replay now have separate local source coverage in
`beam_suffix_table.py`, `beam_depth_driver.py`, and `beam_solution.py`; the
At that stage, the v5e-4 request was still provisioning. The later physical
outer-ring results are recorded below.

### Physical v5e-4 outer-ring and request-2 gate — 2026-11-19

The existing TPU Builders four-chip node `t1v-n-4d43176e-w-0` was reused; no
replacement VM was created. The public MultiGPUBeamSearch `main` head at run
time was `557ab98a95887304142a1387a21cf03d4ef7c013`, 68 commits ahead of the
previous ledger pin `9ccbe373739e995de8620678ec8dd10c5adcc6fb`. The interval
updates Rust/Python inference selection, candidate preparation and caching,
resident-session identity/persistence, CNOT failure diagnostics, and related
docs/tests. It does not change the CUDA dispatcher, Stream1–5 kernels, or
scorer kernels. The synthetic physical gate exercises none of the newer
model-backed Rust/Python inference boundary.

Retry 15 compiled and ran the sharded producer and consumer on four physical
TPU v5 lite devices. It completed all 19 ring epochs, recycled the four-entry
pool, and observed pending consumer work before waiting to reuse ring 0. All
pool entries were Free after drain. The device-side threshold update published
69 on every rank, with exactly one S5 threshold update per rank. There were no
error, stop, or fatal flags. The final A/B banks matched the independent NumPy
Hash128/score/owner oracle exactly: 2,070 globally unique records, distributed
as 540, 488, 495, and 547 across owners 0–3.

The synthetic frontier contained 288,120 live candidates across ranks and
311,296 padded candidate positions were scanned. The CPU owner-routing oracle
measured at most 2,914 incoming records in either pre-pressure ring, below the
3,072 receive reserve. The configured local candidate bound was 4,096; the
combined pre-S3 reserve was 7,168 in each 8,192-entry bank. Producer CPU
oracles matched both a full ring (3,840 live / 3,810 unique per rank) and the
partial final ring (2,910 live / 2,880 unique per rank), including 30
cross-slot duplicate hashes per rank.

This gate intentionally used two 64-parent slots per ring. It validates the
fixed two-slot assembly, one global S3 consumer per ring, request-2 exact A/B
refresh, bounded incoming reserve, and outer-ring reuse. The current donor
defaults to one 256-parent slot (`STREAM3_BATCH_CANDIDATES = 256 *
MOVE_COUNT`); with 30 moves its 7,680 candidate positions pad to 8,192. A
two-slot configuration at 256 parents would pad to 16,384. At this point the
TPU exact A/B path was still capped at an 8,192-entry bank, so neither
256-parent geometry could reserve incoming space. The donor-default capacity
and model-backed whole-search/replay gates remained open. The measured 0.205 s is a
synthetic fixed-scorer ring run, not a search throughput claim; consumer
compile took 48.88 s. No overlap claim is made.

Retry 14 reached all 19 consumers with healthy terminal controls, then stopped
at the CPU fixture comparison because its expected empty first-error sentinel
was zero instead of `0xffffffff`. Retry 15 corrected that oracle field and
passed all comparisons. Both reports are preserved.

Evidence is local under `.tmp/flexstart-physical-gate/v12-outer-ring/`:

- Retry 15 source archive SHA-256:
  `9bebb9909d2865a75ed374fb946d78dcb1b6edfb38823401092391200379483f`.
- Retry 15 report SHA-256:
  `a59fc1d0fe16ebc2ec01eaba47d5c3310671bfaaf9b96ebed0749c2b909b02ea`.
- Producer HLO SHA-256:
  `5650a2219c57281e9fa5101ff5cb0508c5f3f647cacbaad1928469ad71cdcb5e`.
- Consumer HLO SHA-256:
  `c0bec8ade380106a5a99d1335681c8b084663ea74973b66c992fde98dc6d0491`.
- Retry 14's failed-after-oracle report SHA-256:
  `2f1eb152f41f8899fa3e8d9398e154e63fdc74fcfe98599b8d6afe59c53eebed`.

### Retry 17 — pressure-triggered request-2 after both A/B banks fill

Retry 17 strengthens the earlier physical gate. The same four-chip v5e-4 node
ran the two-slot producer and one completed-ring consumer for 19 epochs. The
four-entry outer ring wrapped while a consumer was pending; reuse waited until
the prior consumer left `Stream3Running`, and every entry was `Free` after
drain. No VM was created or replaced.

The beam was raised to 3,811 so the first ring's 3,810 globally unique records
did not trigger pressure. The per-epoch control snapshots show A occupied and
B empty after ring 0, then both A and B occupied on all four ranks after ring
1. Capacity pressure triggered exact request-2 on ring 2, before the periodic
S5 interval of 100. The resulting threshold was 128 on every rank; the update
counter advanced exactly once, with no errors, stops, or fatal flags. The
post-update A/B contents matched the independent CPU oracle exactly: 3,840
global unique records, with 975, 929, 949, and 987 records on ranks 0–3.

The gate scanned 288,120 live and 311,296 padded candidate positions. Its
bounded reservation was 4,096 local candidate slots plus 3,072 incoming slots
inside an 8,192-entry bank. The independent routing oracle found at most 2,914
incoming records per rank in either of the two pre-pressure rings. Producer
oracles matched payloads, validity masks, packed words, S2 uniqueness, and 30
cross-slot duplicate hashes per rank for both a full ring and the partial final
ring. The physical device run took 0.206 s after a 49.05 s consumer compile;
this is a synthetic fixed-scorer gate, not model throughput evidence.

At retry 17, the tested geometry was two 64-parent slots per ring; the donor's
256-parent slot was still untested. The donor config defaults to one such slot,
which pads to 8,192 candidates for 30 moves; two slots would pad to 16,384.
At that time the exact A/B bank cap was 8,192, so default-slot admission was
still open. Model/checkpoint integration, full search and replay, eight-rank
validation, CUDA parity, and physical overlap measurement also remained open.

Retry 17 evidence is preserved under
`.tmp/flexstart-physical-gate/v12-outer-ring/`:

- Source archive SHA-256:
  `ef454f6e59d123bb13d4982c065007db8743568f727d24b9af1986bb185c4812`.
- Gate report SHA-256:
  `80c0c058a1b89d5fedccc894cafe80c8e81f5bbd9e478923b2b3729a408916c6`.
- Producer HLO SHA-256:
  `2b6c117e2e06b93ed9742acf2357e90cab7505e5b113fe0407fe06eaa7e8c3b0`.
- Consumer HLO SHA-256:
  `b6984897c2e4fb700f5b7fdaa5ab30ea0b3c3eef4cc1931f72c9b992d7b01837`.

### Donor-default slot and four-rank reservation — physical gate, 2026-11-19

The current public donor `main` was rechecked at
`557ab98a95887304142a1387a21cf03d4ef7c013`. `src/config.hpp` defaults to
`B_MICRO=256`, `STREAM3_BATCH_CANDIDATES=256*MOVE_COUNT`, and `RING_COUNT=4`;
`src/config.cpp::derive_config` therefore selects one default slot. The same
header sets `shard_count=64`; retry 6 below exercises all 64 logical local A/B
shards per TPU rank.

The new gate ran on the same existing four-chip v5e-4 VM. It used one fixed
256-parent slot per ring, 30 moves, 20 ring epochs, and a final partial slot
with 33 parents. Its synthetic frontier supplied 587,640 live candidates and
scanned 655,360 padded positions. With an 8,192-entry candidate buffer, the
four-rank worst-case pre-S3 reservation is 8,192 local plus 3*8,192 incoming
records = 32,768. The gate configured that full bound in each A/B bank and the
real score range of 307,201 histogram bins. Its independent CPU owner oracle
measured at most 5,804 incoming records in the first two rings, below the
24,576 receive reserve.

After ring 0, A was occupied and B empty on each rank. After ring 1, both banks
were occupied. Capacity-driven exact request-2 fired at ring epoch 2, before
the periodic interval of 100, and published threshold 34 on every rank. The
post-refresh A/B contents matched the independent CPU oracle exactly: 1,020
globally unique records distributed as 262, 253, 241, and 264 across ranks
0–3. All four ranks had zero errors and stops, and the threshold update count
was one. At outer-ring wrap, the consumer was pending before reuse; the pool
drained to four `Free` entries.

The physical run completed in 0.423 s. Producer compile took 0.467 s; consumer
compile took 579.367 s and emitted 23,739,571 bytes of HLO. Runtime is from a
synthetic fixed scorer and is not search-throughput evidence. The gate used one
logical local A/B shard per TPU rank, not the donor's 64-shard default. It does
not accept model loading, full search/replay, the full 64-shard state, eight
ranks, CUDA parity, or producer/consumer overlap.

Retries 1 and 2 preserved the expected early shape failures: retry 1 hit the
8,192 exact-bank limit; retry 2 hit the 16,384 S4 histogram limit. Both stopped
before bank mutation. Retry 3 raised those bounds and passed the donor-default
slot gate with one logical local A/B shard per rank. Evidence is under
`.tmp/flexstart-physical-gate/default-geometry/`:

- Retry 3 source archive SHA-256:
  `b3e19c64a978370d6c0609d7a805630a531197f4cd2aa681e9866b1752cc44fa`.
- Retry 3 report SHA-256:
  `50bc412758e99fe3367d60c9d86ab018503f0e8a5b5a684b7bd507de2e5ee08b`.
- Producer HLO SHA-256:
  `c510cb7497a306381e4f8c98ddf3021f717ba1ad42dfc84fc649d1caea534c77`.
- Consumer HLO SHA-256:
  `ec967426036a72951f78a1d2698982a34c80429371836b47ff2ae00d36439a24`.

#### Full 64-shard state — retries 5 and 6

Retries 5 and 6 used the donor's 64 logical local A/B shards per rank on the
same four-chip v5e-4 node. Retry 5 completed all 20 consumers with no errors,
but the gate rejected its threshold-update schedule: it configured periodic
S5 at 100 completed S4 jobs while one stream service can complete up to 64
shard jobs. The periodic S5 refresh therefore ran at ring epoch 1; the actual
capacity request-2 refresh still ran at ring epoch 2. This was a gate setup
error, not an admission or threshold mismatch.

Retry 6 raises the periodic limit above the test's maximum possible ordinary
S4 jobs (`20 * 64 = 1,280`; limit 1,281) and records the per-rank completed-job
counter at each ring. It passed with exactly one threshold update at ring epoch 2,
threshold 34 on all ranks, zero errors/stops, and exact final bank contents:
1,020 unique records distributed as 262, 253, 241, and 264 across ranks 0–3.
The independent producer oracle matched the full first ring and partial final
ring, including 30 duplicate hashes per rank. The CPU owner-routing oracle
found at most 5,804 incoming records in the first two rings, below the 24,576
reserve. The outer ring wrapped while a consumer was pending and drained to four
`Free` entries.

The run used 587,640 live candidates across ranks, scanned 655,360 padded
candidate positions, and completed the 20-ring device run in 4.099 s. Producer
compile took 0.467 s; consumer compile took 727.392 s and emitted 239,277,822
bytes of HLO. The fixed synthetic scorer is not model-backed search or a
throughput benchmark; no CUDA parity or physical overlap is claimed.

Evidence is under `.tmp/flexstart-physical-gate/default-geometry-64shard/`:

- Retry 5 source archive SHA-256:
  `636877d0f98dcda67007f6e1ef86c46bddfe41683e40cb318a042601be04534b`.
- Retry 5 failed-attribution report SHA-256:
  `a9d1de8e7d53f5fe3403e9e0efc95afbab8a9f45552d5ed518bc8e2d5a405e7e`.
- Retry 6 source archive SHA-256:
  `67b2fa231616fb6728acf63c8d7884311eedc86c07d3164f7687a5cdfe7b390e`.
- Retry 6 report SHA-256:
  `7c6bd862040930a9d3100799876715418fd05e69c4f66e76f5baab1e3e15dadf`.
- Retry 6 producer HLO SHA-256:
  `d17a2fe7fd8070deb6653ce18fcb438ee7af327445b502bcf3741d209d1237dd`.
- Retry 6 consumer HLO SHA-256:
  `68b80019370e59f34fe0a4d096e63bad54bb84c9911c2a1539fe31d9d1bffeaf`.

### External Artgor scorer and donor S3 integration — physical v5e-4, 2026-11-20

Two larger gates ran on the same four-chip `v5litepod-4` TPU VM with JAX and
JAXLIB 0.10.2 and libtpu 0.0.42.1. The first used the full Artgor tensor
contract `(150,150,24,1024,1024,10,30)`, the two-dispatch exact scorer, a
rank-sharded gather of 1,024 parents, and the donor S2 ring producer. It
completed all 20 ring epochs (19 full slots and a final 33-parent slot),
covering 587,640 live candidates and 655,360 padded candidate positions. All
20 candidate-ring results matched the independent CPU byte/hash oracle. On the
partial ring each rank produced 990 live candidates, 960 unique hashes, and
30 duplicate hashes. The scorer returned BF16 `[1024,30]` zeros on each call;
the first compile-plus-call took 1.912 s and the measured producer calls
totaled 2.003 s.

This is a scorer-shape and call-boundary gate, not trained-model evidence. The
weights were all zero with unit LayerNorm scales, and the donor's 128-byte
synthetic state fixture was padded with 22 zero bytes to the 150-byte Artgor
input. It establishes exact execution and the S2 output oracle for the full
tensor shape, not score quality, actual checkpoint compatibility, S3, or
search throughput. The report is
`.tmp/flexstart-physical-gate/v13-artgor-external/beam_artgor_external_scorer_physical_gate.json`
(SHA-256
`0321deba96d875925959618b03b59ee03376284d3af72bc0d1dcf48e14106e57f`); its
source bundle manifest SHA-256 is
`437fcc573e0e6f4f57d05362726930bbcc37dc716bb871a7ec420316756e9165`.

The second gate composed the external `score_ring` callback with gather, S2,
the donor-default outer ring, S3, the 64 logical local A/B shards per rank,
request-2, and the final-bank oracle. It ran 20 rings across four TPU ranks,
with one 256-parent slot per ring, the final 33-parent slot, 587,640 live
candidates, and 655,360 padded positions. The synthetic external score
callback returned the same deterministic parent-ID scores used by the donor
gate's independent CPU oracle. Producer/hash/owner results and the final banks
matched exactly. Capacity request-2 fired at ring 2 and published threshold 34
on all ranks. The exact final bank contained 1,020 unique records, distributed
262/253/241/264 across ranks 0–3; every rank reported zero errors and stops.
The outer-ring pool drained to four `Free` slots. The full consumer compiled
in 664.161 s, generated a 238,190,633-byte HLO, and the 20-ring device run took
5.194 s. The report records the HLO SHA-256 as
`d3c21837790d488f38946e4c152f3b6cfc46f057e8d65e0e3da699cbc4d4f5bc`; the raw
HLO was not archived locally. No consumer was still pending at ring wrap in
this run, so it supplies no overlap evidence.

This composition gate verifies the external scorer ABI and downstream S3
behavior, but its scorer is a deterministic fixture rather than Artgor model
output. It therefore does not establish model-backed threshold quality, full
search/replay, CUDA parity, eight-rank behavior, or producer/consumer overlap.
The report is
`.tmp/flexstart-physical-gate/v13-external-s3/beam_candidate_outer_ring_physical_gate.json`
(SHA-256
`334ab951ff16fc68421d2903245f791abcad0585a822ceddccb59dff352a3447`); its
source bundle manifest SHA-256 is
`5cf37e8d1a8c64a3bb2334efa9599a0fe9655f46302db93a92a9bdf88275ff55`.

### Full-depth finalization attempt and next Flex-start slot — 2026-11-20

The first physical one-depth gate exercised the external scorer through
request-2, top-1000 selection, materialization, and atomic frontier/history
publication on the four-device v5e-4. It compiled and ran the candidate ring,
then passed the final phase mask, tiled XLA scan, rank prefix, capped indices,
and grouped compaction lowering. It failed while lowering
`beam_final_streaming_coverage.pallas_mark_final_targets`: a scalar status
store to TPU VMEM raised `ValueError: Cannot store scalars to VMEM`. The gate
did not reach publication and `exact` is false. This is not a full-depth
acceptance result.

The report is
`.tmp/flexstart-physical-gate/v13-one-depth-index-compact-fail/beam_one_depth_external_scorer_physical_gate.json`
(SHA-256
`5e76668cd2fd86d8a772a05bdf44258e3a31efee157f97c4b5c5fecbf5943764`); its
source bundle SHA-256 is
`8a1a48533507aef72b023fa4f8eedc2b092439cd25723476212f94d085906e4e`.
All three scalar status writes are now expressed as 128-lane Pallas writes
with the payload in lane zero. The targeted local coverage tests pass (9/9).
The updated source manifest SHA-256 is
`b594209b8d4bb03960781a89251e0e23b04316124a300b1de160982dbd7efe25`; this
vector-store fix still needs a physical rerun.

The TPU Builders award email dated 2026-11-16 confirms $1,000 in GCP credits
for 365 days from that date and says the program has a pool of Flex-start TPUs
for participants. The linked [TPU Builders Getting Started Guide](https://docs.google.com/document/d/1u2W79sxupb1Nm53zONbsnjyHzwcjuu-76urThl-MhRs/edit?tab=t.0#heading=h.hmf4fs2s9a4y)
describes this as capacity shared among builders, not an exclusive reservation.
It directs v5e serving users in `us-west4-a` to the legacy Cloud TPU queued
resources API. Its [Flex-start instructions](https://docs.cloud.google.com/tpu/docs/request-using-flex-start)
allow runs up to seven days; the TPU Builders guide recommends Flex-start for
uninterrupted runs and describes Spot as a cheaper, preemptible alternative
using the same pool.

The exhausted request's v5e-4 VM was absent and its queued resource was
`SUSPENDED`. Two completed queued-resource records were deleted to release
quota. One successor request, `tpubs-v5e4-depth-20261120`, was created at
2026-11-20 01:19:09 UTC with a 24-hour maximum run duration and a two-hour
allocation window. Its initial state was `WAITING_FOR_RESOURCES`; no TPU VM
was active at that check. Current [Google Cloud TPU pricing](https://cloud.google.com/tpu/pricing)
lists $0.60 per v5e chip-hour for Flex-start in `us-west4-a`, or $2.40/hour
and at most $57.60 for four chips over 24 hours, excluding ancillary resources.
The next physical run must use this single request and retain its own report,
source manifest, and exact publication checks.

The coverage-store fix was uploaded and re-run on that same VM. Lowering
advanced to `beam_final_phase_masks` and then stopped with Mosaic `E2003`
because `c[0, shard]` could address a non-128-aligned scalar inside the clean
count tile. The output is still `exact: false` and did not reach publication.
The failure report and log are under
`.tmp/flexstart-physical-gate/v13-one-depth-control-alignment-fail/`;
report SHA-256 is
`f77a4b8ec2353f9010daefa5e257fb557d08b27d6b679d58b6830640b89172918`, and
that run's source manifest SHA-256 is
`b594209b8d4bb03960781a89251e0e23b04316124a300b1de160982dbd7efe25`.

The physical retry `v13-one-depth-aligned-control` stopped before publication:
Mosaic TPU lowering in JAX 0.10.2 does not implement `dynamic_slice` inside this
Pallas kernel. Its report is under
`.tmp/flexstart-physical-gate/v13-one-depth-aligned-control/` (SHA-256
`6ea3fbe8792a1be4a4256e01255dfce9e9a8464120a988d9583c1527e41fe397`); its
source manifest SHA-256 is
`af63129cb4ae5d4a079814af3a2db39f659e6ff48c5a0cc67dc75fdb23af18c1`.

`beam_final_phase_masks` now compares one aligned 128-by-128 score tile with
its corresponding aligned 128-count tile. Shard rows are padded to a multiple
of 128; count tiles advance by 128 for each shard group. This removes both the
unaligned scalar read and the unsupported dynamic slice while preserving
source-shard order and live-prefix masks. A 256-shard boundary case verifies
the second count tile. Eleven local interpreter tests across phase masks,
resident selection, and the selection chain pass. The new source manifest
SHA-256 is
`bb11ccc5a7a6d37514f20f81d50450bccf401ad4a54fa0c308a856e14b7bc111`, and the
uploaded source archive SHA-256 is
`6566054a5104694e9c8efc4a43b38b47421206c8800daaecc9d83bd5a74c69fd`.

The `v13-one-depth-wide-phase-tile` compile advanced through the 128-by-128
phase-mask kernel, then failed before publication in
`beam_final_indices`: indexing `bases[phase, source_rank]` performed an
unaligned scalar load from the rank-major VMEM row (`E2003`). The report is
under `.tmp/flexstart-physical-gate/v13-one-depth-wide-phase-tile/` (SHA-256
`19f1377c5b4e3dcee3d4fd7ece25de602fa027b6d38feb3ec1fbc6cbd257ab6`); the log
SHA-256 is `e3cbf7908c8c141b838c233f64b59ce8a12dddda82f5ff906a9862298d021fb8`.
The source manifest for that attempt is
`bb11ccc5a7a6d37514f20f81d50450bccf401ad4a54fa0c308a856e14b7bc111`.

`beam_final_indices` now performs rank-prefix lookup, 64-bit carry and cap
comparison as XLA JAX array operations. The lookup remains on device and
avoids Pallas scalar loads for short rank metadata. Ten local tests for
indices, residency, and rank-shard selection pass; a regression test confirms
the index stage emits no Pallas kernel. The new source manifest SHA-256 is
`32627a93402627e448e8fd6e4cc95fcbeb5329c51a601a69b3abbd40da880254`, and the
source archive SHA-256 is
`d8a0641f4cb70c78ce358457c1182741e4ee0a2d4d6f8d3b826a9665a2672f22`.
Physical attempt `v13-one-depth-jax-index-arithmetic` advanced beyond index
generation but failed before publication when Mosaic TPU lowering could not
legalize `arith.minui` from `beam_final_epoch_schedule.local`. Its report is
under `.tmp/flexstart-physical-gate/v13-one-depth-jax-index-arithmetic/`
(SHA-256 `49e7558ce0718f70be8a140290a9d809bce0c54d32248702490473d1457b0851`);
the log SHA-256 is
`40b591c83dcbd372989dfcb718c97ac9631d23a16e4372789fb49e1f196aa4ba`. The
source manifest for that attempt is
`32627a93402627e448e8fd6e4cc95fcbeb5329c51a601a69b3abbd40da880254`.

`beam_final_epoch_schedule` now computes interval checks, bounded round
counts, and the local error gate through JAX/XLA array operations. Both S5
agreement collectives remain in the rank loop. Thirteen schedule and
materialization tests pass, including a trace check that keeps only the two
collectives as Pallas kernels in this component. The new manifest SHA-256 is
`5c8f686dbd6bbf5f6a9a6bd3e316097979227574efaadfee30d373751ba23fd3`, and the
source archive SHA-256 is
`02880a8fc46ca299e22a62bcd2757b82c381dccaf310ee779f14e6854db91b79`.
Physical attempt `v13-one-depth-jax-control-schedule` reached final publication
after the full donor depth, then failed because
`pallas_history_tiles_to_soa` was invoked directly on a rank-sharded array;
JAX 0.10.2 requires this Mosaic kernel to run inside `shard_map`. Its report is
under `.tmp/flexstart-physical-gate/v13-one-depth-jax-control-schedule/`
(SHA-256 `ac043d90e1044d87f8863cf7392bcbedcfcd1f15b34b12853e7b9026c9288582`);
the runtime log SHA-256 is
`ec1f1ba3601ea32faa118c728e0835a96edf33819b9972dd1a3bcc3efc1f44cc`. That
log also records TPU worker `vmem_address_out_of_range_vld0` diagnostics and a
subsequent libtpu `SLICE_FAILURE_CHIP_DRIVER_ERROR` abort. The Google Cloud VM
still reports `READY/HEALTHY`; the relation between those hardware diagnostics
and the JAX publication error is unresolved, so they are tracked separately.

Final history export now wraps the aligned per-rank Pallas copy in a
rank-leading `shard_map`; publication consumes those already-exported arrays.
The history consumer/publication tests pass (9 tests), as does a separate
rank-sharded publication test.

Physical attempt `v14-one-depth-shard-mapped-history` stopped in the final
phase-mask kernel before selection/materialization/publication. The report
identifies `E0200 RuntimeUnexpectedCoreHalt` in HLO
`beam_final_phase_masks.1`; the TPU worker log has repeated
`vmem_address_out_of_range_vld0` diagnostics. Its report is under
`.tmp/flexstart-physical-gate/v14-one-depth-shard-mapped-history/` (SHA-256
`42726197208f36dc4128597d355784dfa148550fcb9e08b9d64987e0d19869d4`); the
runtime log SHA-256 is
`e91e1f800a060315bd5b6788d62b88eec568e0f7a8b4d2f30b1b2ea250c5139d`. The
local 256-shard boundary test reproduced a phase-mask error at shards 127/128.
The large Pallas tile has been removed; XLA now broadcasts clean counts over
candidate positions. Three phase-mask tests and five selection-chain tests
passed locally.

The `v15-one-depth-xla-phase-mask` attempt failed at the final publication
barrier in Pallas HLO `beam_final_compaction_layout.1`, with an HBM-to-VMEM
DMA `BoundsCheck`; it had passed the phase-mask kernel but did not reach
selection completion, materialization, or publication. The report SHA-256 is
`F8E280A42058FD1999F2959AB413D8144495B65D600BC1F0F6711CD239595818`; the
runtime log SHA-256 is
`B8338C154C291F9C5D321F8C025CFEC2DE2DE602703CA3B8AC4065BC9D23BE47`.
Its source manifest SHA-256 was
`a953c5476107897d7e9b7cc6be07735ed56137f3e654c79c04f4ecd2cc99fa06` and its
archive SHA-256 was
`fc43cac73c0dee5461b1a736fbba8ce6b4e8edc9c111403efac8f2ae4c681f2f`.

The root cause was confirmed in the traced Pallas `BlockMapping`: both the
layout conversion and the next compact-preparation kernel returned offsets
already multiplied by their block sizes. With default `pl.Blocked` dimensions,
JAX scales those block indices again. For grid coordinate `(1,1)`, the layout
kernel therefore requested `(64,0,16384)` instead of `(8,0,128)`. The v16
source returns block coordinates, and its structural regression test checks
the actual interpreted starts for both kernels. The separate CPU Pallas
interpreter content test passes but does not catch this TPU address-generation
failure.

Local verification: 8/8 tests passed across final selection and compaction,
including the multi-row/multi-column block mapping regression. Manifest SHA-256
`e3d506b7969ae0d7881b80a935b9e12bcb7fb1e464c15daaec47e4df0ba6560e`; archive
SHA-256 `47dc98d99b63a9668d0f4e170e6ceb9e61e5a780fbd93fa3046d8ddc5c500692`.
At the time of the preceding entry, the v16 synthetic one-depth gate was
pending physical exactness and publication on the same four-chip v5e VM. The
gate later completed as v32; its accepted result is recorded below.

2026-11-20 physical gate v32 completed on the same existing four-chip v5e-4
VM (`us-west4-a`), with no replacement instance. It ran the donor-default
256-parent ring for 20 epochs, then performed the forced request-2 flush,
top-1000 selection, state materialization, and atomic frontier/history
publication using deterministic external integer score keys. The current
CUDA donor pin was `ccd0657789e26ade55b5b5060dc9a409c44b8da1`; the TPU source
pin was `7097303db205bdfb9f799d1795e3a76b1fb7316a`. On JAX/JAXlib 0.10.2 and
libtpu 0.0.42.1, the run took 826.540 seconds and reported
`status=complete`, `exact=true`, and `driver_status=published`.

The independent CPU publication oracle matched all 1,000 selected states and
their parent/move history links byte-for-byte. Each destination rank published
250 entries; threshold was 34, with 990 selected below it and 10 at it. The
pre-cap globally unique set had 1,020 records; all 1,000 published hashes were
unique, padding was zero, and 39 routes crossed the original S3 owner. Request
and final-stage error controls were zero, the stream reported no fatal shards,
and all ring slots drained to `Free`. This accepts one complete published
layer only; it does not establish sequential multi-layer search, trained-model
replay, or performance/traffic acceptance.

The earlier v31 apparent history mismatch was an oracle-order bug. The CPU
oracle sorted survivors by score/parent/route, while CUDA Stream4 preserves
Hash128 order and the final less/equal scan preserves that traversal. The
oracle now uses `(hash_hi, hash_lo)` order; the new regression
`tests/test_beam_one_depth_external_scorer_oracle.py` failed before that fix
and passes after it. Combined targeted local verification passed 8 tests for
the oracle and final transport.

Reproducibility artifacts are under
`.tmp/flexstart-physical-gate/v32-donor-hash-order-cpu-oracle/`:

- report SHA256 `faaa34f7980260cc4a0bf973000aeb8be94706e786d175e3c8df90fc556c1cdf`
- runtime log SHA256 `10acb7374a5fa5b48fa9a9b0cafc6a2f00f34a68f32943ad367787fa1ed57693`
- source manifest SHA256 `36efd55cdd8d90880dc0a6288dbe557e747d6a1f54157bf7060ffbc94db50726`
- source archive SHA256 `0c8b14e770ecd2a27e048c2d557e22956987cf14b7ff50970de6b211107f720a`
- remote runner SHA256 `e3689817f01aed669c5f0fe7f32a18d300fff0b0e9ea6a34120b6a4772545116`

The next acceptance gate is multiple consecutive physical depths with the same
integer score-key oracle. Model/checkpoint integration and replay then remain
open.

2026-11-20 physical gate v36 `v36-two-depth-cuda-s3-oracle` completed on the
same existing four-chip TPU v5e VM in `us-west4-a`; no replacement instance was
created. This run used source `7097303db205bdfb9f799d1795e3a76b1fb7316a`, CUDA
donor `ccd0657789e26ade55b5b5060dc9a409c44b8da1`, 64 A/B shards per rank, the
donor-default 256-parent ring for 20 epochs, deterministic external integer
`score_ring` keys, request-2 flush, exact top-1000 selection, materialization,
and atomic publication over two consecutive depths. It is a fixed-score
selection/publication gate, not a trained-model replay.

Both depths reported `status=complete`, `exact=true`, and
`driver_status=published`; the independent CPU publication oracle matched the
TPU result. Depth 1 had threshold 34, 1,020 pre-cap unique records, 990 below
and 10 equal to the threshold, and 1,000 unique published records split
250/rank. Depth 2 had threshold 97, 1,023 pre-cap unique records, 993 below
and 7 equal to threshold, and the same balanced 1,000-record publication. Its
history replay checked all 1,000 states and both history layers on every rank.
Both layers had zero reported producer/stream/selection/materialization/
history/delivery errors, zero fatal shards, zero stop/solution controls, zero
published padding, and 38–39 cross-owner history routes. The run took 833.511
seconds total: 798.176 seconds for layer 1 and 16.645 seconds for layer 2.
These are not comparable steady-state timings: layer 1 includes first-use
costs and 20 ring epochs, while layer 2 consumes a much smaller frontier.

The v35 layer-2 route discrepancy was a CPU-oracle bug, not a TPU mismatch.
CUDA Stream3 resolves identical hashes by `(score_key, payload_id)`; the old
oracle used payload ID alone. Both physical TPU routes produced the same child
bytes, and after correcting the two CPU oracles the expected route matched the
v35 result. A regression now covers that case; targeted local validation
passed 6 tests with 1 skipped.

Reproduction artifacts are under
`.tmp/flexstart-physical-gate/v36-two-depth-cuda-s3-oracle/`:

- report SHA-256 `d525b96402c07619db806af4191f6fbb3d5d5d121619200d4c63d831e617388b`
- runtime log SHA-256 `0c23df709e73b0f73b5338dbe90318ee2b2e4779488ad2c273b506bafc46cdd9`
- source manifest SHA-256 `d1b8fb4afbabe7fc5d1e1ae547bebf58569a62ae7806973f9ccac7febe1ed5a5`
- source archive SHA-256 `51d109c1a203bb7c60ad186ba8ed3e02a81de2ca9891d54fefc88639037f7997`
- remote runner SHA-256 `aeeed44256b4966e6de1c09ec68b4cf53424dd6a59c155808ac69c722acb0429`

This establishes two exact consecutive physical layers with replayed history
under deterministic score keys. Trained checkpoint compatibility/replay,
dedicated skew/empty-rank/partial-tail and overflow-rejection/recovery gates,
post-optimization correctness, and fixed-load HBM/ICI/host-traffic performance
measurements remain open.

2026-11-20 physical gate v37 `v37-stream-round-pressure` completed on the
same existing four-chip TPU v5e VM. It exercised the full serialized Stream3
local-plus-remote round at four ranks with A/B banks of 8,192 records, a
2,048-record candidate buffer, and a 6,144-record incoming reserve. The
request-2 preflight admitted the large pressure case on all ranks, selected
threshold 2,047 everywhere, and returned no errors or sticky fatal flags.
Executing with the live pressure path was exactly equal across every output
leaf to executing from the pre-reserved state. It published A counts
`[2048,2048,2048,2048]` and B counts `[8192,0,0,0]` without exceeding bank
capacity.

The physical overflow case returned the common error on all four ranks,
latched fatal on all four, left both banks at their 8,192-record bounds, and
launched no S4 jobs. The gate completed with `exact=true` on JAX/JAXlib 0.10.2
and libtpu 0.0.42.1. Compilation took 28.387 seconds for preflight and 40.986
seconds for the integrated round; the measured round executions were 0.018
seconds for pressure success and 0.013 seconds for fail-closed overflow. These
are individual gate timings, not a fixed-load end-to-end search benchmark.

Artifacts are under
`.tmp/flexstart-physical-gate/v37-stream-round-pressure/`:

- report SHA-256 `a0bde43175c49f8dbb2cbd5e55f212a8da107c267f5a025aa78dcf1de10dca72`
- runtime log SHA-256 `b7376ab7ac214074bd578e6ef34b1a709b596dbfc35ffcafdcc67816167b0eaf`
- preflight HLO SHA-256 `ed1758712d2cd937f332b51a5c7324c87d107aa144d155f4958f1c41d658c27c`
- integrated-round HLO SHA-256 `4757dc423ca72c449142281bb6c04a296fe726710a1df9cd1d21d502367e28e0`
- source manifest SHA-256 `7bea5ffb340b0c435aa27c31c81e81569bde990a890fef1acd4cd1e00ea8a9d0`
- source archive SHA-256 `531dc0ab76591c580c0e3af0c6b984e947e7eba5e45babcb209374883960c73a`
- remote runner SHA-256 `adf55ed7166cd21339c3fd30662dadb63c24cd6976231ec8f55774ef6f4179f9`

This closes physical request-2 pressure and fail-closed bank overflow for the
integrated Stream3 round. It does not yet test post-error recovery, skewed or
empty ranks, stop publication, or a partial final frontier slot; those remain
separate gates along with trained-model replay and performance work.

2026-11-20 physical gate v38 `v38-outer-ring-partial-tail` completed on the
same existing four-chip v5e VM with `exact=true`. The synthetic fixed scorer
processed 2,401 parents per rank, 30 moves per parent (288,120 live candidates
total), using two 64-parent slots per ring and a four-entry outer ring over 19
epochs. The final epoch had 64 parents in slot 0 and 33 in slot 1 on each rank.
The independent CPU producer oracle matched both the first and last ring
including all packed words, payload, validity mask, and 30 cross-slot duplicate
hashes per rank.

The final A/B bank oracle matched 3,840 unique records at threshold 128, with
per-rank A/B counts `(970,5)`, `(920,9)`, `(940,9)`, `(980,7)`, no dirty/fatal
records, and no error or stop controls. Request-2 updated exactly on ring 2;
the periodic S5 path did not run. Ring 0 was reused on epoch 4 only after its
consumer completed and the slot became `Free`; a consumer-pending wait was
observed, and every slot was `Free` after drain. Compilation took 43.603
seconds for the consumer and 0.590 seconds for the producer; the full run was
0.205 seconds after compilation. This is a synthetic scheduler/producer gate,
not model inference or a throughput benchmark.

Artifacts are under
`.tmp/flexstart-physical-gate/v38-outer-ring-partial-tail/`:

- report SHA-256 `150539153f0d80ea47a9c5a07fd862fcd0cbd4b0f33a0b0184212bd5d10575ce`
- runtime log SHA-256 `0fd499d17bf9f77607155f3094522f4694ecb0f4dde2f44c35781671d4993218`
- producer HLO SHA-256 `738e6a1c66a00fac6df4b81d68230c46461e9fb279661c8402e481983be8e408`
- consumer HLO SHA-256 `4ea75b5f838819d3095c4ea0df3495f07fa54482c0d553a116b7f959ad7d1d16`
- source manifest SHA-256 `6861f5364bcc19f54551bbaba6a6456faa2065040446cfc24c76944776f94673`
- source archive SHA-256 `181439cb5e0fadb860a8bf1e3e55c5065ec10e011d0c31b2bad2d6397480a045`
- remote runner SHA-256 `1b86a36dd83ab8c884f23098a4ce0971e7fe0636d13029883a496e4f9fb45f61`

The tail and ring-reuse cases now have physical coverage. This gate used equal
frontier counts on all ranks; skew/empty-rank behavior and recovery after a
fatal overflow remain open.

2026-11-20 physical gate v39 `v39-skew-empty-rank-r2` completed on the same
four-chip TPU v5e VM in `us-west4-a`, with no instance replacement. It used
frontier counts `[0, 2401, 2401, 2401]`, 30 moves, two 64-parent slots, a
four-entry outer ring, and 19 epochs (216,090 live candidates total). Rank 0
had no producer-side frontier candidates; it correctly received routed
records into A/B. The receive-capacity CPU oracle measured a maximum of 2,823
incoming records against the 3,072 reservation. The partial last epoch had
`[0,0]` parents on rank 0 and `[64,33]` on each active rank.

The CPU producer oracle matched the first and last ring byte-for-byte for
packed words, payload IDs, validity masks, and live counts. It found no
producer hashes on rank 0 and 30 intentional cross-slot duplicate hashes on
each active rank. Request-2 ran on epoch 2 and published the exact common
threshold 2,529 on all ranks; the final A/B contents matched the independent
CPU Hash128/owner oracle at 3,840 records. Per-rank A/B record counts were
927, 974, 987, and 952, with no dirty/fatal entries, errors, or stops. All 19
consumer jobs completed. At outer-ring wrap epoch 4, reuse waited while the
consumer was pending, observed the slot return to `Free`, and all slots were
`Free` after drain.

The first v39 attempt reached final A/B equality but the harness still asserted
the symmetric-case threshold 128. That report, log, and HLO were preserved in
`.tmp/flexstart-physical-gate/v39-skew-empty-rank/attempt1/`. The CPU oracle
was corrected to account for the rank-relative score-ID range and empty-rank
duplicate count, then the immutable `r2` package passed with `status=complete`
and `exact=true`. Local validation passed the focused regression, `py_compile`,
and `git diff --check`.

The compiled consumer took 42.774 seconds (19,065,187-byte HLO), producer
0.592 seconds (313,798-byte HLO), and post-compile execution 0.202 seconds.
These are fixed-gate compilation/run timings, not a throughput result.
Artifacts are under
`.tmp/flexstart-physical-gate/v39-skew-empty-rank-r2/local-artifacts/`:

- report SHA-256 `79e56ca1a006f7604bf15974408f28f558dbb5861816cc077cd334cbb710117e`
- runtime log SHA-256 `88cb696ba66aa12d59fe395e6ea98ab58fe75a1eaeca83ed57834584733a9e81`
- consumer HLO SHA-256 `530877df8ab74df5e3f7200c41a3452009f178e1d10a3ed55e4e9172ef0cd83b`
- producer HLO SHA-256 `24c4ec99e0ae535e5dab7838258836d71ddbb04fbad320d0c9a7e0850fd998aa`
- source manifest SHA-256 `47a5689bbfd8f10e36525caade186cc5b469103252797bf879fb87c97db131dd`
- source archive SHA-256 `939e61ed6c118e5d61281ad703b1c7e6496be374dc9f58c1cff5156d0614bcb3`
- remote runner SHA-256 `c93786927c89cebd2591d3f8c269ec71d50fb9c7bb9ebfe18b33130f1124cceb`

This closes the skewed producer, empty input rank, incoming reserve, partial
tail, and outer-ring reuse gates for the synthetic fixed-score workload. It
does not establish trained-model replay, post-overflow recovery, stop
publication, or performance acceptance.

2026-11-20 physical gate v40 `v40-outer-ring-failure-recovery` completed on
the same four-chip v5e VM. It ran the full StreamRoundCall consumer under the
outer-ring scheduler with 2,048 candidates/rank, 8,192-entry A/B banks, and a
6,144-entry incoming reserve (8,192 total required). The insufficient-reserve
case returned common error `[1,1,1,1]` and sticky fatal on all four ranks; A/B
bytes and counts were unchanged, no S4 jobs were launched, and the scheduler
did not submit a second ring. After consumer drain the pool reported
`((0, Free),)` with `next_epoch=1`.

The same pool object then accepted epoch 1 with a fresh clean stream state and
completed the existing v37 physical success fixture: errors/fatal were zero,
clean A counts were `[2048,2048,2048,2048]`, clean B counts were
`[8192,0,0,0]`, and lane-zero S4 jobs were `[1,0,0,0]`. The terminal threshold
after the period-1 S5 service was zero on all ranks. The pool drained to
`((1, Free),)` and `next_epoch=2`. This proves ring reuse after a logical
fail-closed reserve error when starting a fresh stream state; it does not reset
or resume the fatal search state itself.

The first v40 attempt failed a local round shape check; the second reached both
physical rounds but carried a stale expected terminal threshold. Both reports,
source bundles, and logs are preserved in `attempt1/` and `attempt2/`. The
corrected `attempt3/` report is `status=complete`, `exact=true`. The focused
fixture test, `py_compile`, and `git diff --check` passed locally. Consumer
compilation took 40.085 seconds (18,541,467-byte HLO); overflow execution and
recovery execution were 0.053 and 0.016 seconds. These are gate timings, not
search throughput.

Artifacts are under
`.tmp/flexstart-physical-gate/v40-outer-ring-failure-recovery/attempt3/`:

- report SHA-256 `5dc9a7ebda506fa727f84bccb7ef8d8d97293eee2dacb22870a852eb710f5443`
- runtime log SHA-256 `9ab8ab658b2e2852db877142429099d99d3fee0a3caad42e85b1adc52d81293e`
- consumer HLO SHA-256 `0b7bfe4d5408634d5f2173f40a3ed420adeda3bf71d4d8b06c6440c5877697ec`
- source manifest SHA-256 `ff99cf64c9da597c85df39d46049083d90355ab892228d6bef6e4415737224d5`
- source archive SHA-256 `3a4af93562a8b27232c0b7abac495f42e652b465ad7164385a67dfd7e85ab8fe`
- remote runner SHA-256 `3f735fc11f090cfa34aa38d6e196f39185ab31cc21ad4954cd9153b0fc52385f`

This closes physical insufficient-reserve fail-closed behavior, no-A/B-write
and no-S4-publication checks, scheduler stop after the ready fatal, outer-ring
drain, and same-pool reuse with a clean state. Coordinated solved-stop
publication and trained-model replay remain open.

2026-11-20 physical gate v41 `v41-stop-publication` completed on the same
four-chip `v5litepod-4` TPU in `us-west4-a`. JAX exposed four physical devices
as `TPU v5 lite`. The fixture had 8,192 parents/rank (32,768 total), 64
possible ring epochs, two 64-parent slots, and one exact direct solution at
rank 2, parent 4,096, ring epoch 32. The CPU fixture oracle found no earlier or
later direct hit.

The physical scheduler submitted consumers for epochs 0 through 32, then
stopped before the remaining 31 epochs. Stop lane zero was `[1,1,1,1]`, error
was `[0,0,0,0]`, and the solved controls contained one attempted/found/stop
record only on rank 2, with no collector overflow. The host reconstructed
move `[0]`; exact byte replay reached the central state. The result retained
the original published object at depth 0, appended no history layer, and did
not enter the final selection/publication call. The ring drained to
`((32, Free),)` with `next_epoch=33`. Elapsed time was 36.987 s including
first-call compilation and execution; it is not a throughput measurement.

The first v41 attempt rejected a harness-only ready-threshold mismatch
(4,096 threshold with 2,048 bank capacity) while tracing S4. The fixture was
corrected to 4,096-entry banks; the required local, incoming, and resident
reserve is 2,048 entries. The previous attempt did not reach a physical TPU
program. Both it and the earlier strict device-name precheck report are
preserved beside the successful report. Local fixture tests, `py_compile`, and
`git diff --check` passed after correction.

Artifacts are under `.tmp/flexstart-physical-gate/v41-stop-publication/`:

- report SHA-256 `0efe4cbf442571115944a0daa229da7d08cbb7e529eda33558ce538514be5614`
- source archive SHA-256 `6cb391c830c3569cbeea663d84a6c18d6dbd0ebaf4fa8976d04916ccfe7b01fe`
- source manifest SHA-256 `47dc1591df817a21eae3f914243c74d808e795d931c09709bc692fb7c1722803`
- remote runner SHA-256 `65b121bdf42c510df9d58927bedcb8a09ef6ebfd468d5cdde2d9da2bdd9eacf5`

This closes the physical first-solution common-stop and no-new-depth
publication gate for the synthetic fixed scorer. It does not establish
trained-model replay, CUDA numerical ranking parity, or throughput. The stop
path still reads readiness/control lanes on the host at ring wrap; TPU
collectives and device-side admission carry candidate data and common stop.

2026-11-20 TPU Builders Flex-start allocation verification. The TPU Builders
award email dated 2026-11-16 says $1,000 GCP credits were applied for 365 days
and that a pool of Flex-start TPUs is available to the project. The user's
explicit test-series spend cap remains $100. The linked getting-started guide
specifies the legacy Cloud TPU queued-resources API for v5e in `us-west4-a`;
its example uses `flex-start`, a bounded `max-run-duration`, and a request
validity window. The guide says Flex-start capacity is shared among builders.
Google's current Flex-start documentation specifies queued provisioning,
up-to-7-day run durations, and automatic TPU deletion when a requested run
duration ends.

A read-only cloud check at 2026-11-20 23:40 UTC found the existing
`tpubs-v5e4-depth-20261120` TPU in `us-west4-a` `READY`/`HEALTHY` on
`v5litepod-4`, backed by queued resource
`projects/464602775770/locations/us-west4-a/queuedResources/tpubs-v5e4-depth-20261120`
in `ACTIVE` state. Its reported termination timestamp was
`2026-11-21T01:19:38.284972724Z`. It is a Flex-start resource, not Spot. No
cloud resource was created, stopped, or deleted during this verification.

2026-11-20 MultiGPUBeamSearch current-main recheck. GitHub reports current
`main` at `7a64b79524ec0a81d7fa8c08bf0082639a9a8a40`; the donor SHA used by the
latest physical TPU gate, `ccd0657789e26ade55b5b5060dc9a409c44b8da1`, is 28
commits behind. The compare lists no CUDA dispatcher, Stream1–5 kernel, or
scorer-kernel changes. It does include newer CNOT Rust/Python compatibility
selection and collective changes: local setup, selection, exchange, and fixed
gather preparation failures are coordinated over the existing Gloo control
group before peers enter later data-plane collectives; SIGINT is preserved as
a coordinated cancellation at checked-stage boundaries; reusable Stream 5
fixed-gather buffers receive shape/device/contiguity validation before NCCL.
These changes preserve CNOT winner ordering, score policy, rank ownership,
payload format, and CUDA kernel behavior according to the new upstream
`ARCHITECTURE_NEED.md`. The corresponding evidence is CPU/Gloo and
installed-wheel evidence; the upstream notes explicitly leave physical
CUDA/NCCL failure recovery unverified. Existing TPU gates cover fail-closed
capacity errors and common stop, but do not by themselves establish parity for
each of these newly coordinated setup/cancellation boundaries.

2026-11-21 physical v40 overflow/recovery recheck after the JAX index-dtype
fix. The updated worktree bundle ran on the same four-device Flex-start
`v5litepod-4`; no TPU resource was created or resized. The preflight dirty-drain
loop now supplies `int32` for every `dynamic_update_slice` start index, avoiding
the CPU/x64 trace failure from mixed `int32`/`int64` indices. Gate result was
`status=complete`, `exact=true`: 40.719 s consumer compilation, 0.0521 s
overflow execution, and 0.01645 s fresh-state recovery execution. The
insufficient-reserve case reported common errors `[1,1,1,1]`, kept A/B bytes
unchanged on every rank, emitted no S4 jobs, and drained epoch 0 to `Free`.
The same pool object then accepted epoch 1 with fresh stream state, cleared the
fatal controls, completed the existing success fixture, and drained to
`Free`; this remains a synthetic fixed-score gate, not model replay or
throughput.

The bundle used source label
`working-tree@7097303db205bdfb9f799d1795e3a76b1fb7316a`, pinned by its archive
hash, and donor main `7a64b79524ec0a81d7fa8c08bf0082639a9a8a40`. The consumer
HLO was 18,649,843 bytes. Artifacts are under
`.tmp/flexstart-physical-gate/v40-outer-ring-failure-recovery/attempt4-int32-dtype-fix/`:

- source bundle SHA-256 `5ce8573dc2126985f9eacf25d58ab8b58be4d29cc41a2aa166ad9f84570d12c7`
- source manifest SHA-256 `3fd316fb0d36c8b2fbe311ad004cac685857a06219b55f450d4cf29f3cf9c6ea`
- remote runner SHA-256 `4b7f33b1e5cee8f098d669e5156dec7da46907a695924f9a4c62e33195eb5a40`
- report SHA-256 `1f59cfbc83f98d435fffbf07b4d0dc506944143a557c52186f8ee40e261253fe`
- consumer HLO SHA-256 `197f5d77b7c38b40bd09b28129d92e81ba10b9413999a205e20f4f29e40ab4e7`

Local verification history: the first broad run used the long Codex AppContainer
temp path and exposed a Windows `zipfile.extractall` path-length failure; the
same test passed with a short `--basetemp`. A short-path fail-fast run then
passed 176 tests before identifying the mixed-index dtype defect above. After
the code fix, the pressure/stop test passed in 218.42 s. The two eight-rank
trace fixtures also had invalid test geometry (256-entry banks versus a
128-entry local cap plus the full seven-peer reserve); they now explicitly use
the 1,024-entry bank and full 128-candidate live bound, and both traces passed.
The full 1,474-test suite was not completed after these changes; do not report
it as passing.

2026-11-21 two-depth physical gate packaging retry. The current-source bundle
contains 119 manifest-pinned files, including the `int32` Stream3 preflight
index fix, and uses CUDA donor main
`7a64b79524ec0a81d7fa8c08bf0082639a9a8a40`. The first remote launch stopped
before archive validation, extraction, or Python/TPU execution: Windows text
newline translation had left CRLF in `source_bundle.sha256`, so remote
`sha256sum -c` interpreted the filename as `source_bundle.zip\r`. The bundle
builder now writes the checksum as explicit LF bytes. The repaired local
archive and manifest validate, and the preflight file is present. The retry
bundle SHA-256 is
`c88d339863651b1b0f94bd09307236b62d0b58ae53cad684925e5670b4019f3c`;
runner SHA-256 is
`4ad25006912cc2973b5d650e1c11bc5f4d2f562dafa6f07e1829d1a18b8bce4d`.
There is no physical result for this attempt. At 2026-11-21 01:14:27 UTC the
existing Flex-start `v5litepod-4` was still `READY`/`HEALTHY`, with automatic
termination at 01:19:38 UTC; the prior two-layer gate took 833.5 seconds, so
the remaining window was insufficient. A request for one successor TPU,
scheduled after that termination for a single two-hour test window, was
blocked by automatic approval review because a replacement resource had not
been explicitly approved under the user's instruction to avoid recreating
TPUs for each run. No successor resource was created. The corrected bundle is
ready; physical multi-depth acceptance remains pending.

Read-only cloud recheck at 2026-11-21 01:24:41 UTC confirmed the previous
node had auto-terminated: `tpubs-v5e4-depth-20261120` returned `NOT_FOUND`,
and its queued resource was `SUSPENDED` with `stateInitiator=SERVICE`. The
queued-resource list contained no successor request. No TPU workload was
running and no cloud mutation was made by this recheck.

2026-11-21 current-source manifest and trained-artifact audit. The repaired
two-depth bundle's manifest differs from the earlier completed two-depth
bundle in exactly one source file: `src/tpu_beam_search/beam_stream3_preflight.py`.
The same source bytes for that preflight were included in and physically
exercised by the v40 four-rank overflow/recovery gate; this does not compose
that result with the two-depth published-frontier oracle. The repaired
two-depth bundle still needs a full physical run.

Read-only model-input search found no real `q555_2k_BEST.pt` or `p900.json` in
the worktree, original project folder, connected Drive, or the five
TPUBeamSearch Cloud Storage buckets. The local `.pt/.pth` files are named
synthetic parity fixtures. The v41 `trained-megaminx-precision.npz` contains
only 4,096-row logits and integer keys, not model parameters. Kaggle was not
used. Trained-model full search and replay remain pending until an authorized
source for the checkpoint and generator file is available.

2026-11-21 correction: a public release attached to the pinned CUDA donor was
not included in the earlier local/Drive/GCS search. Downloaded only from the
GitHub release
`TryDotAtwo/MultiGPUBeamSearch/releases/tag/cube555-inputs-20261001` (no
Kaggle access). The release asset `cube555-inputs.zip` is 132,372,839 bytes;
its SHA-256 `49d61a127540cd197db9bf75aacad5712a7ab54d3fbcb39bf2da9ae9bb477286`
matches the GitHub release metadata. ZIP CRC check passed, and all seven
payload files matched `manifest.json`. It contains the real
`model/q555_2k_BEST.pt` checkpoint (99,061,299 bytes; SHA-256
`2b540c3e396f7fb5710ccc44201a698740df1761495ee4059be706374e8e5ac2`),
`piece_layout_555.json`, `puzzle_info.json`, and competition `test.csv` plus
`sample_submission.csv`. The artifact README identifies the weights/layout
as a preserved copy of Artgor's published inference artifacts.

The exact upstream support scripts required by Artgor's original runner are
already pinned locally under `third_party/artgor_cube555_v344319112/` and
match the expected source hashes: `jax_model.py`
`6d00da89ce45cf84167db20780e30f676cde3ae756d376c8e05a7e0dcf98e46e` and
`jax_beam_spmd_v_only.py`
`aaa0dbe16fd82a0f2bc08f1216f4e87c8a2a63c855f5d7012b6c18d8b57d42cb`.
The bundle and sources are staged under `.tmp/cube555-inputs-release/` plus
the pinned `third_party` directory. This resolves the missing-checkpoint
source blocker, but not execution: the existing Artgor notebook validation
entrypoint requires eight TPU devices, while the authorized physical target
is v5e-4. A four-chip model-backed runner still needs to invoke the current
rank-sharded depth driver and emit checkpoint/source/input/geometry hashes,
score-ranking diagnostics, and bytewise replay evidence. Until that is run,
trained-model full-search acceptance remains open.

2026-11-21 outer-ring recovery source audit: the exact gate file and runtime
dependency hashes match the successful v40 physical bundle. A four-virtual-CPU
`shard_map` lowering with a shape-checking round stub confirms the wrapper ABI
local shapes `(8,2048)`, `(1,2048)`, `(1,)`, `(8,2048)`, `(1,2048)`, and
`(1,128)` for words, payload, count, neutral, validity, and terminal stop.
This is trace-only ABI evidence; StreamRoundCall's real transport correctly
refuses an implicit CPU multi-rank simulation. The v40 physical report remains
the acceptance evidence for fail-closed overflow and same-pool recovery; this
CPU trace does not add a new physical result.

## 2026-11-21 aggregate collector correction and trained row 37 replay

The v6 row 37 loss was traced to `pallas_collect_segments`: its append guard
tested `amounts[0,0]`, which is only the count in logical shard 0. A nonempty
segment with no records in shard 0 was therefore skipped. The collector now
tests the per-segment wire count, verifies that all logical shard counts sum
to that count before mutating A/B, rejects nonzero count lanes outside the
logical shard range, and retains whole-group reserve preflight/rollback. The
focused collector regression set passed 6 tests in 72.63 s. Collector SHA-256
`38f773d5068963abde2d98a59b554c335ba389c6908a66007e3f08e9c3f8b868`; test
SHA-256 `e250cbe0b1a2a4d185b3c09b36fa7df11bc2efeb9fb15bdfeb6670e5c30c4d1f`.

The corrected collector passed the full physical row 37 S3 transport gate on
the existing four-device v5e-4. It used 64 logical shards/rank, candidate
capacity 8,192, bank capacity 32,768, aggregate receive capacity 23,040, and
the captured trained-model ring SHA-256
`7bcdeb4893db7ed56226c85ef969ef4652725ba8bf09f23507b0981fa826b52f`. All 30
records arrived exactly once at owners `[8,8,7,7]`, with exact record
multiset/digest `d0e0ce0a96f1007ba37147196c09ab31103beb94462a9fdb8dfa831fac140d56`
and no fatal on any rank. Report:
`.tmp/flexstart-physical-gate/row37-s3-tail-8192-shard64-v2/beam_s3_row37_tail_transport_physical_gate.json`
(SHA-256 `f2221997abcaa60af0c1cea9a2abdd5a1ddbaf0cb8c44e4f385f779710e7bdf6`);
HLO SHA-256 `8c7f851931c195af66f4b2284539a4a86f40395e381faf24e1c61814baec0209`.
This gate stops after S3 and does not establish S4/S5 or model replay.

The subsequent model-backed run used the public Cube555 release asset
`49d61a127540cd197db9bf75aacad5712a7ab54d3fbcb39bf2da9ae9bb477286`,
checkpoint SHA-256
`2b540c3e396f7fb5710ccc44201a698740df1761495ee4059be706374e8e5ac2`, test
CSV SHA-256 `c9e4d5f61378af1940be5501c581e9c898a1a29eba040035c3dd50ca75139e9d`,
donor `7a64b79524ec0a81d7fa8c08bf0082639a9a8a40`, and the same four physical
TPU v5e devices (`JAX/JAXlib 0.10.2`, `libtpu 0.0.42.1`). Its source label was
`working-tree@7097303db205bdfb9f799d1795e3a76b1fb7316a-collector-shard-fix`,
base bundle SHA-256
`727484f439af7eb8ad69b1277c03415b8ccb06b279e5cb5d4f05d3fbff52d86b`, and
overlay SHA-256 `d3b4d9c0841be3e372511709d904e70f481113bf0b7feb86f3d8ec09c602bd57`.
The overlay pins model-gate SHA-256
`62c895170a08535d32bade50a99c46211eff2a6d9f832890350731f90fe3eb49` and the
collector hash above.

For row 37, beam 1,000 and depth cap 3, the physical driver published 30 unique
states at depth 1 and 736 unique states at depth 2. The known solution prefix
was present in both; depth 1's captured candidate ring independently matches
the CPU row 37 children and the corrected S3 gate preserved all 30. The third
attempt found one solved record on rank 3 before publishing another frontier;
the common stop left the published depth at 2, with counts `[184,184,184,184]`.
The pool drained to `Free` (`next_epoch=3`), and solved-buffer overflow was
false on every rank. The returned path `[f0,d4,r4]` was replayed from the
original 150-byte state to the target; final state SHA-256
`f22b2e614e92d6453612b707385038300293d2cc292b148bc5335754b5ea30fd`.
Report status is `complete`, `exact_replay=true`. Report SHA-256
`3156b6d8894df199f907e3e0b5f8c8beaa38233333da9ac1d4f06ee4f92eeb25`; input
ring SHA-256 is the same as above. Artifacts are in
`.tmp/flexstart-physical-gate/output-row37-beam1000-v7-collector-fix/`.

The full search took 706.86 s: first depth 682.96 s, second 23.27 s, and the
third stop attempt 0.60 s. The first depth includes its initial compiled call;
this is not a warmed throughput/profile result. The numerical diagnostic still
compares TPU BF16 against pinned donor CPU FP32, not CUDA: 30,450/30,720 score
keys differ and top-4096 overlap is 3,182. CUDA scorer parity, full ordered
frontier/history comparison, and HBM/ICI/host traffic profiling remain open.
The earlier note that the trained row 37 runner still needed execution is
superseded by this scoped row 37 result; broader trained-search acceptance is
not closed.

2026-11-21 trained row 36 on the same four physical v5e devices, checkpoint,
donor, beam 1,000, seed, and corrected collector. Its exact local CPU oracle
found the depth-2 path `[-r1,-f0]` before the TPU run. The physical search
completed with `status=complete`, `exact_replay=true`; the first published
frontier had 30 unique states across counts `[8,7,8,7]` and contained the
known first-move prefix. The depth-2 attempt found one solved record on rank 3
and stopped before publishing another frontier. Solved overflow was false on
all ranks; pool epochs 0 and 1 drained to `Free`. CPU replay reached the target
with final state SHA-256
`f22b2e614e92d6453612b707385038300293d2cc292b148bc5335754b5ea30fd`. Search
time was 685.24 s; first depth was 678.38 s and the stop attempt 6.85 s, so
this remains a cold-run duration, not warmed throughput. Row 36 input state
SHA-256 `abe4295e4e620b9c56d0850293c7861f44424bafc872b7ea418ef0647e46ba9d`.
The report used the same base bundle and overlay as row 37; report SHA-256
`685eb9f5e786f29c23ef77cd045ee630abb70f6ccce603a1338d6463d4a9ae93` is under
`.tmp/flexstart-physical-gate/output-row36-beam1000-v1-collector-fix/`.

The row 36 report predates the new full-frontier/history audit and records
counts, uniqueness, prefix presence, errors, and the found path replay, but not
all published frontier bytes/history records. The row 37 v9 result below closes
that audit gap for both published depths. Remaining checks are physical
v36/v40/v41 rechecks on the collector-fixed boundary, trained scorer comparison
with production CUDA on captured real frontiers, and warmed S1-S5 profiling.
Eight physical TPU ranks remain untested.

2026-11-21 row 37 v9 completed that stronger audit on the same existing four
physical v5e devices. The v8 `failed` report was a harness-only false failure:
the first audit incorrectly required the stored S3-owner byte of each history
route to equal the final balanced publication rank. `beam_stream3.py` packs
`source_rank << 16 | S3_owner << 8 | move`; final balancing may publish on a
different rank. The check now validates owner range and replays source/parent/
move to the actual byte state. A regression explicitly covers owner rank 1
published at rank 0. All 10 model-gate CPU tests pass.

The v9 full row 37 report has status `complete`, exact replay, the same trained
checkpoint/donor/seed/geometry as v7, collector SHA-256
`38f773d5068963abde2d98a59b554c335ba389c6908a66007e3f08e9c3f8b868`, and
model-gate SHA-256
`273baa24a7c57373735e0bb933c665f82287778e837874c727487d08597d3a39`. Overlay
SHA-256 is `3ff454e9e5f39bafa79885adaada04c839782fed6761044f9b0b567815fd7da9`;
report SHA-256 is
`810cacb504519a5675ecba67f75191c1049b42d2371ffb09744292ea706f434a`. Artifacts
are in `.tmp/flexstart-physical-gate/output-row37-beam1000-v9-history-owner-route/`.

At published depth 1, the final rank counts are `[8,7,8,7]`, all 30 states are
unique, the CPU-generated legal-successor set matches exactly, and all 30
history records replay to their published bytes. At depth 2, all 736 states
are byte-unique and all 736 parent/move histories replay exactly; the known
solution prefix remains present. A separate local reload rebuilt the two-layer
`RankHistoryStore` from the saved NPZ files and reproduced the report digests
and replay counts. The exact audit artifacts have SHA-256
`fe2f6d8a7a1b1ee8883160eef60f708ffc25ccaf058a6812c280fc0ac3640b19` and
`cbb9fdd5d3de00e298efe78a2cc2f28244b44c692ab54dd4511b60caa3e1df59`.
The depth-3 attempt stopped before publishing another frontier, returned
`[f0,d4,r4]`, and passed the full 150-byte replay. Solved overflow was false
on every rank and all pool slots drained to `Free`.

This instrumented run took 724.49 s; its first depth took 698.94 s and includes
the cold compiled path plus full CPU history checks and NPZ export. It is not a
warmed throughput measurement. Scorer comparison is still CPU FP32 versus TPU
BF16, not production CUDA; host/TPU traffic and HBM/ICI profiling remain open.

The collector-fixed physical v36 exact two-depth gate completed on the same
four-device v5e-4. The bundle changes only the collector versus the pinned
gate source and has SHA-256
`8177c714cd9db88145a411e8333e86c2c598a5d04d63215529bb0a9c566bae32`. Both
depths were exact; thresholds were 34 and 97, and all 1,000 second-layer
history records replayed. Total cold run time was 858.24 s (depths 821.60 s
and 16.65 s). Report SHA-256 is
`c13f814d8a520a4ece73ecd43468525591e47b2b1b7140a804b8c12be93e29ff` under
`.tmp/flexstart-physical-gate/collector-fix-rechecks/v36-two-depth/`.

The collector-fixed v40 insufficient-reserve/recovery gate passed on the same
four physical devices, bundle SHA-256
`57eddbd6afbd530a109dd5c6ce4a564a7b7b6bfe8dbe3da99dbd4540d65fff77`. The
overflow attempt set common/sticky fatal on all ranks, preserved both A/B
banks byte-for-byte, emitted no S4 jobs, and drained pool epoch 0 to `Free`.
The same pool object then succeeded with fresh stream state, no error/fatal,
nonzero S4 work, two S5 threshold updates on every rank, and epoch 1 drained
to `Free`. HLO SHA-256 is
`1f29240ad096e17e85dd263a4f5b8b2fdd2072eb79c560a68ca58ca05936ec8b`; report
SHA-256 is `e95e95cd477162026904552fc01486b0d47bf75b84e5f65443f9ad7f0c4d5c9a`.
Artifacts are under
`.tmp/flexstart-physical-gate/collector-fix-rechecks/v40-overflow-recovery/`.

The collector-fixed v41 late-solution stop/publication gate also passed on
the same four devices, bundle SHA-256
`4cdd79418c377c57be7f03cf128251b9e67b3f766b680cb444a74f489de07345`. A
solution at logical epoch 32 triggered common stop on all ranks; the pool
drained to `Free`, epochs 33–63 were skipped, the final selection call was not
entered, published depth remained zero, the original frontier object remained
published, and no history layer was added. The path replayed to the target.
Elapsed time was 37.58 s; report SHA-256 is
`76f1bfb132592c50fb7638d3158a2a7626eb03f5732579feeeecbd5edf648c2f` under
`.tmp/flexstart-physical-gate/collector-fix-rechecks/v41-stop-publication/`.

The row 37 v9 model run already exercised the corrected collector through
S3/S4/S5 and final publication, with exact depth-1 CPU successor-set equality,
full bytewise history replay for both published depths, and exact solution
replay. The separate v36/v40/v41 reruns now close their fixed-score protocol
checks on the collector-fixed source. Remaining items are trained-score
comparison on captured real frontiers against the donor production CUDA path,
and a warmed full-path TPU profile that separates compile, first depth,
saturated depths, launch, HBM/ICI, host transfer, and overlap. The available
v9 numeric diagnostic still uses synthetic legal scrambles and CPU FP32 as
reference; CUDA execution was not performed. Eight physical TPU ranks remain
untested.

The row 37 fixed-key v6 gate then passed on the same existing v5e-4. It
consumed the saved depth-2 frontier with 184 parents per rank, produced exact
S2 identity records for all 22,080 candidates (5,520 per source), retained
20,407 source-ring winners, and matched the CPU A/B oracle exactly at every
`(owner, shard)` pair across all 64 shards per owner. This closes the earlier
global-multiset validation gap: the recorded 17,790 A/B records have per-owner
counts `[4368,4500,4469,4453]`, exact threshold 6,272, 990 records below the
threshold, 19 available equal-threshold records, and the donor ordered tie
rule selected 10. Final counts were `[250,250,250,250]`; all 1,000 saved
frontier/history entries replayed exactly on CPU.

The report is under `.tmp/fixed-key-cutoff-v6/output/`, with status
`complete`, source bundle SHA-256
`0193b0c823655a419e1832d44dc4115235d3ddd4814588f41c3ceb15b4bd9afe`, report
SHA-256 `4ef9fced71832a5da363b7d8de1f3e41ec79c45d36512d8d612c41a7eff04fb6`,
candidate capture SHA-256
`c0011d582f6df3ddb450e7131c81bc50511a4bbccd123816f2536ebc8c49fa0b`, and
published history SHA-256
`180e92e7c91ec729c90470676f9020528a1574d98f0c4c5ed74c01a4c0d4f5e0`. Physical
driver time was 700.99 s including compilation, execution and drain; this is
not a warmed performance result. The fixed-key gate establishes the dataflow
contract only; native CUDA scorer parity, trained-search quality and warmed
S1-S5 performance profiling remain open.

The fixed-score range guard passed a separate four-rank physical fault gate on
the same v5e-4, JAX 0.10.2, and donor `7a64b79524ec0a81d7fa8c08bf0082639a9a8a40`.
The ordinary S2 producer used 256 parent rows per rank, 30 moves, candidate
capacity 8,192, bank capacity 16,384 and receive capacity 90; live parent
counts were `[1,1,0,1]`. In two executions using one compiled call, rank 0
received either key `bins` or live `UINT32_MAX`; both reported one error at
ordinal 0 and zero admissions. Rank 1's `bins-1` keys admitted 30 children,
rank 2's empty input with sentinel scores produced no range error, and rank 3
also admitted its 30 valid children. The normal distributed consumer set
common error, stop and fatal on all ranks, preserved both A/B banks exactly,
and emitted zero S4 jobs. All gate assertions passed.

The source bundle SHA-256 is
`e532fd0753885ab89f99d8247de8e6b4144ed5da15a868a81550c49d2c6f4cd3`; the
range-gate source SHA-256 is
`ded249f22ccbb990eaa96531ac0a1fef984c0f8f3fe6617182a11c881d279c19`, and
report SHA-256 is
`99979e1efbf0562e30f1e9a9bc7ff32ea3d1de3999f743a7a27d128d3c4cb1e7` under
`.tmp/score-key-range-v5/output/`. Compilation took 47.83 s. This is a
correctness fault injection, not a performance measurement or trained-scorer
comparison.

The row-37 K=4,097 fixed-key exact cutoff gate passed on the same physical
v5e-4. The run used the captured depth-2 frontier, donor
7a64b79524ec0a81d7fa8c08bf0082639a9a8a40, bank capacity 32,768, receive
capacity 8,192, and the production fixed score keys. TPU execution completed
in 680.98 seconds; this includes compilation and is not a warmed throughput
measurement. The producer emitted exactly 22,080 S2 candidates, retained
17,790 unique A/B records, and selected threshold 6,816 with 4,012 records
below and 85 equal records. Published destination counts were
[1025,1024,1024,1024].

The physical depth-3 publication and history NPZ match the independent CPU
oracle componentwise in all six arrays: depth, rank counts, destination rank
IDs, all 4,097 state rows, parent indices, and packed routes. CPU oracle SHA-256
is 397f806139f594ac10bd060ab37ab8a2d93b281e524eda2a35ce4a502ba4b0d8;
physical capture SHA-256 is
2aa444bf768dfe2b76d72c1860cc9b41cd48209d87aacc08ef1e54959d0aa791.
Source bundle SHA-256 is
15de4908dada96c5c624c914ad63289cb97da22cd8d9030604bedafc4de70131;
report SHA-256 is
ba99a3782ead8f80baa9bf893d0faf628b57b9d5e669482fb0671deed4397de3 under
.tmp/fixed-key-cutoff-v7d-beam4097/output/. This closes the exact fixed-key
depth-3 publication check. Five-ring depth-4 publication, late remote-overflow
rollback/recovery, trained scorer parity with native CUDA, and warmed
throughput remain open.

The five-ring row-37 depth-3-to-depth-4 fixed-key gate then passed on the same
physical v5e-4. Bundle SHA-256 is
`c36fca808f9749f1477ac274ead28fc4499711d5e02dea698f88c8efa56fa878`; report
SHA-256 is
`36767044787d27953bff7d7fa7d3f22bc36df40390e4560e9445955ab619b82f` under
`.tmp/multi-ring-row37-physical-v4/output/`. The gate captured all five S2
rings (122,910 exact candidates): four full rings of 7,680 candidates per rank
and the final `[30,0,0,0]` tail. Four physical slots drained to `Free`, slot 0
was reused at epoch 4, and the pool advanced to epoch 5.

The raw A/B capture contains 109,183 live records. Each physical sibling was
Hash128-unique; the two siblings had 7,279 cross-buffer duplicate hashes. The
donor-ordered logical A/B union reduced to 101,904 records and matched the CPU
oracle exactly at every owner/shard pair, both overall and through the exact
threshold 1,181. The selected depth-4 frontier has destination counts
`[1025,1024,1024,1024]`; all 4,097 state, parent, route, rank-ID and depth
fields match the CPU publication artifact byte-for-byte, and all 4,097
history records replayed. Raw A/B SHA-256 is
`a91b377e03b41370d02c6c65294f5d6ac7bbe7dc7fb7befa55e88e97af33edae`; combined
S2 capture SHA-256 is
`aa2761886f8733e0577ed2e7568e531c600a1faceaf60e9415e58be3c6438842`; final
publication SHA-256 is
`26c9f1c65b4cf337313dcc69f27b54973d41e1b81cf8a6145b8e6370fb2922c5`. The
physical call took 708.34 s including compilation and drain; it is not a
warmed performance measurement. The gate's focused local regressions passed
5/5. Late remote-overflow rollback/recovery, trained scorer parity with native
CUDA, and warmed throughput remain open.

The four-rank late aggregate receive-overflow gate has now passed on the same
existing `v5litepod-4` TPU VM. It used donor
`7a64b79524ec0a81d7fa8c08bf0082639a9a8a40`, JAX/JAXLIB 0.10.2, libtpu
0.0.42.1, candidate capacity 2,048, bank capacity 8,192, and receive limit
6,143. The source overlay is identified by bundle SHA-256
`dba2ff01e0ad09f3283a8568f4f4896cd0d89dee6d8f50a4fa216e2358d6120e` over
base `7097303db205bdfb9f799d1795e3a76b1fb7316a`.

After request-2 preflight selected threshold 2,047 and placed 2,048 clean
records in A on each rank, the exact 6,143-record remote receive and the
6,142-record one-spare case both completed. The 6,144-record late receive
failed by one on owner 0 after its 2,048 local records had been collected.
All four ranks reported common fatal; A/B bytes and all controls except the
fatal field matched the post-preflight snapshot; histogram, epoch, and
threshold remained unchanged; and S4 emitted no jobs. Clearing only fatal and
retrying with the same compiled executable and exact-limit input succeeded.
The physical run recorded 27.42 s preflight compilation and 40.60 s round
compilation; per-call execution was 0.0048–0.0263 s. These isolated calls are
not a warmed search throughput measurement.

Receipt directory: `.tmp/late-receive-overflow-physical-v1/remote-receipt/`.
Report SHA-256 is
`fa47a97ee84135aab46d390a0ab01a7260977f1ff1942217ad73d296ae26dd99`;
fixture SHA-256 is
`31baf24a303038395059b89dd5ef7ba60933e0bdc8e182a5b0cf32185e354e10`;
round HLO SHA-256 is
`53594d1023bdea43676e82ee7660490949877c0a00256137f1e393da2162048b`;
preflight HLO SHA-256 is
`8bfa85dce88936c03a6d70f700cb4afbf9bfa3ca05d45d2e7fd6c69c65946ea1`.
This gate verifies late round rollback, no S4/S5 histogram commit, and
same-session recovery. It does not invoke the later frontier/history
publication boundary. Trained native-CUDA scorer parity and warmed
S1–S5 profiling remain open.

The late-overflow scenario was then replayed through the ordinary
`run_sharded_beam_depth` driver and its real compiled `CandidateRoundCall`
consumer on the same four physical v5e TPU devices. The source bundle is
SHA-256 `229418663adb8c737bc14c90dd9cf2043a2637c8833b68c76496c325cd1aabbc`
over base `7097303db205bdfb9f799d1795e3a76b1fb7316a`, with CUDA donor
`7a64b79524ec0a81d7fa8c08bf0082639a9a8a40`. Runtime was JAX/JAXLIB 0.10.2
and libtpu 0.0.42.1. S1/S2 production was a fixed ring replay fixture; this
isolates the ordinary consumer-to-publication boundary, not model inference.

Ring 0 completed without error and left 2,048 records in A on every rank.
Ring 1 completed without error and left 2,048 records in each A and B bank on
every rank. Ring 2 supplied the previously validated owner-0 overflow batch:
2,048 local candidates and 6,144 remote candidates against the configured
6,143 receive limit. All four ranks reported common error and stop on this
ring. The driver returned the identical published object at depth 0; all four
history stores remained empty; each frontier hash matched its pre-run value;
the final depth call count was zero. Pool epoch 2 drained to `Free`, with
`next_epoch=3`. The whole driver call took 0.924 s after compilation; that is
not a throughput result.

Receipt: `.tmp/late-receive-overflow-driver-v3/remote-receipt/output/`.
Report SHA-256 is
`93922b37a04d10a41642f082540fce7a95e9b7520b86b23ec81ea3adaca17dba`;
compiled consumer HLO is 18,677,360 bytes with SHA-256
`fe27491c4eb3dabb4410bbff44075a1178ae5b62f564f578d032eccabeef931a`; gzip
receipt SHA-256 is
`31a38e9a5b7b0b7c152290608da617a9d316649abe32c8eb0249a0d58dfadec0`.
This closes the ordinary depth-driver no-publication check for this
late-overflow replay. It does not replace the round-level exact-threshold
rollback test, and the trained native-CUDA score comparison and warmed
S1–S5 profile remain open.

The trained row-40 Cube555 search completed on the same four physical v5e TPU
ranks using the ordinary `run_sharded_beam_depth` path, checkpoint SHA-256
`2b540c3e396f7fb5710ccc44201a698740df1761495ee4059be706374e8e5ac2`, and
CUDA donor `7a64b79524ec0a81d7fa8c08bf0082639a9a8a40`. The task state SHA-256 is
`9852a9df60062e008fd1f207af0fb662d722f3c6e7f120f582db4e9d41232a34`; the
source bundle SHA-256 is
`eb48c098a51517df7c61b637e6ced5b0a1ccd5e4bf5db02ccf6d4f91be864a26` over
base `7097303db205bdfb9f799d1795e3a76b1fb7316a`. Geometry was 4 ranks,
beam 1,000, state length 150 (stored width 160), candidate/frontier capacity
8,192 per rank, 256 parents per ring, bank capacity 32,768, and receive limit
23,040. Runtime was JAX/JAXLIB 0.10.2 and libtpu 0.0.42.1.

The driver published three complete depths: 30 states at depth 1, 736 at depth
2, and 1,000 at depth 3. Every published state had exact reconstructed
history; the depth-1 set matched the CPU expansion exactly. The first-solution
attempt at depth 4 stopped without publishing another frontier. The returned
path `f1,-f3,f0,d0` replayed from the original 150 logical bytes to the goal;
final-state SHA-256 is
`f22b2e614e92d6453612b707385038300293d2cc292b148bc5335754b5ea30fd`. All four
ring slots drained to `Free` and the pool advanced to epoch 4. An independent
local receipt verifier confirmed the report, input hashes, published counts,
history replay, pool state, and solved path.

The cold driver call took 723.92 s (721.30 s in search steps); it includes
compile and full history/NPZ capture, and is not a warmed throughput result.
The receipt report SHA-256 is
`66ef7fc2e0b30ef920af8e3ad653e6c1d6347d18f8c7957d71ce4bd215f8b7a2` under
`.tmp/row40-trained-search-20261121-v1/final/output/`.

The trained numeric diagnostic used donor PyTorch CPU FP32 as reference; CUDA
execution was not performed. On 30,720 diagnostic candidates, 30,450 score
keys differed and the top-4,096 set overlap was 3,182. Thus the physical
trained-search path and replay are confirmed, but native CUDA/TPU score parity
and a paired quality comparison remain open. Warmed S1-S5 throughput and
architectural optimization also remain open.

The five-ring row-37 fixed-key gate was repeated on the same four physical
v5e TPU ranks after replacing the final global bitonic compaction sort with
stable 128-wide tile counts, prefix offsets, and scatter. The donor is
`7a64b79524ec0a81d7fa8c08bf0082639a9a8a40`; the source bundle is SHA-256
`d5d698af156fa0fddaec258d8e0af2e5bdbb4e9f3cd710b592e69ced1cf3a3e3`, based
on accepted bundle `c36fca808f9749f1477ac274ead28fc4499711d5e02dea698f88c8efa56fa878`
with the current compactor and gate support files. The compactor SHA-256 is
`20ae1cb0e8ea13cd8b62a685a0c4c9178c2326fbed92da6b2dda8028c09db978`.
Runtime was JAX/JAXLIB 0.10.2 and NumPy 2.5.5.

The physical run consumed row 37 depth 3 into depth 4 with fixed uint32 score
keys, K=4,097, five epochs, four reusable ring slots, candidate capacity
8,192, bank capacity 32,768, receive capacity 8,192, and 256 parents per
rank/ring. All 122,910 candidates were present with per-epoch source counts
`[7680,7680,7680,7680]` for the first four epochs and `[30,0,0,0]` for the
last. The pool ended at epoch 5 with every slot `Free`; slot 0 had been reused
for epoch 4. The exact A/B owner/shard multisets and logical union matched the
independent oracle, with 109,183 raw bank records, 101,904 unique union
records, and no duplicate Hash128 records inside an individual buffer.

The exact cutoff was 1,181 on every owner. Publication produced counts
`[1025,1024,1024,1024]`, 4,096 below-cutoff records plus one selected equal
record, 4,097 unique states, and 4,097 replayed history records. After
download, every array in the physical publication NPZ (`depth`, counts, rank
IDs, 150-byte states, parent indices, and packed routes) compared exactly to
the independently produced CPU-oracle NPZ. The run returned `exact=true`,
`status=complete`, and took 715.66 s including compilation, device execution,
and drain; compile time was not separated, so this is not a warmed throughput
measurement.

Receipt directory:
`.tmp/multi-ring-row37-physical-v5-prefix-scatter/collected-output/`.
Report SHA-256 is
`85f81906d498b7699227c9773845eb8bf2c0e20499be02d995ce64400af22a82`;
CPU-oracle publication SHA-256 is
`aef2bf3fe4b0b81a293d3fb992a8a0a21213a128869a6eedbe5b8ed3ccaf6fd2`;
physical publication SHA-256 is
`26c9f1c65b4cf337313dcc69f27b54973d41e1b81cf8a6145b8e6370fb2922c5`.
This closes physical multi-ring fixed-key acceptance for the current final
compactor. Trained row-40 execution/replay exists from the prior gate, but
native CUDA scorer comparison, paired quality, warmed S1-S5 profiling, and
the remaining host/history and HBM/ICI optimizations are still open.

The final-selection ABI was then bounded independently of the resident A/B,
candidate, and mailbox capacities. The ordinary `make_sharded_search_calls`
factory now requires compile-time `max_beam_count`; for Kmax=4,097 it derives
`selection_capacity=8,192`, passes both through final depth and selection, and
fails closed if the runtime beam or local selected prefix exceeds the bound.
The physical gate report records both values. Source head is
`working-tree@7097303db205bdfb9f799d1795e3a76b1fb7316a-final-selection-k4097-cap-v1`;
bundle SHA-256 is
`03ab3d5de3188e78db6a61fb087155880df31ac37eea2338927da07c22a5191d`.

On the same v5e-4 and identical row-37 fixed-key inputs, the five-ring gate
returned `status=complete`, `exact=true`. All 122,910 S2 candidate records
were captured over the same five epochs. Every array in the five S2 captures,
raw A/B capture, CPU-oracle publication, and physical frontier/history
publication compared elementwise equal to the previous wide-output run. The
ordered 4,097 states, parent indices, routes, and history therefore remained
unchanged. Exact A/B owner/shard multisets matched; the final cutoff remained
1,181; destination counts were `[1025,1024,1024,1024]`; all 4,097 histories
replayed; and pool slot 0 was reused for epoch 4 before all slots returned to
`Free` at epoch 5.

The bounded run took 705.11 s including compilation, execution, and drain,
versus 715.66 s for the prior wide-output run. These cold measurements do not
establish warmed speedup. HLO was not exported in this gate; warmed A/B
profiling and explicit compiled-shape comparison remain open. Local regression
suite: 31 passed, 1 skipped in 282.79 s. Receipt directory:
`.tmp/multi-ring-row37-physical-v6-selection-cap/collected-output/`.
Report SHA-256 is
`77c9069b5f02ad0fa8a7604fdc90414fffdccebfb830c342ea5003c4e9fbb207`;
physical publication SHA-256 is
`26c9f1c65b4cf337313dcc69f27b54973d41e1b81cf8a6145b8e6370fb2922c5`.
Trained replay with the bounded ABI, native CUDA scorer comparison, and paired
warmed throughput remain the next checks.

The trained row-40 competition search was repeated on the same four physical
v5e ranks using the bounded final-selection ABI. With beam/Kmax=1,000 the
selection capacity was 1,024. Source head is
`working-tree@7097303db205bdfb9f799d1795e3a76b1fb7316a-row40-final-selection-cap-v1`;
source tar SHA-256 is
`a1ddd3a9536a08c1beffef1992d5ab584ef998c9b12f8c1b60b33ef3e6c3dac1` and
manifest SHA-256 is
`4de9c39c5857c029b29bc9648b69228c61317b21c9647393ddf66ece5ffadb56`.
Checkpoint SHA-256 remains
`2b540c3e396f7fb5710ccc44201a698740df1761495ee4059be706374e8e5ac2`; row-40
state SHA-256 is
`9852a9df60062e008fd1f207af0fb662d722f3c6e7f120f582db4e9d41232a34`.

The gate published the same 30, 736, and 1,000 frontiers as the previous
wide-ABI run. All arrays in all three published frontier/history archives
compared elementwise equal to the prior receipt. At depth 4 the normal stop
returned `f1,-f3,f0,d0`; replay reached the goal with the expected 150-byte
final-state SHA. All four ring slots were `Free` at epoch 4. The run returned
`status=complete`, `exact_replay=true`. Cold search time was 675.66 s versus
723.92 s before the cap; saturated-input depth 2 fell from 23.20 s to 9.55 s,
and depth 3 from 16.98 s to 3.29 s. These are different from the requested
K=4,097 warmed profile and are not its speed acceptance.

The raw model-gate report has an empty `source_bundle_sha256` field because
the executed wrapper used the wrong checksum-filename suffix. The uploaded
tar and executed wrapper were independently hash-verified on the same VM;
the extracted code path was explicit. The exact run/source/report linkage and
this field omission are documented in
`.tmp/row40-trained-search-v2-final-selection-cap/execution_provenance.json`.
Report SHA-256 is
`bf637554417243cd1519339ea49a08675e06e2a27c41b169ed41a6bf19fec4c4`; the
provenance receipt SHA-256 is
`3d55e2f86cfcfcc4a4e2979f0baaed0386babcf47fa37096e2111a4953d1b13e`.
This validates trained replay and preservation of the accepted row-40
frontiers; the paired K=4,097 warmed profile and native CUDA scorer comparison
remain open.

### Warmed profile: wide final-selection ABI vs bounded `Kmax=4097`

On 2026-11-22 the same existing four-chip v5e ran two ordinary trained-search
profiles on the same deterministic Cube555 scramble. The pinned donor is
`7a64b79524ec0a81d7fa8c08bf0082639a9a8a40`; checkpoint SHA-256 is
`2b540c3e396f7fb5710ccc44201a698740df1761495ee4059be706374e8e5ac2`; dataset
SHA-256 is `c9e4d5f61378af1940be5501c581e9c898a1a29eba040035c3dd50ca75139e9d`;
initial-state SHA-256 is
`a2cc2b8b80d639c7f46d9238f3fdff5e43f078399fb0b392add3eda91698462c`. Both
used scramble seed `20261122`, Zobrist seed `349668`, beam 4,097, 192 parents
per ring slot per rank, six consumed rings at saturated depths, candidate
capacity 8,192, bank capacity 32,768, and receive reserve 17,280. The input
frontier was `[1025,1024,1024,1024]`; each measured depth processed 122,910
logical score slots and 196,608 padded slots.

The untraced saturated depth samples were 16.170806, 16.170865, and 16.170224
seconds for the wide-output path (median 16.170806 s), versus 6.604676,
6.603050, and 6.602831 seconds for bounded selection output (median 6.603050
s). That is 2.449x by paired median and meets the 8.1-second target. The
corresponding measured score-slot rates were 7,601 and 18,614 slots/s. These
are three warmed samples from one workload, not a distribution across tasks.
The first-depth cold totals were 682.891 s and 747.402 s respectively; the
64.511-second difference is not an isolated compile measurement. Both runs
completed depth 9 as `depth_limit`, published `[1025,1024,1024,1024]`, and
returned all pool slots to `Free`. A CPU meet-in-the-middle preflight found no
solution within eight moves, so this profile does not claim a solution replay.

This was an intentional source A/B, not byte-identical code: the capped bundle
adds the bounded final-selection ABI in `beam_depth_driver.py`,
`beam_final_cap.py`, `beam_final_compact.py`, `beam_final_depth.py`, and
`beam_final_selection.py`. The cap versions of those source modules exactly
match the manifests of the previously accepted physical row-37 fixed-key and
row-40 trained replay gates. All checkpoint, dataset, task, runtime, TPU
geometry, and non-patch workload settings were held fixed. The full manifest
comparison and per-run receipts are in
`.tmp/warmed-profile-pair-20261122/paired_profile_summary.json` (SHA-256
`05f8cdd1f3e444184bf2d6bf0f5a8e50e7379bdb0c49a88f0582df9d1c9e244c`). Source
bundle hashes are `01e6ccf6e31471b4336a2e0ec13d70a55e18abf031005653a862ff9648d5003e`
for wide and `287134dd46a01c6247721e0bdbb01c98cd7a6a61a39bfc43337e0ba13af8045c`
for capped selection.

The wide native XPlane trace is SHA-256
`7f6c687e5d35d10d876ac0d5da588200a82236ab7fb730bdd3e7bf2de7c51f85` (847,089,666
bytes); bounded selection is
`34f4e616266a357014098dcb02ff1b223034575610a2e0e858afbdef0adcb093` (838,284,187
bytes). The native XPlane scan confirmed four device planes and approximately
219,420 XLA Ops per device in the wide trace. The cap trace removed all
`u32[7,8388608]` sort-width occurrences and changed the bounded grouping arrays
to width 8,192. It still retained four `u32[8,8388608]` occurrences in
`%add_bitcast_fusion.2 = u32[8388608,11]`, sourced from
`beam_final_compact.py:82`. That is the remaining full-bank record matrix, not
the bounded selection buffer. The raw marker/event counts and trace SHA values
are recorded in
`.tmp/warmed-profile-pair-20261122/xplane_analysis_summary.json` (SHA-256
`2308baade2cd96033dfd5000d2e07ea25265d7d47228f59c6df1b18c26b5dc67`). A new
local compactor patch (source SHA-256
`f0e3c89747f066a1350538b0f49c1156e5c6d7651254ffb7fa40d9e04d94c1c7`) now
scatters bounded source IDs and gathers only selected records. Its abstract-HLO
regression failed before the patch on the 8,388,608×11 intermediate; the
focused command `python -B -m pytest tests\test_beam_final_compact.py
tests\test_beam_final_selection.py tests\test_beam_sharded_final_depth.py -q`
passed 17 tests in 127.41 s. The patch has not yet been compiled or run on
TPU. Per-rank coverage for the old cap
trace remains unresolved because XProf's full event enumeration was truncated;
trace-context entry alone is not treated as device-event coverage.

The report records 655,360 bytes of history copy and 2,064 bytes of
publication controls per depth. These driver counters are not a complete
host-transfer trace. Current JAX allocator high-water values are also not
hardware HBM peaks, and the pair has not established ICI bytes or stage
overlap. The compactor patch needs a physical rerun and native coverage before
this profile can close the architecture milestone.

The native CUDA scorer comparison remains unrun. This Windows executor reports
PyTorch `2.8.0+cu128` with `torch.cuda.is_available() == false` and zero visible
devices; `nvidia-smi` fails for lack of permission. No separate paid GPU was
started. Existing CPU-FP32 versus TPU-BF16 diagnostics remain intermediate
numeric evidence, not native CUDA parity.

The solved-hit audit also produced a local rollback change in
`beam_candidate_round.py`: S2 records are kept only if the full common stream
round returns without fatal. A failed ring restores its incoming solved arena
and controls, preserving hits from earlier accepted rings. The injected late
common-error regression failed before the change (seven current-hit words
remained in the arena) and passed after it: 1 passed in 10.69 s. Source SHA-256
is `482858d83b84842cd57683833ff7c4dc27c9788e9143a56b2a03d19ac343c10e`; test
SHA-256 is
`2e09a2507837cfade676921d138c6b85ccbb012f5a58a6e6860127aacaaef2a7`.
The wider candidate-round/solved-service run produced no final summary after
long silent waits and was interrupted. This change has not had its actual
late-receive-overflow hit case run on TPU; its physical gate remains open.

### Physical K=4097 gate after bounded bank compaction

The bounded compactor was compiled and run on the existing four-chip v5e-4
using the same row-37 depth-3 frontier and five-ring fixed-key workload as the
v6 selection-cap receipt. Donor is
`7a64b79524ec0a81d7fa8c08bf0082639a9a8a40`. Source head is
`working-tree@7097303db205bdfb9f799d1795e3a76b1fb7316a-final-selection-k4097-bounded-compaction-v2-solved-fatal-v1`;
bundle SHA-256 is
`c57074e0458e499e521fb4df31ed37bc92130382987a3d95e4c8b2e9dfaebb33` and
source manifest SHA-256 is
`b8310c43829446ea7fd72307986d56f1cd1fa191b3d9e1567aff4f04edd29c8b`.
The bundle updates the bounded compactor, the candidate-round solved rollback,
and the fixed-key parser regression, with their tests. In this fixed-key case
there were no solved hits, so the solved rollback is still not physically
exercised.

The physical report returned `status=complete`, `exact=true`. Four physical
TPU v5 lite devices processed 122,910 exact S2 records in five epochs with
counts `[7680,7680,7680,7680]` for each of the first four epochs and
`[30,0,0,0]` for the tail. All four pool slots were `Free` at `next_epoch=5`,
and slot 0 was reused for epoch 4. With 64 shards per rank, 32,768-record A/B
banks, and an 8,192 receive limit, the donor-order source-ring oracle produced
119,395 winners, then 101,904 exact owner/shard A/B records after dedup. The
physical A/B owner/shard multisets matched exactly. The final threshold was
1,181; 4,096 selected records were below it and one equal record completed
K=4,097. The published counts were `[1025,1024,1024,1024]`.

All six arrays in the physical frontier/history NPZ compared elementwise
equal to the independently generated CPU depth-4 oracle, including state
bytes, destination ranks, 64-bit parent indices, and packed routes. The gate
replayed all 4,097 histories and found 4,097 unique hashes. Its five S2
captures, raw A/B-bank capture, and final publication are byte-identical to
the previous v6 physical receipt, showing that the compactor change preserved
the selected result. The run took 709.78 s including compile, device execution,
and drain; it is not a warmed speed measurement.

Receipts are in
`.tmp/multi-ring-row37-physical-v7-bounded-compaction-20261122/collected-output/output/`.
The physical report SHA-256 is
`7152ddf461014e175c8a793b78eb95f452425e11f3cfc399f71c2ff0d035be3d`; S2
capture SHA-256 is
`aa2761886f8733e0577ed2e7568e531c600a1faceaf60e9415e58be3c6438842`;
raw A/B-bank SHA-256 is
`a91b377e03b41370d02c6c65294f5d6ac7bbe7dc7fb7befa55e88e97af33edae`;
physical publication SHA-256 is
`26c9f1c65b4cf337313dcc69f27b54973d41e1b81cf8a6145b8e6370fb2922c5`.
This closes the bounded-compactor physical fixed-key check for this geometry.
Late receive overflow with a solved hit, native CUDA scorer parity, and the
remaining warmed host/ICI/HBM profiling and optimization gates remain open.

### Physical ordinary-driver late overflow with solved-hit rollback

The candidate-round rollback is now exercised on four physical v5e TPU chips
through the ordinary `run_sharded_beam_depth` consumer. Donor remains
`7a64b79524ec0a81d7fa8c08bf0082639a9a8a40`. The run used source head
`working-tree@7097303db205bdfb9f799d1795e3a76b1fb7316a-late-receive-solved-rollback-v1`,
bundle SHA-256
`bd3439a8853e0d02e19b5384814fa650dc70d0272d39550ddcda648bb7b0d1b6`,
and source-manifest SHA-256
`51bf5fb9b8c69fe0a2933570f1e42c38e762c923d239249e1f64af3959788b49`.
The fixed fixture first accepted a diagnostic hit on rank 3 in ring 0. Ring 2
then staged a different diagnostic hit on rank 0 and hit the aggregate receive
limit: 6,144 incoming records against a 6,143 limit, one over. These hashes
are rollback sentinels, not replay-valid puzzle solutions.

The physical report returned `status=passed`, `exact=true`. After the late
fatal, the common error and stop flags were `[1,1,1,1]`; solved attempted and
found counts were `[0,0,0,1]`, preserving rank 3's earlier hit. Its exact hash
remained in the arena, while rank 0's fatal-ring hash was absent. No ring
produced S4/S5 jobs, the final materialization call count was zero, and the
published depth, frontier hashes, history object, and history lengths stayed
at their prior values. The one-slot outer pool drained to `Free` at epoch 3.
The consumer compiled in 44.835 s; the three-ring driver execution and host
checks took 0.934 s. HLO export is 18,700,115 bytes with SHA-256
`b4529390eacf2410ad4e2c929544fb4412315e7e9cf3ca1f4778a93454f41979`.

Receipts are in
`.tmp/late-overflow-solved-hit-v1-20261122/collected-output/output/`.
Report SHA-256 is
`2c57a63a65bfe8bd88d7d8b5582e0f3ebd2d5bba83f12e4420a622b31f4f2b89`.
This closes the physical solved-hit rollback case for late receive overflow.
Same-executable clean retry remains covered by the separate S3 recovery gate;
native CUDA scorer parity and warmed host/ICI/HBM architecture profiling remain
open.

### K=1M geometry and multi-tile S5 preparation

The static K=1,000,000 plan is recorded in `docs/TPU_K1M_SCALE_PLAN.md`.
At four ranks it reserves a 262,144-slot frontier per rank, 5,760 live
candidates per ring, an aggregate receive limit of 17,280, and 4,096 resident
records per logical owner shard. The conservative all-to-one-shard bound is
23,040 incoming+local plus 4,096 reserve, within the 32,768-record sibling
bank. The existing capacity regression also confirms the exact 2,048/2,049
reserve boundary at 30,720 local+incoming records.

The ordinary search-call factory now passes a configurable 4,096-record S5
chunk width through request, history, response, and receive paths; the default
remains 128. The accepted 128-wide exchange path remains unchanged; the
multi-tile path still stages 128-record DMA tiles. Receive compaction and the
response planner now accept the full multi-tile width. Local interpret and
JAXPR checks cover the changed paths, including 129 valid records across a
256-record snapshot and a 300-record response split into 256+44+0. The
profile gate keeps XPlane capture and full frontier/history export separate
from ordinary timed profiles.

This is local preparation only. K=1M has no physical receipt. The previously
used v5e-4 was absent on the last fresh instance lookup; no replacement VM or
new charge was started. The 4,097 fixed-key physical receipt remains the
existing regression. Before any K=1M acceptance, the current bounded
compactor, HLO memory analysis, actual allocator/HBM high-water, multi-rank
ICI semaphores, request-2 reasons, publication, and warmed model depths must
be measured on the already authorized v5e-4.

For every new external source-bundle launcher, stage the reusable helper from
the checkout at `benchmarks/beam_source_bundle_preflight.sh` beside the remote
launcher, outside the archive being verified, then invoke it before extraction:
`bash "$RUN_DIR/beam_source_bundle_preflight.sh" "$RUN_DIR"`. This is the
persistent source for the next launcher; it does not depend on `.tmp` artifacts
or on the not-yet-extracted archive. The helper strips CR bytes from the
checksum manifest before `sha256sum` parses the filename while still checking
the archive contents. A raw `sha256sum -c source_bundle.sha256` in a
Windows-authored runner can treat the filename as `source_bundle.zip\r`.

### K=1M trained search attempt and failure diagnostics

The existing four-chip v5e run used the ordinary trained-search path with
`beam_count=1,048,576`, 192 parents per ring, 4,096-record final chunks, the
`q555_2k_BEST.pt` checkpoint, and the legal scramble at depth 40 / seed
20261122. It was not a K=1M acceptance: the search published 30, 736, and
17,790 states at depths 1–3, then returned a common error on depth 4 with only
17,790 input states. The depth times were 550.897 s (cold compile and first
depth), 10.125 s, 3.813 s, and 17.876 s to the error. `jit(consume_local)`
tracing took 301.7 s. No saturated layer or K=1M throughput result was
measured. One compact depth-3 history sample replayed bytewise.

The multi-tile exchange's HBM count staging passed local tests and the
physical search published its first three layers after the fix. The failing
profile did not retain producer errors or terminal controls, so it localizes
the error only to the ring producer/consumer path before final publication.
The model-search gate now records lane-zero terminal controls on a profile
error and exposes `--capture-ring-controls` to record producer ring index,
live count, and error planes. That flag adds per-ring host reads and marks the
timing invalid. A follow-up source audit found the prior producer wrapper had
been attached to the local calls tuple after session construction, while
`run_depth()` reads `search_session.calls`; the wrapper therefore did not run
in the search. The gate now replaces the producer on the session's actual
calls object. A regression exercises that exact binding, and the compact
control regression passes locally.

The frontier gather's exact K=1M geometry is covered locally: the final
192-parent window of a 262,144-row rank returns 64 live rows and zero padding;
the observed 4,448/4,447-row depth-4 inputs return 32/31 live rows at ring 23.
This removes the previously suspected frontier-tail gather from the leading
causes, but does not diagnose the physical error.

The last v5e-4 node `tpubs-v5e4-accept-20261121` returns `NOT_FOUND`, and the
project/zone TPU VM list is empty. Its queued-resource record remains in
`SUSPENDED` with `stateInitiator=SERVICE`; Google defines `SUSPENDED` as the
requested TPU resources having been deleted and the request no longer being
eligible for allocation ([queued-resource states](https://docs.cloud.google.com/tpu/docs/queued-resources)).
The same allocation cannot be resumed; a new request would be required. No
replacement resource was started.
The saved Kaggle pair runner still hardcodes width 32,768, so it is not a
valid K=1M pair; its Kaggle-style per-owner top-K/all-to-all selection and
four-layer exact history also differ from the port's A/B threshold and full
publication history. The K=1M physical retry and paired measurement remain
pending an available authorized v5e-4.

## 2026-12-01 — Birth-aware final placement

The donor placement is in MultiGPUBeamSearch
[`3afd74a`](https://github.com/TryDotAtwo/MultiGPUBeamSearch/blob/3afd74a7354c0922546bbf9c2582063db5e14529/src/final_placement.hpp).
TPU search exposes it through `final_birth_placement=True` and the model gate's
`--final-birth-placement`. The ordinary default matches the donor's opt-in.
Selection freezes the exact top-K first. Each selected record retains its
original parent rank, parent index and move. Target quotas consume local
births first, then assign surplus in rank order. Within a destination, slots
follow the original less/equal, owner and winner order.

The placement exchanges two counts per birth and an error flag from each rank.
It reuses the bounded request, history and response paths and their atomic
publication checks. This keeps placement independent of the ICI lifetime
protocol. Request and history metadata may cross ranks. Full-state remote
payload is restricted to moves from surplus birth ranks into target quotas.
Response subepochs use the mesh-wide maximum live peer count and preserve a
common fatal decision even when there is no response to deliver.

The affected CPU suite passed all 19 cases. The full rank-sharded final call
published and replayed all winners for a balanced input and a one-record
surplus. The four-rank delivery check rejected an invalid birth on a single
rank before preparing send payload. The complete final graph lowered offline
with v5e hardware metadata at four ranks, K=1,048,576, 64 shards per rank,
32,768-record banks, and 4,096-record transport chunks.

Runtime performance still needs a paired v5e-4 measurement with the same
saturated input and checkpoint. The placement changes physical rank and slot
assignments. Compare later-depth history with the same mode on both engines.

### Direct local materialization

In birth-placement mode, final materialization partitions validated request
metadata before building any response bytes. A local request uses its uint32
target slot directly. The Pallas kernel loads its parent, applies the move and
stores a compact child in the private frontier. The full-width response record,
packing and transport remain on the remote branch. When the mesh has only
local children, it skips the remote branch completely.

Local targets and incoming responses use the same coverage map. The ranks
agree the error and whether either branch has work before starting any
frontier stores. Keeping Pallas launch order uniform allows the CPU TPU
interpreter to check uneven work across ranks. An empty rank runs the common
launches with no row DMA.

The two-device CPU TPU-interpreter check with race detection replayed mixed
local and remote children at slots 41605 and 107141, which share the same low
16 bits. It checked all 160 stored bytes, history words and coverage. The
all-local input made no remote materializer or response transport call.
A local/remote duplicate hit the same coverage map and prevented publication.
Both ordinary rank-sharded publication cases pass. The full current final
graph lowered offline with v5e metadata at K=1,048,576 on four ranks.

The model gate can compare host-ready K=1,048,576 results using
`--paired-kaggle-report`. The comparison checks input bytes, model, precision,
hardware and actual saturation before calculating the throughput ratio.
It records the distinct selection methods and backpointer transport scopes.

### S4 dispatch over ready shards

The resident S4 service now evaluates readiness for all shard pairs together,
then walks the ready shard IDs in their original ascending order. It shares
the readiness predicate with the single-pair claim and keeps the same busy,
receive-reserve and epoch-wrap checks at admission. At 64 shards a ring with
no work skips 128 per-pair claim and counter-guard calls. A ring with every
shard ready has the same claim count plus the queue preparation.

The 57 focused CPU cases and seven ordinary S3–S5 round tests passed. The
production shapes for 64 shards and 32,768-record banks lowered offline for
four v5e ranks. This dispatch change still needs a saturated hardware timing.

### Hot-loop profiling and sort workspace

In the archived v5e-4 K=4097 depth 9 trace, six ring consumers took 3.286 s
on each rank. S4 service covered 2.917 s of that interval, including 2.680 s
in its external compare/exchange calls. The archived implementation sorted the
full 32,768-record bank for each S4 job. The current ready-shard dispatch and
smaller clean/dirty sort spans change that workload. The earlier K=1,048,576
report has complete depth times and no stage timing.

The next sort change reduces each S4 compare/exchange record from eleven
planes to the eight source words and one original ordinal. An unsigned
sentinel ordinal orders padding after every live key, including an all-ones
Hash128. Both S3 and S4 can use the same prefix reconstruction. Keep the
current outer S4 span selection. Adding more sort widths inside each S4 span
would multiply the sort graphs before a fresh trace identifies their cost.

The packed S4 sort retains the score, uint64 parent, packed route and
original-ordinal tie order. A regression exercises the all-ones limit and
poisoned masked lanes. Targeted tests cover resident commit, exact request-2
histograms and final A/B union. The source C++ oracle agrees on the exercised
S3/S4 winner and mask cases. The full four-rank S3–S5 round lowers offline
with v5e metadata, 64 shards, 32,768-record banks, 8192 candidate lanes and an
aggregate receive limit of 17,280. Its largest sort uses the 9-plane workspace.

S2 indexes position-major Zobrist rows directly in VMEM. Its remaining
class gather takes the same four Hash128 words without the intermediate
position gather. CPU tests compare to independent hashes and goal flags.
The Cube555 S2 geometry (192 parents, 30 moves, 160 storage bytes) lowers
for v5e metadata. At S3, empty local and peer segments skip partitioning.
At pitch 8192, S3 chooses the first supported span covering the live count
from 128, 1024, 4096 and 8192. The returned peer pitch and neutral
tail remain canonical. Tests cover all span boundaries, incoming order and
late overflow rollback.

The paired K=1,048,576 command now enables birth-local final placement.
It pins the archived Kaggle engine and independently counts logical child
moves from committed backpointers outside the timing window. The test rejects
exchange between balanced ranks and accepts one move for one surplus child.
The paired result still requires a fresh physical execution.

### S3 coalesced collector writes

The prior round prepared local and incoming writes together, then applied
one aliased scatter per source. When sources share a short tail in a shard,
this can read and write the same 128-record bank tile once per source. Keep
the read-only plans and distributed acceptance. Drive one scatter with the
small per-shard extents and the original local and peer payload buffers. A
shard can visit each sibling's touched tiles once while applying source
extents in order. Retaining separate payload buffers avoids a new full-pitch
copy. Extra per-tile extent checks trade scalar work for fewer bank DMAs;
the physical benefit depends on how often writes share tiles.

Replayed the first captured S2 ring of row 37 depth 4 from the physical
four-rank v5 prefix-scatter run. An independent Hash128 and S3 winner oracle
produced 29,793 records. All eight words per record, order, bank tails and
controls matched in CPU Pallas interpretation on the four owner inputs.
From empty banks, this input addresses 1,055 destination tiles across the
four ranks with separate scatters and 287 with coalescing. Those are counts
of addressed bank tiles. They exclude source DMAs and elapsed time. The
focused 39 collector and exchange cases also passed, including the shared
destination tile, source-tile crossing, sibling split and overflow rollback.
The shared-tile case passed the TPU DMA interpreter with race detection.

Request 2 now forwards the production canonical-tail setting into both
forced S4 drains. With the neutral tail established at depth reset, the
commit updates only the tile span covering old or new live records. In the
distinguishing CPU fixture, each of four commits wrote 256 slots instead of
512, with byte-identical winners, canonical tails and active histograms.
The raw-input default still canonicalizes the entire bank. Forced request 2
and the coalesced collector lowered offline for the v5e production geometry.

### Bounded periodic S5 snapshot

Use the maximum active score-row count to choose the smallest compiled score
span among 0, 128, 1024, 8192 and full capacity. The zero branch skips the
score rows. With a count of 8192 in the K1M geometry, the snapshot scatters
up to 524,288 logical positions per rank instead of 2,097,152. The reduction
still computes the maximum of the active sibling CDFs, publishes the same
padded histogram, and leaves the exact request-2 Hash128 union unchanged.
No performance inference follows for occupancies above 8192.

CPU checks covered equal keys, inactive counts and poisoned tails, every
span boundary and the ordinary periodic admission path. The integrated
S3–S5 production round with these changes lowered for four v5e ranks at
K=1,048,576. Compilation and warmed runtime still require TPU hardware.

### Packed S3 send buffer

S3 already splits remote winners in stable destination order. Its old ICI
adapter expanded the compact stream into a full candidate-capacity array
for every peer. Keep one send buffer and align each peer's start to 128
records. The count block still travels on ICI; sender-local scalar metadata
supplies the corresponding start. Keep the existing snapshot shape and
receive ordering so collector admission retains its verified input ABI.
This reduces send workspace and repeated index gathers. It adds one scatter
and a sender offset to the DMA address. An asymmetric DMA-interpreter test
can distinguish the layout before a physical timing of this change.

The DMA receive side now writes each snapshot directly to its source-rank
slot. This preserves the collector's source order without a full-payload
reorder after the exchange. The production 8,192-lane shape stages 268 KiB
of send payload per rank, down from 768 KiB. The four-rank DMA interpreter
matched all eight words, counts and neutral tails with race detection for
asymmetric, empty and partial segments. The targeted S3/exchange suite
passed 57 cases. The production four-rank collector lowered offline with
the packed shape and without the receive-rank reorder. Neither check
measures physical ICI time.

### Birth placement in the paired measurement

Use the `codex/beam-final-placement` donor branch (`3afd74a`) when
checking balance-only frontier movement. The donor's default branch does
not include this placement revision. For the 2× comparison the TPU CLI
now selects this path automatically when supplied a Kaggle report. A
standalone fixed-frontier measurement can still select either path. Check
the sum of surplus children from committed backpointers outside the timed
interval. This distinguishes local materialization from sending frontier
payload to all balanced destinations. It does not measure metadata ICI or
the time spent in S3 exchange.

On CPU the ordinary sharded final published the exact child bytes and
history with zero movement for balanced births and one move for a
one-child surplus. The paired comparator rejected reports with excess
moves, missing evidence or disabled placement. The combined benchmark and
final placement suite passed 45 cases.

### Packed producer-to-consumer window

Keep the rank-sharded, window-leading candidate arrays returned by the
producer as a single pytree. The existing bounded loop can take each ring
directly without dispatching per-ring slices from the host or rebuilding
the window inside the consumer. The tuple path remains for producers that
deliver rings individually. Keep the lifetime fence on the complete
outstanding window so an error or stop cannot release data still in use.

The scheduler and pool passed 26 tests on four CPU devices, including
ordered bytes across five rings with a partial window and donation. The
normal v5e factory lowered at K=1,048,576 with eight rings per call. The
producer returns the `[8,4,8,8192]` word array directly and the consumer
uses dynamic ring extraction without a full candidate-word concatenate.
Lowering shows removal of the round trip in the program representation.
Physical memory use and wall time still need measurement.

### Direct S3 owner split into the ICI source buffer

The CUDA compact-wire experiment on two RTX 3060s cut candidate bytes by
25%, with no speed gain on its balanced K=524,288 cases. Porting those
24-byte records would add pack/unpack and would have to prove traffic savings
on the TPU's tiled layout and valid parent/score ranges. Keep the full meta8
payload for now. The ordinary TPU split already computes each record's
position within its owner, which can address the aligned ICI buffer directly.
This should remove one full-width scatter and the lifetime of the intermediate
remote prefix. Compare with an independent per-owner byte oracle and inspect
the production lowering before attributing a performance gain.

The direct split and collector passed 46 targeted CPU cases. A four-rank
DMA-interpreter check compared every word against a NumPy oracle with
interleaved owners, local and remote live records, empty peers, and partial
aligned segments. The v5e StableHLO for an 8,192-record S3 split contains
one scatter to the 8,192-column local output and one to the 8,576-column
wire. The ordinary S3 collector also lowered with the 64-shard, 32,768-bank
production geometry and a 17,280 receive limit. Device elapsed time and
peak allocation still require the physical test.

The paired runner can now query memory estimates from the executable
handles created by its ordinary JIT after the timed interval. This can
locate a large cold-compile allocation without a duplicate compile or
measuring a separate workload. It reports compiler arguments, temporaries,
outputs and aliases separately from device allocator high-water. The CPU
benchmark suite passed 38 cases, including same-handle discovery and the
unchanged number of depth calls. TPU runtime support remains to be verified.

### Physical v5e-4 pair, 2026-12-01

Freeze the tested production path and run the full paired fixture before
changing final publication again. This observes the bottleneck at the
actual million-state width and avoids paying for a separate synthetic
compilation. A no-solution or underfill on the reference fixture is a
useful first result but cannot qualify the 2× claim.

The saved Kaggle kernel metadata identifies
`kamilla1158/cayleypy-cube555-tpu-beam-q`; the notebook imports the saved
`jax_beam_spmd_v_only.py` engine from the Cube555 TPU artifacts. The pair
uses that engine with the common `q555_2k_BEST.pt` model and a fixed frontier
of 262,144 states per chip. The notebook's default model and beam settings
are outside this pair. One v5e-4 allocation runs both engines sequentially.

The first physical paired compile reached the ordinary owned consumer and
Mosaic rejected the dynamic source slice in the packed S3 DMA. It could
not infer alignment from a scalar-prefetched peer start. Every start is
the exclusive sum of 128-record-rounded spans, and each transfer begins
at an integer tile within that span. Supply that invariant at the packed
DMA slice and retry only the TPU engine on the same allocation. This
distinguishes compilation of the actual ICI kernel from offline lowering.

The reference finished on four physical v5e chips with all four ranks at
262,144 unique live outputs. Median host-ready warm depth was 1.650439 s
(samples 1.650439, 1.650160, 1.650463 s), so the paired target is 0.825219 s.
Its reported compile interval was 83.602775 s. The independent native
scorer comparison also completed on this VM. Across 131,072 identical
parents, four v5e chips delivered 336.304 useful dense TFLOP/s (42.68% of
aggregate BF16 peak) through device-resident score keys and status. The
retained LibTorch CUDA run measured 17.661 TFLOP/s (41.06% of the FP16
reference peak) on one RTX 3070 Laptop GPU. Native FP16 and TPU BF16 score
keys differed. Best-move agreement was 92.37%, and the diagnostic
pre-dedup top-4,096 overlap was 3,753. Those are scorer measurements,
with complete search timing and fixed-key selection tested separately.

The corrected packed DMA compiled and the normal TPU path published all
1,048,576 children, with 262,144 on each rank and eight sampled history
links replayed. Births and destinations differed for 4,567 children,
exactly the summed surplus across birth ranks. The warm host-ready times
were 20.182730, 20.179146 and 20.181992 s, each without a backend compile
event. First synchronized call took 235.197 s including compilation. The
paired speedup over the participant engine was 0.08178; the remaining gap
to the 0.825219 s target is 24.46x. The pre-window historical run took
792.8 s at the same width with a different implementation and input.

The complete-depth sample cannot identify whether the remaining time is
ring service, child materialization, or publication. Keep the compiled
path and the exact paired input, and measure a single warmed depth with
separate phase boundaries and device trace. This adds a synchronization
and profiler overhead in the diagnostic run, so retain the untraced
pair as the speed reference. If the trace truncates, use its coverage to
select a smaller window and retain the synchronized phase durations.

The separate physical row 37 comparison completed with exact 122,910
candidate records in five rings (last counts `[30,0,0,0]`). The raw A/B
banks had 109,183 live records and their logical owner/shard union had
101,904 records, with 7,279 duplicate hashes across the two banks.
Threshold 1181 was common to all ranks. All 4,097 ordered records and
their full histories replayed exactly. The fixture checks the corrected
S3 ICI code with the ordinary one-ring consumer and legacy final
placement. The K1M pair separately exercised eight-ring windows and
birth-aware final placement. On the K1M first call, events recorded
89.108 s in backend compilation of the owned ring consumer and 63.731 s
for the final program; the sum over all compile events was 160.594 s.

The native warm profile captured all 171 windows per rank. With separate
readiness barriers the wall time was 20.190 s, including 18.825 s for
ring service and 1.331 s for finalization. Rank 0 recorded 11.279 s
in `jit_assemble_window_local`, including 11.201 s for the Stream2
Hash128/goal call, and 7.264 s in `jit_call_owned`. These are rank-local
event sums, not totals across devices. The current S2 does 160 loop
iterations per candidate tile. Attempt a batched gather and XOR
reduction over positions while preserving the existing parent/move
enumeration, palette groups, mask and comparison of padded bytes.
This spends more VMEM per tile than the scalar loop. Offline lowering
and CPU bit-exact results can rule out shape or semantic regressions,
but only the same physical pair can confirm the expected throughput.

The same trace recorded 2.709 s in the solved collector on rank 0.
The full depth published, so there were no accepted hits under its
first-solution policy. The solved service already calculates the count
and attempted-counter overflow before the collector. Use that count to
skip rank-local record packing and the serialized append when there is
nothing to accept. Preserve the existing collective order even when only
one rank has hits, and preserve previously accepted rows on every branch.
This change is independent of the hash and needs its own timed comparison.

The S2 tile comparison passed on a real v5e chip for parent counts 192,
137 and zero. All four hash planes, exact goal flags and the validity
mask matched the preceding implementation; the fixture includes a known
hit. The saturated tile took 8.419 ms before and 0.295 ms with the
position layout folded. Mosaic needed explicit OR/XOR trees and the
center in an aligned `[positions, candidates]` uint32 tile. The previous
offline lowering did not prove support for the final device layout.

With the vector S2 kernel, the same K1M input completed at 9.082088 s
median (9.082521, 9.082088, 9.079084); its first synchronized call took
224.167 s. The published counts, sampled replay links and complete
birth-to-target audit matched the earlier geometry, including 4,567
cross-rank children. The benchmark receipt was complete before a shell
launcher error. Separate immutable launcher paths now preserve their
terminal status when another variant is staged.

In finalization, the trace attributed 0.505 s of 1.331 s on TPU 0 to
streaming target marks. Try a private per-target count scatter and
array-wide duplicate check for valid chunks. Retain the ordered
Pallas path for malformed chunks and its first-bad ordinal, reason,
and private prefix. This adds one capacity-length scratch vector per
call, which must pay for itself against the previous row-by-row DMA.

The small CPU integration run exposed two pre-existing configurations.
The factory default without a live bound selected two padded peer
segments even for a two-rank mesh. Cap that default by the number of
available peers while preserving declared live/receive contracts. Set
the existing float fixtures to valid score-domain geometries so the
benchmarked computation and strict production domain check are both
covered. The physical four-rank K1M settings specify their live and
receive capacities explicitly and do not depend on this default.

The public search factory and ordinary Cube555 runner use parent-rank
placement by default. The paired physical runs already exercised that
placement. The owner-ordered fixed-key fixtures request the old mode
explicitly so their exact published-slot oracles stay reproducible.

The K1M trace shows four full-buffer copies per ring after the S4
admission conditional, totaling 0.558 s of TPU 0 events. Fold admission
into the ready-shard mask so the same loop executes zero iterations on a
refusal and fatal agreement still runs. This computes ready controls even
on refusal, in exchange for giving XLA one bank carry. Check the lowered
copy schedule separately before attributing a runtime gain.

On the same one-million-state input, the solved fast path completed in
6.356890 s median and the addition of the vector final coverage check
reached 5.842013 s. The first synchronized calls took 219.474 and
220.148 s, respectively, including compilation. Both published all
four quotas and moved exactly the same 4,567 surplus children. The
physical solved probe covers an empty round, one accepted hit on one
rank, and one rejected hit. The final coverage probe compares all
output words with the ordered implementation on valid indices,
duplicates within and across chunks, and a uint32 out-of-range index.
Its valid 16,384-row chunk took 0.332 ms versus 6.993 ms. The new
interpretation guard for JAX's threaded TPU simulator retains the old
ordered kernel there and does not affect compiled hardware calls.

Two further local changes follow measured device work. Rank 0 spent
0.292 s in row-at-a-time final materialization. Try tiled gathers of
parent bytes and move permutations with packed-word stores. The fast
path must pass exact-byte and malformed-request comparisons before a
physical run. It trades repacking and a tile-sized intermediate for
fewer sequential DMAs.

Both pressure rounds spent about 167 ms each in the exact A/B histogram.
Ordered winner records are unnecessary for this consumer. For strict
sorted unique prefixes, count both banks and remove the larger key for
each matching Hash128. That leaves exactly the minimum key counted once.
Keep the sorted-union fallback for unordered inputs and preserve the
fatal checks and subsequent clean and retry. This reduces record
materialization, with no change to the pressure epoch or S4 policy.

The S4 ready-mask variant completed three untraced warmed K1M depths in
5.644880, 5.644640 and 5.644377 s on the fixed input, with 218.680 s for
the first synchronized call. The four quotas, eight replayed links and
the full 4,567-child movement matrix matched the coverage-only run. The
local ready-shard case verifies both no mutation and no jobs when an
otherwise ready pair is refused. The admission/history test group also
passes request 2 and publication rollback/retry. The wall-clock gain
over the coverage-only run was 0.197 s, smaller than the old copy-event
sum.

On the profiled S4 variant, the same layer spent 4.807 s in the ring
phase and 0.822 s in final flush plus materialization. Commit and host
history drain took 9.28 ms and 2.38 ms. The traced layer elapsed 5.664 s
before trace export, near the untraced 5.645 s median. Keep working on
resident S3/S4 and exact pressure data movement. Eliminating host history
wait alone does not materially close the gap to the 0.825 s target.

The new trace has 171 consumer windows per chip. Between the two traces
the sum of rank-0 copy events stayed near 1.54 s. The old HLO shows four
64 MiB A/B copies per ring in the S3/S4 boundaries, or 341.5 GiB of
copied payload per rank at 1366 rings. Renumbered events with similar
frequency and time remain after masking S4 readiness. The compact new
trace does not prove their exact shape. The 0.197 s paired gain is real;
its cause is open.

For the next residency change, first test a rank-local HBM reference
inside a bounded sharded consumer. S3 should reuse the approved append
ranges and S4 should update one selected sibling. The reference should
never change on refusal. Keep the existing explicit Pallas alias path
if references cannot lower with the collective order and HBM constraints.
This is a larger change than adjusting masks. Its evidence needs to show
that full-bank copies vanish on all ranks, plus byte equality, the
request-2 epoch and retry across a reused window. A clean XLA lowering
alone does not establish physical aliasing.

The combined direct pressure histogram and packed-word local materializer
passed the physical preflight: all local state bytes for live counts 0,
137 and 256, the error no-op, an exact 1,313-key histogram including an
unordered bank, and an invalid-count failure. The paired K1M depths
took 5.917138, 5.917878 and 5.918491 s, preserving all quotas, eight
replayed links and the 4,567-child movement matrix. The first synchronized
call took 222.828 s. The two changes together regress by 4.8 percent
relative to the retained 5.644640-s S4-ready bundle. Roll both back in
the ordinary code and keep the frozen experimental sources and receipt
in the iteration folder. This result does not isolate the slower change.

The Flex-start resource was released after physical acceptance and the
baseline, experiment and compact trace reports were copied. At 21:13 UTC
the TPU node and queued resource were absent from the provider lists.
Direct lookups independently returned `NOT_FOUND` for both.

The next change isolates the S3 bank commit. The existing coalesced Pallas
scatter aliases both bank inputs to its outputs, but the caller selects
whole banks across an outer accepted/fatal conditional. Feed the common
agreement into the small extent table instead. On a refusal every extent
ends at its start, so the aliased call has no bank DMA to issue. Select
only the small controls, retaining counts and the sticky fatal lane.
The larger per-source fallback keeps the old guard. This costs one
no-work kernel launch on a fatal round. It keeps the admitted write
order and makes the bank output single-path for the usual 4/8-rank
geometry. Compare traces of the real commit before and after, as XLA can
still copy at a different live-range boundary. In parallel, a small Ref
probe will decide whether the next S4 change needs a new bank layout.

The real packed S3 entry point lowers at 64 shards per rank and 32,768
records per bank on the abstract v5e target. The four-rank preimage has
one bank-valued `stablehlo.case`. The new four- and eight-rank lowerings
have none and retain both explicit bank operand aliases on the Pallas
call. The shared-fatal fixture now has valid planned writes to both
siblings on the healthy rank and verifies byte-identical banks and
control padding after a refusal.

The separate HBM Ref probe wrote two distinct `[1,128]` tiles per rank
inside a two-iteration `shard_map` loop. TPU interpretation with race
checks matched all 2,048 words. Offline v5e lowering contains an
explicit bank alias inside the loop and a donated entry argument.
Generic CPU interpretation did not update the Ref in this configuration.
Even the correct target lowering cannot determine whether the physical
allocator inserts copies. Favor the existing explicit Pallas alias ABI
for the first S4 writeback so the test characterizes residency without a
simultaneous migration to Ref state effects.

For this S3/S4 packet, use one Flex-start v5e-4 for the ordinary driver
overflow check and the paired K1M timing. Compare the frozen preimages
of only the modified modules with the new writeback on identical code,
weights, state bytes, ring geometry and VM. A complete warmed regression
will outweigh a cleaner lowering. The S4 writeback adds a transfer of
the selected private prefix, so the prior paper copy count does not
predict the full-layer gain. Retain the queued duration limit and
release the resource after the existing gate and the pair finish.

The four-rank S4 lowering at the production capacities has no full-arena
conditional values and one Pallas writeback with four arena aliases. Local
byte checks cover both private-bank tails and compact histogram fringes,
including a disabled writeback, and the three ordinary S3→S5 round checks
pass. A frozen three-module preimage supplies the paired control. Use the
same benchmark, reference manifest, input, other modules and v5e-4 runtime
for both variants. Keep the native participant baseline at 1.650439 s from
the exact archived engine and input. This pair measures the S3/S4 patch;
the 2× comparison requires a fresh physical pair when the target is met.

Compare the two timed variants' complete published frontier and current
history digests in destination order. Compute the digests after the last
timed depth. The existing sampled replay still tests state reconstruction.
The digest check distinguishes byte changes outside that sample from an
unchanged publication and keeps the 160 MiB frontier read out of timing.

While the resident packet runs, prepare two separate follow-up experiments.
The retained trace places the vectorized S2 hash at only 0.125 s on rank 0.
It puts one per-ring S5 control exchange at 0.263 s summed on that rank,
where more than one device's progress can determine the wait, and the full
final call at 0.822 s. Try one unsigned lane-zero collective reduction at
the existing S5 control boundary. Preserve each logical stage of agreement;
lowering to an all-reduce will not by itself establish lower device time.
Independently test whether capped final selection can read resident tiles
directly, keeping owner and tie prefixes and full ordered records. Baseline
whole-depth receipts and the ordered fixed-key fixture will decide whether
either experiment changes semantics or timing.

The new physical mixed overflow gate passed on four v5e chips. With 6,144
incoming records and a limit of 6,143, all four ranks reported fatal and
preserved both A/B banks and the accepted frontier/history. The accepted
hit survived and the staged hit from the fatal ring was excluded. The
current K1M half of the pair completed at 4.493455 s warm and 210.304159 s
for the first synchronized call including compilation. It published all
four 262,144-entry shards and moved exactly 4,567 children. The old half
still needs the full-byte digest comparison before acceptance.

If the exact pair passes, capture one warmed retained-variant profile to
discriminate between the proposed request collective and bank-state
branch split. The retained previous trace assigned 4.807 s to rings;
subtracting the 1.151 s wall gain does not assign the remaining cost to a
specific kernel. A new coverage-complete device trace can distinguish an
actual reduction in full-bank copies from changes in other S4 work. The
first synchronized call of the second half of the pair can reuse the
first half's persistent cache and cannot be compared as equally cold.

On `tpubs-v5e4-resident-20261202`, the paired preimage median was
5.638608 s and the resident-packet median was 4.493455 s (1.25485×;
20.31% shorter). The ordered full-frontier and history digests matched
over 1,048,576 survivors, including packed owner/source and parent words.
Keep the S3/S4 packet. The terminal launcher status was 127 from the
final shell label after the successful `compare` stage; the reproducer
now uses `stage=series`. The participant comparison still misses the
0.825219 s target by 5.45×.

The retained 4.493 s build's warmed trace has 3.648830 s in S1–S5 and
0.822273 s in finalization. The preceding trace had 4.806591 s and
0.822253 s respectively. Exercise one change at the remaining preflight
boundary on this same VM: put the unchanged, globally agreed request-2
path in a zero-or-one-iteration loop, letting normal requests manipulate
only controls. This keeps the dirty drain, exact union, clean drain and
retry intact. Target lowering removes four bank-valued conditionals
from outside the cold branch, but a zero-trip loop can still incur copies
in the compiler's buffer assignment. Require a new physical late-pressure
pass and exact full K1M publication, then compare untraced throughput
with the 4.493 s build. Keep the separated variant only if runtime improves.

Both native traces contain 171 owned ring windows and the final program on
each chip. Rank-0 `copy` event time fell from 1.541716 s to 0.480031 s.
These are per-device event times, not measured ICI/HBM bandwidth. Current
XPlane source metadata places `conditional.451` in the outer request
dispatch in `beam_stream3_preflight.py`. The two repeated 16-MiB histogram
copies together accounted for about 0.138 s on each rank. The name-only
guess for `beam_s5_request_exchange.16` was incorrect. The source stack
places it at the common S4 fatal agreement in `beam_s4_s5_service.py`,
where it is 0.156 s on rank 0 after the residency change. It can wait for
actual S4 work on other ranks. The separate post-receive S3 `pmax` probe
does not target that event and is not a candidate for this physical wave.

The isolated preflight split passed the physical late-receive overflow on
the same VM and matched both complete publication digests at K1M. Its
three synchronized warm depths were 4.215764, 4.214036 and 4.217486 s.
The first synchronized call including compilation was 204.111559 s.
Retain the split in `beam_stream3_preflight.py`. End-to-end median for
the wave improved 5.638608 → 4.215764 s, or 1.33751× throughput, with
all 1,048,576 records and the same 4,567 remote children. The participant
engine still has a 2.55× shorter warm depth and the target needs a further
5.11× improvement. The exact reports and full native trace are under
`.tmp/k1m-current-physical/received/resident-pair-20261202/`.

The fixed-key logical order and physical overflow proof do not resolve
native trained search parity. The distinct native test is the existing
ordinary `graph.beam_search(backend="native")` on the Cube555 row 40,
with one graph-bound ResMLPQ, all 30 moves, K=1000, four steps and no BFS
touch. Its path should replay to the exact byte goal in four moves. The
local Windows/isolated scorer can compare scores, but the full donor
executor needs Linux with CUDA/NCCL and WSL was inaccessible.

The installed preflight split passed the focused ordinary final-flush and
publication-replay tests. After retaining the reports and native trace,
deleted the test allocation. At 2026-12-01 21:58:24 UTC separate provider
GETs returned `NOT_FOUND` for both its TPU VM and queued resource.

## 2026-12-02 — Participant reference and local child permutation

The saved notebook metadata identifies `kamilla1158/cayleypy-cube555-tpu-beam-q`.
The downloaded engine and model-source digests match the paired benchmark
receipt. Retain the 1.650439 s warm v5e-4 result at K=1,048,576 and the
0.825219 s target. The participants' engine uses a per-peer quota, hash64
deduplication and owner-local top-K. Reporting full-layer time on the same
input complements the separate exact fixed-key donor comparison.

Test the established Stream2 packed-word gather in final local child
materialization. The existing resident kernel spends about 0.292 s per
profiled layer, including one parent read and one result write per child.
Replacing its quadratic select/reduce can reduce vector work while keeping
the validated byte DMA and target placement. The alternative of batching
several parent DMAs could also reduce wait time, but changes lifetime and
scratch reuse. Evaluate the gather alone first on the Cube555 geometry.
Require exact output bytes with partial tiles and distinct parent bytes, and
successful v5e lowering. If it passes, the next physical pair can determine
whether permutation or DMA dominates this kernel. This only addresses a
fraction of the required whole-layer speedup.

The packed gather passed the focused 129-request test with an independent
NumPy permutation, untouched destinations and zero padding. The interpreted
two-rank direct-local/remote publication regression also passed, along with
the diagnostic materializer suite (11 tests total). The 262,144-parent
Cube555 geometry lowered to the abstract v5e target with the same uint8
HBM output alias. Both runtime speed and the TPU compiler's final layout
selection still need the physical pair.

### Wider rounds with the original reservation rule

Use a larger physical sibling for the 512-parent ring before considering
an actual-demand admission policy. K1M then uses 512 rounds instead of
1366. With 30 moves and four ranks, the local bound is 15360, the aggregate
receive bound is 46080, and the normal resident reserve is 4096. The sum
fits a 65536-record sibling exactly. The rank-local banks grow from 128 to
256 MiB. This choice preserves the pre-S3 pessimistic reserve and exact
request-2 sequence. Sending records before admission and then reserving
actual per-shard demand could use the smaller bank, but would change the
pressure trigger and require proving equivalent ordered selection.

Keep the current geometry as the control. Check the enlarged S4 sort and
logical A/B union, including widths above 65536, plus the ordinary composed
preflight and final lowering. Keep small live sort spans available so
empty bank capacity alone does not dictate the typical sort cost. Physical
selection, pressure and latency at this new geometry remain separate gates.

Implemented the shared bank ceiling and threaded the resolved width through
the ordinary model runner. The K1M planner accepted 512 parents at exactly
65536 records of capacity and rejected one more resident record. The exact
A/B histogram test crossed a 65536-record live span with a duplicate split
between the two banks. It counted the lower score once. The focused local
suite passed 12 cases. The composed four-rank round and ordinary finalizer
both lowered to v5e with 65536 records per bank.

Start the physical comparison at 448 parents. This needs 13440 local and
40320 incoming records, leaving 11776 for a resident sibling, including the
4096 planned reserve and 7680 extra for skew. At 512, a shard with both
siblings above 4096 can legitimately fail at the exact retry. The 448 setup
uses a 16384 source pitch and 64K bank and reduces the number of logical
rings from 1366 to 586. Compare full depth time on the existing K1M input
with the 4.215764 s retained run. Source dedup boundaries depend on ring
geometry. Require both publication digests to match when comparing
optimizations at fixed geometry.

The first physical attempt compiled the 64K consumer and reached final
delivery. Mosaic rejected the experimental packed gather's vector reshape
in the local materializer. Restore the physically accepted permutation and
retry on the same chips and input. This isolates the wider rings and leaves
materializer changes for a separate like-for-like comparison.

The corrected wide run completed all three timed K1M depths with a
3.835751 s warm median, down from 4.215764 s. The work per logical
ring grew along with the source pitch, so the 57% reduction in ring
count gave a 9.0% wall reduction. Next isolate selection from resident
A/B tiles. The previous native trace assigns 0.822 s to all final work.
Reading only useful tiles could reduce that figure by removing bulk
layout copies. It may add repeated DMA for fragmented selections. Keep
the wide ring, model, input, and receiving routes fixed. Accept only if
the full ordered frontier and history digests match and the gain exceeds
the warmed spread.

The wide baseline recorded 3.835751, 3.835044 and 3.835994 s, with no
backend compile events in these samples. The first synchronized call was
245.266587 s including compilation. It published four shards of 262144
survivors, replayed eight sampled links and sent 4565 children in final
balancing, the minimum for that placement. Runtime allocator peak was
4.291 GiB on the busiest rank. The compiler reported 12.611 GiB of
temporary space for the final executable; allocator and compiler report
different scopes. The corrected receipt and the initial layout failure
are preserved in `.tmp/k1m-current-physical/received/wide-20261202/`.

The separate live-tile selection passed on the same chips with exactly
matching ordered frontier and history digests. Median warmed depth
was 3.600135 s, a further 6.14% reduction. Keep this selector. Profile
one warmed depth with this variant to separate remaining ring work from
final delivery. Reuse the frozen source plus overlay for the trace so
the consumed program can hit the persistent cache. The trace's barriers
and export are outside the paired warm timing. Compare to the old trace
with explicit scope and per-rank coverage before picking another kernel.

The wide native trace covered all 74 owned windows and the final module
on all four chips. With profiling barriers, rings took 2.629556 s and final
flush/materialization 0.949517 s. Rank 0 spent 2.239689 s in the ring
consumer alone. Test the prepared S4 tiled merge on top of the accepted
selector. The prior source-attributed trace put about 0.51 s in A/B merge,
including request 2. The wide trace still places the dominant work in
the ring consumer. The new merge co-ranks tiles before moving whole rows,
which can trade search work for fixed plan/merge overhead. Keep the wide
schedule, final selector and bytes fixed. A matching full output plus a
warm time gain establishes the net benefit even if nested trace events
cannot be added to assign the gain to a particular call.

The bounded factory now selects these same tile kernels in the ordinary
final call. The unbounded diagnostic path keeps its existing ABI. Kernel
bodies match the physical overlay exactly. The affected CPU integration
suite passed 35 cases after wiring, including sparse tiles, exact tie
order, 64-bit parent words, fail-closed caps and sharded publication.
The physical candidate's warmed runs were 3.599726, 3.600135 and
3.600281 s. Its 148.380014 s first synchronized call reused the ring
executable from persistent cache. The final compiler temporary estimate fell from 12.611 to
5.018 GiB. Maximum allocator peak was approximately 4.290 GiB.

The tiled S4 candidate reached the physical backend and failed because
its dynamic gather read a one-bit validity lane. Keep that mask in u32
through the compare-exchange network, using predicates only at comparison
and output. The tile records and exact stable merge keys stay identical.
The narrow bit-width change is worth one retry on the same VM. A failure
elsewhere in the candidate or a warm regression leaves it out of the
accepted path.

The bounded selector's existing cap test fails with JAX x64 enabled:
an implicit reduction widened the input and output of the Pallas while
carry differently. Set lane indices and these scalar reductions to i32,
matching the ABI and the physical x64-disabled run. Exercise the same
factory test in both modes. Keep the two-word parent and global index
representation unchanged.

The S4 retry passed seven exact CPU cases and reproduced the production
exact A/B histogram count of 324. The physical compiler then aborted
in `layout.h:341` with implicit vector rank 1 vs. required rank 2,
before recording a warm sample. Keep the existing S4 merge in production.
For a future minimal physical kernel probe, evaluate a valid mask carried
as an extra u32 row of a legal 2D tile. The current evidence supports no
S4 timing claim.

The selector and fixed-key union suite passed 23 tests after pinning
these index reductions, including the cap check in both JAX x64 modes.
The physical timing above used x64 disabled. A GitHub compare confirmed
that donor main still points to `dfa62e9d05f514b45139bca45498f316a7c48c02`.

The retained wide variant takes 3.600135 s per synchronized layer on
the shared K1M model and input. The participant reference is 1.650439 s
and the 2x target is 0.825219 s. The wide final device module still
spends 0.291627 s in direct local materialization across 17 chunks.
An isolated next experiment can batch the unchanged permutation with
independently staged parent reads and result writes. Keep target coverage,
remote delivery, and the final atomic publication at their existing
boundaries. The traced kernel duration bounds the maximum gain possible
from this change alone.

The eight-request candidate became ready before releasing the TPU.
Twelve local cases and four-rank lowering passed. Reuse the warmed
compilation cache for one paired full depth on the same VM. This tests
real semaphore allocation and DMA overlap without a second provisioning.
The byte selector, final routing and coverage checks stay fixed. A larger
program may cost more than it saves, so require a terminal exact digest
match and a warmed gain before adopting it.

Read source locations directly from the retained XPlane. On rank 0 the
wide trace attributes 0.522405 s to the S4 service loop, 0.378178 s to S3
preflight, 0.270910 s to incoming collector writes and 0.210858 s to the
source sort branch. Request 2 visited the pressure branch once and that
branch took 0.195426 s. Final freeze used 0.179843 s to construct the
resident view and 0.101471 s for the dirty drain. The new final compact
kernel itself took 0.017420 s. These are nested device event intervals,
so compare their scope before adding any totals. The native archive and
per-rank summary are preserved with the paired reports.

On the same wide input, eight-request local DMA passed with matching full
frontier and history digests. Timed depths were 3.426290, 3.426548 and
3.427641 s, with no backend compile events in the samples. The median
improved 4.82% against live tiles alone and 18.72% against the previous
192-parent baseline. The first synchronized call was 149.024227 s with
the ring executable cached. Peak allocator use was 4.295 GiB on rank 0.
The exact placement still required 4565 inter-rank state moves and the
sampled replay covered eight links. Use the accepted eight-request kernel
for ordinary local delivery. Both delivery paths share the unchanged
byte permutation. The current K1M full-depth measurement is 2.08x the
participant's time, with a target of 0.825219 s.

Thirteen targeted local materialization and sharded publication tests
passed after integration. The raw native XPlane and both failed S4
receipts were downloaded along with the accepted DMA8 report. Deleted
the test allocation `tpubs-v5e4-wide-20261202` after delivery. Separate
provider GETs returned `NOT_FOUND` for its TPU VM and queued resource
at the end of the series.

### S3 bucket prefixes, 2026-12-02

The participant reference is the private Kaggle notebook
`kamilla1158/cayleypy-cube555-tpu-beam-q` (kernel 138378565). Its archived
metadata names the Artgor artifact dataset, and the archived engine and
model source match the two digests in the paired v5e-4 report. The paired
measurement runs the participant's engine with the common single ResMLPQ
checkpoint and a saturated input. The notebook's default configuration
has its own model and accelerator settings.

The wide trace's 0.270910 s interval covers incoming shard partition.
The resident-bank append custom call takes 0.077026 s. Numerous per-tile
reduce-window prefixes occur inside both the local/peer partition and the
owner split. Try one Pallas program per 128 candidates for these prefixes.
Keep the cross-tile counts, stable order and all-peer reservation in the
existing path. This adds a custom call and tile-count output. CPU equality
and abstract lowering can prove the contract and isolate the replaced
operations. Physical Mosaic compilation and paired elapsed time decide
whether the extra call pays for itself.

The first abstract lower rejected unsigned Mosaic reductions. Each reduction
selects exactly one packed word, so use signed reduction and recover its bits
without changing the count in any byte. The updated path passed 24 focused CPU
tests and abstract lowering of the actual four-rank consumer. This covers
stable live payloads, exact counts and offsets, packed receive and precommit.
The native compiler and performance remain open. Use a short physical prefix
probe alongside the rank-2 S4 merge probe on the next allocation. Compare the
full layer only for configurations that pass their isolated compiler checks.

The paired reference layer expands the same 30 moves from every parent. It
processes the layer in one JIT with 131,072 entries per owner and source, one
packed all-to-all and one owner-local Hash64 dedup/top-K. The paired run turned
off pre-top-K and parent streaming. Its engine does not pay for 586 online A/B
rounds, request 2, or global cutoff and ties. This identifies why neither its
quota nor its owner-local selection can be copied into the exact port. The
port still moves only the records required for final balance.

### Physical prefix and merge wave, 2026-12-02

The previous goal turn advanced the implementation and reproduced stable
bucket routing on CPU and in the v5e lowering. The live provider inventory
shows no TPU VM in us-west4-a. Request one v5e-4 Flex-start VM with a 90-minute
limit and use the pinned layer fixture. Reuse the same VM and cache for tests
and timings. Compile the two kernels in separate processes to isolate a
Mosaic abort, then use the ordinary search only for candidates that compiled.
This trades a short local kernel run for avoiding a full layer compile on an
invalid layout. Only the full-layer frontier and history digests and the timed
warm interval can establish whether the port remains exact and speeds up.

The 4- and 64-bucket prefix tests passed on physical v5e, including an
all-high-byte tile, a mixed partial tail and zero live records. The native
rank-2 S4 probe failed before launch at Mosaic `arith.extsi` from a one-bit
vector to eight-bit layout, attached to `select_n`. Try a scratch merge whose
padding sorts after all real records and whose canonical tail is restored from
the known output length. If a legal all-maximum record ties that padding,
all eight words are identical. This avoids the validity-marker cast and
boolean-result selects. Only a physical oracle pass permits another full run.

The XPlane reserve subkernel accounts for 0.009214 s over all 586 rounds.
Do not prioritize vectorizing this predicate based on the entire preflight
interval. A separate final-view experiment may halve padded resident views:
all 256 union calls in the existing profile used the 32768-record branch.
A mesh-wide upper bound on valid clean A+B counts can safely select a 32768
snapshot in that case. This retains the exact inner merge and can at most
remove the cost of wide view/histogram/selection plumbing. Keep it separate
from the current native probe and verify a full-capacity fallback on overflow.

The standalone S3 kernel and the full 586-ring search passed on four physical
v5e chips. Three synchronized repetitions took 3.363494, 3.363096, and
3.363374 s without backend compilation in those samples. The median is
1.84% lower than the accepted DMA8 baseline of 3.426548 s. The first full
call including compilation took 254.918372 s. Both full publication digests
match, all four ranks hold 262144 states, eight sampled links replay, and
the final transfer count remains the minimum of 4565. Three focused request-2
and retry checks passed locally. Retain the new S3 path as the baseline.

The sentinel S4 compiled on physical v5e in 0.555 s and matched all eight
record words at the 65536 width, including nonaligned and all-ones records.
The whole-layer sentinel branch keeps the accepted prefix stage and measures
the same input. Keep the prior S4 path until the combined publication and
latency are checked. The compact final branch passed its scratch CPU and
four-rank abstract lowering checks. Its smaller buffer does not remove the
inner 32768-record merge, so defer its physical timing to a broader final
rework instead of starting a third layer compile for this wave.

The sentinel path published the same frontier and history at K1M. The warm
median is 2.989825 s, down 11.1% from 3.363374 s on the same VM with tiled
prefixes already enabled. It preserved the eight checked links and 4565
necessary state transfers. Integrate the exact tile body into the ordinary
S4 and A/B callers. Use it on TPU for tile-aligned banks, exercise it in
interpret mode, and keep the existing XLA implementation for other
backends or layouts. The physically tested overlay proves the body and its
two call sites. A comparison after integration must check that the ordinary
TPU trace still lowers to the same branch and launch geometry.

The ordinary code now uses the measured kernel in both reserved S4 and the
exact A/B union. Its co-rank and tile functions are identical to those in the
physical overlay apart from the diagnostic debug argument. Ordinary CPU
interpretation matched the commit oracle for 111 winners and the pressure
oracle for 147 unique records. Four exact-histogram tests passed. Both the
448-parent consumer and finalizer lowered with the sentinel custom call in
their TPU branch. The integrated source itself has not been recompiled on
physical TPU in this wave.

The paired result and both probe logs are in
`.tmp/k1m-current-physical/received/prefix-20261202/`. The combined warm
samples were 2.990856, 2.989373 and 2.989825 s. The first synchronized call
including compilation took 245.906850 s. Against the accepted 3.426548 s
baseline, the time reduction is 12.75%. The participant remains at 1.650439 s
and the 2x target at 0.825219 s. Both the VM and its Flex-start request
returned NOT_FOUND after deletion.

Plan the next optimization against the combined build. A native timeline
can tell whether remaining work concentrates in padded S3 buffers or the
post-drain exact union and delivery. Prepare fewer writes in the S3 pipeline
or the compact final resident view locally, then attach the trace to the
next necessary physical wave. The older XPlane timings cannot attribute the
residual after two different kernels changed. Native Linux CUDA search
replay is still separate from the isolated CUDA scorer comparison.

### Shared S3 send workspace, 2026-12-02

The existing sender builds a neutral local buffer and an aligned peer
buffer from the same partition. Reserve the first aligned band of the peer
workspace for local candidates and scatter all the records once. The sum of
the rounded bands fits: live length is at most the aligned pitch, and each
of the other rank bands adds at most one tile of alignment. The production
collector observes the live count for each band. For packed snapshots it
can ignore storage beyond the rounded receive count, so leave those columns
unspecified and retain the existing initialized tails for general callers.

The alternative of prepartitioning by owner and shard changes the count
protocol and can expand prefix scratch. The shared workspace keeps this
change away from receive admission and A/B arbitration. XLA may still copy
the sliced local view, and the removed neutral DMA is only a small part of
the whole layer. Verify actual DMA and exact collected records before
measuring latency with the next integrated physical wave.

Nine local tests passed, including four-rank interpreted DMA with the
largest possible padding overhead at the fixture pitch, exact peer words,
poisoned dead tails, and rollback on peer capacity or metadata failure.
The compact post-drain finalizer separately passed 19 existing CPU tests,
four CPU comparisons against the full finalizer, and four-v5e lowering at
K=1048576. Neither change has a physical timing in this wave.

Work stopped on the coordination request. The control plane returned no
TPU VMs in `tpubeamsearch/us-west4-a`; the only three remaining requests
were historical entries suspended by the service. There was no running
TPU VM to shut down. Keep the current source and the 2.989825 s physical
baseline. When work resumes, verify the combined ordinary implementation
on the pinned layer before attributing any speedup to these changes.

### Native TorchTPU baseline, 2026-12-02

Add a separate baseline using native `torch_tpu` and `torch.compile` with
the TPU backend. Keep its candidate metadata, resident logic, collectives,
and materialization in Torch tensors. Share the input fixture, trained
checkpoint, quantization profile and output verification with the Pallas
measurement. Calling the existing Pallas kernels from Torch would reuse
verified code but would measure frontend overhead on the same backend
instead of giving us a compiler-generated baseline.

Start with exact tensor stages before measuring speed. Use fixed-shape
rank-local batches with live masks. Carry two resident banks and admission
across ring steps. Select before final materialization so the birth rank
applies the move and only the balance surplus moves as full state bytes.
Keeping execution static trades some padded traffic for stable compiled
shapes. A physical trace will show how much padding is paid and whether
the native stack compiles the required operations. Equal fixed-key outputs
establish semantics, while a separate trained K1M run establishes throughput.

The native-model CLI solved competition row 40 on CPU and replayed
`-f3,f0,f1,d0` byte-for-byte. Its preceding layers contained 30, 736 and
1,000 states. This validates ordinary local orchestration and history
with the real checkpoint. CPU and JAX BF16 scorer diagnostics diverge,
so use identical integer keys for selection parity and record the
model-backed comparison as a separate end-to-end measurement.

Use one bounded v5e-4 allocation with a separate TorchTPU virtual
environment. First execute the same real row on the four physical ranks.
It checks native compiler support, rank agreement, empty peer messages,
materialization and replay before spending the remaining window on the
million-state width. Reuse the same node and pinned input/dtype for the
warm series. Expect module compatibility and dispatch overhead to be
more uncertain than the arithmetic. A small successful run cannot
establish performance or allocation behavior at K1M.

Cloud TPU issued the single v5e-4 Flex-start allocation, limited to 90
minutes, in us-west4-a. TorchTPU 0.3.0 with Torch 2.15.0+cpu ran all four
physical workers. Row 40 again replayed `-f3,f0,f1,d0` to the target and
published 30, 736 and 1,000 states before stop. Native ragged exchange
executed as part of that search. The K1M input digest matched the earlier
fixture before the wide job started. The composed CPU tests now also
distinguish request 2 counting a duplicate once, and exact rollback and
retry when the aggregate receive would exceed its capacity by one.

On this device, rerun the ordinary Pallas build with the shared S3
workspace and compact final view after TorchTPU completes if the
allocation still has time. It replaces the cross-VM comparison with the
same node and checks the only two Pallas changes since the 2.989825 s
physical result. The torch stack and Pallas stack need distinct libtpu
environments. Compare complete Pallas publication digests to the accepted
Pallas result before interpreting faster latency. Treat any TorchTPU
scorer-induced differences under the same checkpoint as their own
numerical comparison.

The first native K1M attempt stopped at ring 8. Dynamo's guard on
`parents.storage_offset()` made an executable variant at every frontier
slice, until it hit the default limit. Raising the limit would allow
hundreds of avoidable compilations. Move the parent slice into the
compiled producer using a tensor base. Normalize the bounded S4 and
final-chunk views at their compilation boundaries, where the same
guard would recur. This adds bounded device copies but leaves the
large frontier and resident arrays in place. Rerun only the wide job
on the same VM and cached environment.

The retry reached three completed search depths on the fixed K1M input.
The first depth took 95.666443 s and the first two warm repeats took
30.161888 and 30.165281 s. The Flex-start lease ended before the terminal
receipt could be collected. The provider reports a terminated VM and a
service-suspended queue, so the complete timing series and final sampled
replay remain unverified for that lease. Use one replacement for the
frozen bundles. Collect the Torch receipt as soon as it is ready, then
collect the Pallas receipt separately. One repeat of the established
model timing and one complete trace of the current Pallas variant can
distinguish ring work from final delivery without revisiting search
geometry or redoing the CPU matrix.

The MultiGPUBFS S13 transport experiment motivates retaining live-range
routing. Its compact owner exchange cut submitted network bytes per new
state from 42.6745 to 21.3412 and full traversal time from 1,149.954 to
904.314 s on two T4s. The Torch port uses count-checked native ragged
messages for live remote records. Keep per-peer offsets and exact
admission in Pallas when reducing staging. The BFS dense representation
also relies on a graph-specific, collision-free rank into a compact
bitmap, an assumption the unrestricted Cube555 beam does not have.

The replacement v5e-4 completed both TorchTPU cases. The native row 40
receipt confirms the four-move replay. The full fixed input has the same
frontier, checkpoint, and puzzle digests as the Pallas and participant
inputs. Warm full-depth samples with host-ready history were 30.400923,
30.238609, and 30.485523 s, with median 30.400923 s. The first call took
104.923035 s including compilation. The final depth published 262,144
states on each chip, replayed eight sampled parent links, and moved
4,309 full states for balance. All 586 logical rings used the normal
driver and the depth reported one pressure request. The receipts are
`.tmp/torchtpu/row40-v5e4.json` and
`.tmp/torchtpu/paired-v5e4-k1048576.json`. The source bundle SHA256 is
`637097c59828291e3a27bea25d7e1fdba0a2d8fdac647ec232882f96a8bea35d`.

The current Pallas bundle then completed on the same v5e-4. Warm samples
were 2.960493, 2.960997, and 2.960186 s, with no backend compilation
events in those calls. The first call took 245.332060 s with compilation.
The window consumer took 88.163937 s of XLA backend compilation and its
finalizer took 71.793097 s. All 1,048,576 frontier states and history
hashed identically to the 2.989825 s receipt. Eight sampled links replayed
and 4,565 full states moved, the sum of the birth-rank surpluses. The
Pallas report is `.tmp/torchtpu/pallas-current-k1048576.json`.

On the same input and hardware, current Pallas is 10.27 times faster than
the native Torch baseline. Its warm median is 1.794 times the participant
reference time, with an absolute 2x target of 0.825219 s. The participant
uses per-peer quotas with owner-local hash64 selection and four host
history bytes per survivor. This implementation uses global exact
Hash128 selection and twelve host history bytes. The paired reports
record both host-ready timing endpoints.

The extra traced Pallas call took 2.978 s before exporting its trace.
Rings took 2.307 s, final flush and materialization 0.634 s, commit
9.9 ms, and the final wait for history 2.3 ms. Measure cuts to repeated
ring work against this current profile. Eliminating the entire final
phase would still leave the ring phase above the end-to-end target.
The compiler's finalizer temporary estimate rose from 5.247 to 5.786 GB
across the two Pallas builds. Keep that estimate distinct from the
allocator peak recorded for the complete run.

The verified XPlane archive is
`.tmp/torchtpu/pallas-current-verified.tar.gz`. Every rank has 74 owned
consumer windows, 586 ring preflight encounters, and one full
finalization. Owned consumer module time was 1.891–1.915 s per rank.
This confirms the priority of S3/S4 in the next optimization. Inspect
the compact dedup-to-routing boundary before changing the final path
again. The final logical movement and complete publication digests
must remain identical on the pinned input.

After local report and archive verification, the replacement node and
its Flex-start request were deleted. Both returned NOT_FOUND in fresh
provider queries. The prior node appears only as a terminated record and
its queue was deleted earlier. There is no live TPU from this series.

### Pack the S3 winner lanes directly

The current trace shows 401, 102, and 83 S3 source sorts at widths 2048,
8192, and 16384, respectively. Today the sort returns compacted ordinals
at full pitch, the next operation rebuilds eight planes, and a separate
owner pass and prefix partition consume those planes. Use the same
sorted winner mask to compute the owner and pack the live records
inside each selected width. This keeps the static DMA ABI and should
avoid the extra compaction and full-pitch owner scan. A single shared
full-pitch pack would keep the lowered graph smaller, at the cost of
treating all narrow rings as wide again. Expect more branch code in
exchange for less work per ring. Check both device compile and warmed
execution before retaining the change for throughput. Keep the
standalone dedup and split contracts, compare the live wire ranges and
counts to the independent Hash128 oracle, then compare the complete
physical publication and timing to the 2.960493 s reference.

The same trace identifies 384 S4 sibling choices returning an entire
`[64,8,65536]` arena. The two compiled branch copies together account
for about 155 ms on TPU0. Materialize the shard slices first and use
elementwise selection on the resulting `[8,65536]` records. The
worst case reads both shard slices. It avoids allowing an arena copy
to implement the branch, provided the optimized compiler graph keeps
selection below the slice. Bundle it with the S3 change for one
same-input K1M search and profile. Attribute individual changes only
to their observed trace intervals. If timings regress or outputs
diverge, the two narrow source edits can be bisected independently.

TorchTPU first-hit order is a separate correctness change while the Pallas
bundle runs. The direct-goal fixture can have rank 0 hit from local parent
1 and rank 1 hit from local parent 0 in the same ring. The CUDA runner
selects by absolute parent index, then packed route, then hash and suffix.
All direct hits have the same goal hash and no suffix. Keep the best hit
from the first accepted hit ring, since every subsequent ring has strictly
larger parent indices on every rank. Drain the remaining rings on multiple
ranks as the CUDA dispatcher does. This costs extra work on the terminal
depth and lets a later fatal cancel the depth. The multi-rank synthetic
test distinguishes both changes and the existing warmed timing fixture
has stop disabled.

The two-rank CPU transport fixture selected rank 1 parent 0 and replayed
the exact goal. It drained two rings. Injecting an invalid key in the
second ring returned a common fatal, retained the input and suppressed
the pending solve. All three focused Torch tests passed. The earlier
physical Torch receipts remain pinned to their source bundle.

The combined Pallas build completed on four physical v5e ranks using
the previous million-state fixture and checkpoint. The three warm
host-ready depths took 2.636125, 2.636066 and 2.635313 s versus the prior
median of 2.960493 s, a 1.123x throughput improvement. The first call took
238.289301 s including compilation. The consumer compiled in 89.133539 s
and the finalizer in 71.769390 s. All four ranks published 262,144 records.
Full frontier and history digests matched the previous run. Eight
parent links replayed and the finalizer moved 4,565 full states, exactly
the minimum for the recorded placement. The participant reference is
1.650439 s, with the selection and history differences documented above.

Native XPlane includes 74 owned consumer windows and 586 ring preflights
per rank. The 384 full-arena copy events observed on each previous rank
are absent from the owned consumer on every current rank. The TPU0
consumer went from 1.914605 to 1.588022 s. Traced ring time fell from
2.307 to 1.982 s and finalization took 0.634 s in both builds. This
attributes the observed full-arena copy removal to S4. The combined
ring speed does not isolate a separate S3 improvement.

The source bundle SHA256 is
`1f69fb23d9a218b79d0e52747f05e60b61ba7e0c95c287dc504fc6e8eedac038`.
Reports are `.tmp/s3s4-physical/pallas-k1048576.json`,
`pallas-phases.json` and `trace-coverage.json` in the same directory.
The archive `wave-receipts-verified.tar.gz` includes the compile log
and raw XPlane, verified against the remote SHA256
`cf1b792b98011690153af67ee14cd246f07142a4bc61802568773cc61314bef8`.
The Flex-start VM and queue were deleted after local verification.
Fresh provider describes returned NOT_FOUND for both resources.

### Send S3 segments in collector shard order

The previous wide trace attributed about 301 ms per layer on TPU0 to
local and incoming shard partitioning in the consumer. Each source already
sorts Hash128 and packs one live span per owner. Add owner and collector
shard as the leading sort key and send each owner span with a shard-count
directory in its existing 128-word ICI count tile. The source pays one
extra sort key and computes the route for admitted records before dedup.
In exchange the receiver can use the snapshot in place, retaining the
current ledger of local then ascending peer extents. Hash-equal candidates
have the same route, so source winners and the order within each shard
must agree word-for-word with the old stable partition. Align the peer
spans only. Aligning every shard would add padding and DMA work.

Keep sender-local offsets separate from the directory, and reuse the
same all-source capacity plan and common failure collective before any
bank append. An accurate timing can still regress if the extra key and
directory verification dominate the saved grouping. Measure the four-rank
compiled path and expect the same complete publication digests before
comparing performance. Small CPU fixtures verify exact counts, malformed
directory rejection and rollback, including an equal-total wrong-shard
case. Meshes whose geometry cannot use this directory retain the established
transport contract.

The small sender regression compares all eight words to a donor-salt
oracle, including masked lanes, score and ordinal ties, and an empty
peer. The receiver compares the same inputs to stable repartitioning
and checks both an equal-total incorrect shard directory and a receive
limit exceeded by one. Both failures leave A/B and the active dirty
counts untouched. The full four-rank v5e graph passed abstract Mosaic
lowering after putting the source dimension outside the two VMEM tile
axes and using the existing batched-gather layout for the directory.
The frozen source archive overlays four S3 modules on the measured
2.636066 s bundle, using its launcher and fixture parameters.

On four physical v5e chips, the three warmed K1M steps took 2.353906,
2.353970 and 2.352641 s. The median is 1.120x faster than the previous
2.636066 s result. The first synchronized call took 234.843043 s with
compilation. The traced ring phase was 1.699233 s and finalization
0.633644 s. Each rank published 262,144 states, both full publication
digests matched, and the same eight history links replayed. The logical
balance transfer was still the minimum 4,565 complete children.
The same-input participant result remains 1.650439 s with the previously
documented selection/history differences. The 0.825219 s target is open.

Native XPlane on TPU0 has 74 owned consumer windows, 586 directory
validator calls taking 6.16 ms in total, and zero old bucket-prefix
calls versus 2,930 previously. The consumer fell from 1.588022 to
1.308207 s. The existing 586 ICI exchanges took 72.70 ms versus
71.55 ms. This locates the improvement in on-chip collection.

The round-level receive overflow gate ran on the same v5e-4. The
request-2 preflight set cutoff 2047 on each rank. Exactly 6,143 incoming
records were accepted. With 6,144, all ranks returned fatal, both banks
and the threshold epoch matched the preflight snapshot, and no new S4
job committed. A clean repeat succeeded in the same executable. This
gate covers round rollback. Full publication bytes were checked in the
separate saturated run above.

Reproduce with `.tmp/s3-directory-physical/make-bundle.py` and the
retained `run-s3s4-k1m.sh`. Both physical receipts pin source archive
`9faa55cdb60f464f8f76827e6486893d7711f2dc755891e48cab2d472c7a0b70`.
The paired report, trace coverage, raw trace and overflow evidence are in
`.tmp/s3-directory-physical/`.

### Use scalar balance boundaries in the final placement hot path

The preceding trace attributed 44.5 ms to the birth-slot gather fusion
over four million-lane passes. For the small meshes used here, count the
scalar upper bounds at or below each ordinal and derive its destination
directly from the birth rank and slot. This is the same right-biased
boundary rule even when several empty destinations share an endpoint.
Leave the general search for larger meshes, where unrolling all rank
bounds would grow the compiled program. The current S3 physical archive
is already frozen. Test this change separately against the four-rank
ordered request/history oracle before measuring it in another bundle.

All five final birth-placement tests passed with four CPU devices,
including the ordered prepared request/history oracle and common refusal
for an invalid selected birth. The wide four-rank final graph also passed
abstract v5e lowering. Hardware timing remains separate from both checks.

The same physical baseline shows two distinct final routing scatters on
million-slot arrays, 77.7 ms for requests and 76.8 ms for history. A larger
change can derive history at the birth rank from the already validated
materialization request, then carry it alongside the few moved states.
The origin of the request is the selecting S3 owner, so preserving that
source through the request exchange is a requirement. This would replace
one of the wide route groups while keeping parent/source/owner/target
independent and the established exactly-once coverage and fatal checks.

### TorchTPU fixed-key parity on the ordinary runner

Reuse the accepted four-rank Pallas row-37 capture and its indexed score
table as the next Torch baseline check. The trained physical timings
measure the native scorer and the full search, but differing BF16 keys
cannot prove exact selection or equal-key ordering. The archived capture
is already in donor selection order, split into the old contiguous
destinations. Compute the new placement in the host verifier by assigning
birth quotas and moving only their ordered surplus. Compare every
destination slot, state, parent and route through the existing Torch
driver. The check isolates selection and delivery from scorer precision
and does not imply physical throughput or full CUDA mode coverage.

The ordinary Torch verification compared all 4,097 ordered child states,
parents, and routes with the four-rank Pallas capture after host birth
placement. The five rings published [1025, 1024, 1024, 1024] with cutoff
1181 and 3,072 surplus states on this intentionally skewed score fixture.
This comparison used CPU tensors and the test transport's four simulated
collective ranks because the local Windows Gloo build failed to initialize.
All three Torch search tests passed, including the exact request 2, late
overflow rollback, clean retry and multi-rank stop cases. The new fixed-key
mode has not been run on a physical TPU. Its local report is
.tmp/torchtpu/row37-fixed-key-cpu.json.

The S3 directory Flex-start node and queue both returned NOT_FOUND after
retaining the locally verified performance and overflow archives.

### Couple final history to the child at its birth rank

Remove the second wide final routing stream only in birth placement.
The ICI request snapshots already identify the selecting owner by source.
Carry that identity through bounded request compaction, then reconstruct
the same packed route at the birth rank. Local requests use the accepted
local target mark, and balance responses carry history in their existing
padding where it fits. One coverage result can then certify both arrays:
each validated request or response writes exactly one state and one history
record with the same target. The legacy two-stream path remains an oracle.
This trades a bounded metadata scatter per live chunk for the measured
wide history grouping and its independent receive/control sequence. Check
distinct owner, parent rank and target, common errors and complete coverage
before drawing a speed conclusion from a physical run.

### Route S2 parent tiles at the BlockSpec boundary

The last complete K1M V5e trace spent 130.3 ms in the immediate Hash128
and goal kernel and 193.4 ms in S2 assembly overall. On the 448-parent
profile, the kernel gathers all four 128-parent blocks into registers for
every candidate tile. A tile with exactly 128 consecutive candidates
cannot cross a parent-block boundary because each such block accounts
for 128 times the move count. Stage just that block and keep the generic
gather for other tile widths. This leaves the hash, goal and candidate
order intact. The upper performance bound is the original hash kernel
time, and compiler staging or other hash instructions may limit the
actual gain. Keep this change outside the frozen joint-final comparison.

Both tile widths matched an independent NumPy hash/goal oracle for 448
parents, including a partial fourth block. All nine Stream2 tests passed.
The ordinary 448-parent, 30-move Cube555 kernel lowered for v5e with its
150 value classes and 160 storage positions. Physical timing is pending.

The raw baseline XPlane confirms serial producer and consumer execution
on all four ranks despite 74 host windows of lookahead. TPU0 spent
318.106 ms in the S3 sort and pack region, 318.149 ms in ordinary S4,
and 214.762 ms in the request-2 loop. The disjoint bitonic kernels in
those three regions accounted for 477.534 ms. The selected run therefore
supports measuring replacement of the exact lexicographic sorter before
changing host dispatch again. Start with a compiler-generated sort on
the observed 8,192-record S4 shape. If it slows down or does not lower,
use exact range partitioning on the high hash bits and a short sort per
range with the old sort on skew. Preserve the unsigned hash, score,
parent, route and ordinal order, including all-ones live rows.

The exact unsigned S4 sort probe on one physical v5e sorted 32 distinct
8,192-record batches. It matched the complete NumPy ordering, including
all-ones live keys before padding. Native XLA sort took 38.87 us per
batch versus 581.11 us for the Pallas network. Use it for bounded
S3/S4 winner sorts through 8,192 lanes, whose keys all end in the input
ordinal. Keep the bitonic path for larger workspaces until their
compile and scratch costs are measured. This replaces compare/exchange
passes with a compiler primitive while leaving compaction, routing and
ICI under the same protocol. If the integrated layer changes a winner
or regresses scheduling or scratch, the isolated speedup is insufficient.

On four physical v5e chips, the joint history and scalar balance changes
reduced the existing paired K1M median from 2.353906 s to 2.202129 s.
The three untraced calls had no backend compiler events. The first
synchronized call including compilation took 233.298 s. The traced final
stage dropped from 0.633644 s to 0.481560 s while ring time stayed near
1.70 s. The entire frontier and history digests matched the preceding
bundle, eight sampled history links replayed, and exactly 4,565 full
states moved for balance. The XPlane trace confirms that the old history
group scatter disappeared. The archive, source bundle and timing report
are under `.tmp/final-joint-physical/`. This physical comparison
precedes the S2 staging and integrated XLA sort changes. The Kaggle
reference took 1.650439 s at the same width on the paired input, with
different selection and history formats. The 0.825219 s target remains open.

The native TorchTPU 0.3.0 fixed-key runner completed the same five-ring
row-37 publication on all four physical chips. It matched all 4,097
ordered states, parents and routes with cutoff 1181, target counts
[1025, 1024, 1024, 1024] and 3,072 surplus children. It used no pressure
request on that input. The report is
`.tmp/final-joint-physical/torch-fixed-k4097.json`. The separate trained
K1M Torch baseline remains 30.400923 s per warmed full layer. The
ordinary CUDA donor at bfb8653cc7fdb395e8080bb667cd1f35f061e36d also
solved trained row 40 at K=1000 on one RTX 3070 with
`-f3,f0,f1,d0`, and host replay matched all 150 goal bytes. Its
receipt is `.tmp/native-cube555-local-row40/receipt.json`. This is
single-rank trained replay. Multi-rank native CUDA ordered parity is
still outstanding.

The bounded XLA sort integration passed 24 relevant CPU tests with
three optional C++ oracle tests skipped. An independent NumPy oracle
also matched all 5,765 survivors and the neutral tail in the integrated
8,192-lane S4 prefix check. The new K1M physical launch was rejected by
cloud-action auto-review during the compute pause. Integrated speed
and physical scratch are pending. The completed joint-final node and
its Flex-start queue separately returned NOT_FOUND after receipt transfer.

### Carry only request words in the wide final grouping

The joint-final XPlane attributes 85.747 ms to the seven-plane request
scatter and 2.409 ms to its separate interval count. The same prefix
that assigns a position already gives the peer starts, counts and bad
route count. Reuse those values and scatter only the four request
words. Apply the same preparation to the optional separate history
stream. Keep the instrumented response grouping interface, whose bounded
interval recount totaled 0.076 ms. Give each dropped lane its own
out-of-range index so every scatter update names a distinct position.
The payload scatter and its prefixes still execute at the selected
capacity; the gain and device scratch have to be measured. Confirm
stable order across tiles, zero controls outside the mesh, and that a
bad live route suppresses both streams before transport.

The four-rank v5e lowering at K=1,048,576 has a four-plane request
scatter with unique indices and no separate wide interval custom call.
The grouped request shape drops from 28 MiB to 16 MiB per rank. The
complete Cube555 final graph also lowers at this geometry. The CPU
K1M preparation matched every payload word and interval for 262,144
live requests across three populated peers and one empty peer.
Sixty-one focused CPU cases passed across grouping, chunking, final
selection and sharded publication, including interpreted DMA with a
duplicate target, an out-of-range target, and preservation of the
previous publication. The two test fixture adjustments were re-run
at their individual node IDs. This change has no new physical timing.

### Reuse the birth prefix for joint-history request staging

The local prefix for a birth rank already counts its preceding live
records in input order. Add the exclusive local totals of lower birth
ranks to obtain the old request scatter position. Use that ordinal
before adding the global phase/owner offsets used only for target
placement. Reuse the locally gathered phase counts for the intervals
and apply the existing common fatal to the full batch. This trades an
integer position per selected slot in the birth loop for the separate
wide grouping and its scans. It keeps the 16-byte request and the
bounded pack/ICI schedule. Prove the same order across a 128-lane tile
boundary and both phases. If the lowering retains the duplicate group
or the loop carry regresses device time, reuse is insufficient.

The four-rank staged-stripes oracle matched every request and interval
with and without joint history, including a less/equal pair at lanes
127 and 128, empty ranks, poisoned padding and a common live-route
failure. The focused CPU suites passed 44 cases, including exact
sharded frontier and history. For the v5e-4 lowering, compare
`make_final_depth_call` at K=1,048,576, 64 shards, bank capacity 32,768
and chunk 4,096. Keep joint history in both graphs and clear
`request_placement` on the delivery plan in the control. Both graphs
have one unique-index scatter with output `u32[4,1048576]`. The
general grouping's `[4,8192,128]` prefix is present in the control and
absent with reuse. This is target lowering from frozen banks. Device
scratch and time for the full layer remain to be measured.

### Fit S3 key staging to the admitted sort width

The joint-final trace ran 83 sharded sender sorts of width 16,384
per rank. Their 2,988 disjoint bitonic leaf events took 98.615 ms
per rank. No ordinary S4, request-2 or final drain sort exceeded
8,192 in this trace. Extend the native lexicographic sort to 16,384
only in the directory sender and keep larger S4/A/B workspaces on
their existing path. The probe at 8,192 establishes the fast native
primitive, but 16,384 still needs device compilation and timing.

The sender used to scatter keys to the full 16,384-column neutral
workspace even when the admitted branch sorted only 2,048 or 8,192.
Use count to select the branch, scatter directly into the selected
width on the narrow branches and mask in place on the full branch.
This trades a count reduction for skipping prefix/compaction altogether
when the entire pitch is sorted. Keep the original unsigned comparator,
including payload and input ordinal. The sort makes the initial order
of live keys irrelevant once those full tie-break keys are retained.
If the backend does not support the wide native sort or mover costs
offset the structural change, compare the two edits separately.

The legacy full-width key scatter took another 32.150 ms over 586
calls per rank. Four-rank v5e lowering of the ordinary directory sender
now has native 2,048-, 8,192- and 16,384-key sorts. It has only the two
narrow key scatters; the 16,384-column staging scatter is absent and
the three 16,768-column wire scatters are unchanged. The related CPU
suites passed 33 cases (four optional C++ oracle cases skipped), plus
three request-2 cases. This establishes ordering, payload and directory
layout on the exercised inputs and the target graph change. Physical
compilation, memory and integrated timings for this change are pending.

### Use the measured TorchTPU depth as a baseline

Feed the completed native TorchTPU receipt to the existing paired Pallas
runner. Matching frozen inputs, puzzle, weights, BF16, full beam and
host-ready timing makes the comparison reproducible without another TPU
allocation. Keep the Kaggle comparison independent. The trained backend
scores can differ, so use the separate fixed-key receipt for ordered
correctness and report the ratio only for the measured full-depth scope.

At dfa62e9, CUDA Stream2 writes the local rank into both rank bytes of
the direct solved record. Torch returned only the source byte. Correct
the solved route alone in `_hit`; the candidate route must still let S3
insert the hash owner. The two-rank stop case already makes rank 1 win
and replays its move, so checking both rank bytes distinguishes the ABI
without changing the historical stop-disabled K1M timings.

The ordinary Pallas CLI now accepts `--paired-torch-tpu-report` and
computes the ratio from warm samples. Local verification of both saved
pairs gave 10.268872× for the same-VM 2.960493 s Pallas result and
13.805241× for the later 2.202129 s Pallas result on a separate v5e-4.
A changed checkpoint or frozen frontier produces `incomparable`. Nine
focused CPU tests passed, including rank-1 packed solved route and replay,
late overflow and retry, exact A/B pressure, and CLI wiring. The route
correction has no new physical receipt. The trained ratio uses the
stop-disabled search depth through host-ready history and does not
measure solve rate or isolated scorer utilization.

### Lower the ordinary donated window at the physical K1M geometry

Trace `make_sharded_search_calls` through its owned eight-ring window,
with abstract v5e mesh arrays for the shape of the physical receipt.
This checks whether the directory sort and all admission/collector
branches lower together with the actual A/B and histogram carries. A
separate sender lower cannot expose window sharding or donation faults.
The abstract graph can confirm alias metadata and lowered operators;
buffer reuse, executable memory and speed still require the TPU run.

`PYTHONPATH=src python .tmp/final-joint-physical/lower-owned-consumer-k1m.py`
lowered the complete production window to 7,820,911 characters of
StableHLO. It contains the native 16,384-key sort and lacks the old
`u32[7,16384]` key scatter. All four depth-private A/B and histogram
arenas remain declared buffer donors. StableHLO does not bind the
physical output aliases for those donors.

### Batch local final materialization in XLA

On TPU0 the joint-final trace spent 120.650 ms in 17 local materializer
calls plus 27.300 ms in their byte-arena layout changes. The per-request
masked reductions and row DMAs remain even when most children stay on
their parent rank. Use native indexed gathers on the bounded request
epoch and one scatter into the checked unique destination slots. Keep
the already accepted coverage, history and ICI paths. This trades the
hand-scheduled DMAs for static batched gathers and may pay for masked
lanes on sparse ranks. Check all bytes, padding and failure events, then
lower the full finalizer. Reconsider if the backend duplicates the full
arena per epoch or the warmed physical timing regresses.

CPU JIT matched the independent byte oracle over the complete
262,144-row destination at production epoch width 16,384, with 12,517
live requests and 3,867 poisoned padding requests. The abstract v5e-4
final-depth graph includes the real A/B freeze, banks of 65,536, 64
shards, 65,664-wide histogram rows and 4,096-record chunks. It lowers
the local path to one `unique_indices=true` scatter into the compact
`u8[262144,160]` frontier and removes the old local materializer custom
call. The validated remote DMA remains in the graph. Seven focused
CPU cases passed, including duplicate and out-of-range remote responses,
exact joint history, and atomic publication. The local byte oracle also
passed with X64 enabled. The 120.650 and 27.300 ms figures describe the
prior executable. The new graph still needs backend compilation and a
warm physical measurement.

### Reduce request agreement to the scalar collective

Align the preserved phase annotation to the four native device tracks.
During the 1,700.905 ms ring phase, TPU0 had 380.483 ms of producer
modules and 1,308.291 ms of consumer modules. Producer and consumer
intervals were disjoint even across all ranks. Across the 75 Python
readiness waits, only 3.809 ms fell outside TPU0 module execution.
Larger host lookahead alone has little idle time to recover. Genuine
producer/consumer overlap would require different TPU execution
scheduling and contention measurements.

The request exchange sends a 128-word tile per peer and performs a
second local MAX, though only lane zero is observed. Use one scalar XLA
MAX per existing decision and retain the ordering with data transfers.
Combine the two solved decisions as max(fatal=2, stop=1, idle=0), made
after the same local append. Decode fatal and stop as separate flags.
This frees one unconditional consensus per ring and avoids a tile walk
when only the hit count is used. It trades explicit DMA/semaphore order
for the already used native collective. A barrier can still wait for
peer computation. The measured 93.956 ms post-S4 exchange is not an
estimate of savings. Test unsigned levels and zero padding, remote
pressure/fatal, stop priority and the existing candidate rollback.

Ordinal alignment of the 586 post-S4 agreements shows that 89.778 ms
of rank 0's 93.956 ms elapsed before the last rank reached the barrier.
Only 50 rings committed any S4 jobs across the mesh. The sum of S4
entry spreads was 3.361 ms and the exit spreads summed to 166.394 ms.
Replacing the exchange preserves the common fatal fence. Reducing the
range of per-rank S4 work or overlapping independent work is a separate
way to shorten that wait.

The production K1M eight-ring owner consumer lowers to StableHLO with
eight scalar signed `all_reduce` sites, retains four A/B and histogram
buffer donors, and omits the old request-exchange kernels. The complete
abstract v5e-4 final graph with A/B freeze has 13 scalar MAX sites
across the four ranks and keeps both direct local scatter and remote
parent DMA. These are counts of static graph sites. The 35 focused CPU
cases passed, including unsigned MAX and neutral padding across shards,
remote fatal over a local hit, request 2, candidate rollback, and final
request/history routing with owner, birth and destination distinct.
Backend compilation, device execution, and a new physical timing remain
pending.

### Read the local S3 prefix from the shared wire

The saved K1M trace attributes 6.876 ms to the three conditional copies
out of the packed wire and 3.459 ms to relayout of that local copy on
TPU0 over 586 rings. Both the directory validator and the coalesced
collector read the live prefix. Use the same packed wire reference as
the ICI sender in the directory path. Set the logical bound from the
original peer snapshot pitch, since the wire also has room for remote
segments. A count one beyond that pitch must fail even when the next
word is allocated and has the advertised hash. Preserve the separate
local segment for the generic partition path. Verify the byte-exact
boundary cases and inspect the lowered graph for a shared operand. If
the backend still inserts a separate layout conversion, the physical
benefit will be smaller than the removed instruction time.

Passing the wire to the consumer alone still left a dead 16,384-column
slice in StableHLO. Split the raw directory sender result from the
legacy formatter so the production caller does not stage that slice.

At the ordinary v5e-4 K1M geometry, the eight-ring consumer now lowers
with the same `u32[8,16768]` SSA operand at the variable-count exchange,
span validator and coalesced A/B scatter. There is no slice from that
operand to `u32[8,16384]`. Thirteen focused tests passed and the optional
native C++ oracle test was skipped. The shared-buffer fixture accepts
all 256 exact local records and rejects 257 despite a valid shard hash
in the allocated suffix. It checks full A/B, controls and peer ordering
across source and destination tile boundaries. Backend layout, traffic
and wall time remain to be verified on TPU.

### Batch S4 jobs only inside the current ring

The saved device trace has 312–328 jobs per rank in consecutive groups
of four with the same S4 stage width, about 81–85% of timed jobs. All
four ranks in the largest burst (ring 80, 25/22/40/26 commits) were in
the 16,384 stage. Start from that stage and guard on identical full-sort
or merge mode before batching. Take the identical ascending shard and
sibling selections from the post-S3 snapshot. Keep the serial path for
the saturated completed-job counter, mixed modes and tail. Combine
independent record and histogram computations, then install the same
per-shard bytes and versions before reporting the count to S5. Delaying
work to future rings would change which histograms are visible to
request 2 and periodic S5. Extra resident scratch and TPU layout costs
can outweigh reduced serial dispatch, especially with the newer sort.
Check per-sibling records, histogram rows and versions, epoch wrap,
and the first S5 decision against the ordinary serial path before
measuring the slowest rank and full layer on the integrated executable.

Implement the four-job dirty-merge case first. Guard the same occupied
stage, nonzero clean and dirty prefixes, dirty input width, strict clean
hash order and room for all four completed jobs. Reuse the donor sort
keys and the existing 128-record co-rank merge body. Batch the merge
grid and writeback across disjoint shard rows while carrying only the
selected prefixes. The slowest observed burst consists of this stage.
All jobs using another mode, tails and the counter boundary use the
current serial path. On a single-core v5e the batched grid may still be
serial within the vector unit. The hypothesis is less per-job launch,
compaction and writeback overhead, not four times the compute rate.

The four-job path now runs through the ordinary resident S4 service.
It stages only the selected prefixes, uses the existing dirty winner
sort and co-rank merge, and installs the new record and score prefixes
directly in the chosen bank and inactive histogram version. Compact
histogram count tiles go to the full resident row offset. The batch
does not cross the common fatal check or the S5 publication boundary.

The complete K1M eight-ring TPU lowering contains an independent
`4×8192` dirty sort, one co-rank merge call over four prefixes, a
`4×16384` score sort and one writeback call carrying the four selected
prefixes. S3 still takes the single shared wire and the outer A/B and
histogram arenas retain all four buffer donations. The lowering does
not establish compiled scratch, merge scheduling, or speed on v5e.

Fifty-seven focused CPU and interpreted Pallas tests passed. The new
fixture observes a real group of four followed by a serial tail, with
five jobs crossing the period-64 S5 boundary. It also checks two legal
commits with no batch at counter limit, and four batched commits that
reach UINT32_MAX before the fifth is refused. Both banks, active and
inactive histogram rows, versions, jobs, epoch, and published thresholds
match the previously used serial path. Request-2 exact-union admission
and failure when capacity cannot be freed passed in the same suite.

### Pack the S3 score and source ordinal

S2 assigns `ring_base + slot_offset + lane` before slot assembly, which
preserves full slot offsets and masks holes. Within an admitted normal
ring, payload and source ordinal therefore have the same ordering. In
the 13,440-lane Cube555 geometry, `307201 * 13440 = 4128781440`.
Using that logical pitch as the radix leaves UINT32_MAX reserved and
combines the score and ordinal into one column. The route and four hash
columns retain their comparator positions, so the sorter can take six
inputs instead of eight. Recover the ordinal only when gathering the
winning metadata. Inspect sort operand shapes, then measure whether the
memory/compare savings beat the guard and constant remainder cost.

Keep the generic payload comparator for low-level callers and replay
rings with arbitrary identities. The ordinary directory path uses one
rank-local predicate over threshold-admitted lanes to guard the score
and ordinal limits and the nonwrapping unit-stride payload relation.
Use the first physical payload slot as the base for a single reduction.
An external ring with a missing base there may choose the generic path;
its selected records still follow the same payload order. Both branches
finish before any collective or ICI call. This trades an additional
local check and larger compiled graph for keeping both caller contracts.

Nine focused tests passed, with the optional native C++ oracle skipped.
The new test observes the six-operand branch on a wide input with
padding holes, scores on both sides of the signed-32 boundary, an
all-ones hash, and a live UINT32_MAX payload. It observes the
eight-operand branch on noncanonical payload, wrap, out-of-range score,
and ordinal outside pitch, checking the exact winning parent and all
wire and directory bytes. A four-rank CPU replay of the five captured
row-37 depth-4 S2 rings also produced identical wire, directories and
send offsets for both paths, including three empty ranks on ring 4.
With cutoff 307200 it compared 122,910 live inputs and 119,395 source
winners.

The production K1M target lowering contains six- and eight-operand
native sorts at each source width of 2,048, 8,192 and 16,384. The
shared wire and four-job S4 path remain present. StableHLO grew from
7,899,238 to 8,202,356 characters with the guarded fallback. Device
compile time, HBM layout and warm layer time are still unmeasured on
v5e-4. Keep these changes in the same next integrated physical run.

### Reduce the S2 error summaries and slot controls together

The saved TPU0 trace puts 193.356 ms in S2 assembly. Hash128 and goal
checking account for 130.304 ms before the separate parent BlockSpec
change. The two unchanged sequential error summaries account for
14.149 ms each. Replace their ordered shared-output updates with a
rank-local count and minimum index. Keep the two source summaries and
merge them as before. Use ordinary XLA conditions for count admission,
found gating, and ring validity so the compiler can fuse adjacent work.
This gives up the explicit tile schedule. Inspect the target lowering
and compare exact inactive and rejected outputs. The old timings rank
the work, but do not predict the new executable's speed or layout.

The eight-ring production producer lowers on the abstract four-chip v5e mesh
with two independent add/min pairs over 13,440 candidate lanes. The
Hash128/goal, score quantization and metadata record kernels remain. The
producer no longer calls the sequential error scans or separate Pallas
controls for parent count, solved admission and the ring mask.
`PYTHONPATH=src python .tmp/final-joint-physical/lower-producer-k1m.py`
repeats the lowering with dynamic float keys from a test callback.

The same helper lowers in the full production finalizer with A/B freeze,
16,384-lane response validation and an unchanged 13 scalar MAX agreement
sites. Native local scatter and validated remote DMA remain present.
The 58 focused CPU cases passed, including live-only key validation, the
16,384-lane summary with high-bit error codes, K1/K2, solved rollback and
streaming coverage. Rechecking malformed ring counts verifies the exact
first index 135 for slot 1 lane 7, a zero live count and a zero mask. The
updated producer and finalizer still need backend compilation and warm
runtime on TPU.

### Share class indices in the immediate Hash128 kernel

The donor computes each child's table XOR and compares all its bytes
to the goal. Keep that definition and the current parent-major output.
Each child value is a byte, so its low seven bits are the same index
in either of the two reachable 128-class banks. A partial bank is
already zero-padded. Reuse the index and choose the bank by the high
bit, without doing an independent clamp, range test and masked XOR for
each word. One-bank tables must still mask upper-half bytes. In the
common single move bank, every lane's move is already in that bank.
This simplifies the vector program without expanding the tables or
changing gather width. It does not reduce the eight lookups per
position in Cube555. Verify exact bytes and goal flags across both
class boundaries and check the actual Mosaic lowering before measuring.

The existing S2, K1/K2, batch and fixed-key ring tests passed (27 tests).
The new byte-boundary case covers class widths 17, 128, 150, 256 and 257.
The ordinary eight-ring K1M producer lowers for the abstract v5e-4
mesh. A separate CPU Pallas interpret check used 416 saved Cube555
states, all 30 inverse goal predecessors, and two tail parents.
It matched all four Hash128 words for each of 13,410 live candidates,
reported exactly 30 goals, masked the inactive lanes and rejected the
predecessor with corrupted padding despite its matching hash.
`PYTHONPATH=src python .tmp/final-joint-physical/check-s2-cube555-wide-ring.py`
repeats that check. There is no physical measurement for this change.

At 448 parents, width 160, 30 moves and 150 classes, the immediate
kernel lowers to 345 Mosaic operations, down from 413 under JAX 0.10.1
with the same parent tiling. Class clamps account for 16 removed
signed min/max instructions. Comparisons fall from 51 to 31 and
selects from 20 to 14. Both lowerings still contain 12 dynamic-gather
sites, including eight class gathers. These are static IR counts.
Backend scheduling and the warmed device-time difference are open.
`PYTHONPATH=src python .tmp/final-joint-physical/compare-s2-mosaic.py`
compares the two vector bodies with the same current BlockSpec.

The sparse alternative is now supported by an independent NumPy
witness. In the pinned Cube555 action table, 18 moves change 20
positions and 12 change 44. For a move from source position `p` to
destination `d`, the exact correction is `Z[d, value] XOR Z[p, value]`.
Start from the parent's full Hash128. Update the full-state mismatch
count by adding new mismatches and subtracting old mismatches at moved
positions. Equality of the resulting hash alone cannot settle a goal.
The witness matched all 13,440 candidate hashes and goal flags, including
poisoned padding.

Before replacing the production layout, lower a move-major tile with
the parent-base prepass, then restore the original candidate order.
The counts predict roughly four times fewer position lookups with
unpadded supports at the recorded ring width. Each move now has its
own delta table. It introduces more table footprint and extra staging.
Use the dense variant in the same layout to separate a work reduction
from costs due to staging or transposition. K1/K2 and the generic
permutation path keep their existing contracts.

### Lower sparse immediate S2 at the real ring width

Prepare the base and per-move delta tables once. At runtime, compute one
base Hash128 and mismatch count per parent in 128-parent tiles. A second
kernel processes one move and one parent tile per program. Stage only the
source rows in that move's support, then turn its result back into the
existing parent-major S2 pitch before metadata admission. Start with one
common support width rounded to eight rows. This pads the 20-position
moves to 48 for Cube555 and keeps one compiler shape. It gives up some of
the sparse arithmetic savings but makes the staging, tile ABI and cost
measurable. Keep the dense path selectable for the first same-input
comparison. A successful lower with exact bytes does not predict the
cost of the source gather, extra table reads or final transpose.

`prepare_sharded_search_session(..., sparse_s2=True)` now stages the
immutable plan once for the ordinary producer. Use `--sparse-s2` on the
existing Cube555 paired or search command. The report includes
`s2_hash_mode` and separates plan preparation from warm depth time.
Omitting the flag uses the dense kernel. K1/K2 sessions use dense S2.

For 448 parents per rank, the two kernels process 819,200 position-lanes
per ring with the common 48-position support and 512 physical parent
rows. The dense kernel processes 2,150,400. The sparse delta table is
5.625 MiB per replica and the base table is 640 KiB. Source staging
has 737,280 uint8 entries per ring. These are declared shapes without
measurements of layout copies, traffic, or peak liveness. Runtime
includes the source gather, full goal bookkeeping and transpose.

The real Cube555 preflight agrees with dense Pallas and NumPy across
all 13,410 live records and all inactive lanes. All 30 exact goal hits
are preserved. A goal predecessor with a corrupted untouched byte
retains the expected hash and still fails the exact goal check.
The two-rank CPU producer matches all output leaves across a full ring
and a partial ring with an empty rank. CPU transport is outside that
fixture. The production eight-ring TPU lowering verifies that the two
new kernels replace the immediate dense kernel under the flag.
The focused suite passed 36 CPU tests. It includes empty and partial
batches, K1/K2 regressions and the public session's fatal rejection,
reuse and exact replay in both dense and sparse modes.

- `PYTHONPATH=src python .tmp/final-joint-physical/check-s2-cube555-wide-ring.py`
- `PYTHONPATH=src python .tmp/final-joint-physical/lower-producer-k1m.py --sparse`
- `python -B .tmp/final-joint-physical/probe-s2-sparse-layout.py`

Backend compilation and elapsed time on v5e-4 are open. Compare the
two modes on the same frozen K1M input through host-ready history and
compare their complete publication digests before changing the default.

### Align native TorchTPU with CUDA and test sparse action expansion

Use the donor's single-host birth placement from `3afd74a` and the
Stream5 boundary from the CUDA dispatcher. Existing four-chip receipts
establish balance-only state delivery and a 30.400923 s trained baseline
for the archived build. The ordinary Torch entry still needs an S5 request
for completed jobs at the drain boundary without demanding capacity for a
nonexistent next ring. Verify that an empty peer joins this request. Preserve
an occupied write-side choice when the selected S4 job's sibling has no space.
Pad the immutable hash table to the byte domain once and silence inactive
parents before the scorer. Verify that arbitrary inactive bytes and invalid
inactive keys never enter the live search or break collective ordering.

The S13 BFS speedups remove work via exact representation and smaller
transport ranges. Cube555 has neither S13's collision-free small rank nor
its relative-generator order. As a separate Torch option, precompute the
same permutation-support delta as sparse Pallas S2. A parent hash and exact
goal mismatch count are shared across actions. Each move gathers only the
values at changed positions and corrects both quantities. This needs a
read-only delta table and may lower poorly or pay more gather cost despite
the smaller extent. Keep dense ATen as the baseline default and compare
ordinary fixed-key publication, then full warm performance before using
the option as an optimization. Test with live and inactive tails and a
nonidentity move or a false exact goal sharing the same hash.

That build defaulted the multi-rank S5 period to the logical shard count.
The later committed-histogram revision restores the count of physical banks.
The six Torch CPU regressions passed. The case with pending S4 work on one
rank verified that the empty rank joined request 1 and its cutoff update.
The fixed-key ordinary driver with four simulated CPU ranks and sparse S2
matched all 4,097 saved row-37 frontier bytes and backpointers over five
rings at the then-configured period of 64 jobs. The cutoff is 1181, counts are
[1025, 1024, 1024, 1024], with 3072 surplus states and no pressure request.
The report is `.tmp/torchtpu/row37-fixed-key-cpu-sparse-s2.json`.

At 448 parents per rank, the ATen producer's independent NumPy check
matched 13,410 live Hash128 records and all 30 goal hits. An intentionally
corrupted live byte sharing a goal hash failed the exact goal test. Dense
and sparse produced identical metadata and flags through CPU fullgraph
Dynamo. The Cube555 lookups are 4500 logical positions per parent for dense
and 1470 for sparse. This is work geometry, not a time or byte measurement.
Trained row 40 with `--sparse-s2` replayed `-f3,f0,f1,d0` to the goal on CPU.
The previous v5e-4 trained and fixed-key receipts remain specific to their
bundles. A full-width physical remeasurement of the new Torch build and the
sparse A/B remain pending. Torch still uses serial host-controlled S4 jobs
and a padded ATen materialization buffer before compact balance delivery.

### Accumulate exact pressure bins from the merged winner mask

On the saved 2.219 s traced K1M run, request 2 spent 49.344 ms in
exact A/B histogram work on TPU0, including 10.636 ms in wide record
scatters. Keep the current co-ranked merge and sorted-prefix guard.
Feed score keys with their exact winner mask directly to the histogram
scatter, including the adjacent-lane check across tile boundaries. The
single-bank branch can read its score plane directly. Keep packed
records for S4/final publication and retain the defensive full sort for
unordered experimental inputs. The earlier binary-search direct histogram
changed its sort/search strategy and regressed in combination with a
separate final materializer. Retaining the same merge isolates removal of
the survivor prefix scan, eight-plane scatter and reload. It cannot
remove the remaining merge and histogram scatter, so the old trace is
neither the expected saving nor a same-source A/B. Verify exact bins,
request-2 readmission and fatal, and inspect the production TPU lowering
before any repeat physical profile.

The first lowering removed the sorted-branch record scatters but
duplicated the full histogram update across nested cases. Have each
branch return only its scores and mask, then accumulate once per span.
This keeps one histogram update site per span and leaves only bounded
score data in the case results.

On the abstract four-v5e K1M geometry (64 shards, 65,536 records per
bank, 307,201 bins), the matched histogram lowering removed all 13
wide record overwrite scatters. It retained five histogram adds and
left the unordered-input fallback with one ordinal scatter per span.
The production eight-ring consumer also lowered on the same logical
profile with eight scalar agreements, the S3 packed split and four
buffer donors. The `.tmp/final-joint-physical/lower-exact-pressure-k1m.py`
and `lower-owned-consumer-k1m.py` scripts reproduce the two frontend
checks with `PYTHONPATH=src` and `JAX_PLATFORMS=cpu`. Mosaic backend
execution and physical speed are open.

The 33-case integration group covered histogram snapshots, request-2
readmission with both histogram modes, retained fatal when no room can be
freed, and ordered final publication. After moving the histogram
accumulation outside the inner cases, the four threshold-path checks
passed again. The dedicated Pallas interpretation check still matched
the sorted and unordered fixture. It covers a duplicate on the 127/128
boundary and a live all-ones Hash128.

### Search S4 tile boundaries with only Hash128

The retained K1M trace identifies the co-rank search separately from
Pallas tile merge/compaction. Each input prefix is strictly unique and
ordered by hash, so co-rank needs only the four hash words. A/B copies
can be split by a tile boundary and the fixed A-first co-rank would
then hide a better B record. Keep the existing full-key tile network,
including its all-ones padding behavior. Compare score, parent high,
parent low and route only at tile boundaries where an A/B pair can be
out of full winner order. A boundary check must see a live record on
its right. Inside each tile the existing first occurrence wins.

This trades a short boundary correction for smaller co-rank gathers
and comparisons at every binary-search step. It does not shrink the
Pallas record transfers or change the local tile comparator, so
co-rank shape reduction alone cannot predict full-layer latency.
Verify a reversed best score and provenance across tiles, including
one case where the left record exceeds cutoff. Verify a live all-ones
hash and a stale matching tail, and inspect the full K1M lowering.

The matched abstract v5e pressure probe verified four-word co-rank
operands and four-word gathers at all five live-span widths. At the
largest span it gathers `[4, 1025]` instead of `[8, 1025]`, while the
tile merge still receives cuts and the two eight-word sources. The
same consumer lowered through the production four-rank K1M eight-ring
graph. Its textual StableHLO increased about 4% with the added
boundary logic, a size observation without a measured compile cost.

Reproduce the co-rank comparison with
`.tmp/final-joint-physical/lower-exact-pressure-corank-k1m.py` using
`--baseline --corank-words 8` and `--corank-words 4` under `PYTHONPATH=src`
and `JAX_PLATFORMS=cpu`. The final-resident test covers score, high and
low parent words, and route deciding the winner at the 127/128 boundary,
plus a live maximum hash in a partial mixed tile. A separate CPU tuple
model matched 4,096 cases including 1,593 boundary winner corrections.

All 33 cases in `test_beam_final_resident`, `test_beam_histogram_snapshot`
and `test_beam_s4_s5_service` passed locally. This checks final order,
pressure-bin counts and batched S4 commit bytes through CPU/Pallas
interpretation. Timing, backend compile and memory traffic on physical
v5e are pending.

### Publish committed Stream4 histograms in TorchTPU

The CUDA dispatcher builds the periodic Stream5 threshold from the
histograms published by completed Stream4 jobs. Torch currently rebuilds
these histograms by rescanning the resident record banks at every periodic
request. Store one histogram per physical bank and publish the new bins
with the cleaned prefix. Stream5 reads the committed bins and keeps the
per-shard maximum CDF. Request 2 still uses the exact Hash128 union of all
live entries, including dirty tails. The serial Torch dispatcher needs one
committed histogram per bank, about 150 MiB per rank at K1M. This moves work
from the periodic request into each S4 job, so a speedup depends on the
frequency of those jobs and requests. A CPU check can establish identical
selection and snapshot semantics; a new physical timing is required for
this build.

The donor's two-bank ready scan also gives an equal-credit/equal-kind
claim to the nonwriting bank, even if both banks are full and the receive
reserve is zero. Keep the current write side when its sibling has no room.
Test both orientations explicitly. This corrects zero-receive geometry
and should leave the distributed K1M discovery of ready banks unchanged.
Apply the same rule to Pallas so the two backends agree on this edge.
The existing full-bank cases should select the nonwriting sibling and
leave the write lane unchanged in each orientation.

The multi-rank period counts physical banks, not logical shards. Restore
128 completed jobs for 64 A/B pairs, and the donor's default of 64
on one rank. Derive the clean-ready watermark from the same geometry
function as Pallas. An explicit override still supports isolated tests.
For the trained timing, verify balanced full-K publication after every
timed call before admitting its sample. The extra count check is outside
the existing host-history-ready timing endpoint.

Nine Torch core tests, five Torch-related benchmark checks, and 52 Pallas
readiness and S4/S5 service checks passed. The regular CLI reproduced all
4,097 frontier rows and backpointers of the saved row-37 fixed-key oracle
over five rings with four simulated CPU ranks. The derived clean-ready
watermark is 32,618, period is 128, and cutoff is 1181. Row 40 with the
trained checkpoint on one CPU rank replayed `-f3,f0,f1,d0` to the goal
with the derived single-rank period of 64. A small trained paired run
checked all three published counts, and the new S4 and S5 functions
traced through CPU fullgraph Dynamo. Reports are in
`.tmp/torchtpu/row37-fixed-key-cpu-committed-s4.json`,
`.tmp/torchtpu/row40-cpu-committed-s4.json`, and
`.tmp/torchtpu/paired-smoke-32.json`.

### Invert the final compaction prefix with vector search

The archived K1M TPU0 trace attributes 17.507 ms to the final live-tile
compactor. Inside each contributing tile its inverse-prefix lookup
compares 128 destinations with all 128 source lanes, then reduces each
row. The inclusive live prefix is monotone, so seven vector gathers can
find the first matching lane with bounded binary lifting. Keep plan
lookup, source DMA, phase order and metadata assembly intact. The live
write mask bounds the requested ordinal to the source prefix. Masked
lanes may select a different source lane, but their reads stay in range
and no bytes are written. This trades a wide compare/reduce for serial
vector gathers. Identical outputs and smaller Mosaic shapes can verify
the mechanics. Gather latency and layer time still need physical data.
Check source holes, a partial cutoff tie, and a split tile on both sides
of the phase boundary before taking this into a physical profile.

The final selection and publication group passed 23 tests under CPU
Pallas interpretation. The new case compares all eleven output planes
against NumPy for 165 less-than records followed by 102 of 166 ties,
including a missing input tile, a split source tile, lane 127, and a
zeroed output tail. The case also passed separately with the explicit
in-bounds gather mode. A second fixture tested K=0, 111, 127, 128, 129
and 257 across both phases.

At K=1,048,576 the production four-rank final graph lowered to both the
compact and full frozen-bank branches in abstract v5e lowering. In each
compactor Mosaic IR removed the 128-by-128 compare and reduce and added
14 `vector<128xi32>` gathers, seven per phase. Reproduce the same-source
comparison with `PYTHONPATH=src`, `JAX_PLATFORMS=cpu` and
`.tmp/final-joint-physical/lower-final-live-compaction-k1m.py`. This is
frontend Mosaic lowering. Physical TPU compile and layer latency for the
new kernel remain open.

### Batch the request 2 dirty drain across independent shards

The retained K1M trace spent 134.039 ms before the exact pressure
histogram on TPU0. Two groups of 64 serial dirty sorts account for
78.428 ms within that scope. Both banks used the 16,384-record merge
with an 8,192-record dirty sort. Reuse the ordinary S4 four-job merge
for four adjacent logical shards at a time, once for A and once for B.
No observer reads these private shards until the dirty drain returns.
At one captured cutoff, updates to different shards commute. Both
siblings are dirty, ordered in their clean prefixes and smaller than
capacity. The serial write side after A then B is therefore A. Only
reorder when the completed counter can account for all eight jobs.
Any busy, fatal, unordered, unmatched-width, insufficient-epoch or
partial group uses the serial in-shard A-then-B path. In particular,
keep its exact accepted prefix at epoch exhaustion and its per-shard
fatal controls. The exact histogram, agreements, later clean drain
and full reservation stay on their existing path.

This replaces serial sort dispatch with bounded batched sorts and adds
temporary storage and a local eligibility check. Validate all bank and
histogram bytes and epoch/controls against the existing serial path,
and inspect the actual production K1M consumer lowering. The saved
trace identifies candidate work, not the expected latency saved.

The five-shard comparison exercised two real four-job commits followed
by one serial sibling, then repeated with room for seven jobs. The latter
kept the serial order, accepted A of shard 3, prevented B of that shard
from committing, and continued marking the next eligible shard fatal.
Both runs matched the serial reference across bank bytes, both histogram
versions, active version bits, controls and the entire epoch tile.
All 21 pressure preflight, readmission and S4/S5 service tests passed
under CPU execution and Pallas interpretation.

The production eight-ring, four-rank K1M lower contains two calls to a
shared request-2 commit body. Its dirty and histogram sorts are
`[4,8192]` and `[4,16384]`, followed by the batched co-rank merge and
the four-output aliased Pallas writeback. The consumer still has eight
scalar agreements and four donated resident buffers. Reproduce with
`.tmp/final-joint-physical/lower-owned-consumer-k1m.py` under
`PYTHONPATH=src` and `JAX_PLATFORMS=cpu`. The `--serial-pressure`
control removes only the new pressure branch. It changes the textual
StableHLO from 8,629,804 to 8,491,129 characters, a 1.63% increase for
the batch. This checks the generated graph; physical compile, HBM reuse
and warm time are pending.

### Skip TorchTPU response epochs with no balance traffic

The CUDA birth-placement branch at `3afd74a` schedules full-state sends
from the live balance counts. TorchTPU already limits live response rows
to the balance surplus, but constructs a response pack and enters its
count and payload collectives for every selected stripe. Derive a small
mesh-wide stripe mask from the exact selected birth and destination before
materialization. Use the existing shared schedule read to bring the mask
to the host. A stripe with no remote response still exchanges request
metadata as needed, materializes its local children and validates full
frontier/history coverage. A stripe with any remote row takes the same
counted exchange on all ranks, even if some ranks have no local send.

This adds one short device reduction and one small collective per final
layer. It saves response packing and collectives only for empty response
stripes. Check an ordered placement with both kinds of stripe and compare
the published bytes, routes and exact number of response calls. The
archived 30.400923 s trained baseline still describes its original build.

The paired report already holds both sets of score and hash settings.
Compare those fields and require birth placement on the Pallas side before
printing a ratio. They affect selection or the full-state traffic being
timed. This reuses both archived reports and leaves ring and tile sizes
available for backend tuning. The existing comparator test can make one
configuration field differ at a time, then compare the two measured pairs.

The two-rank regression observed two response epochs before the change
and one afterward, with one full state sent. It also matched the previous
publication after a late S3 overflow and retry. The ordinary fixed-key
runner matched all 4097 states and history records over five rings with
four simulated CPU ranks. The cutoff was 1181 and 3072 states moved for
balance. Trained row 40 replayed `-f3,f0,f1,d0` on one CPU rank. The
local-only and remote materialization variants both traced with Dynamo
fullgraph, and the check caught a remote record omitted by a bad schedule.
Fourteen focused tests passed. The tightened comparator recovered 10.269x
for the same-VM pair and 13.805x for the later cross-VM v5e-4 pair. Updated
TorchTPU backend compilation and timings are pending.

CUDA can limit each birth and target receive arena independently and use
more rounds under skew. TorchTPU retains the aggregate `world * chunk`
response limit for its single-host baseline. Placement order and the
number of moved states are independent of that scheduling choice.

### Use TorchTPU as the same-workload timing control

Reuse the measured four-chip TorchTPU control and the fixed-key publication
oracle. Keep the latest CUDA default branch as the S1–S5 reference and the
donor birth-placement branch as the reference for balancing only surplus
states. This pairs the user-requested finalization with the measured system.
Rerunning the old bundle would verify timing repeatability but would leave
the updated ATen path unmeasured.

Require the archived Cube555 histogram domain as well as matched scale,
max score and hash seed before reporting a ratio. The historical Pallas
runner uses 307201 bins without writing that field. A mutated Torch receipt
with the same score range but a different number of bins can currently
pass. Check it with a one-field negative case and reuse both physical pairs
to verify valid historical receipts still pass. Follow the Pallas runner's
cold call plus untimed warmup before recording new Torch samples. The
additional depth costs one warm call. It reduces first-use effects while
warm-sample timing alone cannot establish the absence of compilation.

The comparison still returns 10.268872× for the same-VM pair and
13.805241× for the later cross-VM pair. A changed Torch bin count rejects
both. The CPU model command published a 32-state depth on four calls and
recorded the first call, warmup, and two warm samples separately. The
existing physical receipts remain bound to their original runners.

Use the existing Torch depth-entry collective for common input admission.
Score mode and stop policy affect which collectives a worker enters. A
rank-local exception or a rank entering fixed-key shape validation alone
can block peers. A packed control vote with the same launch count keeps
the benchmark endpoint stable and detects the disagreement before S1.
Check scalar counts before narrowing so an out-of-range count cannot wrap
to a valid slot. The regression must fail the whole input, preserve the
previous publication, and allow a valid retry in the same session.

The mixed-mode case reproduced the collective mismatch before the fix.
After the fix, the two-rank test agrees on fatal for score mode, stop
policy, width, invalid storage, out-of-range count and fixed-key geometry.
The valid retry publishes one exact child and backpointer. The 51 Torch
and model-gate tests passed. The ordinary CPU runner solved Cube555 row 40
and replayed `-f3,f0,f1,d0` byte for byte. Its report is
`.tmp/torchtpu/row40-cpu-preflight-v2.json`. Physical validation and new
warm timings for this source are pending.

### Count final score bins inside the bounded resident union

In the archived joint-final K1M trace, TPU0 spent 16.60 ms in 64 scatter
calls over 32768 score lanes, after the frozen A/B winners were already
available. Accumulate bins from each logical shard's exact winners before
padding to the physical A/B shape. Keep one rank-local histogram and the
same cross-rank reduction and fresh cutoff. A live winner outside the bin
domain still enters the frozen view and contributes nothing to the bins.
Reject the same invalid controls before the local union. Empty shards
should issue no scatter. Direct callers can still ask for metadata only.

This moves the histogram carry into the shard loop and makes its update
depend directly on the merge result. A full A+B branch can issue one wider
scatter in place of two bank scatters. A shorter fixed span should update
fewer lanes, but the existing trace does not reveal the deduplicated
counts. Check exact bins, sentinels, spill into B, rejection and end-to-end
selection. Inspect the ordinary K1M lowering for the actual scatter width
per branch before using the result in a physical timing.

The ordinary four-rank K1M final lowered with one 307328-bin uint32
histogram and scatter widths 1024, 8192, 32768 and 65536 in both
storage branches, plus 131072 in the full branch. Reproduce with
`PYTHONPATH=src JAX_PLATFORMS=cpu python
.tmp/final-joint-physical/lower-final-resident-histogram-k1m.py`.

### Prune clean final records during the frozen A/B union

The same K1M trace spent 78.16 ms in the final S4 drain before the
60.72 ms frozen union. The drain's changed histogram versions and job
counter are private and discarded. Keep the final validation of busy
and fatal controls and the old all-nonempty-bank job budget. Drain
dirty prefixes only, and pass the active cutoff into the frozen union.
Pruning the clean siblings there gives the same winners because score
is the first tie-break field for one Hash128. Skip the drain entirely
when there are no dirty prefixes. The fresh final Kth calculation
still has no inherited threshold.

This can increase the merge input size before the union prunes keys.
If stale clean entries push raw counts past the compact view's limit,
the common full-width branch can run where the old path had compacted
first. Inspect that decision in the physical K1M check. Locally verify
the clean-only and mixed paths at a prior cutoff, including an A/B
duplicate, an above-cutoff record, underfill, ties, and rejected controls.

The archived TPU0 trace separates 9.51 ms in clean-only S4 jobs from
62.93 ms in dirty merges inside that drain. On all four archived ranks,
each shard reached the 8192 clean and 16384 dirty span branches. Thus
at most 24576 live input records per shard reached the drain, below the
32768 compact span even before pruning. These are old execution times
and bounds. The new physical timing is pending.

The final/resident/native-union regression group passed 39 cases on CPU
and Pallas interpretation. In the ordinary final call, clean-only input
skipped the S4 drain, a dirty tail drained at the active cutoff, and both
matched the cutoff, ties, frontier and parent links. The changed
two-rank birth-placement test passed both storage branches. On one rank
131 clean entries forced the mesh-wide full branch, with 128 above the
active cutoff. It published the same five selected children and exact
history after balancing. The compact case used the same ordering rules.

### Enqueue packed S3 transfers before waiting on their bytes

In the archived K1M trace, the packed candidate exchange took 72.68 ms
on TPU0 across 586 rings. It issued each power-of-two payload chunk and
waited for send and receive before issuing the next width. In a peer
epoch the chunks occupy disjoint aligned slices. Enqueue the live packed
chunks together, with a separate send and receive semaphore per binary
width and reused epoch slot. Each sender and its receiver derive the
same width and offset from the agreed count. Keep the ready handshake
before the count exchange and all payload waits before ACK and reuse.
Collector admission and source order stay the same.

This increases the number of DMA semaphore lanes and live descriptors.
The TPU can still serialize work on the same link, so the saved waits
do not translate directly to speed. The older staged and unpacked
direct paths keep their existing sequence. Exercise at least three
simultaneous chunks, unequal counts, zero peers and reused slots in the
distributed race-detecting interpreter. Check the Mosaic order and keep
the physical K1M timing open until measured.

The 42 exchange and collector tests passed in CPU simulation, including
the three-chunk slot reuse with eager and on-wait DMA. Ordinary four-rank
K1M Mosaic lowering shows eight binary issue sites before the sixteen
payload waits, with ACK after all waits. The lowering and interpreter
checks leave physical timing open.

### Slice full, in-bounds parent windows contiguously

The archived K1M trace gives 43.69 ms to the window gather. The retained
frontier has 262144 rows per rank and 448 parents per ring, so the current
gather uses absolute per-row indices even for complete windows well
inside storage. For a complete in-bounds window, take one contiguous
slice and reshape it into the existing ring/slot layout. Still mask dead
parents and preserve all controls. A window with a repeated ring, an
overflowing storage tail or an invalid identity uses the existing gather.
Choose at the window boundary so vectorization cannot run both branches.

This introduces a scalar device branch and may add compiler work. It
should replace per-row indexed loads in the common arm, but StableHLO
and CPU parity do not establish a TPU speedup. The existing multi-rank
window test already distinguishes first and last parents, sparse ranks,
keys, payload IDs and a repeated tail. Also check the K1M gather lowering
before touching the host scheduler or the score path.

The XPlane archive contains all 74 gather launches per rank. Module totals
are 43.694, 12.561, 14.354 and 12.560 ms. Within the module each rank spends
about 0.879 ms on the indexed gather and 9.624 ms on `copy.15`, which
converts the layout of the full `[1,262144,160]` buffer. Each copy accounts
for 80 MiB of nominal read plus write bytes. The new path applies to
73 full windows, with one repeated tail. Verify the optimized layout and
presence of that copy on the next physical trace before attributing a win.

The ordinary four-rank K1M lowering now has one `[3584,160]` dynamic
slice and keeps the indexed tail. A 600-case CPU differential against
the archived single-ring producer matched every byte, base, count,
payload and error leaf, including wrapped indices, aligned storage, a
short storage and the repeated tail. Reproduce the full producer graph
with `PYTHONPATH=src python .tmp/final-joint-physical/lower-producer-k1m.py
--window-slice`.

### Bound medium periodic score snapshots to 16384 records

In that same trace each rank ran the periodic compact-score scan once
over 4,194,304 lanes and twice over 524,288 lanes. The wide scatter took
36.608 ms. The active S4 prefixes in that call fit in 16384 records per
physical bank, but the next available span after 8192 was the full 65536.
Add the observed 16384 span. It reduces the selected kernel input to
1,048,576 score lanes at 64 logical shards and leaves the exact request-2
union intact. One branch increases compilation size. Larger active banks
still take the existing full span. The existing active-version oracle
should cover 16384 and one beyond it. Check the sized scatter in the
ordinary K1M lowering before claiming a change to the real program.

The archived committed-score sort width is at most 16384 for ordinary
S4 and request-2 S4 on this depth. Input histogram controls start empty.
The wider periodic scan therefore came from an active count between 8193
and 16384. The snapshot oracle checks the new branch endpoints with a
stale inactive version, repeated keys, and out-of-bin scores. The ordinary
consumer TPU lowering lists scatter widths 8192, 65536, 524288, 1048576
and 4194304. The exact pressure path, request reductions and four buffer
donations remain. The 49 frontier, scheduler, histogram and admission
tests passed. Run the graph check with `PYTHONPATH=src python
.tmp/final-joint-physical/lower-owned-consumer-k1m.py`.

### Let the scorer consume the stored parent pitch

The archived K1M search issues a separate `jit_gather` to crop each
parent from 160 to 150 bytes before the Artgor prefix. That module spans
22.197 ms across 74 calls on TPU0. The exact prefix already crops to
logical state length before embedding. Configure the search scorer to
receive the padded pitch directly and leave the existing standalone
scorer profile at its original shape. Pad the diagnostic input once on
the host so it exercises the same prefix shape as search. This changes
the module boundary and can change the compiler's assigned layouts.
Check that padding contents have no effect and that the ordinary caller
feeds the wider argument to the compiled prefix and retains the separate
head. Test the two paths on physical TPU before assigning observed time
to the removal.

The XPlane leaves for that separate crop total 0.226 ms. The larger
module envelope includes scheduling time, so it is a weak standalone
speed estimate. The patched scorer at the production four-rank K1M
geometry lowers the rank-local `[3584,160]` input crop to `[3584,150]`
inside the prefix loaded from the real `q555_2k_BEST.pt` checkpoint.
The ordinary scheduler test compared every score with the prior cropped
caller while filling padding with byte 255. The 47 scorer and Cube555
runner tests passed. Runtime timings and optimized layout of the new
producer remain open.

### Skip old S3 bank reads for fully overwritten tiles

The saved v5e-4 trace spends 77.0 ms in 586 coalesced collector calls
on TPU0. The kernel loads the old tile even when local and peer appends
replace every record. Track coverage of the whole bank interval in
source order while finding its bounds. A fully covered tile can start
from initialized scratch. Partial tiles and disjoint extents still need
the old bytes. This adds coverage arithmetic and a predicate, so a
mostly pruned layer may see little benefit. The packed-capacity fixture
crosses both source and destination tiles and splits a full destination
tile across local and peer writers. Validate complete bank bytes and TPU
lowering before measuring the next physical bundle.

The 12 existing collector cases passed on CPU. At shard 1 the fully
covered tile [128,256) receives local [128,253) and peer [253,256);
both boundary tiles keep their unmodified bytes. The four-rank K1M
consumer lowered with the collector, the same shared S3 wire and all
four buffer donations. No physical skip frequency or speed was measured.

### Match sparse S2 move tiles to support size

Cube555 has 18 moves that change 20 positions and 12 that change 44.
The optional sparse path now shares the original parent pass and uses
24- and 48-position tiles, then restores the donor action order before
joining scores, hashes and provenance. The planner minimizes padded
positions across at most two buckets. A uniform support width still
uses one move kernel without a reorder. This trades a second kernel
and an output gather for fewer position operations and smaller input
tables. Dense S2 remains the default.

At 448 live parent slots the declared sparse work drops from 819,200
to 598,016 position lanes, including physical parent padding. The
delta table drops from 5.625 to 3.9375 MiB per replica and the source
gather from 720 to 504 KiB per ring. These are shape differences.
Actual HBM traffic and elapsed time need the paired physical run.

The recorded Cube555 input matched all 13,410 live Hash128 records,
30 exact goal flags and the zero inactive tail. The interleaved
two-bucket fixture matched all dense producer leaves, including
scores, provenance, a partial ring and an empty rank. Seven focused
CPU tests passed. The two public-session tests passed two consecutive
searches with replay in each of dense and sparse modes. The ordinary
K1M TPU lowering contains the two source gathers at [512,18,24] and
[512,12,48].

### Issue S3 traffic across independent peer snapshots

The archived K1M trace on TPU0 has 586 calls to the count-bounded
exchange (72.680 ms), versus 6.164 ms in shard-directory validation.
The old exchange completes counts, payload and acknowledgement for
one peer offset before starting the next. Try posting traffic for all
three offsets of the four-rank packed path before waiting on their
payload bytes. Each offset already owns a distinct source-ordered
snapshot. Use dedicated scratch slots and a distinct semaphore per
offset and payload width, retaining every send/receive wait and ready
and acknowledgement. Keep existing serialized behavior on other
layouts and ranks. This adds scratch and lets the fabric arbitrate more
concurrent transfers. Contention or compiler barriers may offset the
latency benefit. Evaluate asymmetric, zero and multi-chunk peer counts
in the race-detecting interpreter and verify lowering before measuring
on the target slice.

The 24 remote-transport tests passed. The packed four-rank test also
passed after marking every directory lane by sender and epoch, so it
checks the entire 128-word count DMA, including zero-payload peers.
It tests both eager and wait-driven Mosaic interpretation. The ordinary
K1M target lowering shows eight binary-width enqueue sites before the
payload waits and acknowledgement after them. The three offsets never
share a live DMA semaphore. These results establish byte order and
lowering. The effect on physical ICI time remains open.

### Reuse a staged source tile across S3 bank boundaries

The archived collector took 77.000 ms on TPU0. One source extent can
cross a destination tile boundary while both writes reference the same
source tile. Keep the source ID and aligned column of the existing VMEM
scratch tile across destination tiles within one shard and sibling.
The next source read reuses the tile only on an exact match. A two-tile
source read retains the second tile's tag. This adds scalar comparisons
and loop state, with no extra source scratch. The win depends on extent
length and alignment. Preserve a waited DMA before accessing a new tile
and materialize the first gather before a second fill overwrites scratch.
Use the existing packed-capacity fixture where both a local and a peer
extent cross a destination boundary.

All seven coalesced collector cases passed with the Mosaic race
interpreter, including the crossed destination tiles, wrong directory,
late aggregate overflow and common refusal. On the K1M target,
Mosaic materializes the first vector before the optional second fill,
carries the two tag scalars and retains the original VMEM refs and DMA
waits. The ordinary consumer still lowers with four donations and the
same request-2 batch. Reuse frequency, ICI overlap and end-to-end
duration still need a physical measurement.

### Batch ordinary S4 jobs on fresh siblings

The archived physical layer shows 250 ordinary S4 full-sort jobs on
TPU0 and 134 dirty sorts feeding a merge. The full sorts allow at most
49 four-job groups when counted within their original rounds. This is
an upper bound before checking each group's exact shape and order.
The current code already replaces the old 8192-lane bitonic sort with
native XLA. The raw [8,16384] bitonic events belong to S3 according to
their source stack. They cannot justify widening the native S4 sort.
The ordinary four-job path, however, requires a nonempty
clean run for every job. Add a group for fresh siblings in the same
bounded native-sort span. Select the same ready shard prefix, threshold
and sibling, and use the existing aliased writeback for records and
histogram versions. Batching trades wider simultaneous sort scratch
for fewer serial dispatches inside the TPU loop. Check byte equality,
zero retention, S5 period and counter saturation against serial S4.

The ordinary K1M lowering now contains a four-row 8192-wide key sort
and a four-row score sort in the new path. The request-2 merge still
has the existing bounded dirty sort and all four main buffer donations.
Four local batch and pressure tests passed. The fresh batch with a
nonready shard between jobs matched serial A/B bytes, both histogram
versions, public S5 and the exact completion prefix at uint32
saturation. This verifies the batch contract and lowering. The
realized batch rate, scratch and elapsed time are physical checks.

### Compact merged S4 winners with a one-plane scatter

The archived S4 mixed-merge scatters took about 10.0 ms in ordinary
rings, 9.8 ms in the pressure drain and 18.2 ms in final mixed unions
on TPU0. Use the same ordered winner mask and exclusive ranks to
scatter source ordinals. Gather the eight rows once and restore the
neutral tail exactly. Live targets are unique; discarded lanes are
assigned distinct out-of-range targets. This trades one gather for a
narrower scatter. The pressure histogram already consumes its own mask.

The three existing resident-union cases passed with full record and tail
comparison, including an equal-hash pair split at lane 127/128 and the
fallback for an unordered bank. The v5e lowering shows scatter shapes
[16384], [4,16384] and [32768] for single, batched and final compaction,
respectively. Physical time and memory traffic remain open.

### Carry immediate-goal hits with the existing candidate hash

For the ordinary external-scorer window without K1/K2, S2 already puts the
same Hash128 in the first four candidate words for each accepted goal hit.
The suffix ID is zero. Carry the hit mask alone on this boundary and reconstruct
the solved row in its existing kernel. Keep explicit solution hashes and suffix
IDs for BFS-touch and direct diagnostic callers. This removes five output
planes, or 2.5 MiB per rank per eight-ring window at 16,384 lanes. It trades
an explicit payload for a shared invariant between S2 and solved append.
The XLA compiler may already share or eliminate some buffers, so the ABI
reduction does not predict the physical HBM savings. Check exact goal replay
and fatal-hit suppression via the public session, preserve the full K1/K2
contract, and check that a K1M TPU lowering actually drops both leaves.

Twenty-two focused CPU cases passed. The public two-search session
replayed both starts with dense and sparse S2 and rejected an invalid
score on a goal hit. The explicit K1/K2 batch suite still passes. Dense
and sparse 4-rank K1M window producers lower with neither optional
solution leaf. The matching owned consumer accepts that ABI with all
four existing bank/histogram donations and the existing request-2 path.
The immediate solved-record kernel takes only candidate words and depth;
the explicit variant still takes the hash and suffix payload. Physical
latency and peak HBM for this build remain unmeasured.

### Pack S3 wire positions with one index per winner

The recorded K1M run used the 2,048-key S3 branch in 401 of 586 rings.
The directory pack currently gathers all eight record words and scatters
all eight into the full 16,768-column wire, even in that branch. On a
128-aligned sort width W, the aligned live owner spans sum to at most
W + 128 * (world_size - 1). Each owner adds less than 128 columns, and
the overall span is a multiple of 128. Scatter one encoded source
ordinal and owner per admitted winner within that bound. Gather the
eight original words once and reconstruct the route. Pad afterward to
keep the fixed wire and existing ICI offsets. At the 2K branch this
exchanges a wide scatter for a gather over 2,432 output columns and a
neutral pad. The new gather includes rank padding, so the lowering and
exact wire oracle can prove the shape and bytes but not the net gain.
Check a case reaching the aligned bound and both ordering-key paths.
The same pack reads a 256-entry shard prefix for every output position.
Its gather accounted for another 24.24 ms on TPU0. Subtract the owner-start
vector from the aligned wire starts once and broadcast-select the gap on
four ranks. The position formula is still the winner ordinal plus the
padding inserted before its owner. Keep indexed owner lookup for larger
meshes. This trades the wide gather for up to three scalar selections.

Both complete wire/directory oracles passed at 16,384 capacity and 2,048
admitted rows on four and eight CPU ranks, with every peer present. On
four ranks the owner counts 1, 1, 1, 2045 use the full 2,432-column span.
Both generic payload keys and packed ordinal keys match the NumPy wire,
including route words and neutral padding. The remaining affected S3 and
round checks and the existing original C++ routing smoke also passed.
That smoke uses the general owner path; the independent wire oracle
covers the changed shard-directory path.

The ordinary four-rank K1M lowering has one-plane scatter widths 2,432,
8,576 and 16,768. It has no eight-plane wire scatter and shares one full
wire value across the same three Pallas consumers. The request-2 path
and the four owned-buffer donations still lower. On TPU0 the old wire
scatter and old shard-offset gather each accounted for about 24.2 ms;
the new physical layer time and allocation peak are still open.

### Write an ordinary single S4 job directly to its resident bank

The ordinary single-job path currently selects a full private sibling,
reads the old histogram rows, commits the sorted prefix into those private
buffers, and copies their prefixes again into the four resident arenas.
For canonical bank tails with compact histogram storage, the final writer
already rounds the old and new live spans to 128 and uses the new histogram
count from its own tile. It does not need the previous rows as inputs to
that private commit. Select only the occupied sort-width span, reuse the
existing stable preparation, and return the prepared records, histogram
and controls to the existing four-alias writer. Keep all full arenas out
of the dynamic width switch results and leave the dense or noncanonical
path in place. Static padding on private results may still allocate
full-width scratch. Check the actual K1M graph for the bounded reads and
absence of the private commit in this path, and compare full bank bytes,
both histogram versions, threshold and epoch with the old single-pair path.

The recorded physical K1M trace had 384 ordinary single S4 jobs per
rank. On TPU0 the old full-sibling select, two old histogram slice
operations and private commit totalled about 8.94 ms. Those are old
operation durations, and the new padding can offset the reduction.
The current production K1M lowering replaces the six private commit
sites in `service_one` with bounded input slices and one four-alias
resident writer. No conditional returns an entire resident arena.
The separate request-2 paths and four main buffer donors still lower.
The legacy-byte oracle covers both siblings and both histogram versions,
including the wider branch where 132 retained records yield 131 histogram
keys. Physical bandwidth, allocation and full-layer latency remain open.

### Carry S3 tie order implicitly in ordinary S2 windows

Each admitted slot emits payload ID `ring_base + slot * slot_pitch + lane`.
Assembly preserves the fixed slot position, including gaps. The common base
can be dropped after the existing overflow checks and the checked producer
can communicate the original physical lane implicitly. The K1M pitch
13,440 and 307,201 bins fit one uint32 key, so the directory path can
statically use the packed key without rechecking the payload tile or
tracing the generic eight-key sort. Other geometry uses the original lane
as the final explicit sort key. Single-rank and nondirectory paths may
synthesize it locally. Standalone callers with arbitrary payloads keep
their current behavior and checks. This saves 512 KiB of declared output
per rank per eight-ring window. The S2 Pallas metadata kernel still writes
a private payload plane as part of its existing ABI. Check arbitrary
payload fallback, high absolute IDs, inactive gaps, and exact bytes on
both sides of the radix limit before judging the physical benefit.

Sixteen focused CPU cases passed, including window replay, the partial
slot and wrap guards, the same high-ID duplicate winners and every wire
word and offset for explicit, packed implicit and unpacked implicit keys.
For normal K1M, the dense and sparse v5e producer lowerings have no payload
leaf. The matching owned consumer contains only the six-key S3 sort at
2,048, 8,192 and 16,384 lanes, preserves the shared wire, request 2 and
all four buffer donations. The logical lossless reduction at the window
boundary is verified. The actual payload scratch, compilation time and
warm execution on physical v5e-4 remain unmeasured for this bundle.

### Omit the private candidate-ID output in the metadata kernel

The earlier implicit-order window drops the ID array only after S2 has
written it as a Pallas custom-call output. Move the same static choice to
that custom call. Omit the output reference and store while still
computing lane-local overflow from the original absolute base. Per-slot
assembly preserves order and validates a homogeneous payload ABI across
all slots. Ordinary per-ring capture and external fixed-key diagnostics
continue to receive explicit IDs. This trades a static kernel variant
for less per-slot scratch and memory traffic. Compare both calls' record
and error outputs for valid, wrapping and invalid-key cases, and confirm
that the production dense and sparse TPU graphs omit the custom-call
result, not just the window leaf.

At the 4-rank K1M geometry, both the ordinary dense and sparse producer
lowered with only `u32[8,13440]` records and `u32[1,13440]` lane errors
as the metadata custom-call results. Both still take the absolute base.
Fourteen metadata tests passed. Seventeen producer, window, session and
ring tests passed in the first group. Its one failure was a test reading
`ring.found` instead of `ring.batch.found`. The corrected overflow case
passed for both ABIs. Physical allocation and elapsed time remain open.

### Collect accepted direct hits in the Torch reference

CUDA Stream2 increments a bounded solved arena even with early stop
disabled, provided the caller supplies solved buffers. Torch's timing
entry leaves these buffers off, but had no way to collect without
stopping. Add an opt-in bounded rank-local arena to the ordinary depth
driver. Keep the existing timing and first-hit entry points. Record a
batch only after the common S3 outcome accepts it, so a failed batch
cannot leak hits and earlier accepted batches remain inspectable.
Use the existing per-ring status and masked append, with no new
collective. The focused test should distinguish three separate outcomes:
two rings publishing with their hits, capacity overflow preserving the
attempt count, and a bad later ring retaining only prior accepted hits.
That demonstrates direct solved ABI and transaction boundaries on CPU;
it does not prove TorchTPU lowering, overlapped scheduling or K1/K2.

The ten Torch CPU tests passed. The distributed test matched published
frontier/history with and without collection, checked the direct goal's
Hash128, parent64 and packed route, distinguished a two-hit attempt from a
one-row arena, and excluded a healthy rank's hit when its peer rejected
the same ring. The 30.400923 s native K1M baseline remains tied to the
earlier four-chip report and the no-collection timing entry. The append
also passed CPU Dynamo fullgraph with a second, overflowing batch. The
actual paired report comparison reproduced 10.268872× at the same timing
boundary and on the same VM.

### Merge only the five pressure-histogram words

Keep the co-rank split and bounded sorted-union algorithm for request 2.
The histogram observes Hash128 equality and the smaller score. It never
uses parent or route when the scores tie. Project the two staged inputs
to hash plus score before the tile merge and compare only score when a
duplicate crosses a tile boundary. Keep the eight-word resident input
DMA, unordered fallback, and provenance comparisons on S4 and final
records. Projecting before DMA would need a different layout or extra
reads, so this change targets merge instructions and the declared result
width first. The TPU may round the vector layout back to eight rows. Check
both sorted and fallback histograms and the exact readmission/overflow
path, then inspect every pressure span in the v5e lowering. A narrower
result alone cannot establish a faster complete depth.

Each tile compare/exchange can share one ordered comparison across its
min and max lanes. Every output word participates in the tuple, so the
max lane can also select its partner on equality without changing any
word. Replace the second lexicographic chain with a boolean equality.
This also applies to full-record S4 and frozen-bank merges. Check the
same exact-record and all-ones cases and inspect emitted TPU operations.

The four-rank K1M pressure lowering reports five output words at every
span from 1,024 to 131,072 with the original two eight-word inputs. In
the emitted Mosaic IR, a single 32,768-lane merge uses 224 → 112 row
comparisons for full records and 140 → 70 for hash plus score when only
the compare/exchange formula changes. These are static counts before
physical code generation. Ten pressure, admission, and final-threshold
cases passed after narrowing. On the final code, five focused cases
passed for cross-tile and full-width duplicates, byte-exact full-record
tie order, and serial versus batched S4. The regular donated K1M consumer
also lowered with the compact pressure path and four retained donors.

The read-only Google Cloud list for `tpubeamsearch/us-west4-a` showed
the TorchTPU VM `TERMINATED` and the three listed queues `SUSPENDED`.
There is no fresh physical compile or timing for this change. The prior
K1M XPlane attributed 8.818 ms to the exact-histogram tile merge and
16.057 ms to its 64 histogram updates on TPU0. These measurements scope
the old work and do not estimate the new full-layer speed.

### Reuse S3 source tiles across shards and siblings

The saved K1M XPlane shows 77.000 ms on TPU0 for coalesced collector
scatter over 586 rings. A packed source is shard-ordered, so a source
tile may feed two siblings' destination tiles and several adjacent
shards. The previous single tagged tile is dropped at each sibling and
shard boundary. On the ordinary two-to-eight-rank path keep one 128-lane
VMEM tile and an SMEM aligned-offset tag per source, initialized once
per ring. Use one program with a sequential shard loop so scratch
lifetime is explicit. Existing preflight, common error, extent order,
waited DMA and both bank aliases stay in place. Meshes with more than
eight sources still use a per-shard grid and a bounded scratch cache.
The extra source scratch on four ranks is 12 KiB. A missed hit or
serialized kernel scheduling may offset any hardware gain. Verify
spans crossed within both source and destination tiles, shared source
tiles across shards and siblings, and unchanged refusal before lowering
the full eight-ring K1M consumer.

The grouped live prefixes progress monotonically in source coordinates.
Each shard sends a given source extent to one sibling, so visiting the
two siblings does not reorder that source. A standard cached source can
cross a destination boundary without rereading its prior aligned tile.
On the two-shard, four-source fixture, Mosaic interpretation counted
seven candidate source DMAs when tags were reset at each shard and four
when they persisted. The bank RMWs and directory-validation DMAs are
outside that count. All seven coalesced collector tests passed under
the Mosaic race detector, including the two-bank byte and control oracle
and aggregate overflow with no partial write. The separate nine-source
interpreter check matched the one-slot fallback, and the publication
rollback/retry test passed. The full abstract v5e-4 K1M consumer lowered
with the packed shared wire, request 2 and four retained donations. The
existing `lower-owned-consumer-k1m.py` reproduces that check. New physical
wall time, occupancy and effective bandwidth are still open.

### Compact bounded S3 sort inputs by ordinal

The short and middle S3 sort widths currently scatter every input key
plane before sorting. Compact one source position per admitted record,
then gather all keys at the chosen width. The full-width route still
sorts the original positions. The narrower writes trade scattered key
updates for a bounded gather, which can help when the current cutoff
admits fewer than 8,193 of 16,384 slots. The count, order and sentinel
are unchanged. Check both packed and generic payload ordering, the
same-width transition and a full v5e-4 S3 lowering. This change does not
predict the cost of the gather or the resulting layer time on hardware.

The four-rank v5e-4 lowering for the eight-ring K1M consumer has ordinal
scatter outputs of 2,048 and 8,192 signed integers. All three native sort
widths still have six keys, and the owned stream buffers still have four
donations. In the targeted CPU suite, 17 cases passed. The four cases
requiring the original C++ source oracle passed separately with that
oracle enabled. The native Torch search and pressure suite passed 10 CPU
cases, and six CLI and paired timing checks passed. The README now shows
the paired Pallas command from the current checkout, using the same frozen
input and geometry as the archived 2.202129 s run. This was not a new
physical timing run.

### Share parent tiles across sparse S2 rings

The ordinary sparse producer is already called in a fixed eight-ring
window, but the assembly scan invokes Hash128/goal kernels separately for
each ring. On K1M each call pads 448 parents to 512, so the window uses
32 tiles instead of 28. Calculate the sparse hash and exact goal over
the flat window first, then split the outputs at the original slot
boundaries. Restore each slot's safe live mask before the existing score,
metadata and error logic. Keep ring positions, original counts, S3
admission and stop on their existing boundaries. Dense and K1/K2 retain
their original paths. Aligned slot sizes keep the original sparse
schedule because batching cannot save tiles there.

Also pass old/new goal labels with a singleton lane axis and broadcast
inside the TPU compare. This avoids building a full-width table at the
kernel boundary. The sparse hash source staging spans more parents at
once. At K1M the two buckets together declare about 3.45 MiB of uint8
gather results per rank, so any HBM or wall-time improvement needs a
physical measurement. Compare every window leaf across a tail, verify
an invalid ring contributes no solved hits, and inspect the production
TPU custom calls and padding before measuring.

The ordinary v5e-4 K1M lowering has one parent-hash call with
`[28,4,128]` output and two move-delta calls over the shared window.
Their goal input shapes are `[160,1]`, `[18,24,1]` and `[12,48,1]`.
The metadata call still emits 13,440 positions per original ring.
Dense lowering also passed. Reproduce the two shape checks with
`.tmp/final-joint-physical/lower-producer-k1m.py --window-slice` and
the same command with `--sparse`, using `PYTHONPATH=src`.

The two-rank scheduler test matched every dense and sparse output leaf
at a rank-empty tail, nonzero first ring, repeated tail, and invalid
live score/count. The separate Cube555 permutation/Zobrist oracle
matched 13,410 and 3,870 Hash128 values on two 448-parent raw slots,
with 30 and 31 exact goals and zero inactive lanes. The S2/operator
suite passed 23 cases and the scheduler/session suite passed 20,
including one shared case. Sparse stays selectable through
`--sparse-s2`. No physical compile or trained depth was run here.

### Gather final requests at the transfer epoch

Birth placement already knows the stable positions and intervals. The
joint-history path scatters four request words into a full Kmax arena,
then reads that arena in bounded ICI epochs. Keep one inverse ordinal
per grouped position and gather the four original words only for the
current transfer. Reuse the existing aligned packer on the ordinal
plane, including its count and error controls. Reject an invalid live
ordinal before any requests can be sent. Preserve phase/owner order
inside each birth rank, checked uint64 parent words and the existing
balance-only response path. The legacy separate-history path keeps its
grouped request array.

For K1M this removes three of four full grouping output planes, or
12 MiB/rank of staged writes. The saved XPlane measured 85.75 ms in the
older seven-plane grouped scatter, so it cannot attribute that time to
the four-plane implementation. The new per-epoch gathers may be less
coalesced than reading already grouped payload and need a physical
comparison. Check each outgoing word, count, invalid index, empty
peer and final history, and verify the scatter and gather shapes in
the ordinary v5e-4 lowering.

The first full TPU lowering exposed a Mosaic restriction on
`take_along_axis` with a singleton index batch. The ordinal packer now
explicitly gathers each 128-lane half as a vector. The ordinary K1M
graph has one `u32[1,1048576]` request grouping scatter, no
`u32[4,1048576]` grouping scatter, and an epoch gather to
`u32[4,4,4096]`. The existing `lower-final-resident-histogram-k1m.py`
probe verifies those shapes alongside the frozen histogram widths.
This verifies lowering and declared staging, not device memory traffic.

The final request/routing group passed 46 CPU and Pallas interpreter
cases. After the singleton gather fix, three focused chunk and
four-rank birth-plan cases passed again, as did both race-detecting
two-rank final publication cases. They cover balanced and surplus
delivery, exact frontier bytes and backpointers, multi-tile requests
and invalid-ordinal suppression. No physical runtime was started.

### Keep only delivery metadata after the frozen union

The joint request/history route reads only parent words and route from
selected records. Keep the full eight words through Hash128 dedup and
the cutoff histogram. Then write four frozen words (including score)
and six selected words (including index and validity). Restrict the
projection to bounded finalization with joint history. Direct callers
and separate history keep their existing layout.

This should halve the declared resident output and remove five
full-width selection planes per rank. It adds a second static ABI and
may leave the cost of the upstream union unchanged. Compare the same
balanced, surplus, duplicate and rejected inputs through both paths,
then check the actual K1M lowering. Those checks can verify exact output
and shapes. The effect on device traffic and runtime needs a physical
comparison.

The ordinary four-rank v5e K1M graph lowers with frozen inputs
`u32[128,4,32768]` and `u32[128,4,65536]` and a
`u32[6,1048576]` selected output in both cases. The preceding
eight-word layouts held 128/256 MiB per rank at those spans, versus
64/128 MiB after projection. The selected layout falls from 44 to
24 MiB per rank. These sizes describe declared arrays. The K1M probe
also retained the histogram scatter widths and bounded request gather.

The resident, selection and birth-placement suite passed 28 local
cases. A separate rerun of the resident span-boundary oracle passed
both layouts with identical cutoff bins, including score-zero, duplicate
hashes crossing the A/B boundary, unsigned parent words and the neutral
tail. Both race-detecting two-rank publication cases passed with all
projected and full output leaves equal. The independent oracle checked
ordered frontier bytes and backpointers with truncated ties and the
expected balance surplus. A count above one bank's capacity produced
common error, zero target counts and unchanged frontier/history scratch.
No physical execution or timing was performed for this change.

### Finalize dirty records without publishing private S4 jobs

After the writer drain, final selection only observes the minimum record
per Hash128 in A+B. The unsigned winner tuple starts with score, so
pruning at the active cutoff commutes with taking the per-hash minimum.
Merge admitted clean and dirty records directly when their total fits
the existing 8192-lane native sort. At wider counts, use the existing
bounded S4 winner preparation on just the dirty siblings of one shard,
then take their union. Skip the intermediate bank, histogram, version and
epoch writes. Keep the common busy, fatal, capacity and job counter gate
and the fresh final threshold. The ordinary S4 and request-2 services
still publish their state before any following ring.

Always sorting raw A+B can enter the wide Pallas bitonic path, so use
the native-sort limit as the crossover. Select the common storage span
from raw counts before private preparation. This can choose a larger
arena when records are heavily pruned, though the archived K1M trace
bounds the raw shard totals below the compact span. The private wide
path also gives up batched commits across shards. Verify both branches
at the crossover and compare exact cutoff and publication before
checking the production v5e lowering for removed commit sites. The
archived stage times cannot predict the new physical runtime.

The resident and ordinary final depth group passed 20 CPU cases.
At raw totals 8192 and 8193, the independent fixture gets the same
four ordered winners and exact bins, including a cross-bank duplicate,
an unsigned provenance tie and a dirty record above the active cutoff.
Both race-detecting two-rank publication cases passed with exact
frontier and backpointers, balance-only movement and no partial
publication after an invalid count. The shared S4, admission, and
request-2 suite passed 20 cases.

The production four-rank K1M final lowers without the S4 claim,
record/histogram release or shard writeback sites. Both final storage
spans still prepare wide dirty prefixes locally and keep the same
four-word resident, six-word selected and bounded request shapes.
The eight-ring consumer still lowers with four donated buffers and the
request-2 S4 commit. Reproduce with the existing
`lower-final-resident-histogram-k1m.py` and
`lower-owned-consumer-k1m.py` probes under
`.tmp/final-joint-physical/`, with `PYTHONPATH=src JAX_PLATFORMS=cpu`.
Both are offline v5e lowering. Physical compile, live scratch and
warmed depth latency with this bundle remain unmeasured.

### Verify the short Hash128 sort key in wide S3 spans

The exact packed-ordinal S3 path sorts by route, four Hash128 words
and the score/ordinal key. First try route, high 64 bits and the same
score/ordinal key. Within each adjacent live route/high64 run, read
the original low 64 bits by ordinal. Any differing low words trigger
the existing full sort at that width before constructing a directory
or sending bytes. Otherwise each run represents one full hash, in
the same order with the same winner. Routing still uses all 128 bits.

Use the check at 8192 and 16384 lanes in the ordinary implicit path.
The archive puts 72.8% of sorted positions in those widths. Leave the
2048-lane path unchanged because the extra gathers and reduction can
cost more than two sort words. The checked path may still cost more
on TPU and uses a second sort on real high64 aliases. A route-local
sort needs a new bounded skew plan, so it is a separate option.
For this change require byte-identical wire and counts with and without
an alias, then inspect the ordinary v5e graph for the narrow sort and
its exact fallback. A warm physical comparison is needed for speed.
Use same-route aliases that differ in each low word separately so the
fixture also detects a check that reads only one of those words.
Reuse the full-span ordinal fixture for the real non-power-of-two
pitch of 13440, where recovering the lane requires a remainder.

The affected directory and split suite passed 34 cases. The skipped
C++ donor comparison then passed with the existing source oracle.
The checked prefix passed all three alias cases against both the
six-key control and the independent wire/directory oracle, including
ties, a masked lane, an all-ones hash and empty peer. The updated
full-span ordinal case passed at capacity 16384 and pitch 13440.

The production v5e-4 K1M eight-ring consumer lowers to six sort
operands at 2048, and four operands with a conditional six-key
fallback at 8192 and 16384. The checked branch, shared packed wire,
request-2 commit and four buffer donors are visible in
`.tmp/final-joint-physical/lower-owned-consumer-k1m.py`.
Physical execution and sort/depth timings were not measured.

### Use native TorchTPU as the CUDA-architecture control

Keep the existing ATen search and compare the ordinary S1–S5 contracts
against donor main `dfa62e9`. Use `3afd74a` for birth placement, since
that donor branch carries the balance-only finalization. The archived
trained throughput and the separate physical fixed-key publication answer
different questions. Keep both. A matched trained input alone cannot prove
ordering parity because the backends produce their own BF16 keys.

Check balance in the timed Torch runner from the committed history after
the samples. Reconstruct the actual birth/destination counts independently
of the planner and compare both the number of moved children and the
minimum surplus. This catches an unnecessary published transfer even if
the planner's reported count is correct. It costs a host scan and a small
gather outside the measured interval. It neither measures ICI bytes nor
detects an unused wire transfer, so keep the existing test of actual
response send counts. A current physical run is still needed for timings.

The 12 affected CPU tests passed. The existing two-rank case sent one
state and detected an injected three-move publication with the same quotas
and the same birth totals. It also rejected a wrong moved count on just
one rank. The ordinary trained CLI published all 32 states and recorded
the expected zero movement on one CPU rank, after its cold call, warmup
and two timed repetitions. The archived four-chip run recorded 30.401 s
median and 104.923 s first depth, while the archived same-VM Pallas run
recorded 2.960 s median. The separately archived fixed-key TorchTPU run
matched every one of 4097 ordered states and backpointers in five rings.

### Select the compact periodic cutoff from committed prefixes

For any candidate key x, the conservative count of one logical shard is
the greater of the two active banks' upper-bound indices at x. This is
the same count as the current ordinal minimum followed by a histogram.
Use these indices directly for ordinary periodic updates. Request 2
still needs the exact Hash128 union and keeps its existing histogram.

Search four key bits per round. At 307201 bins the mesh reduces five
vectors of 15 counts, instead of gathering a 307328-bin count pair per
rank. Each refinement introduces a collective dependency and indirect
reads into both version arrays. Small vectors in StableHLO establish
the logical payload reduction. Whether the additional dependencies
and memory accesses improve v5e runtime needs a paired hardware run.
Preserve the diagnostic exchange and compare the full threshold ABI
against the dense path across multiple ranks before using that run.

The ordinary eight-ring K1M consumer passed offline v5e lowering. The
periodic loop body reduces 15 signed counts and gathers just `[128,15]`
keys from the active version inputs. The only remaining dense histogram
exchange in that consumer is the existing exact request-2 all-gather.
Its commit and four buffer donors remain. The 28 admission, threshold
and epoch tests passed, as did the separate four-CPU-rank test with 11
hand-computed output tiles. The same fixture matched the former dense path.
Reproduce the integrated graph check with `PYTHONPATH=src JAX_PLATFORMS=cpu
python .tmp/final-joint-physical/lower-owned-consumer-k1m.py`.
Neither lowering nor CPU runtime establishes warm TPU latency.

### S3 bank placement can change pressure admission

CUDA checks that one idle sibling per shard can hold the full local plus
receive bound. That check leaves the write selector unchanged. The local
S3 graph picks a bank for its actual records and can claim a bank for S4
before the actual aggregate receive chooses its own bank. The rule is
present in donor main and the birth-placement branch. [CUDA admission](https://github.com/TryDotAtwo/MultiGPUBeamSearch/blob/dfa62e9/cuda/dispatcher.cu#L3394-L3411) · [CUDA bank selection](https://github.com/TryDotAtwo/MultiGPUBeamSearch/blob/dfa62e9/cuda/stream3.cu#L719-L780)

Torch reserve sets the write selector from the full bound and plans one
combined append. Ordinary Pallas first checks for capacity, then pins
one selector per shard after requests 0, 1 and a successful request 2.
Its collector plans local rows and then incoming rows from the advanced
local controls. S4 runs after both. In Pallas CPU interpretation with a
128-record bank, bound 64, A used 80, B empty and 16 actual records, both
capacity checks passed. The collector chose A at offset 80 with the
original selector and B at offset 0 with the ordinary pinned selector.
[Torch reserve](../src/tpu_beam_search/torch_resident.py#L26) · [Pallas preflight](../src/tpu_beam_search/beam_stream3_preflight.py#L290) · [Pallas collector](../src/tpu_beam_search/beam_remote_exchange.py#L382)

The CPU scheduler model uses four ranks, at least two shards, bank
capacity 8, local and receive bounds 2 each, and an S4 ready watermark
and dirty trigger of 6. One owner shard receives five `(local, incoming)`
pairs `(1,1), (1,2), (1,1), (1,2), (1,0)`. Hashes are unique, keys are
equal, the beam retains all rows and other shards have room. With the
production Torch reserve and ready rules, A/B occupancy follows
`(2,0), (5,0), (5,2), (5,5)`. Request 2 frees nothing and the fifth ring
fails. Modeling the CUDA local append, ready claim and receive in source
order gives `(2,0), (5,0), (6,1), (6,4), (6,5)`, with all rings admitted.
This is a scheduler-model result. The five-ring outcome still needs
end-to-end device verification.

Keep the common worst-case capacity check and exact request-2 retry.
To approach the donor's placement, plan the local offsets, S4 claim and
receive offsets against private controls. Validate actual receive counts
and both plans before the common commit. A rejected round must preserve
the A/B state after admission, including any completed pressure flush,
and publish no new jobs, hits or frontier/history. If the CUDA claim
needs bank space freed by S4 before receive, its prospective counts must
be available to the planner before committing either append. This costs
extra planning work while retaining the existing failure boundary.

### Plan the CUDA S3 bank claims before the common commit

Use the donor's existence check for the full local plus receive bound
without changing the write selector. Plan the actual local append, then
claim the ready S4 sibling in the resulting controls, then plan aggregate
receive. The ready claim marks the bank busy and leaves the other bank
with receive credit. The donor creates this claim inside the local S3
graph, but queues the new S4 job after remote collection. No bank data
or histogram is needed to compute the claim. A rank without a source
ring still receives data and performs no local claim. A real source
ring filtered to zero still evaluates the ready controls.

Keep the plans and claims private until the common collector decision.
After success, scatter the two plans, then complete the stored claims
using the existing S4 sorter and histogram publication. This preserves
atomic receive failure and avoids running a speculative bank sort or
copying populated banks. The trade-off is an explicit claim descriptor
and no TPU overlap between S4 and the next exchange. CUDA may still
complete older jobs asynchronously. Compare the actual siblings,
accepted jobs and request-2 outcome, then lower the K1M consumer to
check that the aliased collector and bounded S4 path remain in use.

The ordinary distributed Pallas and Torch entry points now use this
order. The Pallas interpreter with injected counted peer snapshots
verified the original selector when no bank was ready, a post-local A
claim driving received rows into B, exact rollback at receive cap plus
one, an exhausted source rank and a real ring with no local survivors.
The Torch two-rank regression used three fixed-key rings. The old path
failed the last admission after request 2. The new path published all
10 ordered children and backpointers at cutoff 10 with no request 2.
The 11 Torch tests passed. The distributed append planner also traced
through Dynamo fullgraph using the CPU eager backend.

The ordinary eight-ring K1M v5e lowering kept four resident donors, the
shared packed wire, bounded single and batched S4, and the existing exact
request-2 commit. The compact S5 query remains a 15-count all-reduce. The
updated builds still need physical lowering through device code generation,
ICI execution and a paired warm run. Archived measurements apply to their
original builds.

Use the same nonpinning admission in the pressure gates' isolated
snapshots as in the ordinary round. Keep the exact rollback comparison.
In the success fixture, the initial selector is A, so expect the local
rows to join A, S4 to clean A, and the incoming rows to remain dirty in
B. Checking both bank occupancies and the S4 descriptor distinguishes
this order from the old check that expected all new rows in B.
The affected round, S4/S5 and exchange suite passed on CPU with 97 tests
passing and three skipped. Both large pressure fixture tests passed.
The updated assertions have yet to run on hardware.

### Shard the exact global cutoff histogram by score

The ordinary request-2 and final freeze paths already count exact A/B
winners once per rank. Their global choice all-gathers both 32-bit words
of every bin even though the high word is always zero. The largest
supported mesh and bank geometry has at most `128*64*2*65536 = 2^30`
slots, so both every bin and every cumulative count fit signed 32 bits.
Keep the local winner histogram and replace its transport and prefix
scan in both paths. Use one reduce-scatter over contiguous 128-bin tiles,
exchange one total per rank, then reduce the first qualifying key across
the mesh. Within a rank, scan tile totals and expand only the first
qualifying tile. Preserve padding, insufficient counts, K=0, the prior
cutoff and every existing collective error gate.

A replicated low-plane all-reduce needs one fewer dependency but leaves
the whole score domain and its scan on every TPU. Choose the sharded
route to test a smaller per-rank workspace and scan. Extra scalar
collectives or TPU lowering may erase the wall-time benefit. Require
matching cutoff tiles against an independent CPU oracle across slice
boundaries, ordinary request-2 and publication checks, and v5e lowering
of both callers before claiming the structural change. Runtime speed
remains a physical comparison.

The earlier TPU unsigned MAX rejection makes signed MIN the default
for the scalar candidate collective. All valid bin keys are below
INT32_MAX, which can serve as the collective's missing-key sentinel.

Both ordinary K1M v5e graphs lower the exact scan to a 307712-element
signed reduce-scatter with a 76928-element result per rank, then one
signed total gather and one signed scalar minimum. No two-plane
histogram all-gather remains in either graph. That reduces the declared
collective result from 9,834,496 to 307,712 bytes per rank before the
scalar collectives. These are tensor sizes, not measured ICI traffic.
The ring lower still has all four bank/histogram donors, and the final
lower still has the compact and full frozen-bank views and the existing
balance-only materialization path. Both existing lowering probes run
from `.tmp/final-joint-physical/`.

In CPU testing, the global cutoff matched the independent NumPy prefix
on one and four ranks, including padded tiles, a zero beam, an underfill
and a prior cutoff. The two-rank production preflight received request 2
from only rank 0, deduplicated both full siblings on that rank, then
selected 389 from rank 1's three tied records. It reopened both ranks
with the expected counts and unchanged write selectors. The existing
two-rank final tests produced exact frontier and history in the locally
balanced and surplus cases. The current donor main is still
`dfa62e9d05f514b45139bca45498f316a7c48c02`; it uses NCCL histogram
reduction before choosing the cutoff. Physical throughput and the
cost of the new scalar dependencies remain open.

### Overlap each S3 bank write with staging of the next tile

The retained K1M trace attributes 77.000 ms to coalesced A/B scatter on
TPU0 across 586 rings. The current collector still waits immediately
after each bank write on the same semaphore it uses for reads. Keep
two 4 KiB bank tiles and separate DMA semaphores for their writes on the
ordinary cached source path. Within each sibling, wait for tile i-2
before reusing its buffer, enqueue tile i after its merge, and drain
all outstanding writes before leaving the sibling. Each wait can
reconstruct the exact aligned source and destination using the tile
index. Bank addresses used by different iterations are disjoint.

Draining at the sibling boundary leaves single-tile intervals with
no overlap. A ring-wide pipeline could overlap those intervals too,
at the cost of carrying both pending destination addresses across
dynamic shard and sibling loops. Start with per-sibling lifetimes so
those boundaries remain explicit and empty intervals issue no DMAs.
The extra 4 KiB of VMEM, loop overhead or shared TPU DMA resources may
erase any speed gain. Keep source loading, partial-tile reads and
common admission unchanged, including the serial wider-source path.
Check consecutive reused buffers, A/B handoff, exact untouched bytes
and refusal under the race detector. Then lower the ordinary K1M
consumer and inspect the waits, aliasing and scratch shapes.

The focused collector/admission run passed all 14 selected CPU cases.
The race-detecting fixture writes three destination tiles in A and four
in B, with partial boundaries. Both write modes preserved all expected
records and adjacent words. A one-record overflow left both banks
byte-identical. A separate nine-source interpreter check matched the
serialized fallback for accepted and refused writes.

On the ordinary abstract v5e K1M consumer, the coalesced scatter keeps
both bank aliases, the shared wire and the four donated resident
buffers. The emitted Mosaic kernel has VMEM `[2,1,8,128]`, two write
semaphores, and a separate read semaphore. Bank write enqueues have no
immediate wait. Reuse and final-drain wait sites reference the matching
VMEM and HBM tiles. The nine-source variant still issues and waits
each write on its single semaphore. Reproduce the integrated lowering
with `.tmp/final-joint-physical/lower-owned-consumer-k1m.py` and inspect
the collector body with Pallas `debug=True`. Physical overlap and
full-layer timing remain unmeasured for this build.

### Use one native Torch session for complete searches

The warmed TorchTPU control already calls the ordinary rank-local S1–S5
pipeline and measures a full frozen layer. Keep that latency scope. Move
the real multi-depth solve from the benchmark into the prepared Torch
session so the same control is usable for a complete search. Match the
CUDA entry's zero-step semantics before allocating a frontier or invoking
the scorer. Keep the committed parent/route pages on their rank and fetch
only the selected backpointer at each accepted depth during reconstruction.
Replay the reconstructed permutation path byte for byte before reporting a
solution. This keeps history in device memory until return, using one page
per published depth. It targets the direct-goal profile and keeps the
existing complete-layer timing endpoint with host-ready history. Validate
the search on two ranks with a moved parent and with both zero-step cases.

Check the rank schedule in the existing depth admission collective. A
mismatched ring size or final chunk could send otherwise valid inputs
into different collectives. Extend the small agreement payload instead
of adding a round-trip or forcing equal rank-local counts.

The native Torch CLI now uses the prepared search session. The 12 Torch
CPU tests passed. In the two-rank session test, rank zero's winning
first move was published on rank one and replay reconstructed both
moves. An already solved root and a non-goal root with zero budget
invoked no scorer. Mismatched ring/chunk geometry failed before scoring.
Row 40 with the trained checkpoint replayed `-f3,f0,f1,d0` through the
ordinary CLI after publishing 30, 736 and 1000 states. The current
timer separately published a full 32-state CPU fixture and replayed both
sampled history links through its host-ready endpoint. The new session
has not run on physical hardware. The archived Torch baseline
remains 30.401 seconds per warmed K1M layer under its original build.

### Pack the native S4 provenance key on the four-rank profile

The saved K1M trace has 250 ordinary full/fresh 8192-row sorts, 128
ordinary 8192-row dirty sorts and 128 such request-2 sorts on TPU0.
No S4 Hash128 sort exceeded 8192 in that depth. The trace predates the
switch to native XLA sort, so its bitonic times cannot predict the gain.
Improve the native sort before carrying S3 run directories into the bank.

With two route rank bytes in 0..3 and a parent index below 2^20,
the parent low word and the 12 significant route bits fit in one word.
Use this only when every live lane has that geometry and a zero parent
high word; keep all four Hash128 words, the score and the original ordinal.
The check runs once per actual batch to keep the old sort off the fast
path. Wider provenance still uses the nine-word order. Packing adds a
predicate and another compiled branch. These may cost more than the two
saved operands, so require a full-layer measurement before claiming a win.
Check the complete ordered bytes against an independent lexicographic
oracle, including tied winners, a masked poison record and the guard's
boundary. Lower the ordinary K1M caller with its pressure path and donors.

### Respect a zero-move limit at the ordinary Pallas search entry

CUDA main checks exact start/goal equality before its first expansion and
permits max_steps=0. Apply that check at the prepared single-start
boundary, after frontier validation. Compare only the live root on its
rank with the same padded bytes as S2, and return a depth-zero result
without an opened ring, synthetic record, or history entry. Verify the
empty path by the existing byte replay. The positive-budget single-root
path pays one scalar read. Keep multi-root positive-budget search and the
lower-level depth API on their current contract, since identifying every
matching root would require a distinct result for each start. The
existing CPU/Pallas session already proves one-move behavior and can
distinguish both zero-move outcomes and ring reuse.

The depth-driver suite passed all 16 cases, including real dense and sparse
Pallas sessions in CPU interpretation. Both zero-move cases left the pool
epoch at zero. The already-solved path replayed against the actual goal and
reported a mismatch against a differing goal. Scorer failure and later
single-move solves retained the original session reuse behavior.

### Complete the K1 BFS-touch path at replay

Use the existing solved-record hash and the host K1 neighborhood that built
the device lookup table. This needs no new device transfers or frontier data.
The caller retains the neighborhood and passes it to replay. Follow the
CUDA donor's `production_runner.cu` order of history prefix, K2 moves, then
the K1 route from the touch hash. Reject an absent hash and replay all
moves against the exact goal bytes.

The depth-driver suite passed all 18 cases and the solution suite passed all
6. An ordinary CPU Pallas search with one forward generation recovered a
three-move solution including two K1 moves. A separate replay checked the
order of noncommuting K2 and K1 moves, a missing hash, and incorrect start
bytes. This verifies reconstruction. Forward budgeting still uses
`max_depth`, and a total `max_steps` needs the matching effective-radius table.

### Recheck the packed S4 build on the paired K1M layer

The saved v5e-4 is terminated and belongs to a deleted queued resource.
That API cannot start an existing TPU. Prepare one replacement Flex-start
request with a finite run duration, and reuse it for the entire check.
Keep the 448-parent, eight-ring, dense-S2 profile, the frozen frontier and
the trained checkpoint fixed. The previous physical build predates several
integrated changes, so this measures their aggregate effect. Accept any
timing only after comparing the complete published frontier/history digests
and the surplus-state count with the saved paired run. Repeated depths on
the frozen input measure steady-state throughput for this fixture.

The S4, admission and logical union CPU suite passed 43 cases with two
optional C++ oracle tests skipped. Both ordinary 4-rank K1M graphs lowered
to the abstract v5e target, including the 7/9-plane native S4 alternatives,
four consumer buffer donors and the final exact cutoff and publication.

On the physical slice, the scorer and S1–S5 ring consumer reached the
final call. Mosaic aborted its compile in `VectorLayout::join` with a
rank-one value and a rank-two implicit layout. The native stack names
the final program without identifying a specific custom call. The new
rank-one gathers in the final live-tile search and singleton request
packer both fit that failure. Compile them independently with their
ordinary chunk and record shapes. Keep the frozen input, runtime and
cached consumer. A standalone success qualifies its kernel, while
only a subsequent complete depth can qualify the corrected variant.

Both exact-shape probes separately reproduced the native abort. Restore the
two-axis prefix match for the live-tile compactor and preserve the singleton
axis through the chunk gather and select. The latter retains the one-word
request directory and the bounded gather of the other request words. The
corrected 65,536-record resident compactor and production indexed request
both compiled on the same v5e-4 in 6.693 s and 3.110 s respectively. The
integrated retry still missed the consumer cache even with the same
directory for cached executables. The original consumer took 163.248 s to
compile. A compilation cache hit must come from the log, not merely from
reusing the cache directory.

The corrected bundle published all 1,048,576 entries and matched the old
complete ordered frontier and backpointer digests. Eight sampled links
replayed. Full-state traffic moved exactly the 4,565 excess births. Warm
host-ready samples were 2.486281, 2.486267 and 2.485584 s, without new
backend compilations. The integrated build is 12.90% slower than the
archived 2.202129-s Pallas build. The archived participant result for the
same input is 1.650439 s; the target remains 0.825219 s. The 309.326-s
first synchronized layer includes backend compilation of 163.747 s for
the owned consumer and 78.792 s for the final program.
The highest JAX allocator peak was 3.813 GiB on rank zero; the other
three ranks reported 3.613 GiB. The reported peak is for JAX's allocator,
and excludes unreported device runtime allocations. The four ranks
executed the full 586 logical rings in 74 consumer windows.

Keep the two layout fixes because they restore physical execution. Keep the
2.202129-s archived bundle as the performance reference. Profile one
additional warmed depth with the corrected bundle on this VM. Its final,
producer and consumer times can separate the integrated regression from
old attribution by shape. This comparison still cannot isolate any one
source change within a phase. The actual source tar, both reports and compile
logs are in `.tmp/final-joint-physical/packed-s4-k1m/`.

The new trace has all 74 consumer windows and one final program on TPU0.
S1–S5 wall time moved from 1.701 to 1.804 s and finalization from 0.482
to 0.657 s. The native producer assembly became faster (0.193 to 0.141 s)
while the consumer modules grew from 1.308 to 1.491 s. In the final
profile, nested events attributed to local materialization grew from
0.152 to 0.464 s. These nested totals can double-count. They identify
the first physical A/B to run: restore the previous aliased Pallas DMA
materializer alone, while retaining the exact freeze, rank-two compaction
and ordinal request staging. Test the overlay on the same VM and require
the whole publication digests and a warm gain. The remaining ring phase
will still exceed the complete target, even if this restores all of the
final-phase regression.

### Local Pallas DMA on the unchanged K1M fixture, 2026-12-03

The isolated physical variant restores the direct local materializer with
an aliased private destination and eight independent DMA lanes. It keeps the
same parent sources, request order, common validation, and balance transfers.
The check for replacing the XLA path is exact whole-publication digests plus
a lower steady-state wall time with the same geometry and ready endpoint.

The three untraced v5e-4 samples were 2.153670, 2.153791 and 2.153998 s.
The median dropped 13.37% from the identically configured 2.486267-s
rank-two run and is 2.20% below the archived 2.202129-s Pallas result.
The entire ordered frontier and history digests were identical across the
three bundles. The 1,048,576 states were balanced at 262,144 per rank.
Exactly 4,565 full states crossed ranks and eight sampled links replayed.
The first synchronized invocation took 134.646 s in a fresh process, with
an explicit persistent cache hit for the owned ring consumer and 76.305 s
of backend compile time for the changed final program. Warm samples
initiated no compiles. Layer-equivalent useful scorer throughput was
24.039 TFLOP/s. The paired participant median is 1.650439 s, so the
0.825219-s objective still requires a 2.61x drop in layer time.

The production materializer and call site use the exact two tested files
from `.tmp/final-joint-physical/packed-s4-k1m/packed-s4-local-dma-source.tar.gz`.
The corresponding report and compiler log are in that directory's
`local-dma/` subdirectory. The measured bundle SHA256 is
`b33182499307bea11df81db92f8a4b629fcc2fa2d19c3bcc7d8b1990d03e45f3`.
The existing 129-record CPU regression now exercises the Pallas entry and
covers the tail, poisoned padding, zero count and common error.

### Next change: S4 writes after a bounded private branch

The full native trace of the 2.486267-s control retained one final program
and all 74 consumer windows. The S4 while-loop on TPU0 measured 768.498 ms,
up from 318.150 ms in the archived 2.202129-s build. The raw trace identifies
984 copies of full `u32[64,8,65536]` bank arenas and 984 copies of full
`u32[128,65664]` histogram arenas inside its 586 S4 windows. Their 1,968
occurrences on TPU0 are disjoint and total 485.820 ms. They occur on the
four-job and single-job paths that return whole arenas. Use bounded records,
histogram rows and job descriptors
as their results and move the aliased bank writeback after the decision.
This preserves the atomic commit sequence and leaves the preflight
request-2 entry alone, at the cost of staging the bounded result for the
common writer. Scattered jobs, both batch paths, UINT32 epoch exhaustion
and preclaimed jobs must agree with the current serial oracle. Check
aliased inputs and result shapes in the ordinary K1M TPU lowering before
requesting another physical run. Only a paired trace can show whether the
arena copies were removed and whether a cross-rank wait also shrank.

The raw control trace is complete locally as
`packed-s4-k1m/rank-two/packed-s4-rank-two-xplane-complete.tar.gz`
under the test directory, with SHA256
`7bf3a4a30c38425ab79b7c444243fb26f91a0252ddf41bc374dc772f22edcf71`.
The provider confirmed both this run's TPU VM and queued request were
absent after release. The previous TorchTPU VM remained terminated.

### Public step budget with BFS touch

Preserve the current forward-expansion interface for low-level K1/K2.
For the donor-style public total budget, choose the effective K1 radius
before dispatch and build the lookup and replay map from the same inverse
neighborhood. CUDA uses `min(radius, max_steps - 1)` with a positive
budget and disables K2 in its public adapter. Use the direct exact goal
mode when the effective radius is zero. Post-filtering a too-long hit
cannot repair an early stop. The three-move cycle fixture distinguishes
the radius-two, radius-one and direct goal paths without modifying the
hot TPU code.

### Compact device history

The wide checked export schedules three words per target slot and retains
decoded 64-bit parent and 32-bit route arrays at the host. At no more than
four ranks and 32 actions, one 32-bit device record can encode a 22-bit
rank-local parent, five action bits, two S3-owner bits, two source-rank
bits and a live bit. Outside those bounds keep the wide storage. Pack only
at the final validated scatter, so this change adds no separate full
packing pass. The canonical decoded route and parent identities must be
identical in both modes. The fixed full four-rank K1M layer then schedules
4 MiB of compact history in place of 12 MiB of wide history. The host
retains the packed words and decodes each backpointer as needed. Compare two modes of the
same bundle on one VM with six ordinary warmed samples in total, one
phase-timed call per mode, identical digests and unchanged balance counts.
Record the async wait and decode after publication separately from phase
time because the wait can overlap an already submitted transfer.

### Physical K1M history pair and bounded S4 writeback, 2026-12-03

One four-chip v5e VM ran both history layouts on the same frozen frontier
through 586 rings and 74 consumer calls. Each published 262,144 states per
rank and reproduced the previous full ordered frontier and canonical
history digests. Each replayed eight sampled links. Final placement sent the
minimum 4,565 full states to rebalance the ranks. The tested bundle is
`history-pair-source.tar.gz` under `.tmp/final-joint-physical/packed-s4-k1m/`
with SHA-256 `1fee997625247b586cb8df100753cf570db54d6c7956e7d3b5cbfca05097022f`.
The output directory `history-pair/` holds the comparison, compile logs,
both individual reports and the trace-derived copy summaries.

| Full layer and history | Wide | Packed |
| --- | ---: | ---: |
| Median of three warm, untraced full layers | 1.845679 s | 1.839078 s |
| First synchronized call, including compilation | 298.015 s | 133.718 s |
| Readiness-barrier trace, S1–S5 rings | 1.488294 s | 1.490307 s |
| Readiness-barrier trace, final flush and materialization | 335.149 ms | 327.598 ms |
| Median history wait and eager decode after publication | 2.378 ms | 0.067 ms |
| Logical history payload | 12 MiB | 4 MiB |
| Actual libtpu D2H completion bytes for history | 16 MiB | 4 MiB |

The packed process reused the persistent `jit_call_owned` compilation from
the wide process. The changed final `jit(local)` took 75.848 s to compile.
The two first-call times characterize different cache states. Wide-history
S4 writeback improved the earlier 2.153791-s result by 14.3% on the same
fixture. Packing reduced the paired full-layer median by 0.36%. The
participant's matching input reference is 1.650439 s. The 2× target is
0.825219 s with the selection scopes documented in the comparison report.

The bounded S4 writer replaced most whole-arena copies. Scoped to all 74
owned consumer windows on TPU0, the old trace had 1,976 copies of the bank
or histogram arena shapes for 486.412 ms. Each new layout had 520 for
127.360 ms. The next measured bank copies all occur in request-2 pressure
drain, at the nested choice and the drain loop after it. They cost
103.941 ms for 256 copies on TPU0 in the wide trace. The proposed next
change keeps exact A/B threshold recomputation and the second reserve check
and moves pressure-path bank updates through the existing bounded writer.
Measure the resulting warm layer before attributing the rest of the gap.

The follow-up pressure change is outside that physical bundle. Its K1M
v5e-4 StableHLO has no full arena outputs in either dirty-drain case and
shares one S4 writer with four input/output aliases. The exact histogram
collectives and outer donations remain. The independent two-rank CPU
check retained a cutoff of 389 when rank zero requested relief and rank
one owned the decisive record. Provider checks found the test VM and its
Flex-start request absent after receipt collection.

### Native CUDA and TPU integer keys on the same Cube555 frontier

The local LibTorch CUDA executor scored the exact 736 parents from the
archived row-37 depth-2 frontier, with the same checkpoint and all 30
actions. The TPU reference is the archived physical S1 replay with
production rank and ring shapes. CUDA used an FP16 body and FP32 head with
TF32 disabled. The TPU fixture used BF16. Across the 22,080 candidates, 156
integer keys agreed. Median absolute key difference was 43 and p99 was 248.
Both backends agreed on the best action for 711 of 736 parents.

Feeding each key array into the same independent owner/ring/A/B oracle
selected 957 common Hash128 identities in the top 1,000. Of those, 920
also retained the same source, parent and action. The TPU-key oracle
matched all 1,000 saved physical TPU slots and their three-layer replay.
The CUDA-key oracle replayed all 1,000 projected records. The receipt is
`.tmp/native-cube555-row37-same-frontier/report.json`. This isolates
trained-key divergence on fixed inputs. The CUDA-side selection in this
comparison was a CPU projection. Distributed CUDA runtime parity and
the first divergent numeric stage of S1 remain open.

Rounding the CUDA head output to BF16 at the final boundary cannot explain
17,262 of the 22,079 unsaturated TPU keys. The bound uses the FP32 score
interval implied by each CUDA integer key and both BF16-rounded endpoints.
For example, CUDA key 6881 admits only 6880 after that final conversion,
while TPU returned 6912. The actual embedding operands already differ in
3,162 of 3,600 entries. The native export uses the checkpoint rounded to
FP16 and the TPU lookup uses the checkpoint rounded to BF16. Before
switching the production head, compare the ordinary and FP32-output Pallas
heads on the same TPU hidden features.
Check that converting the diagnostic output to BF16 reproduces the normal
head, then compare the remaining per-key and cutoff differences with CUDA.

### Pin down the remaining K1M device time, 2026-12-03

Keep 448 parents per rank and eight rings per consumer. The next larger
ring has no nominal reserve headroom and changes when exact pressure
pruning happens. First measure the packed-history bundle with only the
request-2 writeback changed. Compare the same 586 rings, the full ordered
publication and untraced repetitions. Capture one extra warmed native
XPlane so host barriers in the trace do not enter the timed median.

For each chip, split the owned consumer into route, exchange/collection,
ordinary S4, request-2 dirty/exact/clean and periodic work. Separate time
that an early chip spends waiting for peers to enter a collective from
time with all chips participating. Keep uncovered time visible. Attribute
finalizer time to nonoverlapping operation intervals, then use the actual
kernel share before testing a faster local permutation. This trades one
trace per compared configuration for a smaller ambiguity about the cause
of a speed change. The test can locate serial work but cannot establish
that the target is reachable with later optimizations.

The request-2 change published exactly the previous ordered frontier and
history in all four ranks. The three warm samples were 1.712035, 1.711933
and 1.711218 s. The first synchronized call, including compilation, was
297.021 s. The physical source tar is
`profile-pressure/wide-round-source.tar.gz` within the run directory,
SHA-256 `c28fa54f156827bdcac2ab1aef0d1f11923582c64766e1633dfccfae6da8a657`.

The four-rank native trace retained all 74 consumer windows and 586
ordinary S4 occurrences per rank. On TPU0, complete finalization on device
cost 327.131 ms, input gather 41.412 ms, scorer body plus head 117.272 ms,
and S2 assembly 141.112 ms. The owned consumer accounted for 1,051.366 ms.
Its notable exclusive regions were:

| Consumer component on TPU0 | Milliseconds |
| --- | ---: |
| Ordinary S4 | 400.677 |
| S3 owner routing and dedup | 179.945 |
| S3 exchange and collection | 136.902 |
| Post-S4 collective | 122.218 |
| Request-2 dirty drain / clean drain / exact threshold | 55.765 / 35.145 / 34.586 |
| Periodic threshold and other preflight | 22.364 |
| Unattributed | 63.766 |

Of the 122.218 ms in the post-S4 collective, 120.185 ms elapsed before
the last rank entered and 2.216 ms from its entry to the last exit across
all 586 calls. The interval points to unequal arrival time. It does not
measure independent wire transfer service. Module overlap was zero on
all four ranks in the trace.

Aligning the ordinary S4 and post-S4 intervals by consumer window and
ring ordinal isolates where the skew appears. The sum of the per-ring
four-rank entry spreads was 2.793 ms. At ordinary S4 exit it was
226.639 ms, and at the next collective entry, 226.636 ms. The last rank
out of S4 was also last to enter that collective in 584 of 586 rings.
These spreads are per-ring max minus min. They are neither wall time
nor the sum of the four chips' wait durations. The gather variant shows
the same pattern. The S3 exchange/collection phase's largest leaf was
local A/B scatter at 76.48 ms on TPU0. Its variable-count peer exchange
kernel took 12.10 ms.

The full-shaped bank and histogram copy scan fell from 520 copies and
127.360 ms to eight histogram copies and 0.604 ms. The next shapes to
reduce are the ordinary S4 branch's private `u32[4,8,65536]` workspace.
One 291-occurrence layout copy took 52.431 ms and one 132-occurrence pad
took 25.371 ms. Four 16K jobs or one 64K serial job can use one contiguous
64K staging span plus offsets. This preserves the existing bank ownership
and may reduce the differential work before the collective. The matching
finalizer retains 17 calls to the local materializer at 120.61 ms. Test
its tiled byte gather on the same VM, using a bundle that changes only
that kernel.

The local gather variant reduced the 17 calls to 80.712 ms and total
device finalization to 287.249 ms on TPU0. The same-VM untraced samples
were 1.672999, 1.672729 and 1.673588 s. All ordered frontier and history
digests matched, and eight sampled links passed replay. Both runs used
the same trained checkpoint, 1,048,576 input and output states, 586
rings and 74 consumer windows. The `profile-pressure/gather` directory
contains the paired check, phase attribution and compact native trace.
The source bundle SHA-256 is
`17a4991230844db9ecf582f0de36f149eccffa0776a77b48795071ff577c8f2a`.

Next, hold the gather change fixed and compare compact private staging
for ordinary S4. Reduce its reserve from four 65,536-record spans to
one 65,536-record span. Keep prepare, common validation and commit in
their original order, and carry each staged job's aligned source offset
into bank and histogram writeback. The isolated physical comparison
will show whether the lower shape reduces actual copies, and whether
the cost of packing and offsets cancels any of that reduction.

Mosaic rejected the first packed writeback because it loaded the DMA
column as an arbitrary word from the staging descriptor. Store the
offset as a tile number and form the column as a visible multiple of
128 at the DMA site. This keeps the compact layout and its byte order
while allowing the physical compiler to prove alignment. The isolated
writeback compiled at the production shapes on the same v5e-4. The
fresh and merge CPU byte checks both passed after this change. The
whole-layer comparison uses the aligned bundle, SHA-256
`f8211a55c51e5f681d28774ff17f417288ea8c0be73be5168071ed43f7852065`.

The packed ordinary S4 variant passed on the four physical v5e chips.
It published 262,144 states per rank. The full ordered frontier and
history digests matched the gather control, placement made the same
4,565 child moves, and all eight sampled ancestry links replayed.
Warm untraced layers were 1.436669, 1.437191 and 1.436863 s. The first
synchronized invocation, including compilation, was 292.113 s. XLA
compiled the owned consumer in 160.638 s and the final program in
77.903 s. No backend compilation ran during the timed warm samples.

| TPU0, same-VM warmed trace | Gather control | Compact ordinary S4 |
| --- | ---: | ---: |
| Ordinary S4 | 400.692 ms | 252.056 ms |
| Private staging copy and pad leaves | 111.721 ms | 17.967 ms |
| Post-S4 collective, before last entry | 120.272 ms | 87.353 ms |
| Post-S4 collective, last entry to last exit | 2.216 ms | 2.218 ms |
| S3 route and dedup | 179.938 ms | 151.870 ms |
| S3 exchange and collection | 136.929 ms | 132.248 ms |
| Device finalization | 287.249 ms | 269.498 ms |

The four-span copy and pad events disappear in the matched operation
scan. All 74 consumer windows and 586 rings per rank are present in
both traces. The S4 improvement and lower wait explain most of the
observed wall-time change. Adjacent S3 and final module timings also
changed. Keep those timing differences scoped to the measured run.
The next largest combined consumer phase is S3 at 284.117 ms on TPU0.
Its largest leaf is the local A/B scatter at 75.205 ms, while the
variable-count peer DMA leaf is 9.329 ms. A next useful comparison is
one tiled packing/write path for the exact sorted winners, with the
same local-first owner/shard order and bytes. The producer and consumer
modules still do not overlap in these traces.

The `profile-pressure/ordinary-s4` directory contains the paired report,
the four-rank phase breakdown and the native TPU0 XLA/host timing plane.
The same-input Kaggle reference is 1.650439 s with the selection and
history scopes recorded in that report. The resulting 1.149× is short
of 2×, which requires a layer time of at most 0.825219 s.

After exporting the reports, `tpubs-v5e4-profile-20261203` and its
Flex-start request were deleted. Fresh provider describes returned
`NOT_FOUND` for both resources.

### Pack sorted S3 runs and amortize final byte gathers, 2026-12-03

The new control is the 1.436863-s compact ordinary S4 build. Keep score
keys, logical ring order and birth placement fixed. In S3, derive the
owner/shard directory from the boundaries of sorted runs and reuse the
survivor prefix. This trades scatter over all sort lanes for bounded
reads of contiguous routes. Verify ordered live words and neutral
padding, including collisions, empty buckets and the exact receive
limit. In the local collector, test whether keeping both asynchronous
bank stores pending across sibling boundaries removes blocking fences.
Both slots must drain before reuse and before the next kernel can read
the banks, and refusal must still touch neither bank.

The finalizer still spends 80.705 ms in the local permutation kernel.
Batch the byte gathers across the same eight requests that already have
independent DMA slots. The current selector replicates each parent over
all eight TPU sublanes, then keeps one. Giving each sublane one request
should reduce gather work, with eight distinct permutations and masked
tail rows. Waiting for all input rows before the vector operation gives
up the existing overlap between a late input DMA and earlier selectors.
Keep the remote selector and fallback widths, and compare native kernel
time before treating fewer gather operations as a full-layer win.

Local exact tests matched the prior archive across 27 S3 directory cases
with sparse and fully live tiles. The S3 operator suite passed 11 cases,
with the optional C++ executable case skipped. Nine collector cases
passed, including interpreted DMA race checks and refusal. Final-local
materialization matched the NumPy byte oracle for 129 distinct targets,
an empty live prefix and a common fatal after poisoning the tail. The
14-case materialization-round suite passed with eight CPU devices.
Its mock response fixture needed the wide history arena's rank-three
shape to reach the intended response-epoch checks.

Measure the accepted control and the two S3 edits on one v5e-4. The
separate final gather archive also changes the local materializer. Keep
the same extracted source path and persistent cache so an untouched
program can reuse compilations. Generate the same frozen frontier once,
compare full ordered frontier/history, then parse a coverage-complete
device trace per measured variant. The two S3 edit bundle is
`ba9b2c08a9331aefe1f0066ea43501a9602ec68814521177c5744da9aa397c41`.
The archive that additionally batches final byte gathers is
`5582bb9be108185cff9ccb55134ad5e90b79689c64ab0abf9380f9e3931e1333`.

The control on the new VM reproduced the archived median within 1.3 ms.
The native same-VM S3 comparison was 1.438156 → 1.409425 s across
three synchronized warm layers per variant. All 1,048,576 ordered frontier
rows and history entries had identical digests, eight sampled links
replayed, and balance moved the same minimum 4,565 children. The four
device traces cover all 586 rings. On rank 0, owner routing fell from
151.85 to 121.49 ms while exchange/collection stayed at 132.27 vs
132.05 ms. The scatter kernel itself was 75.24 vs 75.69 ms.
The evidence favors accepting the sorted boundary directory, then
dropping the added DMA descriptor state in a directory-only build.
That smaller build still needs the same physical comparison.

The first batched final gather hit a Mosaic relayout error for an
`8 × 256` predicate before the full gate. Keep its values in 32-bit
registers through the sublane gather and zero padding while still writing
each row, where the predicate fits the established byte layout. The
same 129-row CPU oracle passed again. The native gate distinguishes this
layout adjustment from a real speed change.

The next S2 comparison changes only `--sparse-s2`. Its existing branch
computes exact hash and goal deltas on the bytes a move changes. The
physical control spends 141 ms in S2 assembly and 42 ms gathering the
inputs just before S1. Count any extra source gathering, reordering,
or layout time in the whole-layer comparison. Existing native traces show
zero cross-stage overlap, so faster S2 alone cannot reach 0.825 s.

Sparse S2 passed on four physical v5e chips. The same archive and input
went from 1.409425 to 1.314277 s with the flag, and both ordered
publication digests and all 4,565 balance moves matched. S2 assembly
fell from 141.06–141.07 to 45.16–45.20 ms across the four ranks. At
TPU0, the dense hash and goal kernel alone was 113.86 ms. Its sparse
equivalent used 1.63 ms for the 74 parent-hash calls and 15.36 ms
for 148 move-delta calls. The producer's other stages and the final
module stayed within 0.5 ms on rank 0. This supports selecting sparse
S2 for the measured Cube555 profile. Leave dense S2 available for other
move sets and searches with precomputed goal neighborhoods.

The revised final gather passed the physical row-level oracle with
16,377 live requests, poisoned tail, and fatal control. The layer run
retains sparse S2 so the final change is the only difference.
The full layer moved from 1.314277 to 1.273838 s. All ordered frontier
and history bytes, eight sampled history links and minimum balance traffic
matched. The 17 local materializer calls fell from 80.71 to 39.96 ms
on TPU0. The full finalizer fell from 269.75 to 228.85 ms, matching the
kernel reduction. Final alignment and routing costs remain. This is
1.296× the throughput of the 1.650439-s Kaggle receipt. A revised
finalizer executable took 144.59 s through the first synchronized call
in a new process with the other major programs in the cache.

The production candidate drops the two-slot collector experiment and
retains the sorted S3 directory and batched final gather. Run it with
`--sparse-s2` for Cube555. Archive SHA256
`0ca8e05e766125473c2987a728de62529495dca6a567ffcc86720cf1705d6201`.
On the same VM this candidate repeated the byte-identical ordered
publication in 1.271762, 1.271869 and 1.272106 s. The first synchronized
call was 228.56 s with the changed owned consumer being compiled and
the finalizer executable in cache. The frozen input also fed two
consecutive normal driver depths. Both published 262,144 states on each
rank in 1.273 and 1.325 s. All twelve sampled two-move paths reproduced
the final state bytes from the frozen input, including two cross-rank
parent links. The trace measured 4 MiB of packed history D2H per depth.
See `.tmp/final-joint-physical/profile-s3/route-final` for the paired
receipt and native trace and `consecutive/consecutive.json` for the two
successive publications.

In the trace, ordinary S4, its post-S4 synchronization and request 2
still account for roughly 466 ms at rank 0. Evaluate a source-locator
handoff where co-ranked merges used to emit all eight record planes.
The next consumer fetches the exact winners once from the original
bank, including the tie winner at a tile boundary. In abstract lowering
this handoff goes from 512 to 64 KiB for ordinary merge and from
1 MiB to 128 KiB for final merge. It adds register shuffles and gathers
from two inputs. The smaller result type alone gives no physical
throughput claim. Require the same fresh source, native byte oracle
and phase traces before selecting that path.
The native isolated S4 checks passed both ordinary and final production
shapes on four ranks. In the full paired run the source-locator variant
matched both ordered digests and reached 1.268156 s, a 3.71 ms gain.
The consumer fell from 802.88 to 798.23 ms and the finalizer rose from
228.86 to 231.45 ms. Keep the simpler production merge because the added
locator path and boundary handling have little net effect here. The
separate data and trace are in `profile-s3/s4-descriptor`.

Moving the post-S4 reduction alone offers little
headroom. The earlier rank typically spends about 87 ms per layer
waiting for the last S4 worker, while collective completion itself takes
about 2.2 ms after the last entry. The dirty sort family costs about
41 ms across ordinary S4 and request 2 on TPU0. A narrower hash-plus-index
sort could follow the donor's reduction by key, resolving equal scores
with the original parent64 and route. Its source budget identifies an
experiment and caps the expected layer gain from that change alone.
The isolated five-plane prototype passed two exact CPU cases, including
an equal minimum spanning positions 127–130, and lowered to v5e at
8,192 records. The tie path requires two segmented minimum scatters.
Use the trace to price those reads and reductions before considering it
for the ordinary S4 path.

The local materialization oracle also passed on TPU at parent widths
128 and 512, in addition to the full-width Cube555 path at 256. All
three narrow tests compared 16,377 distinct live target rows to NumPy
and checked that the empty and fatal controls retained the old frontier.

If the final gather is still dominated by individual row DMA, distinguish
that limit from earlier repeated XLA arena copies. A layer-wide locally
born request list could use one checked batched gather/scatter into the
private output after the balance epochs. Its per-rank live capacity is
the balanced output quota, because a retained birth already has its
final target on this rank. Keep remote balance chunks and their coverage
checks in the existing loop. The trade is a bounded request arena and
delaying local materialization until the loop has passed, in exchange
for one layout transition and a larger gather. Test this separately
from per-epoch XLA materialization, which paid for repeated full copies.

All six paired reports and reduced native XPlanes were exported and
verified locally. The TPU VM `tpubs-v5e4-s3-k1m-20261203` and its
Flex-start request were deleted. Fresh provider reads returned
`NOT_FOUND` for both.

### Materialize local births from checked history after delivery

The 1.271869-s profile runs the direct local permutation in 17 epochs,
even though only 4,565 of 1,048,576 children need to change ranks.
Each epoch already writes a validated packed backpointer at exactly the
destination row. After the response loop, those four bytes carry every
field needed to materialize a retained local birth. Defer local state
reads to one gather using that existing history. Keep remote response
placement, history writes, target coverage and final agreement in their
original order. The old frontier remains immutable and addressable until
the one gather returns. No additional layer-sized request table is needed.

The risk is a larger one-time XLA gather and working set. Measure it
against the proven Pallas row DMA over the same 4-rank archived input.
The test must distinguish source rank from S3 owner, preserve every
remote target and inactive byte, reject coverage failure before
publication, and show the native final phase and allocator peak. An
abstract lowering alone will give gather and buffer shapes. Work in an
isolated source overlay until exactness and native speed are established.

The overlay passed the three-rank interpreted request/response integration,
including mixed local/remote parent provenance, a replayed backpointer, and
a colliding remote response that left publication unchanged. The test
disables pytest's default production `src` path and fails if it reaches a
per-epoch local materializer call. A separate four-rank CPU byte oracle also
passed empty rank, partial tail, maximum parent, and shared fatal on three
malformed packed histories.

Run the exact accepted archive as the fresh control before testing this
overlay and asymmetric request-2 cleanup on the same v5e-4. The cleanup
batches single dirty siblings independently for four adjacent shards and
keeps the serial path for unsupported combinations. Its isolated A/B oracle
passed all bank words, histogram/version lanes and controls in nine cases.
Profile the two overlays separately so one cannot mask the other.

Fresh control on four v5e ranks reproduced the original full output at
1.269975 s median, with a 309.014 s cold first synchronized depth. Its
XPlane covers 586 S4 rendezvous per rank. TPU0 spent 89.47 ms in those
post-S4 collectives, 87.42 ms of that before the last rank entered. The
latest-entry to latest-exit sum on all ranks was 2.22 ms. The ring consumer
already has host lookahead but no overlap between the profiled producer and
consumer modules.

The wide XLA gather from history was exact in isolation at 262,144 targets
per rank. It took 424.98 ms warm and its compiled temporary estimate was
560,358,912 bytes per rank. In the full run it preserved both ordered
digests but pushed warm depth latency to 1.627866 s. Traced finalization
rose from 229.46 to 584.50 ms while the ring phase held at ~1.02 s. Reject
that lowering. A viable history-based materializer must retain tiled
parent DMA and avoid the full intermediate. Test that with Pallas using
the same old parent storage, remote placement and common fatal.

The source-level S3 attribution found 46.67 ms of bounded pre-sort ordinal
packing in the accepted trace. The candidate sort proper was 6.03 ms. A
native compaction-only comparison can distinguish savings without changing
winner order or mistaking the sort for the scatter. Ordinary S4's separate
trace shows 269 pairs of full histogram memory-space conversions around the
aliased writer, totaling 22.58 ms. Annotate both versioned histogram ports
as HBM in a separate overlay. Require those copies to disappear across the
whole layer so moving them to another call cannot count as a gain.

On the same TPU, asymmetric request-2 cleanup matched both ordered output
digests and all eight sampled replay links. The warm full depth improved
from 1.269975 to 1.249699 s, with the traced dirty drain down from 55.72 to
31.26 ms and the exact threshold and clean drain effectively steady. Keep
the faster preflight. The `request2` CPU subset passed all five tests,
including a new test that observes an A/B/A/B batch and checks winners,
untouched siblings, active versions, histogram keys and the epoch.

The isolated S3 tile compactor was exact at all six tested densities, but
on the v5e it took 142–197 µs per mask versus 93–94 µs for the current
path. Do not promote it. The HBM histogram annotation, tested separately,
matched the ordered output and improved the full depth to 1.236265 s.
The raw TPU0 trace had no full histogram copies in ordinary S4 afterward.
Across all other operations, the same arena size had only 0.77 ms of
copy events. The ring phase improved from 1.01929 to 0.97320 s while the
finalization phase rose from 0.22946 to 0.24000 s. The packed requests must
be checked with both S4 edits enabled before reporting a combined speed.

The native packed-history Pallas oracle was exact at full rank capacity.
Eight-row output DMA took 32.43 ms median in that isolated test, versus
43.42 ms for per-row DMA and 424.98 ms for the XLA gather. The paired
ordinary depth with the tile path alone was 1.233921 s. The final phase
fell from 229.46 to 195.74 ms, with the ring phase effectively unchanged.

The tested combined source is
`.tmp/deferred-final-births/combined-tpu-source.tar.gz` with SHA256
`aad3b7f06ead658529303f61297f22e6d8a86fc82b33573e7c71d17e615daffc`.
Its median of three untraced full depths was 1.202926 s. Both ordered
digests, the eight checked parent links and the 4,565 necessary state
moves matched the fresh control. Two successive ordinary depths accepted
four ranks of 262,144 states in 1.201196 and 1.356787 s. All twelve
two-step replay samples were exact, including two inter-rank links.
The maximum reported runtime allocator high-water increased from 3.81 to
4.23 GiB on a chip. The separately timed first synchronized call on the
partially warm compiler cache was 270.85 s.

Production uses the measured packed-history tile body only for its
supported geometry and keeps the former epoch materialization for other
geometries. The CPU interpreted cases verify the same local/remote bytes,
history, replay and duplicate-target rejection after this narrowing.
Timing and native traces in `.tmp/deferred-final-births/combined-tpu`
bind to the archive above. The warm result is 1.372× versus the Kaggle
reference on this workload, with the existing difference in selection
rules. The project target remains 0.825219 s or below.

The combined native trace confirmed zero full histogram copies inside
ordinary S4 and 0.77 ms of copies of that arena elsewhere, versus 22.60 ms
inside ordinary S4 and 23.17 ms overall in the control. Packed history
transfer remained 4 MiB per depth. The VM and Flex-start request were
deleted after exporting the traces. Fresh provider descriptions returned
`NOT_FOUND` for both.

### Profile the S4 critical path on the packed-history build

Use the saved v5e-4 XPlane to compare the last S4 worker and the throughput
of adjacent producer and consumer executables. Rank-local collective
width includes time waiting for the last peer. The current executable
shows no producer/consumer overlap, and the 73 consumer-to-producer gaps
total 0.70 ms on TPU0. This rules out Python gaps and raw ICI latency as
the dominant problem for the 1.203-s layer. Speed work should replace
memory traffic and sorting on the S4 critical path before changing the
window, reserve or collective contract.

The XPlane also distinguishes a semantic difference hidden by identical
final digests. Both versions ran 586 rings on the same prepared input.
With the histogram result in default memory, the exact A/B recount
kernel ran for all 64 shards at zero-based ring 117. With the HBM result
type it did not run, and ordinary S4 execution already diverged at ring
100. The request-2 difference repeats in the separate variants with the
same writer type. The output memory type alone should preserve the
committed histogram, hence threshold and admission. Freeze all other
changes, look for the first periodic threshold or committed histogram
difference, and compare writer outputs including the unmodified
sibling/version. If the writer is exact in isolation, check the colored
arrays after they cross the ordinary S4 loop and the entry to the
periodic snapshot. Do not credit the entire timing difference to
eliminated histogram copies while the two variants do different work.

The new default-memory control used the same finalizer as the HBM
variant. It published the same ordered depth at 1.214755 s warm.
The diagnostic cut the existing compiled consumer at runtime counts before
and after periodic rings 42 and 84. Before ring 42, the active rows exactly
matched 2,153,264 clean A/B score keys. Both the periodic CPU reference and
all four ranks produced cutoff 29,696. The first bad captured state was
after ring 79 with 261 inconsistent active rows. After ring 83, all 512
active rows disagreed against 4,231,014 clean keys, including zero histogram
counts over shards with more than 8,000 clean records. The CPU periodic
max-CDF reference computed 22,144 from the clean banks. Using the
actual corrupted histogram it predicted retention of 29,696, exactly
what all four chips published at ring 84. The inconsistency is present in
the writer/loop output before periodic selection. The trace alone does
not locate the instruction that first lost the histogram data.

With the explicit HBM result type, all sampled active rows exactly
matched the corresponding clean A/B prefixes on all four ranks.
In particular, the 4,231,014 keys after ring 83 matched and all ranks
published the CPU reference cutoff of 22,144 at ring 84. Both variants
produced the same complete ordered frontier and history. Warm medians
with the same finalizer were 1.214755 s default-memory and 1.202369 s
HBM. Keep the typed output as a correctness requirement on this path.
The timing delta includes the genuinely different S4 and request-2 work.
The first synchronized calls took 350.72 s and 266.96 s respectively on
different compiler cache states. See `.tmp/s4-profile-followup` for the
terminal run reports and periodic snapshots.

Keep the measured geometry for the first S4 pack experiment. Reuse
co-ranked tiles and the original winner mask, then fill the compact
arenas from a destination-tile plan. This removes the ordinal scatter
and eight-plane gather without changing the histogram writer or
its version/epoch contract. Those two operations occupied 41.58 ms in
78 ordinary merge batches, before pricing the replacement kernel. A
four-shard Pallas interpret comparison covered all bank words, full
tails, both histogram versions, jobs and epoch. The target lowering
used an 8 KiB plan and no original wide scatter/gather. Keep the variant
isolated until same-input physical timing and exact ordered outputs
decide if the extra DMA and prefix inversion are worth it.

The all-rank XPlane for the new default-memory control prices a separate
idea. Summing the slowest S4 duration at every ring gives 338.15 ms.
Replacing that sum with the slowest summed rank per eight-ring window,
also ending windows at each observed periodic/request-2 boundary, gives
278.62 ms. The 59.53 ms difference is an idealized S4-only windowing
estimate. It assumes unchanged work and no staging or admission cost
and does not establish that those windows are legally certifiable.

The HBM trace gives 409.67 ms for the slowest S4 worker at each ring,
333.93 ms for the idealized eight-ring grouping with the same periodic
boundaries, and 318.38 ms for sixteen. The corresponding opportunity
in S4 is 75.75 ms and 91.29 ms, before extra staging, exact admissibility
checks and the other costs of grouping rings. On TPU0 the post-S4 join
lasted 119.86 ms total, of which 117.80 ms elapsed before the last rank
entered. The resident consumer took 755.98 ms on TPU0, including
293.11 ms ordinary S4 and 256.28 ms S3 routing/collection. Finalization
took 205.71 ms and the scorer body/head 117.27 ms. This makes reducing
rank-local S4 work and its spread the first target.

The tile packing experiment published the full width and eight sampled
links replayed, but both full ordered digests differed. Its warm median
was 1.626969 s and TPU0 ordinary S4 increased to 584.25 ms. Its new
packing kernel took 40.97 ms in 49 uses. The altered execution also ran
1,488 ordinary S4 bitonic tile events starting at ring 116, totaling
192.75 ms on TPU0. The HBM control had none of those events. The
experiment's later periodic boundaries diverged as well. Reject this
implementation. The elapsed regression is not a like-for-like estimate
of the tile packing kernel alone. Test future S4 edits over successive
writeback, versioned histogram and threshold updates, because the
isolated merge/pack and the CPU service comparison did not catch this.

The three native phase reports, exact diagnostic snapshots and tiled
experiment's raw XPlane are retained in `.tmp/s4-profile-followup`.
The accepted HBM path remains at 1.202369 s versus the measured
Kaggle reference 1.650439 s, with different final selection rules.
The 0.825219 s target requires another 0.377150 s of warm-layer speed.
The profiling VM and its Flex-start request were deleted after exporting
the evidence. Fresh provider reads returned `NOT_FOUND` for both.

### Compact S4 winners with one record scatter

Keep the accepted co-ranked merge and Hash128 winner mask. In the
ordinary four-job path, compare a single stable scatter of whole
records against the ordinal scatter followed by the record gather.
The exclusive prefix maps each kept lane to a distinct destination;
discarded lanes address distinct out-of-range destinations. This
uses the existing XLA primitive in `_scatter_live` and retains the
same neutral tails. It trades the smaller scalar scatter and bulk
read for one wider write, so eliminating a gather can still lose
on physical TPU. Leave the other merge and pressure callers unchanged
in this comparison. Compare all eight record words, both committed
histogram versions, active cutoff and ordered publication. Check the
target graph and a compact same-shape device control before pricing a
full compiled layer. The former tiled Pallas implementation remains a
separate rejected variant.

### Compare one native S4 sort with dirty sort plus co-ranked merge

The accepted chip-zero trace has 78 four-shard co-rank calls plus
ordinal scatter and gather totaling 72.30 ms. It also sorts the dirty
runs before merging. Compare the whole preparation against one native
sort of the bounded 16,384-column input, preserving all winner words.
On the usual four-rank ABI, the six sort keys are the four unsigned
hash words, score and packed parent/route. A wide key path preserves
wide provenance. Compact the ordered first live hash with the stable
record scatter. This sacrifices reuse of the clean ordering and sorts
more live keys in exchange for fewer HBM stages. The native TPU sort
can select a different physical algorithm at this shape. Test the same
cross-run duplicates, arbitrary hash words, cutoff ties, neutral tails,
and wide fallback before comparing complete guarded production batches.
A win in this probe would only justify an integrated comparison.

### Calibrate the same BF16 scorer on TPU and CUDA

The four-v5e and native LibTorch SM86 runs used the same 131,072-state
Cube555 calibration corpus, checkpoint and 30 move keys, with timed
publication of device-resident quantized keys and numeric status. The
CUDA scratch witness uses BF16 model weights and body, FP32 readout,
then BF16 rounding before quantization. It ran four sequential
32,768-parent chunks across one CUDA device. TPU processed one chunk
on each of four v5e chips.

TPU p50 was 19.244 ms, or 336.304 useful dense TFLOP/s and 42.68% of
aggregate BF16 peak. The RTX 3070 Laptop p50 was 374.156 ms, or 17.298
TFLOP/s and 40.22% of its dense BF16 reference at the reported
maximum clock. The ratio of normalized utilization is 1.061. Full
beam search and bitwise parity require separate comparisons. Raw
timings and peak source are in
`.tmp/native-cube555-bf16-witness/saturated131072/normalized-comparison.json`.

On the separate rank-padded 4×256 reachable frontier, 4,364 of 22,080
live score keys and 956 of 1,000 selected hashes match the archived
TPU result. The selected sets use a shared CPU oracle. Changing only
CUDA batch shape from compact 64 to rank-padded 256 changes 11,814 of
the native keys. Capture matching-shape device prefixes before changing
inference arithmetic so microbatch shape and dtype can be separated.

### Replace measured S3 packing and complete grouped S4 preparation

On the paired layer, rewriting only S4 record compaction preserved both
publication digests and changed the warm median from 1.202515 to
1.203091 s. The 78 compaction leaves fell from 41.58 to 32.37 ms,
while the traced wide scatter path added an 11.54 ms broadcast, index
sort, and layout copy. Keep the ordinal/gather path as the control.

Two native exact probes support a different experiment on the same VM.
Replace the three sender ordinal scatters in the ordinary implicit
four-rank S3 profile with stable byte-identical sorting and explicit
owner padding. In the four-job S4 merge branch, replace the dirty
sort and complete co-ranked record merge with the checked six-key
native sort. Keep all unsigned tie keys through the wide fallback.
The combined trial trades clean-prefix reuse and extra sorts for fewer
HBM stages. Since the changes affect distinct traced scopes, compile
the combined package once and require both stage improvements and
the same full ordered device and history output. Hold the active
cutoff, mesh, geometry, model, and communication protocol fixed.

The BF16 physical diagnostic preserved all archived production keys
before adding taps. Adding all intermediate outputs changed 123,440
hidden values versus the untouched TPU executable. Its embedding matched
CUDA, and the isolated first dot had 29 differences in 16,384 values.
The first Dense was closer to CUDA late-bias rounding than to a
materialized BF16 dot followed by bias. Treat this as an instrumented
arithmetic observation. Inspect the optimized production fusion and
require unchanged hidden bits and score keys before attributing a
specific production operation.

The BFS bounded-delta pattern suggests a later resident-bank
alternative. At the sampled ring-84 cutoff, 49.61% of the committed
base had keys above the new cutoff. A cutoff mask can hide those rows
when their sibling commits. Keep exact displaced-record counts for
true replacements. For a typical clean prefix of 8,265 and a dirty
trigger of 4,096, the sum exceeds the available physical old-row
reserve by 585. A deferred overlay would need a separate bounded
region or an exact collapse before reserving collector space. Profile
the proposed gain against the extra pair lookup and collapse costs.

The combined package passed on four v5e ranks. Three full warmed layer
trials from the same saved K1M frontier took 1.068382, 1.068961, and
1.068829 s versus 1.201688,
1.203057, and 1.202515 s for the control. All 1,048,576 ordered states
and packed backpointers matched by full digest, eight links replayed,
and the sampled active histograms of both siblings and threshold/epoch
controls matched. The profile had no request-2 trigger. Its two
focused CPU regressions covered reservation failure and the S4 era
boundary, in addition to the sender comparisons and cutoff tests.

| TPU0 XPlane interval | Control ms | Native packing ms |
| --- | ---: | ---: |
| S3 owner routing and deduplication | 123.36 | 69.59 |
| S3 exchange and collection | 132.92 | 132.47 |
| Ordinary S4 | 293.10 | 224.56 |
| Post-S4 rendezvous | 119.87 | 109.79 |
| Entire finalizer | 205.70 | 205.73 |

The candidate first synchronized call, including compile, took
267.023 s in this session. The fresh control took 351.032 s. All
three warmed calls on each build recorded zero backend compilation.
The overall warm speedup over the participant reference is 1.544×.
The 2× target is 0.825219 s, leaving 0.243610 s. The reference and
Pallas session apply different selection rules. Publication moves only
4,565 children for the observed placement, the minimum for its balance
matrix. Host history used 4 MiB of logical backpointers.

The verified source is
`.tmp/s4-record-scatter/native-packing-source.tar.gz`
(SHA-256 `999347f332bccfd3c3aa29a693cea00edaee54ff260b538370a1ab5c34050679`).
Promoted the three changed runtime files. The S4 service retained its
local HBM comment. Detailed receipts and rank-zero native traces are
in `.tmp/s4-record-scatter/physical`.

The ready-to-publish A/B snapshot has 256 owner/shard pairs, a combined
resident count from 14,844 to 19,586 per pair, and median 19,309.5.
Exactly 253 pairs exceed 16,384 and none exceed 32,768. All 792,845
remaining dirty records are in B. Price one 32K locator-preserving
native sort per pair against preparing B then merging it with A.
Carry score and the immutable source locator in the ordered union,
gather parent and route only for the selected entries, and preserve the
wider fallback. The current finalizer spends 48.63 ms in S4 merge
operations and reads the resident staging again. A narrower logical
staging representation alone does not establish a time reduction.

The unmodified TPU body dispatch differed from native CUDA on 1,531
of 16,384 sampled hidden values before the head. The full production
keys again matched the TPU archive. The discrepancy already exists
in the body on this corpus. Its first production operation remains
open.

The TPU VM and Flex-start request for this series were deleted after
artifact retrieval. Both fresh provider descriptions returned
`NOT_FOUND`.

### Test deferred final provenance reads

The compact final span already requires every rank's A+B counts to fit
32,768. Try a single exact sort of the two immutable prefixes on that
branch, then carry scores and source addresses through final selection.
Winner provenance still participates in sorting. Read parent and route
from the source banks for the selected addresses only. The full-span
branch keeps the existing union and selection. The expected savings are
one dirty-run preparation and less intermediate HBM traffic. The main
trade-off is indirect reads of accepted provenance, which can cancel the
gain even when the logical resident staging shrinks. Compare the full
ordered publications and the final XPlane interval before promotion.

The locator trial matched the independent CPU winner order and histogram
on 31,354 survivors with 32,768 lanes per pair. It preserved the largest
real Hash128, full parent high words, arbitrary route values, and zeroed
the delivery output for a bad selected address. The first pytest
invocation used the checkout's configured `pythonpath`, so the result
from that invocation applies to the checked-in control.

In parallel, the K2 projection had a delayed first-search failure on
160-byte Cube555 storage. Aligning only the permutation table to 256
identity-padded columns keeps the existing aligned Pallas kernel and
leaves the state and Hash128 geometry intact. CPU Pallas case and suite
passed, including displacement across column 128 and ordinary session
replay of the independent shortest path (3, 2, 1, 0). This did not change
the running physical profile, which uses immediate goal detection.

The old native-packing trace attributes 107.75 of TPU0's 109.79 ms of
post-S4 rendezvous time to arrival skew. The final entrant matches the
last S4 worker on 581 of 586 rings. The sum of latest-ingress to
latest-egress time is 2.22 ms. Removing the join alone would leave the
next admission collective waiting for the same work. The ordinary 16K
single-job clean/dirty preparation consumes 81.24 ms of TPU0 leaves
before histogram and writeback. Reuse the accepted exact full-key
native sorter on this branch, including the wide provenance fallback.
It gives up using the clean run's existing sort to avoid dirty-run
preparation and co-ranking. CPU verified both full committed banks,
histogram versions and the 127→128 epoch transition for 6,350 compact
and 6,351 wide-provenance winners. Require an improvement in the full
depth and profile the last entrant before keeping the singleton branch.

The first locator bundle preserved the complete ordered frontier and
history at K1M. The finalizer slowed from 205.73 to 344.46 ms, and
the warmed layer from 1.068829 to 1.207099 s. Two indirect provenance
gathers alone took 162.11 ms. The selected representation reduced peak
allocator use from 5.00 to 4.33 GB per rank, which did not compensate
for the latency. Keep this bundle as an experiment. Test returning the
already sorted provenance key directly in the compact path. For the
measured four-rank profile, 19 parent bits plus 12 order-preserving
route bits leave a tag bit for addresses in the wide fallback. This
retains both precision and the compact resident representation while
skipping the indirect gathers entirely when every winner fits.

The isolated four-source collector passed exact full-bank and rejection
checks on a physical v5e. Replacing the vector gather with the same
cyclic alignment reduced median cost per ring by 40.29, 45.07, and
51.60 microseconds for the three fixture densities. Price the collector
with the single-job S4 change in one ordinary full-depth run. Traces of
the two disjoint device scopes distinguish their contributions.

The combined S3/S4 bundle completed the three warmed K1M layers in
0.980057, 0.979575, and 0.979774 s. All 1,048,576 ordered states and
packed backpointers match the 1.068829 s control. TPU0 XPlane
attribution gives 132.47→110.52 ms for S3 exchange/collection
and 224.56→188.89 ms for ordinary S4. Post-S4 rendezvous fell from
109.79 to 80.03 ms. TPU0's late-entry component fell to 77.98 ms
while latest ingress to latest egress stayed at 2.22 ms. The unchanged
finalizer took 205.68 ms. The first synchronized call, including
compilation, was 349.64 s. The source bundle and native measurements
are under `.tmp/final-native-locators`.

The packed-provenance finalizer ran on the same four v5e ranks with the
same S3/S4 executable. It removed the indirect read from the common path
and reduced TPU0 finalization from 205.68 to 155.84 ms. All 1,048,576
ordered frontier states and packed backpointers match both controls.
Eight history links replayed. The three full warm layers took 0.930689,
0.930581, and 0.930551 s with zero backend compilations per call. The
first synchronized call took 132.37 s with a persistent consumer
cache hit and 68.22 s of XLA finalizer compilation. Peak allocator
use fell from 5.02 to 4.35 GB per rank in the paired run.

Promoted the seven runtime files from
`.tmp/final-native-locators/projected-final-source.tar.gz` (SHA-256
`ab428fcceb8eeef4b25e9c265e51e65a29a848bd040200add909c3c90a302f8e`).
The S3/S4 sampled active histograms and threshold/epoch controls matched
the baseline and the independent periodic samples. The recorded width is
K=1,048,576 at 586 logical rings on a four-rank v5e-4. The new median
is 1.774× the participant's 1.650439 s median, with 105.36 ms left
to the 2× criterion of 0.825219 s. The two engines have different
candidate selection rules. The verified depth uses standard periodic
S5 and never triggers the pressure-specific request-2 path.

The corrected CPU run explicitly loads the projected bundle and passes
three cases: maximum inline provenance versus a dirty wide winner,
two-rank compact publication, and wide-span publication plus rejection.
The inline boundary regression also passes with the promoted checkout.
Both follow-up native rank-zero XPlane captures were verified against
the originals on the VM before teardown.

The promoted trace still shows 188.88 ms of ordinary S4 on TPU0 and
79.95 ms at the post-S4 rendezvous. In that rendezvous, 77.90 ms is
time before the last entrant. Host history readiness contributed
0.068 ms at the median. The hypothetical eight-ring S4 aggregation
would remove at most 47.27 ms from the isolated S4 barrier model in
the measured trace. Treat it as a bound. The next useful distinction
is the cost of preparing versus committing single and grouped S4 jobs,
on whichever rank expires the current ring. Preserve intermediate
admissions and request-2 ordering when testing changes to the join.

After retrieving the reports and verified traces, deleted the v5e-4 VM
and its Flex-start request. Both fresh provider descriptions returned
`NOT_FOUND`.

### Attribute S4 preparation before attempting direct writeback

In the verified projected-final XPlane, the 188.88 ms of ordinary S4 on
TPU0 includes 56.94 ms in sorted-record compaction, 53.25 ms in exact
key sorts, 23.12 ms in record padding/layout, and 7.51 ms in histogram
preparation. The aliased Pallas bank/histogram writeback takes 5.13 ms.
The 79.95 ms in the subsequent rendezvous includes 77.90 ms before all
ranks arrive. Optimizing an isolated writer, removing the rendezvous, or
rerunning the previous co-ranked tile pack would not target that cost.

Hold the exact native sort and winner predicates fixed. Test bounded,
source-ordered compaction using tile-local survivor ordinals and a VMEM
carry. This trades a full record scatter and dense intermediate for a
small routing plan and ordered DMA. The DMA cadence or tile-local gather
can still cost more than the removed operations. Require byte-exact
neutral tails and exact sorted survivors on a paired isolated probe
before changing the bank/histogram writer. A faster probe only justifies
pricing the full layer with the existing periodic threshold and rank
workload. The trace has no pressure request and does not exercise the
request-2 contract.

The same accepted K1M trace accounts for 117.27 ms of S1 body and head
per rank. It scores 262,144 live parents per rank in 265,216 staged
rows. Counting useful dense operations from the ResMLPQ shapes gives
49,377,280 FLOP per parent and 51.7758 TFLOP for the complete frontier.
The S1 windows deliver 441.51 useful TFLOP/s across four v5e chips, or
56.03% of their 788 TFLOP/s dense BF16 peak. The full published depth
delivers 55.64 useful scorer TFLOP/s-equivalent at 0.930581 s. The
isolated 131,072-parent native calibration remains the matched GPU
comparison in this ledger. It has a different execution scope and
does not establish full-search throughput or identical score keys.

The physical compaction probe isolates five implementations on the same
sorted records. Four-job device time drops from 436.64 to 314.13 us
with scalar ordinal sort and gather; that variant passes all fixtures.
For one job it increases from 74.47 to 90.67 us. The source-ordered DMA
probe takes 29.43 us and passes five one-job fixtures. It fails on the
first four-job fixture, beginning at output lane 8. Keep it out of the
ordinary path. The first distinguishing repair is to give each job's
ordinal tape its own physical row block, matching the bank-record DMA.
The current rank-two ordinal tape shares a physical eight-row tile
between jobs. An unchanged first mismatch would direct inspection to
the vector gather and input tape instead. If the streaming probe still
fails, use only the exact four-job ordinal-sort variant for the full
layer pair. The physical compiler abort for the separate K2 smoke is
recorded independently.

Giving the ordinal tape an explicit per-job physical row fixed the
four-job mismatch. All five independent NumPy fixtures now pass on v5e,
including wide provenance, empty, dense, sparse and sentinel cases.
The native XPlane median for the four-job compactor is 139.89 us versus
436.45 us in the same trace. The untraced synchronized medians are
337.46 and 636.01 us. Retain the original width selection and exact
sort. Run this isolated replacement on the existing Cube555 fixture at
K=1,048,576 and 586 rings to check both publication digests and end-to-end
timing. Compare the collector and finalizer interval too, because a
change in the resident consumer can move arrival skew or layout costs.

The full-depth bundle `b25dd2737a485d9ad13f5a03f49680b98830ab3f4cf5332d24649c7944800bf1`
passed the frozen trained 586-ring input on all four v5e ranks. It
published 262,144 states per rank, reproduced both ordered frontier and
history digests, and replayed eight sampled history links. The three
untraced warm calls took 0.865362, 0.865304 and 0.866106 s versus the
0.930581 s projected-final median. The ordinary S4 interval on TPU0
went from 188.88 to 137.79 ms. The post-S4 rendezvous went from 79.95
to 64.52 ms, almost entirely from reduced arrival skew. Time from the
latest arrival to the latest exit remained 2.22 ms. S3 and finalizer
times are effectively unchanged. First synchronized depth took 334.42 s
on a fresh runtime, including 202.54 s of XLA consumer compilation and
69.41 s of finalizer compilation. Promoted the source-identical
`beam_s4_merge.py`. The independent request-2 reservation regression
passed both local parameterizations. The measured full depth has normal
periodic S5 and no request 2.

At 0.865362 s the accepted implementation is 1.907× the participant
reference's 1.650439 s, with 40.14 ms to the 2× target. Selection rules
remain different. Receipts, archive, executable probe and verified
rank-zero XPlane are in `.tmp/s4-packed-commit`. The separate one-chip
K2/K1 smoke on the same VM compiled with the corrected projection,
128-column composition, and aligned K1 DMA. It replayed the known
160-byte test case through the ordinary session as `(3, 2, 1, 0)`.

The separate checked-high64 sort probe preserved full Hash128 order and
provenance on four fixtures, including a deliberate collision on the
retained key and the maximum padding key. It reduced median device time
from 319.84 to 272.83 us for one job and from 687.19 to 639.11 us for four
jobs in the old scatter-compaction fixture. The now-promoted compactor
changes the fusion boundary. Confirm the benefit there before enabling
the shorter comparator in production.

On the promoted full-depth profile S3 owner split plus collection is
about 181 ms, and finalization about 156 ms. The baseline 7.67 ms
variable-count ICI kernel and 54.71 ms aliased S3 append locate more
room in bank handling. The `s3-prefetched-sibling-bounds` scratch patch
moves the exact predecessor-range scan off the Pallas scalar engine.
It matches the prior implementation and NumPy on both complete bank
images under CPU Pallas with race detection, including mixed siblings,
gaps, empty sources and round rejection. It retains both aliases in
abstract v5e lowering. Price its actual wall time and the 31.91 ms
final local materialization kernel before selecting the next patch.

After collecting the receipts, removed `tpubs-v5e4-s4-profile-20261203`
and its Flex-start request. Fresh provider descriptions of both returned
`NOT_FOUND`.

### Narrow the final permutation lookup and measure the S3 preparation

The last exact full layer has 40.14 ms to the current 2× target. In the
31.91 ms local birth materialization scope, each eight-row program
selects up to eight moves by repeatedly reducing the full 30×256 move
table. Store the same table as aligned groups of eight and address only
the group containing each move. The original byte permutation, parent
DMA, mixed local/remote blend, and target positions stay fixed. Dynamic
VMEM addressing may cost more than the removed reductions, so use an
exact paired physical probe with both dense and mixed-source tiles.
Compare the S3 prefetched-bound plan in an independent paired probe and
test the earlier short-key sort with the current compactor. This prices
each mechanism before rebuilding the full-depth graph. Integrate only
verified changes, then repeat the exact trained frontier and history
comparison and trace the boundary where the time moved.

The paired v5e probes kept the complete expected outputs for all three
changes. For the final move table, the synchronized median fell from
32.210 to 31.517 ms. The S3 prefetched plan added roughly 28 us per ring
at each of the three measured densities. It kept the two bank aliases but
added 129,024 bytes of compiler temporaries. Keep that change out of the
search. The checked S4 sort and ordinary source-ordered compactor took
574.59 us versus 618.74 us per four-job call. Keep the final move lookup
and S4 comparison changes together for one physical full-layer run on the
exact frozen shape. The current trace shows only 214 invocations of the
two comparable S4 sort scopes, so the microbenchmark deltas alone do not
account for the 40.14 ms target gap.

The surviving finalizer spends 16.47 ms on 64 chained scatters into the
same local score histogram. Test batching those exact updates while
preserving the ordered winners, count and padding. Exact integer adds
permit reordering within the histogram. Larger workspaces or slower
scatter kernels can erase the savings, so compare paired physical time
before including it. A separate layout check covers the 9.62 ms input
gather copy repeated over 74 windows. It changes both layout and memory
space, and the logical shape of a copy is insufficient to measure HBM
traffic.

The four-chip full-layer bundle
`08f21085c9776c5b4ec7b3b98e2bd74d0e4a2de9d5be05c8f96156126f908bcc`
published 1,048,576 states from the identical frozen input. It matched
both ordered publication digests and replayed eight sampled links. Three
untraced samples took 0.850668, 0.849543 and 0.849822 s, a 15.54 ms median
improvement. Rank 0 ordinary S4 fell from 137.79 to 129.27 ms, waiting after
S4 from 64.52 to 59.68 ms, and finalization from 155.83 to 155.27 ms.
All four ranks show the same direction. Time from the latest S4 arrival
to the latest collective exit stayed at 2.22 ms. XPlane recorded four
1 MiB history transfers for the whole depth. The first synchronized call
took 337.55 s including compilation. This makes 1.9421x relative to the
participant reference, with 24.60 ms remaining to twice the throughput.
The final selector still uses the donor's exact global Hash128 rule.

Two further physical probes preserve exact outputs but do not earn a
change to the search. Batching the four-shard final histogram takes
66.32 ms versus 53.39 ms for the full normal locator microbenchmark.
Carrying S3 write DMAs across shard boundaries saves 2.64 us per ring at
1,400 records, 1.11 us at 5,500, and loses 0.72 us at 10,500. The retained
waits prevent reuse of either VMEM write slot while its transfer is live.

The scoped parent-window probe does earn a full-depth test. Reading a
3584-row aligned window from parent-axis-minor HBM takes 236.07 us versus
359.80 us for the original gather across nine exact scenarios. An explicit
one-time relayout takes the original gather to 243.03 us plus the
relayout. The direct reader leaves ordinary frontier storage unchanged.
It retains the original fallback for a misaligned start or tail. At 74
windows the isolated improvement would be about 9 ms. Measure the full
four-rank linker and HLO because the caller may impose a different memory
layout and the large fallback copy still exists in the isolated executable.

The full-depth gather-only bundle
`d19ba63c6adcb85fd4b8d2b9537e12f723d3a99d020dec8e4f738d4f11f887c7`
also matches both full ordered publication digests and all eight link
replays. The three warm samples took 0.841230, 0.840550 and 0.840787 s.
Rank-zero gather took 31.26 ms versus 41.27 ms. The large layout copy
ran once on the fallback instead of 74 times. Rank-zero S3 remained
at 181.23 ms, ordinary S4 at 129.29 ms, post-S4 agreement at 59.65 ms,
and finalization at 155.26 ms. The S1 body plus head took about 117 ms.
The first call took 65.72 s in a fresh process reusing the same VM cache.
The log shows hits for the native scorer prefix, S2 assembly, owned
consumer and final JIT. It is not a clean-compilation measurement.
At 0.840787 s the participant comparison is 1.963x, or 15.57 ms short
of the 2x threshold. The direct window reader is in the ordinary path
for aligned layouts with 160-byte parent storage. Reports and XPlane
receipts for both full runs are in `.tmp/final-permutation-window/physical`.

The final inverse-prefix probe removed the 128x128 intermediate but took
20.01 ms versus 17.64 ms in the physical paired kernel. The checked short
sort of packed locator provenance saved only 0.92 ms on the 53.41 ms
normal locator probe. Neither changes the production final path.

The ordinary planner rejected the 480-parent geometry before lowering:
14,400 candidate lanes are not 128-aligned. Preserve the production tile
contract. The next legal parent count is 512, which leaves no headroom
beyond the planned 4,096 resident reserve. Use the existing 16-ring launch
window instead. It halves the host-visible consumer windows from 74 to
37 without changing the 586 logical rings, admission or source dedup.
The current runner already sizes the pool for two windows. A larger
execution window increases staging liveness and can worsen layout or
accelerator stalls. Price both whole-depth wall time and allocator peak,
and require complete matching publication digests.

The 16-ring run uses the same bundle and frozen input as the eight-ring
gather run. It executed 37 windows and the same 586 logical rings on each
of four chips. Frontier and history digests both matched and eight sampled
parent links replayed. Untraced full-depth times were 0.812816, 0.812330
and 0.812302 s. The median is 2.0317x the participant's 1.650439 s and
12.89 ms below the 2x limit. Rank-zero gather went from 31.26 to 20.14 ms,
the owned consumer module from 454.60 to 444.12 ms, and S1 from 117.48 to
115.01 ms. S3, S4 and the finalizer still take about 181, 129 and 155 ms
on that chip. The trace shows separate producer/consumer module windows
with zero cross-stage overlap. It shows 4 MiB of actual history transfers.
Peak device allocator use on the busiest chip rose from 4,359,706,112 to
4,362,526,208 bytes. The first synchronized call took 271.64 s, including
203.88 s compiling the new consumer, while the final JIT hit the cache.
Use `--rings-per-consume 16` to reproduce this specific measurement.
The report and native XPlane are in
`.tmp/final-permutation-window/physical/width16-layer`.
The VM `tpubs-v5e4-exact-hotpath-20261203` and its Flex-start request were
deleted after saving the reports and traces. Both fresh provider
descriptions returned `NOT_FOUND`.

The native CUDA comparison now has an independent frozen-input adapter
and a benchmark-only patch at donor `dfa62e9`. The patched timer reports
both device completion and history materialized in host RAM. Its source
applies cleanly, passes the four local activation cases and is accepted by
the donor result loader. Physical CUDA/NCCL timing is still pending. The
reproduction commands are in `.tmp/native-cuda-host-timing/commands.md`.

### Attribute remaining TPU stalls by ring, 2026-12-03

Reanalyze the retained native XPlane before scheduling another full search.
Its stage boundaries separate skew, communication, and device work. It
covers all 586 rings of the complete frozen K1M depth. It does not exercise
request 2, so S3 control changes still need late-overflow and rollback
checks. Traced host phase timers include barriers and are separate from
the 0.812330 s untraced median.

Across four ranks, S3 took 181.28–181.47 ms, ordinary S4 took
129.28–135.28 ms, and finalization took 155.26–155.37 ms. The S3 coalesced
append alone took 54.74–54.99 ms. Variable-count ICI transfer took
7.50–7.86 ms. On TPU0 final locator selection took 51.89 ms, local birth
materialization took 31.37 ms, and final chunk payload exchange took
5.74 ms. XPlane recorded 4 MiB of packed history transfers. The untraced
median remaining history wait was 0.063 ms. Producer and consumer modules
did not overlap in the 37 traced windows.

Post-S4 agreement occupied 53.37–59.63 ms per rank. Across all 586
agreements, 2.22 ms elapsed after the latest rank had entered. The last
to finish S4 was also the last to arrive in 576 rings. The early-to-late
spread grew from a sum of 2.17 ms at S4 entry to 101.28 ms at agreement
entry. These rank-aligned timing sums are not additive with layer time.

The two slowest S4 visits on TPU0 were zero-based rings 20 and 40 at
9.99 and 9.85 ms. They ran 14 and 12 packed fresh four-job sorts,
respectively. These sorts took 3.26 ms between the two visits. Ordinal
scatter and record gather after the sorts took 6.93 ms. The fresh S4
experiment reuses the source-ordered Pallas compactor over sorted record
planes on the four-by-8192 shape. It changes the native sort and adds
tiled DMA. Four NumPy oracle cases match under CPU Pallas race detection,
and the v5e lowering emits the source-ordered compactor. A paired physical
timing must determine whether the saved work pays for this change. The S3
experiment keeps both reservations and the intermediate S4 claim, with
vector operations on the lane-zero controls and one tiled control result.

`owned-phase-breakdown.py` reproduces the distribution from the raw
rank-zero export with `--rank 0 --expected-rings 586 --expected-windows 37`.
The result is `s4-rank0-ring-cost.json` alongside `owned-phase.json` in the
width16 profile directory. A rank absent from the raw export is rejected.

The fresh four-job test on physical v5e took 673.260 us for the
original scatter/gather and 372.480 us for the tiled candidate. All
four cases matched NumPy. The separate four-rank collector test took
133.308 vs 100.645 us per ring, in five samples of 128 rounds. It starts
with peer snapshots already on chip. A failed aggregate receive of 1537
against limit 1536 on one rank preserved both banks on all ranks. The
successful A-claim/B-append case and complete repeated-run state matched.
These checks admit both changes to one paired full-depth check on the
same VM. Promotion depends on ordered frontier/history digests, no warm
compilation, and improvement in full-layer samples beyond their spread.

The full frozen K1M pair on one physical v5e-4 passed with the same
input frontier, checkpoint, geometry, and timing endpoint. Control
samples were 0.812162, 0.812090, and 0.811672 s.
With both changes, samples were 0.781389, 0.780796, and 0.781027 s.
The 31.06 ms difference is between medians with host history ready and
no warm compiler events. The candidate is 2.113× the reference notebook's
1.650439 s on this frozen workload. Ordered frontier and history digests
match for all 1,048,576 published states. Both runs checked eight replay
links, transferred 4 MiB of history, and moved 4,565 children to balance.

On TPU0, the consumer was 443.59 → 411.68 ms, S3 was 181.23 → 153.31 ms,
and the two slow S4 rings were 9.99 → 5.24 ms and 9.85 → 5.83 ms.
Ordinary S4 was 129.26 → 122.42 ms and post-S4 agreement was
59.51 → 62.32 ms. The finalizer was 155.33 → 155.31 ms. Producer and
consumer still did not overlap. Both traces show eight full arena copies
per rank within the whole consumer, none within ordinary S4. Peak allocator
use was 4,362,526,208 → 4,361,075,712 bytes on the busiest chip. First
synchronized calls were 341.59 s and 264.71 s respectively. The latter
reused eligible unchanged programs from the former, so these are separate
cold-start observations rather than a paired compilation speedup.

Promoted the four changed files from the physically measured candidate
bundle `0a5bb3e4d8a23a492271fc870fbc7b5d43a4bc6e548b368e18efff17afb55d47`.
The full reports, comparison, and native XPlane exports are in
`.tmp/s4-fresh-tile-compaction/physical`.
The profiling VM `tpubs-v5e4-s3-s4-profile-20261203` and its Flex-start
request were released. Fresh provider descriptions returned `NOT_FOUND`
for both after the reports and traces were saved locally.

The native CUDA host-ready timer also passed on one physical RTX 3070
Laptop at donor `dfa62e9`, K=4096. Six independent one-depth calls each
published 4096 records. The four warm calls had medians of 206.456 ms to
device frontier and 206.825 ms to host-ready history. Ninja build took
243.271 s and the first layer took 834.808 ms. CUDA moved 128 KiB D2H and
retained 64 KiB host history per layer. The result validates the timing
boundary on one GPU. The four-GPU K1M pair remains pending. See
`.tmp/native-cuda-host-timing/linux-output/host-ready.json`.

### Validate consecutive saturated layers, 2026-12-03

The K1M timing pair resets to an identical frozen input before every sample.
Run the current optimized calls on a single legal start through consecutive
saturated layers. This exercises publication reuse with new parent indices
and hash/score distributions, while the frozen comparison still answers the
paired Kaggle timing question. Use one bounded v5e-4 session for this run and
the small two-rank public Hamming/K1 check if its local oracle passes.

The profile report used the trace start ordinal even with tracing disabled,
so a normal timing-only invocation excluded the very depths it timed. It
also assumed three history words per slot even when the selected format
stores one. Count saturated published depths by actual trace membership and
compute the export bound from the allocated history ABI. Neither change
alters search execution.

All 42 model-gate tests and eight local acceptance cases passed.
The local acceptance cases exercise four CPU ranks, asymmetric birth
placement, history rollback, and the owned consumer aliases. Run bundle
`670ef3910dfa418995de9910f0a63bbcb73b41a035b2789a88a34f244a26c7a4`
contains the current worktree's runtime and the report fix. Its final
materialization and K1/K2 files differ from the earlier frozen timing bundle.
The launch command is `.tmp/current-acceptance/run-acceptance.sh`.

For scorer parity, a fixed-input CPU calculation using saved physical
CUDA first-Dense words found an independent LayerNorm mismatch. The TPU
BF16 arithmetic differed at 7212 of 16384 values. FP32 means, variance,
rsqrt and affine followed by one BF16 cast reproduced every CUDA output in
that slice. A few first-Dense values also differed between hardware paths.
The physical A/B holds the BF16 operands, checkpoint, split prefix/head
and quantizer fixed, and tests the FP32 normalization as an opt-in in a
separate source directory. The prototype retains the TPU two-pass variance.
It tests the cast policy without assuming equality with CUDA Welford.

The consecutive run reached 1,048,576 at depth 5 and published all seven
full-input depths 6 through 12. Each consumed 586 rings. Depths 6 and 7
were warmup. Depths 8 through 10 took 1.045777, 0.964627 and 0.947450 s.
The first synchronized call took 339.936665 s. XLA compilation reported
203.403 s for the owned consumer and 69.831 s for finalization. Packed
history allows 4,194,304 export bytes per full depth. A sampled 12-move
chain with cross-rank links replayed to the exact published bytes. The run
ended at its depth limit with no solution. The sampled chain checks its
published frontier.

The same source and VM then ran the frozen paired input with host history
ready. The three warmed times were 0.780158, 0.776388 and 0.776631 s with
no backend compilation in those calls. The earlier native trace's
frontier and history digests matched. Both full-width TPU runs on this
input moved only 4565 child states for balance. Against the matched
archived Kaggle median of 1.650439 s this is 2.125×. The embedded launch
used an older, unrelated Kaggle receipt and rejected it as incomparable.
The unchanged raw TPU report was paired offline using the existing
comparator and `.tmp/s3s4-physical/kaggle-paired.json`. The production
consumer and final JIT hit the cache in this fresh process. The first
synchronized paired call still took 63.067 s, including tracing, loading
and smaller uncached operations. See
`.tmp/current-acceptance/physical/frozen-pair/comparison.json`.

The two-chip Hamming/K1 case ran on a local submesh of the same v5e-4.
The budget was three total moves and the K1 radius was one. It published
rank counts `[2,2]` and `[4,3]`, crossed ranks for three history links and
replayed all six three-move solutions. The exact CPU oracle validates the
published states and source/Hash128 owner metadata. The fixture is
`.tmp/tpu-supported-matrix/search_matrix.py`.

The one-chip scalar case used the real Stream1 folded-BatchNorm weight
converter, a fitted scalar head and the public search session. The TPU
producer matched the independent first-ring keys `[6,5,3,15]`. Both
accepted top-2 layers matched `[3,5]` and `[1,2]`. The two depth-three
paths `(2,0,1)` and `(2,1,0)` reached the goal bytewise. See
`.tmp/current-acceptance/physical/bn-scalar/search.log` and the fixture
`.tmp/tpu-supported-matrix/bn_scalar.py`.

The physical four-by-256 scorer A/B reproduced all 22,080 archived
baseline key positions before comparing the prototype. Against the native
CUDA capture, exact key matches rose from 4364 to 6347. Sampled hidden
mismatches fell from 1531 to 1447 of 16384. Median absolute key delta stayed
at 32. This is a small fixed-frontier diagnostic and does not select a new
default arithmetic policy. The report is
`.tmp/current-acceptance/physical/fp32-layernorm-ab.json`.

The native CUDA birth-placement fixture now covers two real K4097
frontiers with identical score keys per comparison. The mixed case has
birth totals `[1030,1014,1059,994]` and moves exactly 40 full states, with
per-peer counts `0→1:5`, `2→1:5`, `2→3:30`. The C++ planner extracted from
the donor's `3afd74a` branch and the current TPU Pallas delivery on four
CPU ranks matched all ordered requests and byte replays. The validator
rejects an owner-order permutation with the same selected state set and
checks actual NCCL response counts when present. Native four-GPU execution
is still open. See `.tmp/native-cuda-fixedkeys-parity/commands-birth.md`.

Saved the terminal reports and released `tpubs-v5e4-consecutive-k1m-20261203`.
The VM and its Flex-start request both returned `NOT_FOUND` from the provider.

### Separate final threshold scatter and model readout, 2026-12-03

The final locator trace attributes 16.47 ms to 64 updates of the same
307,328-bin histogram on rank 0. Keep the same sorted A/B locators and
measure whether a coarse histogram followed by an exact histogram of the
chosen group can save that traffic. Four CPU ranks passed 30 comparisons
with a dense threshold and an independent winner oracle. The v5e lowering
removed the full-domain histogram allocation in the isolated candidate.

On four physical v5e chips, the 64-shard, 32,768-slot locator trial used
4,611,482 exact winners with K=1,048,576. Both implementations selected
key 6016 and produced identical ordered locators, counts and error planes.
Across seven alternating warm samples the median went from 56.210 to
78.340 ms. Cold compilation took 32.617 and 32.253 s. Keep the current
dense histogram. This comparison times locator and threshold only. See
`.tmp/final-radix-threshold/radix-v5e4.json`.

The independently pinned readout trial froze the actual CUDA BF16 hidden
activations, weight bits and bias for four 256-row tiles. On four physical
v5e chips the BF16 Pallas readout matched CUDA on all 22,080 live keys.
The two FP32 readouts differed on nine keys by one bin each. Changing
CUDA's readout output alone from FP32 to BF16 changed 21,389 keys. The
first comparison controls for output precision and places the previously
measured thousands of BF16 key differences upstream of the head in this
fixture. The unrounded native production readout and the like-for-like
BF16 diagnostic are distinct policies. The production setting stays as
measured. Commands and data are in `.tmp/cube555-readout-parity`.

Pinned CUDA donor `3afd74a` with the fixed-key test input adapter ran on
one local RTX 3070. It generated 5,520 candidates, deduplicated to 5,107,
and selected 256 at key 6208. All ordered metadata, packed source routes
and reconstructed state bytes matched the independent oracle. This uses
one physical GPU. The distributed balance-only exchange still requires
the four-rank native run. See
`.tmp/native-cuda-fixedkeys-parity/one-rank-sm86/README.md`.

An isolated S3 test precomputed each shard/sibling's bounds across the
same four extents. It compares the whole descriptor and aliased scatter
on one v5e chip with exact agreement against NumPy for accepts and
refusals. It saved 3.14, 3.89 and 3.45 us per ring at 1,400, 5,500 and
10,500 records per ring. A 586-ring projection is 1.84–2.28 ms, so keep
the bound calculation experiment out of the main K1M profile. See
`.tmp/final-radix-threshold/collector-bounds-v5e4.json`.

Four v5e chips exercised request 2 in the ordinary width-16 owned
consumer using a fixed S2 tape. Exact A/B union chose key 2 after a
cross-sibling duplicate. After the first window, ring 16 exceeded the
receive limit by one (384 against 383). Post-preflight A/B bytes and
accepted history remained intact, and the following ring was skipped.
Reducing that receive to 383 with the same calls and pool completed all
18 rings, advanced pool epoch to 35, and published quotas `[1,0,1,0]` at
key zero. Both routes, `1→2→0` and `3→2→2`, replayed with parent 2053.
The initial harness expected `[1,1,0,0]`. Both donor and TPU use
ceil-ranked boundaries. The corrected oracle passed with unchanged
runtime code. See `.tmp/tpu-supported-matrix/owned_pressure.py` and
`.tmp/final-radix-threshold/chain-trace-depth8/owned-pressure-retry.log`.

### K1M production-depth XPlane, 2026-12-03

Traced a complete depth 8 of the ordinary Cube555 search on four v5e chips
and a frozen K1M input on the same VM with source bundle `670ef391`. Both
published 1,048,576 states from 1,048,576 parents. The physical timelines
contain all 586 rings in 37 consumer windows and one finalizer per chip.
Ordinary depth 8 took 1.051 s with tracing. The preceding two saturated
untraced depths took 1.142 and 1.058 s. The frozen trace driver synchronizes
between phases, so use the on-device timings for attribution. The absolute
traced wall times do not replace the separate untraced throughput pair.
The chain driver's `profile_incomplete` status means it deferred native
coverage verification. The native analysis verified the counts above.

| Stage, median across devices | Frozen input | Ordinary depth 8 |
| --- | ---: | ---: |
| Input gather, S1 and S2 | 162.90 ms | 162.99 ms |
| Owned consumer, including the rows below | 400.14 ms | 481.70 ms |
| S3 route and collect | 153.30 ms | 171.79 ms |
| Ordinary S4 | 125.68 ms | 145.44 ms |
| Post-S4 agreement | 58.86 ms | 101.98 ms |
| Finalizer | 155.32 ms | 333.54 ms |

The S4 agreement accumulated 2.58 ms frozen and 2.60 ms chained from last
entry to last exit across the 586 instances. The longer collective durations
mainly follow skew at S4 exit. Both traces had zero request-2 work and zero
measured producer/consumer module overlap.

Final locator time on TPU 0 stayed at 51.9 ms frozen and 51.8 ms chained.
The chain input needed 12 remote materialization epochs and 18 response
subepochs, up from 2 and 2. `beam_final_validated_parent_dma.1` in
`beam_final_materialize.py` took 69.84 ms on TPU 3 and 13.24 ms on each
other chip. The others spent 56.82–57.10 ms in the following `pmax.100`
agreement. In all 12 aligned calls TPU 3 reached the collective last.
TPU 0 spent 56.873 of its 56.908 ms waiting for that arrival. The longest
observed interval from last arrival to any exit was 3.731 us. Keep the
shared bounds/error decision and reduce the workload leading into it.
The kernel waits for one HBM parent DMA per live request before permuting
it and stores each result or padded row separately.

XLA also changes the layout of the carried 40 MiB private frontier on both
sides of `beam_final_compact_response_scatter.4` at each of the 18 response
subepochs. These 36 full-array copies account for 26.15 ms on TPU 0 and
1,440 MiB of logical copied array bytes per chip. This is an HLO shape
calculation. Actual HBM read/write traffic was not measured. The scatter
kernel itself took 31.75 ms on TPU 0. The two opposite layout copies occur
despite the Pallas input/output alias.

Apply the existing eight-row parallel parent-read and byte-gather pattern
to remote final materialization first. Keep validation before DMA, wire
byte order, bounded response epochs, and shared failure behavior. Compare
exact wire bytes and warmed rank-3 materialization and peer wait on the
same chain workload. Pin the private frontier layout in a separate change
and verify absence of both full-width copies in optimized HLO before timing.
The profile and the slower two-stage histogram did not change production.

The first ordinary depth took 339.53 s. XLA compilation accounted for
204.52 s in `jit(call_owned)` and 69.40 s in `jit(local)` for the finalizer.
Compact attribution, native trace extracts, and reproduction scripts are
in `.tmp/final-radix-threshold`. Both local trace extracts passed SHA256
and gzip validation after transfer. The profiling VM and its Flex-start
request `tpubs-v5e4-radix-profile-20261203` were released. Direct provider
queries returned `NOT_FOUND` for both.

### Eight-row remote final materialization, 2026-12-03

The ordinary remote response writer starts up to eight independent parent
DMAs before waiting, applies the established 128-column byte gather, and
stores the whole response tile. Request validation still precedes every
parent read. Little-endian target words and zero padding stayed exact.
Other parent pitches keep the general path. CPU tests cover a tail across
request ordinal 128, poisoned padding and a late rejection. The first
physical compile rejected casting the eight-lane boolean mask to a column.
Constructing the mask directly in the two-dimensional tile fixed lowering
and execution on the four physical v5e chips.

The isolated oracle compared the complete response and error arrays for
rotations of 0, 129, 4096 and 12,288 live requests per rank and a rank-3
late invalid parent. Both versions matched. With 12,288 live on the busiest
rank, synchronized median time fell from about 11.97 to 2.29 ms.

The same v5e-4 ran the ordinary Cube555 seed 20261122 at K=1,048,576.
Only `beam_final_materialize.py` changed from the `670ef391` control.
Identical runtime, checkpoint and search settings produced three complete
untraced saturated layers on both builds.

| Depth | Scalar | Eight-row |
| --- | ---: | ---: |
| 8 | 1.045254 s | 0.992737 s |
| 9 | 0.965375 s | 0.922290 s |
| 10 | 0.948710 s | 0.923308 s |
| Median | 0.965375 s | 0.923308 s |

The depth-10 ordered frontier digest and decoded history digest matched
exactly. Both runs moved exactly the minimum 56,037 children required for
balance at that depth. The synchronized first layers took 334.41 and
335.38 s respectively including cold compilation. These are ordinary
chain timings. The previous paired Kaggle frozen-input measurement has
its own unchanged scope. Commands and reports are under
`.tmp/final-radix-threshold`.

The new depth-8 XPlane covered all 586 rings, 37 consumer windows and
the finalizer on each rank. On TPU 3, remote parent materialization went
from 69.840 to 9.167 ms. The three other chips spent 7.319–7.599 ms in
the following agreement, down from 56.817–57.100 ms. Median device
finalization went from 333.544 to 280.780 ms. The ordered compact
history sample exactly replayed the same eight moves, including two
inter-rank links, to the published state. Full-frontier layout copies
still occur 36 times per chip and cost 26.16 ms on TPU 0. Both native
traces and per-rank breakdowns were retained.

### Frontier layout through final response epochs, 2026-12-03

The deferred finalizer now carries the frontier in the response DMA
operand's private three-dimensional layout across both nested loops.
The scatter still aliases the frontier. The deferred local materializer
and callers keep the two-dimensional frontier ABI. Two three-rank CPU
integration cases checked ordered publication and late duplicate rollback.

On the same physical v5e-4, the normal K=1,048,576 search took
0.965543, 0.904624 and 0.908459 s at depths 8–10. The median fell from
0.923308 to 0.908459 s relative to eight-row materialization alone.
Depth-8 and depth-10 ordered frontier and history digests matched.
The depth-8 XPlane still covers 586 rings and 37 consumer windows
on each rank. It shows that the 36 response-loop frontier copies
disappeared and median device finalization fell from 280.780 to
256.979 ms. The separate 12 parent-input copies on TPU 0 took 6.531 ms.

The frozen-input same-checkpoint comparison finished with three
synchronized full-depth samples of 0.771049, 0.771257 and 0.771081 s.
The saved reference median on v5e-4 is 1.650439 s, yielding 2.1404×.
Both timing endpoints include ready host backpointers. The TPU path
uses exact global cutoff after Hash128 A/B dedup. The Kaggle reference
uses peer quotas, all-to-all and owner-local hash64 dedup and top-K.
All four ranks published 262,144 states, with 4,565 states moved for
balance and eight sampled history links replayed. This benchmark starts
from a full saved frontier and exercises one repeated depth.
Its cache-assisted first call took 62.72 s, separately from warm samples.
The reports, profile breakdowns and tested source bundle are under
`.tmp/final-radix-threshold/remote-pair`.

### Two-job S4 dirty-merge fallback, 2026-12-03

The profiled S4 critical path included 62.4 ms of single-job native
16K sorts and 49.8 ms of private staging and layout work. A rank can
now merge the next two compatible ready shards when the existing
four-job group does not fit. Ready shard order and the epoch bound
are unchanged. At width 16,384 the new branch uses the existing
four-slot native sort with two inactive slots. Only the two real
results reach the write descriptors, histogram versions and epoch.

The local service suite passed 11 cases. The serial oracle includes
an ordinary two-shard tail, the four-shard priority, and one or two
commits before the epoch limit. It compares bank words, provenance,
histograms, control flags, versions and threshold. The focused
native-sort probe matched NumPy and two serial calls for packed
keys, high-64 hash collisions and wide origins. The four-rank v5e
target lowering of the actual preclaimed resident entry passed at
64 shards and 65,536 records per bank. The standalone probe is
`.tmp/final-radix-threshold/s4-pair-lowering/check_pair.py`.
The same v5e-4 ran both bundles on the identical frozen Cube555
frontier at K=1,048,576. Only the S4 service source changed. Warm
host-ready medians were 0.771527 and 0.736952 s over five repeats
each, a 34.57 ms reduction and 1.0469× the throughput. All eight
sampled history links replayed, whole ordered frontier and decoded
history digests matched, and both builds moved exactly 4,565
children for balance. The 1.650439 s matched Kaggle reference gives
2.2395×. The repeated-depth comparison still uses the separate
selection contracts described above.

The control's first synchronized call took 334.91 s with a fresh
runtime cache. The candidate's first call took 272.02 s with shared
unchanged cache entries and a fresh owned-consumer compile. These
measure different cold-start conditions. The same-VM reports are
under `.tmp/final-radix-threshold/s4-pair-physical`.

The native XPlane covers all 586 rings, 37 consumer windows and the
finalizer on each chip. Native two-job merges ran in 44–47 rings per
rank. Exclusive per-rank time was 70.8–71.1 ms in S3 owner routing,
82.5–82.7 ms in S3 exchange and collection, and 102.0–107.6 ms in
ordinary S4. The final device program took 149.8 ms per rank. Across
586 aligned post-S4 collectives, cumulative time from latest entry to
last exit was 2.60 ms. Rank time before the last arrival was 39.9–45.7 ms.
The trace identifies arrival skew as the main contributor to those
collective windows. These device scopes and the instrumented phase
timings are distinct from the full untraced wall time. The trimmed
raw XPlane and breakdowns are in the report directory's `pair-xplane`.

The S3 collector's coalesced bank scatter took about 55 ms per rank
over the 586 rings, compared with about 7.6 ms in the variable-count
exchange call. Exclusive attribution inside the finalizer gives
51.9 ms to building cutoff locators, 31.4 ms to the local history and
state materializer, and 6.4–6.6 ms to final exchanges. The cutoff
locator scan has 64 shard iterations. Its two largest scatter
operations account for 16.5 and 10.6 ms per rank. See
`pair-xplane/final-exclusive.json` for the full program breakdown.

The same VM also completed public Hamming K1 first-stop searches from
two distinct starting states and different root ranks in one
four-chip session. Both stop attempts preserve the accepted frontier;
six paths per start replay all three moves. The pool has four total
epochs after reuse. The explicit K2/K1 two-chip gate hit on rank 1,
stopped on both ranks and replayed `(3, 2, 1, 0)` against the full 160
state bytes. Both logs and their exit records are under `followup`.

The native four-A100 full-layer comparison is pending. Compute Engine
refused creation under the project's free-tier billing before any VM
or matching boot disk was allocated. The reproducible donor build,
runner and timing contract are in `.tmp/native-cuda-host-timing`.

### Fixed-source S3 and post-compaction histogram, 2026-12-04

Two isolated source overlays were measured on one new v5e-4 with
the same pinned model, frozen input and host-ready history endpoint.
Each produced 1,048,576 states, 4,565 balance moves, identical full
ordered frontier and history digests, and eight replayed history links.

| Variant | Warm p50, six calls | First synchronized call |
| --- | ---: | ---: |
| Two-job S4 control | 0.736946 s | 349.476 s |
| Final histogram after locator compaction | 0.741529 s | 130.571 s |
| S3 with four static source references | 0.734689 s | 275.106 s |

The final histogram variant removed the dense histogram carry from
the 64-iteration locator scan. An independent NumPy oracle matched
839,560 winners and 768,695 histogram entries at the real locator
shape. On TPU the resulting 2,097,152-index scatter increased median
depth time by 4.58 ms. The original locator path stays in production.

The collector variant specializes the existing ordered tile writes
for four sources. It keeps the live ranges, slab order, awaits and
bank aliases. Existing CPU Pallas tests with racing DMA checks passed
all nine targeted cases. Four-rank v5e lowering kept the buffer
shapes while increasing the encoded Mosaic body from 17,744 to 25,311
bytes. The physical execution saved 2.26 ms at p50 and all six warm
calls beat the control's best. This is a 0.31% full-depth throughput
gain. The unchanged control compiled the owned consumer and final
program in 213.955 and 69.728 seconds. The collector candidate
recompiled the owned consumer in 216.976 seconds and reused the
unchanged final program. The first-call table mixes cache conditions.

The reports, compact JAX compile log and runnable source bundles
are under `.tmp/final-radix-threshold/locator-histogram`.

The adopted collector build also passed the four-chip owned-window
request-2 check. The exact deduplicated pressure cutoff was 2. The
384th received record exceeded the 383-record limit and preserved the
post-preflight bank bytes and accepted history. A retry at 383 ran
all 18 rings and replayed both published routes. The trained Cube555
row 40 on the same build used the public total budget of four moves
with K1 radius two. It published all 30 first-layer states and
backpointers, stopped on all four ranks at the second attempt, and
replayed all six matching two-forward-plus-two-suffix paths to the
150-byte goal. Both ring slots were free and every error flag was
zero. Raw logs and the replay report are under `physical/followup`.

The collector XPlane covers all 586 rings, all 37 consumer windows,
and the finalizer on each chip. Compared with the preceding control
trace at identical geometry on the previous v5e-4 session, coalesced
scatter dropped from 54.75–55.02 ms to 50.81–50.91 ms per chip.
The finalizer remained at approximately 149.8 ms. These device times
explain the affected scope. The 2.26 ms full-depth improvement comes
from the separate same-VM untraced comparison. Recompute the complete
device breakdown from `physical/collector-xplane`.

#### XPlane follow-up on the current bottlenecks

Independent analysis of the same raw collector XPlane reproduced 37 consumer
windows and 586 rings on each chip. The owned consumer takes 361.5–372.9 ms
per chip. It includes 70.8–71.1 ms for S3 routing, 78.2–78.5 ms for S3
exchange and collection, and 101.9–107.6 ms for ordinary S4. The 586
post-S4 agreements spend 39.8–45.5 ms per chip waiting for the last entry.
Only 2.58 ms accumulate from the last entry to the last exit. The rank with
the latest S4 finish also entered last in 578 of 586 rings.

S1 body and head together take about 115 ms per chip. The XPlane records no
same-chip overlap between S1 and the owned consumer. TPU0 has only 6.77 ms
outside its recorded modules during the 563.12 ms ring phase. Its summed
consumer-to-next-gather gaps are 0.34 ms. This places the measured
serialization on the TPU. The retained host trace includes D2H dispatches
and annotations and cannot measure all host activity.

The same final executable `jit_local(17162206655574860066)` spends about
149.8 ms on the frozen frontier and 256.8–257.5 ms on ordinary depth 8 in
the preceding layout run. The balance moves are 4,565 and 69,095,
respectively. The aliased final response scatter takes 2.81–3.68 ms on the
frozen frontier and 25.28–41.40 ms on the chained frontier. That scatter
writes received states to validated unique targets. The final cutoff
locator remains around 51.9 ms on both inputs. The raw traces and fresh
breakdowns are under `.tmp/final-radix-threshold`.

#### Physical paired finalization on a trained K=1,048,576 chain

Four v5e chips, Cube555 ResMLPQ, seed 20261122, parents per slot 448,
16 rings per consumer window and 4,096 candidates per final materialization
chunk. The donor was `dfa62e9d05f514b45139bca45498f316a7c48c02`.
The untraced timing covers each full depth through synchronous publication.
Depths 8–10 use a full K as input and output.

| Finalizer | Median warm depth | First synchronized depth |
| --- | ---: | ---: |
| Control | 861.99 ms | 346.89 s |
| Single compaction of cutoff locators | 845.04 ms | 128.60 s |
| Eight-row response scatter | 842.16 ms | 130.73 s |
| Both | 822.15 ms | 128.79 s |

The variants reused unchanged executable cache entries after the control.
Their first-depth figures include compilation and execution and do not
measure fresh-cache compile time. The combined variant improved throughput
by 4.85% on this workload. The ordered state and decoded history digests
match at depth 10 with 262,144 records per rank. Balance moved 56,037
states, equal to the minimum for the measured birth counts. The separate
scatter witness covered asymmetric ranks, short and empty tails, nonzero
high input bytes, a late bad target and a common prior error. It measured
4.052 ms scalar and 2.111 ms batched over seven warm calls per variant.

The combined build also passed trained Cube555 row 40 with the exact
four-move CPU replay `f1,-f3,f0,d0`. This was observed in the guest log
before expiry. The aggregate comparison, publication digests, scatter
probe and both individual source variants survived the partial download.
The full row 40 report was cut off when the VM reached its run limit.
The uploaded sources and launcher reconstruct the measured combination
from the collector control and the two verified source overlays.
Raw files and launchers are under
`.tmp/final-radix-threshold/batched-response-scatter`. The combined guest
bundle digest is
`17108525189909c5baf178054f2dcd1fd30d23c1d0e894aac1c692da10352929`.
This paired result is for the ordinary chained workload.

#### Same-VM comparison with the Kaggle Cube555 reference and S3/S4 profiling

Four physical v5e chips, global K=1,048,576, Cube555 ResMLPQ BF16, the
same checkpoint and moves, JAX 0.10.2, and libtpu 0.0.42.1. Each measured
layer has 262,144 live rows at input and output on each chip. Both timers
end after publication and usable host backpointers. Pallas keeps the
donor's global Hash128 A/B selection and balance-only state transfer.
The Kaggle engine `kamilla1158/cayleypy-cube555-tpu-beam-q` uses its own
Hash64 selection and peer quotas, so the ordinary chains can reach
different later frontiers.

| Workload | Samples per engine | Pallas warm median | Kaggle warm median | Pallas throughput |
| --- | ---: | ---: | ---: | ---: |
| Repeated layer with byte-identical input and empty prior history | 5 | 0.710621 s | 1.650374 s | 2.3224× |
| Ordinary search, same 20-move scramble, full depths 8–10 | 3 | 0.823549 s | 1.654926 s | 2.0095× |

The ordinary Pallas samples were 0.864942, 0.818210, and 0.823549 s.
Waiting for the current host history copy added 0.078–0.112 ms on those
depths. The ordinary search published 10 depths and reached the depth
limit without a solution. Its final ordered frontier and history digests
matched a separate run with asynchronous history. The comparison includes
only untraced warm samples. For the repeated layer, Pallas needed 348.165 s
for its first synchronized call including compilation, and Kaggle measured
82.512 s of compilation. For the ordinary search the corresponding Pallas
first depth was 344.076 s. Kaggle measured 83.077 s of compilation and
1.812 s for the first depth after compilation.

The S4 two-job variant removed unused rows from the batch sort and produced
the same ordered frontier and decoded history as the control. Its warm
repeated layer was 0.711028 s versus 0.710621 s for the control. The S3
alternative enqueued source reads in parallel. Its four-chip check matched
all bank words and preserved rejected banks. In the isolated collector
timing it was 7.5–8.4% slower across 1,400, 5,500, and 10,500 live rows
per ring. Both changes remain experiments. The raw XPlane places the S1
body and readout at about 115 ms per chip, S3 routing at about 71 ms, and
S3 scatter at about 51 ms over 586 rings. The last rank determines the
post-S4 wait in the measured pipeline, and device activity fills most of
the ring phase. These overlapping scopes cannot be added to wall time.

On the same TPU, the public `prepare_permutation_search` path solved two
different Hamming starts in one session with exact CPU replay of all three
returned paths for each start, cross-rank history links, and all ring
slots free afterward.

Reproduction lives under `.tmp/final-radix-threshold/s4-two-row-overlay`.
The two comparisons are `physical/paired-same-vm-kaggle.json` and
`physical/followup/comparable-ordinary-chain.json`. `upload.tar.gz`
contains `run-frozen-pair.sh`. The ordinary invocation is in
`run-pallas-host-ready.sh`, and `physical/host-ready-source.tar.gz`
has SHA256 `b388f65ca2c725e0bf720362c5b3b9ec7ff03af643c97047fc7b1aeeb167ebd7`.
The public session receipt is `physical/followup/prepared/driver.json`.
The Kaggle workloads and timing harness live under `.tmp/kaggle-baseline-k1m-v2`.

The full native CUDA multi-rank search comparison and the remaining
backend configurations still need physical coverage.

#### Public prepared search with dense K1 and trained Cube555 on four v5e ranks

The public `prepare_permutation_search` path ran two different Hamming
starts in one session with dense K1, a total three-move budget, and a
radius-one suffix table. Both starts published one layer with one
child per rank, then stopped on the second forward ring. All six paths
per start replayed exactly with one suffix move. The accepted history
had three cross-rank links per start, and the ring slots were free after
epochs 0→2→4.

The same physical TPU also accepted the trained ResMLPQ Cube555 graph
through the public API at K=1,000. The scorer callback used 150 logical
bytes per parent and the search used 160-byte storage. Row 40 published
30, 736, and 1,000 states and returned the exact four-move replay
`f1,-f3,f0,d0`. Row 36 reused the same model/session, published 30
states, and returned `-r1,-f0`. The independent CPU verifier replayed
all 1,000 and all 30 final published backpointers. Prior accepted history
survived the second search. Both slots were free after epochs 0→4→6.
First and second search wall times were 249.09 s including compilation
and 0.060 s, respectively, on JAX 0.10.2/libtpu 0.0.42.1.

The commands use `.tmp/tpu-supported-matrix/search_matrix.py` and
`trained_public_cube555.py`. The receipts `prepared-dense-k1.json` and
`trained-public.json` are under
`.tmp/final-radix-threshold/s3-exact-sort/physical`. The paired native
CUDA launcher now checks the actual ordered K1M rank files, the native
ResMLPQ export and the current 0.710621 s TPU reference. This input
check passed locally. The four-GPU timing still needs a physical host.

#### Direct full Hash128 sort in S3

The v5e-4 XPlane at
`.tmp/final-radix-threshold/locator-histogram/physical/collector-xplane/owned-phase-local-replay.json`
showed work in the S3 wide-ring prefix check. That path sorted the high
words, then gathered the low words and checked adjacency before falling
back to the full Hash128 sort on a prefix collision. The pinned CUDA
donor `dfa62e9d05f514b45139bca45498f316a7c48c02` sorts full Hash128 and
chooses the minimum score and original ordinal within each equal hash.
The TPU consumer now uses its existing direct full-key sort, retaining the
other S3 routing and bank admission rules.

On four physical v5e ranks the isolated pack matched an independent NumPy
oracle on every wire word, count and control. The inputs included prefix
collisions, true duplicates with ties, empty ranks and masked tails.
At 1,500, 5,500 and 10,500 live admissions per ring the medians were
92.98→93.06, 191.55→159.78 and 199.04→160.93 µs, respectively. Both wide-ring
cases improved, and the 1,500-admission case used the same narrow path.

On the same v5e-4 both full-layer variants used the same frozen K1M
Cube555 frontier, BF16 ResMLPQ, balance-only finalization and completion
of host history as the timing boundary. Both published 262,144 states
per rank. The comparison found an exact match of the ordered frontier
and history digests. The control median of seven untraced warm samples
was 0.711851 s, and the direct sort median was 0.705546 s, a saving of
6.305 ms per full layer. Every direct-sort sample was faster than every
control sample. First synchronized calls, including compilation, were
344.419 and 341.756 s. This pair measures a repeated full layer with a
frozen input. The ordinary search comparison with Kaggle above has its
own measurements.

Reproduce the isolated pack with `route_pair.py` and the full comparison
with `run-integrated.sh` under `.tmp/final-radix-threshold/s3-exact-sort`.
`physical/route.json` contains the isolated samples. The terminal
`physical/comparison.json` and `physical/paired-status.tsv` were recovered
from the successful guest command's captured output. The control report
was also retrieved as `physical/checked-layer.json`. The VM expired
before retrieval of the per-variant source archives or the candidate's
full report.

#### Ordinary depth 8 XPlane and final chunk width on four v5e ranks

The exact-S3 production source ran the ordinary Cube555 ResMLPQ chain
from scramble seed 20261122, K=1,048,576, with 448 parents per rank per
ring and 16 rings per consume window. The depth 8 XPlane covers 37
windows and 586 logical rings on each rank, including final publication.
It shows 426.4–436.9 ms in the owned consumer and 199.3–200.0 ms in the
finalizer. The publication moved 69,095 children, exactly the minimum
required to balance the parent ranks. The profiled layer completed in
0.860 s with host history ready. The cold first call was 344.85 s.
The S1 body and head were active for 114.99–115.00 ms per rank. The
51.7758 TFLOP of useful dense work on the live frontier gives 450.23
TFLOP/s over those active intervals, or 57.14% of the 788 TFLOP/s BF16
peak. The untraced warm full-layer median below gives a separate
63.46 TFLOP/s-equivalent over all search work.

The cold driver logs put 211.26 s in XLA backend compilation for
`call_owned` and 69.42 s for final `local`, both persistent cache misses.
Tracing and lowering add 37.77 and 12.78 s, respectively. On the exact
4,096 restart both cache keys hit. Backend load took 4.97 and 1.33 s,
and the first full layer took 62.39 s. The custom chunk 8,192 hit the
owned executable and compiled its changed finalizer in 67.00 s.
`physical/results/profile/cold-start.json` separates these phases.

The last S4 completion coincided with the last entrance into the following
agreement in 583 of 586 rings. Early-arrival time was 73.68–83.22 ms per
rank over the depth. The last entry to last exit of those same agreements
took 2.59 ms total. These are simultaneous rank-local intervals and must
be interpreted on the device timeline.

Exact alignment by window and ring puts 61.0 ms of 16,384-column native
sorts on the last S4 rank in 173 rings. Its ordered compaction and
bank/histogram writeback account for 23.45 and 19.13 ms respectively.
The observed S4 start spread sums to 2.28 ms and the exit spread to
141.14 ms. These are scope attributions with observed starts. The time
actually saved by a replacement depends on the new kernel and schedule.

The finalizer ran 22 request epochs, including 12 with remote parents,
and 18 response epochs. Summing per-epoch rank maxima gives 6.82 ms in
request wire work, 4.10 ms in response wire work, 9.17 ms in remote-parent
materialization and 10.17 ms in response scatter. Local deferred history
used 31.37–32.07 ms per rank. These scopes can overlap. The final commit
agreement took 0.0038 ms after the last rank arrived. Nonoverlapping
final-work attribution gives 54.0–63.5 ms per rank to the locator and
live-tile selection path. The compaction kernel alone used 14.7–24.2 ms.
At full K at most 8,195 of the 32,768 compaction programs have selected
rows across the four ranks. A dynamic local grid with a zero-initialized
aliased output is a separately staged candidate. It retains the full
selection capacity for a skewed owner and the canonical padding.
It passed five existing final-selection CPU cases, exact preflight
including empty and single-owner output, and four-rank v5e abstract
lowering at K=1,048,576. Its physical latency is pending.

The same allocation also ran two untraced chains through depth 10. Only
the final materialization chunk width changed. Both timed depths 8–10 with
full K input and output and completed host history. The 4,096 control was
0.815938 s median and the 8,192 candidate was 0.820280 s. The complete
ordered frontier and history digests matched at depth 10, and both moved
56,037 children for balance. Keep 4,096. Their first synchronized depths
were 62.39 s with the compiled control cache and 127.96 s with a new final
executable for 8,192. These times include tracing, loading and execution.
The 4,096 control transferred 4 MiB of packed history per saturated
depth. The explicit wait for the already-started history copy took
0.084–0.191 ms at depths 8–10.

The public dense K1 path also used a physical two-chip submesh of this
v5e-4. Two different starts shared one prepared session. Both published
two states per rank and stopped on the next ring. Each returned six exact
three-move CPU replays with a K1 suffix and two cross-rank history links.
The ring pool drained after epochs 0→2→4.

The reproducible runner, complete coverage report, chunk comparison and
K1 receipt are under `.tmp/final-radix-threshold/current-chain-profile`.
The untraced chunk series used the same staged source archive for both
widths. The Kaggle comparison above uses a separate same-allocation pair.
The preserved XPlane in `physical/results/profile` keeps all four XLA
device timelines and the host annotations. The local parser reproduced
the full guest trace's finalizer analysis to floating-point precision.
Google Cloud confirmed that this allocation and its VM were removed.

#### Active final tiles and Kaggle notebook on v5e-4

The ordinary K1M pair changed only the live-tile final compactor. Both
variants published the same ordered frontier and history through depth 11
and moved the minimum 53,694 children for balance. On depths 8–10 with
history host-ready, the medians were 0.811863 s for the control and
0.809626 s for active tiles. XPlane at depth 11 measured a 2.43 ms drop
in the slowest finalizer, from 158.56 to 156.14 ms. Keep the control in
the notebook source snapshot. The participant's separate Kaggle engine
measured 1.654705 s on the same VM, scramble and checkpoint, giving a
2.038× ratio for the published control. Each engine retains its own
selection and history semantics.

The portable notebook is `notebooks/cube555_tpu_beam_q.ipynb`. The
companion input ZIP contains the tested source snapshot and the pinned
Artgor loader. Attach its two archives as Kaggle dataset files. The
notebook can download the public Cube555 model and test inputs or use
them from an attached dataset. The default is row 40, beam 1000, four
local v5e chips, JAX/JAXlib 0.10.2 and libtpu 0.0.42.1.

On the final notebook revision the executed Jupyter kernel selected four
physical devices, loaded the pinned source and model inputs, and began
the search cell. Flex-start expired while that cell was running. The
exact path, replay and fresh-process cache hits for this notebook
remain unverified. The notebook supports a trusted restored cache and
a fresh cache fallback. A cache prepared on Google Cloud still needs
verification on the actual Kaggle TPU runtime. The partial execution
and logs are saved under
`.tmp/final-radix-threshold/active-final-tiles/physical/notebook`.

#### Physical acceptance matrix for the local permutation backend

The public entry is `prepare_permutation_search`. It takes one local mesh
with axis `core`. The table records the physical scope of each receipt.
Read `source_bundle_sha256` and runtime fields from each run where present.

| Physical configuration | Verified behavior | Receipt under `.tmp/` |
| --- | --- | --- |
| 1 v5e, fitted toy scalar model with folded batch normalization | Exact calibrated keys and two byte-exact solutions | `current-acceptance/physical/bn-scalar/search.log` |
| 2 v5e, Hamming with dense K1 | Collect mode published two depths and replayed all six three-move solutions | `current-acceptance/physical/hamming-k1-2rank.log` |
| 2 v5e, explicit K2/K1 | Common stop with remote hit and exact `(3, 2, 1, 0)` replay over 160 storage bytes | `final-radix-threshold/s4-pair-physical/followup/distributed-k2.log` |
| 4 v5e, direct trained Cube555 ResMLPQ | One prepared session solved rows 40 and 36 and verified their ordered parent records | `final-radix-threshold/s3-exact-sort/physical/trained-public.json` |
| 4 v5e, fixed-score Cutoff, K=4,097 | Five rings matched the independent exact A/B, tie, ordered output and history oracle | `multi-ring-row37-physical-v7-bounded-compaction-20261122/collected-output/output/beam_cube555_multi_ring_fixed_key_physical_gate.json` |
| 4 v5e, pressure and retry | Request 2 refused 384 incoming records at capacity 383, retained the existing records in both siblings, and published the bounded retry | `final-radix-threshold/locator-histogram/physical/followup/request2.log` |
| 8 v5e, 96-byte paged Cube555 | Completed a 100M-to-100M depth with exhaustive byte and history verification. A separate 155M-to-155M depth took 375.306 s | `v5e8-scale-20261204/k100m-paged` and `v5e8-scale-20261204/k155m-paged` |
| 8 v5e, 96-byte paged Cube555, K=235M | One 235M-to-235M depth in 614.646 s with exact sampled replay. All eight ranks published 29,375,000 rows | `v5e8-profile-20261212/physical/beam_cube555_scale_physical_gate.json` |

The public four-chip K1M search and the Kaggle comparison used the same
VM, initial scramble and checkpoint. At depths 8–10 both engines accepted
and published 262,144 rows per rank. With frontier and history ready,
their warm medians were 0.8216905 s and 1.6548213 s for **2.013923×**
throughput. The Pallas run matched ordered frontier/history receipts.
Each engine applied its own selection rules. The first synchronized
Pallas depth took 359.621 s including 295.020 s of observed backend
compilation. The two runners and raw reports are under
`.tmp/acceptance-20261212`.

For the same frozen 131,072-row BF16 scorer input, the resident-key
calls delivered 336.30 useful TFLOP/s on four v5e and 17.30 on one RTX
3070 Laptop. These are 42.68% and 40.22% of the respective dense reference
peaks. The implementations differ in readout arithmetic. The scorer
receipt is `.tmp/native-cube555-bf16-witness/saturated131072/normalized-comparison-current.json`.
The complete native CUDA four-rank search remains unmeasured. Its
preflight and runner are under `.tmp/native-cuda-host-timing`.

The 235M run stopped retaining completed S4 diagnostic arrays in normal
paged search and released unused online histograms before final selection.
The same geometry had previously exhausted HBM at the first full selection.
The passing run peaked at 12,786,840,064 allocator bytes on its highest
rank. The first synchronized depth took 528.476 s, including 452.247 s of
observed backend compilation. The full depth reported no compilation.

| 235M wall-clock phase | Seconds |
| --- | ---: |
| S1–S5 through candidate drain | 277.291 |
| Final selection and routing | 9.433 |
| Birth plan | 11.312 |
| Materialization and commit | 315.623 |
| Pending history transfers after frontier synchronization | 0.816 |

These are timings at the existing driver boundaries. Materialization
includes local regeneration, repeated request epochs on balance, response
exchange and commit. The profile did not attribute time or bytes among those
operations. The projected 111-layer time is 65,263 s from one full depth.
The 155M profile projects 40,134 s and the 115M profile projects 31,526 s
over the same horizon. The horizon is a set of known solution witnesses.

On the same eight v5e chips, a separate resident decoder passed exact
150-byte state and zero-tail comparisons on 4,096 rows per rank for all
three formats. Synchronized warm medians were 5.110 ms for 96 bytes,
5.202 ms for 64 bytes, and 5.172 ms for 80 bytes. Dispatch is included.
The compact formats still need measurement inside the scorer's load path
and inside final writing. The receipt is
`.tmp/v5e8-profile-20261212/physical/decoder-ab.json`.

#### Replay only balance requests in the paged final apply

The immutable stage still validates all selected requests. Within each
owner-to-birth interval, retained local births precede the requests
assigned to balance destinations. Apply exchanges only that suffix,
with the same ordered payload and destination ordinals. The two-rank
interpreter check crossed a page boundary and verified all 260 states
and history records. An invalid local-only request still failed the
immutable stage.

| v5e-8, one saturated 235M-to-235M depth per build | Full apply exchange | Balance suffix |
| --- | ---: | ---: |
| Warm full depth (s) | 614.646 | 595.082 |
| Candidate S1–S5 (s) | 277.291 | 276.037 |
| Final materialization and commit (s) | 315.623 | 297.437 |
| Apply request epochs | 1,305 | 1,159 |
| Apply off-rank request bytes with tile padding | 3,288,461,312 | 394,022,912 |
| First synchronized depth (s) | 528.476 | 532.665 |
| Observed backend compilation in the first depth (s) | 452.247 | 447.341 |
| Highest allocator peak across ranks (bytes) | 12,786,840,064 | 12,867,145,728 |

Each build ran once on an eight-chip VM of the same type with the same
checkpoint, scramble and geometry. Both published 29,375,000 entries
per rank. The sampled frontier and history byte replay matched across
builds, and no compile occurred during the saturated depth. Request
epochs and tile-rounded bytes are derived from the exact route counts.
They cover only the apply-side off-rank request payload. The current
one-depth estimate for the 111-layer witness horizon is 63,209 s.

A separate one-chip Pallas writer test retained the open output tile,
applied its permutations once, and wrote the tile once. At 262,181
live rows, the warmed median moved from 0.854495 to 0.434246 s over
three samples per variant. Full arena, locator and page IDs matched.
This operation was tested without the scorer, ICI or full search.
The writer experiment is separate from the production source snapshot.
The commands and both reports are under `.tmp/v5e8-balance-20261212`.

#### Current same-frontier K1M comparison

The paired v5e-4 run used the same VM, BF16 model weights, checkpoint,
puzzle and byte-identical frozen 1,048,576-parent frontier on every
repetition. Each arm started with empty history and ran serially on
the same four TPU devices. The Pallas arm used the public preparation
and ordinary full-depth executor. Both retained 262,144 rows per rank
and completed host backpointer publication. Each engine kept its own
selection rules.

| Warm full depth | Samples (s) | Median (s) |
| --- | --- | ---: |
| Pallas | 0.716424, 0.716228, 0.716265 | 0.716265 |
| Kaggle reference | 1.650675, 1.650228, 1.650641 | 1.650641 |

The measured throughput ratio was **2.3045×**. Pallas's first complete
depth was 347.284 s, including 296.924 s of observed backend compilation.
The Kaggle compile took 84.815 s. Pallas replayed eight sampled history
links exactly and moved 4,565 selected children between ranks, the
minimum for those birth/destination counts. The same-input comparator
passed every condition. The full ordered frontier and history digests
match the previously archived identical-input Pallas result. The commands and reports are under
`.tmp/acceptance-20261212/physical-frozen` and its parent directory.

An isolated scorer run reused the same v5e-4, frozen parents and
checkpoint. Over 12 warmed repetitions, resident BF16 Q output took
0.138011 s (375.16 useful TFLOP/s, 47.61% of the 788 dense reference
peak). Resident production ScoreKey output with numeric status took
0.143729 s (360.23 useful TFLOP/s, 45.71% of peak). Its key export was
outside the timed path. The complete 1,048,576 × 30 key payload and
report are in `physical-frozen/scorer-frozen`. The new four-device
native runner can produce the corresponding rank-major keys and nominal
FP16 peak on the same corpus. It passed local staging checks. Physical
four-GPU scorer and full-depth measurements are still pending.

The wheel smoke exposed a nested Pallas `program_id` in K1 lookup that
the CPU interpreter could not lower. The kernel now resolves the tile
base outside the inner query loop. The rebuilt wheel replayed two
starts through the public K1 API in CPU interpretation. The physical
lookup check used two chips of the same v5e-4 and replayed all six
three-move solutions from each of two distinct starts. Both runs
stopped normally with every pool slot free. The physical receipt is
`physical-frozen/k1-lookup-check.json`.

#### Write each local frontier page once

The existing retirement plan still orders source-page reuse. The
writer holds one open page and a staged source page, and applies the
stored moves once before committing a full or final partial page.
The timed pair changed only the writer module. Both runs published the
same ramp counts, route schedule and 29,375,000 entries per rank.
All recorded frontier and history byte replay samples matched.

| v5e-8, warm 235M-to-235M depth | Prior writer (s) | One write per page (s) |
| --- | ---: | ---: |
| Full depth | 595.082 | 501.272 |
| S1–S5 | 276.037 | 275.056 |
| Final materialization and commit | 297.437 | 203.724 |

The measured full depth was 15.76% shorter. Each build contributes one
full-depth sample on the same TPU type, shape and input. The first
synchronized depth took 540.892 s including 476.729 s of observed
backend compilation. The full depth recorded no compiler events and
peaked at 12,867,124,224 allocator bytes on the highest rank. The
111-layer witness projection is 53,365 s. The command, frozen bundle
and report are under `.tmp/v5e8-page-write-20261212`.

#### S3 peer batching on eight physical v5e ranks

The packed S3 exchange can issue two or four peer offsets together.
Ready and acknowledgement are tracked per offset across waves. The
receive directory preserves the original peer order and the full
Hash128, score and provenance words. The public search leaves the
experiment opt-in through `s3_peer_batch_size`.

On the isolated dense fixture the serial, two-offset and four-offset
medians were 65.14, 48.06 and 35.18 microseconds. The counts and all
live words matched on both dense and uneven fixtures. The ordinary
collector preserved exact acceptance through the last offset and both
bank images and nonfatal controls on an eight-rank rollback witness.

The ordinary 235M-to-235M result was 498.264 s with four offsets and
501.272 s with serial peers. S1–S5 was 272.178 versus 275.056 s and
final materialization and commit was 203.731 versus 203.724 s. These
are single warmed depths on the same TPU type and frozen inputs.
Both produced 29,375,000 entries per rank. Request matrices and
sampled frontier bytes and ancestry matched. No compile event occurred
in the measured saturated depths. The four-offset first synchronized
depth took 539.923 s, including 476.647 s of observed backend compile.
The physical receipts and exact launch are in
`.tmp/v5e8-peer-waves-20261212`.

An isolated production rank-local writer A/B on one v5e chip verified
all 262,181 output rows at comparable capacity for page widths 128,
512, 1,024 and 4,096. Warm medians were 434.171, 433.785, 432.996
and 431.381 ms over three alternating samples each. The 4,096-row
width reduced output page iterations from 2,049 to 65 while raising
compiled temporary storage from 551,424 to 3,163,648 bytes. The local
writer gained 0.64%. Keep the existing page width. A finer trace of
packed permutation, gathers and response application can distinguish
device work within the finalizer. The physical report is
`integrated/writer-page-sizes.json` in the same run directory.
The completed run's TPU VM and queued resource were released and verified
absent at the provider.

#### Apply moves directly to the packed frontier words

The experimental Cube555 move plan records only the changed bit groups for
each action. Contributions are grouped by destination word and combined
exactly, including fields that cross a word boundary. The original 96-byte
frontier format and canonical zero padding are shared with the stock writer.

The physical pair used one v5e chip with JAX and jaxlib 0.10.2. Both
variants applied all 30 Cube555 moves to the identical legal-state corpus
and wrote 262,181 entries with 128-row pages. All child bytes matched the
independent host permutation, and the complete arena, locator and page IDs
matched between variants. Median writer time over three warm samples fell
from 433.327 ms to 194.037 ms, or 2.233×. Both XLA executables reported
551,424 temporary bytes and 26,255,360 aliased bytes. The paired writer
report is `.tmp/v5e1-packed-writer-20261212/results/writer-packed-moves.json`.
The VM and queue were released and confirmed absent.

The ordinary paged finalizer accepts the opt-in `packed_frontier_moves`
through both its local page writer and balance materialization. A shared
two-rank Pallas interpretation fixture confirmed exact frontier bytes and
three-word history across a partial remote append. The original writer
remains the default, with the direct move plan available through the flag.

The eight-chip follow-up kept four S3 peer offsets and the original
response exchange. Only local and remote final move application changed.
It completed the same ordinary 235M-to-235M depth in 416.109 s versus
498.264 s, or 1.197× the throughput. Final materialization and commit
took 118.247 versus 203.731 s. Candidate S1–S5 took 274.374 versus
272.178 s. Each build contributes one saturated warmed depth on the same
TPU type, with phase completion waits and no compilation in those depths.
Both published 29,375,000 rows on each rank and matched request tables,
sampled packed frontier bytes, full sampled ancestry, and free slot states.
The 235M test covers sampled replay. The one-chip writer test compares
the entire output arena on its 262,181-row fixture.

The new first synchronized depth took 534.219 s, including 472.411 s of
observed backend compilation. The highest-rank allocator peak was
12,785,389,056 bytes versus 12,867,124,224 bytes. Repeating the measured
full depth after the observed ramp projects 12.32 hours for 111 depths.
The 11.5 h target needs approximately 388 s per saturated depth under
the same projection. It also needs a host history plan for the 299 GB
logical payload. The complete run and separate measured final response
experiment are in `.tmp/v5e8-packed-writer-20261212`.

On the same eight-chip allocation, an independent row-40 check injected
a common error after the ordinary donated writer completed its 736
depth-2 rows. It recovered all 30 earlier accepted packed states,
their exact history and the solved controls, and freed the slots.
Retry in the same session reproduced all 736 discarded states and
backpointers byte for byte. The resumed search stopped on the fourth
attempt and replayed `f1,-f3,f0,d0` to the 150-byte goal. The fixture
had zero prior accepted hits. See `results/paged-rollback` in the same
run directory.

#### Candidate windows at 235 million on eight v5e chips

The regular paged driver republished 235,000,000 states on eight ranks.
Input, checkpoint, geometry, runtime, rank counts, both request schedules,
sampled frontier bytes and the sampled ancestry match the untraced
packed-move result. The traced depth took 500.228 s. Its candidate phase
included trace collection and took 360.458 s. Materialization and commit
took 118.257 s. Use 416.109 s from the earlier untraced depth for throughput
and projections. The first traced-run depth took 553.893 s including cold
compilation. The two measured windows contain no compilation.

Each native XPlane has exact producer and consumer coverage on all eight
ranks for 256 logical rings. The host interval spanned 1496.786 ms near
the first bank service and 283.528 ms in the middle of admission. In the
first, S4 ran 47 complete bitonic networks at width 524,288, with 91
observed calls per network. Kernel union per sort averaged 69.44 ms.
Only one host window took 1223.336 ms; all other sampled host windows
were near 18 ms. The collective tail after the last rank arrived was
1.699 ms summed over 256 rings. That distinguishes S4 job skew from
the time needed to execute the collective after all arrivals.

The middle sample ran no ordinary S4 sort. Selected producer modules
occupied 168.510 ms and consumer modules 107.005 ms. Measured overlap
was under 0.005 ms. The rank-local packed frontend gather and decode
used 114–124 ms, versus about 29 ms for the scorer body. For example,
TPU2 spent 33.032 ms in S3 owner routing, 31.320 ms collecting exchanged
rows and 10.716 ms in the S3 exchange custom call, which includes
tile handling and waits. Both captures had
ordinary fast rings or wide S4 jobs but did not observe request 2.
The two samples identify where to test changes without estimating
the layer-wide frequency of expensive S4 jobs or pressure handling.

The benchmark observer rides existing scheduler synchronization and
turns the profiler off between samples. The raw XPlanes, terminal
manifest, parser output, probe scope and reproduction commands are in
`.tmp/v5e8-s4-profile-20261212`.

The isolated one-chip S4 comparator benchmark passed every output word,
neutral tail and live count at width 524,288 over four fixtures. The
fixed-width control was about 74.2 ms. Seven comparison planes with
checked fallback took about 64.8 ms on the valid Cube555 field widths
and 74.3 ms when the fixture required a wide parent. The half-width
branch took 51.9–55.3 ms with 131,072 or 262,144 admitted records, but
80.3 ms at 262,145. Executable temporary memory was 516,608 bytes fixed,
612,864 bytes packed, and 39,111,680 bytes adaptive. Each case used
seven warmed samples after full-byte verification. The measured scope is
winner production through the experimental variants.
Prefer evaluating the compact comparator on the routine full-bank path.
A half-width branch requires measured survivor frequency and sufficient
temporaries under the normal scale geometry.

A direct packed-word input extractor compared the 96-byte arena on
CPU with stock gather and decode. It matched every byte and control for
736 archived real row-40 parents with noncontiguous locators, including
partial, empty and invalid rings. It checked all 19 crossings between
words and poisoned the 18 unused bits. The new implementation avoids the
byte-view decoding path but adds indexed extraction from the same
24 words. It gives no TPU speed result yet.

The native source-level gather split changes the next choice. On TPU2 in
the mature sample, 74.807 ms of 114.092 ms belongs to the separate
`gather_fusion.2` at `beam_cube555_frontier_codec.py:148`. It reads a
224-byte table with 614,400 scalar indices in each producer dispatch.
Arena reads take 27.639 ms, locator processing and lookup 10.263 ms,
and shifts/converts approximately 0.017 ms. TPU0 and TPU7 give the same
74.8 ms for the table. The packed-word probe alone retains this lookup,
so changing shift width is not the selected path.

For the identity-labelled published Cube555 graph, the six 24-label
orbits have exactly four offsets repeated with a stride of 25 over the
six faces. Their sorted offset rows are [0,4,20,24], [1,9,15,23],
[2,10,14,22], [3,5,19,21], [6,8,16,18], and [7,11,13,17].
The seventh orbit has one offset 12 per face. Validate the entire 32-entry
row including unused ordinals at prepare time. This permits arithmetic
decode using a whole offset word per position, a per-lane shift-and-mask
and 25 times the face index. Other tables can retain the existing decoder.
This changes neither state bytes nor the model. The observed 4.675 ms
per sampled window would account for about 33.5 s at 7,172 such windows.
The projection is conditional on equal cost across the rest of the
layer and cannot substitute for a physical paired run.

## 2026-12-12: arithmetic decoder accepted on eight v5e chips

The normal Cube555 codec now attaches an arithmetic decode plan only when
host preparation verifies all 32 ordinals of every orbit table, including
invalid-ordinal zero outputs. It removes the indirect label-table read
observed in the preceding native profile. Relabelled graphs and the old
three-argument codec construction retain the table path. The 96-byte wire,
input bytes, trained scorer, integer rounding and search ordering are
unchanged by this patch. Twelve focused codec/frontier/paged-recovery
tests passed before the physical run.

On one physical v5litepod-8 with JAX/jaxlib 0.10.2 and libtpu 0.0.42.1,
the actual 16-by-256 paged gather at per-rank capacity 29375104 matched
all 262144 checked states and controls across contiguous/scattered pages,
partial tail, empty and invalid windows. Sixteen paired warmed samples
per placement, with both orders at every address window, gave medians:

| Paged gather placement | Table | Arithmetic | Ratio |
| --- | ---: | ---: | ---: |
| Contiguous | 8.660694 ms | 3.950890 ms | 2.1921x |
| Scattered | 7.854299 ms | 3.147199 ms | 2.4956x |

The subsequent ordinary seven-depth trained search reached K=235000000
and consumed one complete K-to-K depth. Compared with the archived
packed-writer control, all workload, runtime, geometry, counts, complete
final request schedules, pool controls and one sampled seven-move
frontier/history replay matched. Every rank had 29375000 input/output
states. The full warmed untraced depth had no backend compilation:

| Phase | Prior table decoder | Arithmetic decoder |
| --- | ---: | ---: |
| Complete depth | 416.109454 s | 380.214237 s |
| Candidate S1-S5 | 274.374352 s | 239.346120 s |
| Final selection/routing | 9.433595 s | 9.432964 s |
| Birth placement | 11.336869 s | 11.340883 s |
| Materialization/commit | 118.247495 s | 119.067030 s |
| History wait | 2.544042 s | 0.859430 s |

This is 1.0944x full-depth throughput from one warmed sample per build.
The candidate time saved is 35.028232 seconds, close to the prior
33.5-second leaf-based estimate. The full run checks one history path,
not every one of the 235M rows. Maximum allocator high-water was
12784325632 bytes per rank, versus 12785389056 in the control.

Cold first depth took 536.346687 seconds, including 459.822841 seconds
in 40 matched backend compile events. The ring consumer took 261.633258
seconds; the four large final programs took 190.453909. Setup is separate
at 16.742562 seconds. The existing comparison helper matches per-program
log events with each report instead of attributing all cold time to a
single program.

Repeating that full-depth observation in the 111-depth scenario gives
40588.709 seconds (11 h 16 min 29 s), including the observed cold and ramp.
This is a projection, not 111 executed depths, the maximum supported beam,
or a measured Kaggle runtime. The scenario retains 299049090876 bytes of
host-history payload: ordinary wide history holds uint64 parent plus
uint32 route per accepted state, and old layers remain in RAM. The
Google host reported 405677617152 bytes RAM after the search. Kaggle host
and filesystem capacity for that workload remain unmeasured.

The same allocation then accepted a separate public-entry fixture on two
chips for the declared 256-action/256-label configuration. Two narrow
fixes allow all 256 values of the request move byte and preserve identity
generator padding above source index 255 in dense S2. They retain exact
padding comparisons. Thirty focused final-validation/S2/K1/K2 tests passed.
The physical fixture published `[1,1]`, including action 255 routed to the
other rank, returned zero device errors, and replayed both `[32,255]` and
`[255,32]` to the exact goal. These fixes were isolated from the decoder
timing bundle; the reports do not merge the two source compositions.

Commands, source composition, reports and logs are under
`.tmp/v5e8-arithmetic-decode-20261212/RUN.md`. Both stages were fetched
before deletion. The lifecycle helper exited 0 after deleting
`tpubs-v5e8-orbit-decode-r2-20261212`; provider VM and queue queries each
returned empty lists. The matching resource is no longer allocated.

## 2026-12-12: optional retained-history files and current native GPU admission

The public `PermutationSearchSession.search` and explicit-buffer
`ShardedSearchSession.search` now accept `history_directory`. Each search
gets a unique persistent directory; a generation becomes visible only after
every rank's files are complete. Wide history preserves parent64/route32,
and compact words stay compact until canonical planes are requested.
Checked device exports use bounded chunks. Prior accepted generations are
shared as read-only file mappings instead of accumulating anonymous host
RAM. The default remains RAM. File capacity and synchronous durable-write
latency remain explicit costs; the previous 380.214-second TPU depth used
RAM history and is not a measurement of this new option.

| Changed boundary | Evidence and scope |
| --- | --- |
| Public preparation/session, RAM/disk, independent starts | Existing two-CPU-device group: 15 passed in 172.70 seconds, exact states and replay |
| K1 collect through public disk entry | Added case in the same regression: 1 passed in 45.84 seconds; both roots publish 4 then 7 states, all six three-move solutions replay, slots Free |
| Late disk failure after destructive paged final | Existing paged-publication suite: 1 added case passed in 4.26 seconds; second-rank ENOSPC restores old bytes/history and the same calls retry; device final execution/donation simulated |
| Single-rank periodic S5 | Actual public factory now forwards 64, matching donor runtime default; multi-rank remains twice logical shard count because both A/B banks count |
| Notebook runtime option | `TPUBS_HISTORY_DIRECTORY`, code cells compile locally; existing physically verified source/cache archive deliberately unchanged |

Storage-specific cases also cover high parent bits, bounded tails, compact
history, cross-rank replay and persistence after object destruction. The
new host-storage option has no new physical TPU performance claim. Run
commands and scope are in `.tmp/history-directory-20261212/RUN.md`.

One prepared Spot `a2-highgpu-4g` request in `us-west4-b`, bounded to 2700
seconds with delete termination, was refused at 17:06:27 UTC: the account
is still in Free Trial, where non-TPU GPUs are unavailable. Regional A100
quota was available. Readback at 17:08:46 UTC confirmed VM NOT_FOUND and
zero matching boot disks. No retry, account upgrade or alternate rental
was performed. Native four-GPU S1/full-K1M acceptance remains open; this
attempt created no billable GPU resource. Exact logs are under
`.tmp/native-cuda-host-timing/gcp-a100x4-20261212/`.

The original TPU Builders award email was also read: it confirms the
$1,000 credit, valid for 365 days from November 16, 2026, and explicitly
requires a standard paid billing account before using it. The credit does
not itself change account eligibility. Existing native BF16 scorer-only
and matched TPU/Kaggle receipts retain their original scope; neither is
relabeled as this still-pending native full-layer comparison.

## 2026-12-12: donor-style bounded collection in the public session

Live GitHub main remains `dfa62e9d05f514b45139bca45498f316a7c48c02`.
The public adapter's collect defaults are one extra forward depth after the
first accepted hit and at most 2,000 unique replayed move paths. The TPU public
entry now exposes these as `solution_mode='collect'`, `collect_extra_depths`
and `max_collected_solutions`. Explicit `first`/`collect` use 1,024 raw solved
slots per rank by default, matching donor configuration; legacy callers keep
128. The unique path limit and raw buffer overflow are distinct.

After the candidate drain, the host replays each depth's hits, orders them
by the donor's total length/rank/found depth/parent64/route/Hash128/suffix
priority, and deduplicates complete move tuples across ranks and depths.
Either policy stop occurs before final materialization and returns
`collection_capacity` or `collection_window`. Prior accepted paths remain
available after a later error. A failed final publication discards its staged
new paths. `solution_mode=None` preserves the old `stop_on_found` policy,
including the unbounded-window diagnostic collect callers and timing paths.

The actual public K1 integration passed in 43.40 seconds on CPU: one prepared
session, two starts, four raw hits representing two unique paths at the window
and six raw hits capped to the first three paths in donor order. Both retained
the exact preceding four-state layer, replayed to the goal and freed all pool
slots. Four focused host-loop/failure/overflow cases passed in 5.20 seconds.
Legacy public collect/disk and explicit-buffer reuse passed in 44.22 seconds.
Two factory-bound cases verified explicit-first 1024 versus legacy 128 raw
slots in 1.96 seconds, without inference. The new hardware check is separate
from these CPU observations and is recorded in
`.tmp/public-bounded-collect-20261212/RUN.md`.

That check passed on two selected ranks of a physical v5litepod-4 with
JAX/jaxlib 0.10.2 and libtpu 0.0.42.1. The raw arena was `[2,10,1024]`.
The two-swap start stopped at `collection_window` after raw counts `[3,1]`
and returned exactly `(0,1)` and `(1,0)`. The three-swap start stopped at
`collection_capacity` after raw counts `[2,4]` and returned ordered paths
`(3,1,2)`, `(3,2,1)`, `(2,1,3)`; the last came from the other rank. Both
searches reused the same preparation, replayed to the goal, retained depth 1
with counts `[2,2]`, omitted depth-2 history and freed every pool slot.
The source/report/log are retained in the same run folder under
`replacement/`. The source snapshot predates only the explicit-first raw-slot
default adjustment; the collect configuration and body are unchanged. This
small Hamming fixture does not establish a trained saturated-layer timing
or a separate physical explicit-first 1024 acceptance.

Both short-lived physical allocations were removed after result retrieval.
The original exact queue/node were NOT_FOUND at 17:57:23 UTC; the corrected
replacement queue/node were NOT_FOUND at 18:08:21.263 UTC on 2026-12-12.
The provider readbacks are retained in the run folder's cleanup logs.
No TPU from this acceptance remains allocated.

Paged interruption handling now also retains a lazy
`recover_accepted_depth()` callable on the original interruption after arena
donation. Ctrl+C releases failed private outputs and propagates without
starting a full history replay. Ordinary exceptions retain automatic recovery.
The existing actual host publication/ENOSPC/retry witness, with simulated
device finalization, passed both disk-full and interruption parameters in
4.72 seconds; both restore the exact prior bytes and support retry.

The permanent notebook cache launcher now has `--package-source INPUTS_ZIP`.
It builds current source and the pinned model loader from a checkout without
depending on old `.tmp` tar member lists. The actual CLI packaged 252 files;
their bytes matched the source, the loader was unchanged, and the extracted
public API plus the notebook's actual scorer/task/puzzle imports worked in a
fresh process outside the checkout. The shipped physically verified input ZIP
and executable cache remain unchanged. A new source archive deliberately does
not include an incompatible old cache or claim fresh-process TPU hits.

## 2026-12-12: large numeric beams and named-array capacity discovery

The ordinary producer incorrectly numbered candidate payloads across the
entire depth. A valid public K=16,777,217, 256-move single-rank configuration
fit the named arrays but failed on its final live ring when that uint32 ID
crossed 2^32. CUDA instead uses the current ring lane and restores parent64
independently (`stream3.cu:218–231,321–332` in donor `dfa62e9`).

`make_sharded_search_calls` now enables ring-relative payloads for all ordinary
producer variants: local scorer, indexed external scorer, ordinary external
scorer windows and paged gather. Absolute parent64, move, score and Hash128
are unchanged. Standalone gather and explicit candidate ingest retain their
prior checked ABI. The old multi-ring capture explicitly selects
`ring_relative_payload=False` because its oracle records depth-wide IDs.

Seven focused CPU cases passed in 13.99 seconds. The actual public producer
and two-ring implicit window admitted parent 16,777,216 at K=16,777,217,
retaining moves 0 and 255, score 2 and the correct parent words. Broadcasting
the synthetic source inside the compiled check avoided allocating sixteen
million rows. Real two-slot S2 and S3 retained identical metadata and tied
winners under both numbering modes. The explicit payload-overflow rejection
still failed closed. This is CPU contract coverage, not a physical full
16M-state search or a new throughput observation.

The existing geometry planner also accepts `beam_width='max'` with an explicit
per-rank HBM budget. It inverts the named-array costs for every permitted
shard/bank profile across compact-history and row-DMA layout boundaries;
one global bisection would be incorrect. The ordinary numeric heuristic
then selects the actual geometry at that width. Nine arithmetic/established
numeric cases passed in 3.20 seconds without search-array allocation. An
exact 784,465,920-byte/rank budget gives K=8,388,608; K+1 fails. The 2.5 GiB
DMA case rejects K=16,777,216, accepts its successor and selects K=23,139,328;
that candidate's successor fails too.

This estimate excludes XLA scratch and actual allocator peaks. It is not the
donor's full-step-verified working maximum or an efficiently measured beam.
Public preparation still requires a numeric K and rejects an unverified
`'max'` before constructing calls; its distinguishing case passed in 2.01
seconds. Automatic physical working-capacity selection remains open.
The current-source notebook ZIP was refreshed through the permanent packer;
the shipped frozen source and verified executable cache were left intact.
No cloud resource was allocated for these changes. The native four-GPU
comparison retains the previously verified billing-account blocker.

## 2026-12-12: notebook profile wiring and working-capacity controller

The notebook now passes the existing `s3_peer_batch_size` and
`packed_frontier_moves` options to ordinary public preparation and includes
both in executable-cache compatibility. The historical 235M arithmetic
decoder run used peer batch 4 and packed moves; previously the notebook
could select neither. Absent fields in old cache manifests retain None/False
and nondefault kwargs are omitted for compatibility with the archived API.
Three host tests executed the actual config/cache/search cells in 2.87 s.
They verify both parameters reach preparation, legacy cache defaults stay
valid, changed settings reject the old profile, and packed moves require
the paged arena. These tests do not establish TPU cache hits or a new timing.

The existing scale runner now implements `--beam max` using actual loaded
scorer weights and the smallest discovered/capped TPU allocator limit.
It runs the named estimate and adjacent numeric halves in sequential fresh
processes, freezing source, workload and geometry after discovery. A
verified working width requires a compile-free saturated layer, completed
history, exact sampled replay, Free pool slots and at least 80% throughput
retention against the measured half. There are at most three halvings and
one shared deadline. Only a typed accelerator HBM allocation failure can
trigger OOM fallback; unrelated failure, underfill or a cold-only sample
cannot certify capacity. The report distinguishes the arithmetic estimate
from an actually verified width. Nine focused CPU/CLI cases passed in
4.84 s, including real child-process deadline cleanup. Physical execution
of this controller remains pending; it does not yet raise the measured
235M lower bound or prove the best geometry.

Local native CUDA is unavailable below Python: cuInit returned NO_DEVICE
and Windows marked the installed RTX 3070 disconnected. One distinct
private, free 2xT4 Kaggle scorer-first submission reached a TLS EOF in
SaveKernel without a version response; later status is ERROR and read-only
reconciliation also failed transport. No repeated submission was made.
No native K1M physical result follows, and the four-GPU acceptance remains
open. The new source bundle is separate from the frozen notebook source
and physically verified cache.

## 2026-12-12: ordinary scalar-child scoring

`prepare_permutation_search` now has an explicit static
`score_mode='scalar_children'`. It expands one ring using the validated
session's ordered logical generators, applies a scalar callback with one
output per child, and restores the parent-by-move tile for the unchanged
quantizer and S2. Both `[children]` and `[children,1]` are admitted;
other output shapes reject. The default parent-Q scorer retains its prior
dispatch path. This replaces the need for caller-written child expansion
in the existing physical BN scalar fixture, rather than adding an engine.

Three affected CPU cases passed in 37.39 s. The actual folded-BN model
produced the exact first keys `[6,5,3,15]`, top-2 on both published layers
and both literal replay paths through ordinary public preparation. The
wrong scalar output shape rejected, and the previous 256-move parent-Q
late-ring case still passed. The earlier physical BN result used explicit
buffers; physical acceptance of this new public adapter remains separate.
The immutable working-capacity bundle predates this adapter and cannot
establish its physical behavior.

## 2026-12-12: physical working-capacity pair, eight v5e

The immutable working-capacity bundle passed the ordinary trained Cube555
path at the fixed S64/P256/R16/chunk4096, peer-wave4, packed-96 profile.
The source-composition digest reported by both numeric children is
`e69afb0c7ea356230a96b222186037e74fab897f2f8133ebd0b2a3e7a43c4428`;
the bundle is `2e0a8d8cb784c68de73f6c865ea9512f8759349e61a77de9eda15c3f4a962e2d`.
Runtime is JAX/jaxlib 0.10.2, libtpu 0.0.42.1, torch 2.8.0+cpu.

| Actual global K | Warm K-to-K depth | Parents/s | JAX allocator high-water/rank |
| ---: | ---: | ---: | ---: |
| 236,978,176 | 385.514001 s | 614,707.055 | 12,800,685,568 B |
| 118,489,088 | 318.517721 s | 372,001.556 | 12,660,835,328 B |

Each row is one synchronized depth7, with zero observed backend compilation
in that depth, completed history transfer, exact sampled frontier-state
replay, no solved attempts/overflow, and all 32 pool slots Free. This is
not an exhaustive comparison of all states. Both samples have the same
model, start, precision, source and tuning settings. The large width's
per-parent throughput retains 165.243% of the smaller width, exceeding
this TPU controller's 80% policy. Its first depth took 498.957 s, including
430.927 s backend compilation; the lower width's first depth took
450.851 s, including 385.960 s compilation.

The 111-depth scenario (six observed ramp layers plus 105 copies of the
one measured full layer) projects 41,105.030 s / 11h25m05s for the upper
width and 34,005.077 s / 9h26m45s for the lower. Startup outside the
controller was about 8 s, excluding upload and pre-entry verification.
Retained history payload in that scenario is 301,565,330,748 and
150,847,210,812 B respectively. No 111-depth search was executed, and 111
is a scenario rather than a claimed exact Cube555 diameter. The actual
Kaggle host/runtime remains a separate feasibility boundary.

Reports are in
`.tmp/v5e8-working-max-20261212/replacement-r3/adoption/original/`.
The original two transport-only admissions never started a search; the
successful r3 used a guarded detached worker and survived SSH loss by
reconciling its live PID. An exact local-supervisor handoff preserved
that same VM during the pair. A subsequent archive-copy prerequisite
prevented the planned S127 follow-up and triggered cleanup, even though
the pair and finally recovered archive were successful. There is no S127
runtime or OOM evidence from this allocation. Its queue and TPU were both
NOT_FOUND at 20:04:05.1949311 UTC, after results retrieval.

The planner's automatic S127 candidate is K=470,253,568 at
13,137,946,556 named bytes/rank; this excludes XLA scratch. Thus S64's
236,978,176 is a physically verified working width for that geometry,
not an overall TPU memory ceiling. No larger width or new Kaggle ratio
is established by this pair.

## 2026-12-12: S127 program-load limit and final resource cleanup

The single remaining automatic-layout candidate, K=470,253,568 on eight
v5e ranks with 127 logical shards/rank, did not publish its first layer.
At `grow_frontier`, paged final selection failed while loading
`jit_select_paged_local`: typed XLA `RESOURCE_EXHAUSTED: E0101:
RuntimeProgramAllocationFailure`, requesting `4.01G` at the bottom of
memory with `3.25G` reservable. This is the runtime's program reservation;
it is not a measured attribution to one temporary or a proof that every
intermediate width or layout fails.

The named estimate was 13,137,946,556 B/rank, with actual loaded weights
49,899,580 B and allocator limit 16,909,332,480 B/rank. Allocator high-water
was 16,324,918,272 B on failing rank 0 and 13,418,825,728 B on each other
rank. Setup was 179.157810534 s and the failed child wall time
591.646485335 s. There is no K-to-K timing, accepted history or sampled
replay for this candidate. Bundle, checkpoint, source composition and
runtime match the S64 pair above. The successful 236,978,176 width remains
a measured lower bound, rather than a universal or exact Kaggle maximum.

The complete terminal JSON and bounded run/setup logs were recovered by
the existing direct SSH fallback after SCP archive failures:
`.tmp/v5e8-working-max-20261212/global-only/results/beam_cube555_scale_physical_gate.json`.
The resource owner verified both queue and TPU VM NOT_FOUND at
2026-12-12T20:35:18.2701542+00:00; see `global-only/cleanup.log`.
No repeat or lease extension followed. Admission-to-release was 18m43s,
which bounds this allocation's TPU time at $1.50 before credits even if
that whole interval is charged; this is not an actual billing statement.

The observed libtpu diagnostic also exposed a narrow workflow bug: the
capacity classifier required the literal `HBM`, absent from this E0101
message. Current source now recognizes this specific typed, staged
RESOURCE_EXHAUSTED program-allocation failure. The existing affected
classifier test passed in 1.67 s with the actual message, while preserving
host MemoryError, wrong-stage, untyped and provider-rate-limit exclusions.
The frozen physical receipt remains unchanged. This host-only correction
has no new TPU run and does not alter selection, keys or transport.
The current-source notebook ZIP was regenerated with the permanent packer;
the shipped executable cache is unchanged. Actual Kaggle cache/runtime
compatibility and the native production CUDA comparison remain open.

## 2026-12-12: source-only split before wide paged compaction

The actual S127 failure prompted one lifetime change in the existing
owned paged path. Above the wide resident selection boundary, finalization
now freezes the same sufficient delivery snapshot, waits for completion,
releases owned raw A/B, and invokes the unchanged resident selection in a
second JIT. Frozen record storage is retired before the unchanged routing
call, including on compaction failure. Non-owned callers, compact-span
selection and the physically accepted S64 profile keep the former path.
The accepted frontier is not donated until the later existing apply step.

The closest existing publication fixture exercised the actual two-rank
final factory and driver: `tests/test_beam_paged_publication.py::test_owned_wide_paged_selection_preserves_ties_and_retires_banks_before_routing`.
It passed in 7.83 s after the final cleanup change. Full routing and
selection diagnostics match the old path for cross-sibling duplicate
hashes and cross-rank equal keys; manually specified K, phase counts and
cutoff also match. Failure before the snapshot keeps A/B live; they are
retired before compaction, the private snapshot before routing, and the
previously accepted frontier bytes/history survive both injected failures.

For S127, the logical raw A/B, frozen records and packed output sizes are
3.96875, 1.984375 and 3 GiB respectively. These are array-byte calculations,
not measured XLA temporary or layout costs. The extra program boundary may
add synchronization and could expose a later allocation failure. No physical
memory reduction, S127 acceptance or new throughput is claimed. Current
notebook source was repackaged; the physical source and receipts above are
unchanged. No additional TPU was allocated after the first S127 failure.

## 2026-12-12: physical native CUDA reference, private Kaggle v5

The existing private kernel `trydotatwo/tpubeamsearch-native-t4-k1m-20261204`,
version 5, completed on two distinct full Tesla T4 boards (SM75, 40 SM each).
It used the actual donor LibTorch runtime, one native ResMLPQ ensemble member,
FP16 exported features/body and FP32 readout, with `libtorch_eager` and both
inference/micro sizes fixed at 256. This is a supported measured profile,
not a freshly autotuned T4 throughput ceiling. No paid GPU was allocated.

The corpus, checkpoint, puzzle and 30-move order match the preserved TPU
K1M fixtures. Actual CUDA key bytes (125,829,120 B) were downloaded and
verified against the provider digest; numerical comparison uses the actual
preserved TPU key dump, rather than reconstructed scores.

| Warm endpoint, same logical K=1,048,576 | Two T4, FP16 body | Four v5e, BF16 body |
| --- | ---: | ---: |
| Resident score keys plus numeric status, p50 | 2.857104109 s | 0.1437292065 s |
| Useful dense scorer rate | 18.12178653 TFLOP/s | 360.23179988 TFLOP/s |
| Fraction of nominal dense peak for that operand dtype | 13.9398% of 130 TFLOP/s | 45.7147% of 788 TFLOP/s |
| Complete frozen layer, published frontier and host history ready | 3.50525 s | 0.710621038 s |

S1 has 12 warm samples per board after five warmups, aggregated by maximum
rank duration at each sample index. The complete layer has five warm samples
and exact full counts of 524,288 per CUDA rank on every completed sample.
Both use birth placement plus balancing. The absolute complete-layer ratio
is 4.932657, with different chip counts and operand/head precision; it is
not a same-hardware Kaggle speed ratio or evidence of ordered-result parity.
The paired key-rate ratio is 19.878 absolute / 3.279 after nominal dense-peak
normalization. Useful dense work counts two FLOPs per logical multiply-add;
normalization is not a measurement of hardware instruction counters.
Telemetry recorded temperature and no sampled throttle flags, but no actual
SM clocks. The optional admission-log download is not part of acceptance.

All 31,457,280 candidate keys were compared before Hash128 and dedup:
31,418,956 differ, median absolute integer delta 223, p95 687. Diagnostic
flat top-K overlap is 988,214 / 1,048,576 (94.2434%), with 49 equal ordered
positions; best move agrees for 912,115 parents (86.9861%). Cutoffs are
15,941 on CUDA and 16,000 on TPU, with ties in each. These figures do not
prove final donor tie traversal, winner provenance or solve-rate equality.
BF16 body/late BF16 head versus FP16 body/FP32 head is a known contract
difference; this paired observation does not isolate a causal boundary.

Artifacts:
`.tmp/native-cuda-host-timing/dual-t4/kaggle-scorer-first/paired-key-comparison.json`
and `output/native-t4-output/host-ready.json`, `scorer/scorer_keys.u32le`,
rank logs and GPU telemetry below the same directory. The canonical scorer
metadata projection was recovered from provider stdout, with that provenance
recorded, when its separate CDN copy failed; the actual binary was retrieved.
The scorer comparison closes the earlier native-executor availability gap.
Precision-aligned inference and trained quality remain separate open work.

## 2026-12-12: wide selection advances to routing; owned-buffer routing patch

A second physical S127 trial kept the same K=470,253,568, model, input,
P256/R16, eight v5e ranks and pinned runtime. The freeze/park split passed
snapshot and compaction, then failed loading `jit_prepare_paged_local` in
`prepare_frozen_paged -> route_paged_selection`: libtpu requested 7.38G with
4.72G reservable. No depth was accepted, so there is no new throughput,
working-width or replay result. Rank-zero allocator high-water was
16,324,918,272 B, other ranks 13,210,356,736 B, against 16,909,332,480 B.
The report records setup 334.109 s and search wall 839.703 s.

This is the bundle `cf29020d53ebb1376f2d5f277cc8777c6420e9f8a7a29a40ce12a120a7aecfa8`
in `.tmp/v5e8-working-max-20261212/s127-park-ab/`. Its queue and VM were both
NOT_FOUND at 2026-12-12T21:12:07.3613110Z. The entire admission-to-deletion
interval bounds TPU time at $1.85 before credits, rather than an actual bill.

The next source correction reuses the private six-plane selection through
an explicit Pallas output alias and JAX donation in the owned wide path.
Only four request planes are consumed after bounded chunk gathering; unused
full source/meta results are omitted. Source ordinals, exact birth intervals,
parent64 and the former S64/non-owned path are preserved. The joint-birth
path already supplies placement, so generic peer grouping is not attributed
as the cause of the observed allocation.

The existing four-rank birth-placement fixture and two-rank ordinary paged
publication fixture passed in 23.89 s. They compare full/balance chunks,
requests, ordinals and intervals with the former path, poisoned padding,
common invalid-input failure and prior-publication rollback. CPU compiled
alias bytes equal the private projection. Abstract v5e lowering accepts
S127 `(8,6,134217728)` and records the explicit operand alias. Real HBM
acceptance remains pending; prefix temporaries and physical layout costs
were not measured by this local result. The actual factory exposes
`final_call.owned_paged_routing.lower(*specs).compile().memory_analysis()`
for argument/output/temp/alias accounting on the next physical device.

## 2026-12-12: optional donor precision reference, local controls only

`ArtgorExactConfig(precision="cuda_fp16_reference")` now uses original FP32
checkpoint parameters rounded through FP16, explicit native-body rounding
boundaries and FP32 readout in the existing two-dispatch Artgor API. Default
BF16 behavior is unchanged. This emulates boundaries with FP32 operations;
it is not direct FP16 MXU execution or proof of CUDA reduction equivalence.
Three closest CPU controls passed in 7.47 s, distinguishing embedding,
residual/LN and readout rounding. The readout witness produces key 3073,
versus 3074 after FP16 output rounding and 3072 after BF16 output rounding.
The same checkpoint already differs at 3,162 / 3,600 embedding entries
between FP16 and BF16, before any Dense operation. Physical precision-aligned
TPU keys, runtime and trained quality remain open. The in-flight Kaggle
cache v1 retains its earlier frozen BF16 source ZIP; it was not overwritten.

## 2026-12-12: refreshed donor source boundary

Read-only GitHub comparison now resolves public `main` to
`dfa62e9d05f514b45139bca45498f316a7c48c02`: three commits ahead of
`7a64b79524ec0a81d7fa8c08bf0082639a9a8a40`, with the exact pin as merge base.
The entire tree diff is one Vast remote-status JSON. Dispatcher S1-S5,
scorer, finalization, stop and public API have no tree change in this
comparison. Historical physical pins remain valid for that algorithmic
source. The newer birth-balance native experiment uses separately measured
`3afd74a` plus its overlays; it is not relabeled as public-main code.
[Public comparison](https://github.com/TryDotAtwo/MultiGPUBeamSearch/compare/7a64b79524ec0a81d7fa8c08bf0082639a9a8a40...dfa62e9d05f514b45139bca45498f316a7c48c02).

The existing isolated model scorer entry now accepts
`--scorer-precision cuda_fp16_reference`; four-device paired shapes select
the first four local TPU devices on a larger single-host allocation. Device
IDs, active count, precision policy and actual operand/output dtypes are
recorded. FP32 emulation is not assigned the BF16 nominal dense peak. Both
default/reference CLI forwarding checks passed in 2.24 s; no physical key
agreement is inferred from this wiring. Full-search defaults are unchanged.

## 2026-12-12: owned routing misses by 0.16G; count-mask hypothesis rejected

The next immutable bundle `417315018dbd6cbf88111f1d368063d5721d5b62ac022760887c80a47995e5cc`
ran on the same numeric S127 profile in another bounded Flex-start lease.
`jit_prepare_owned_paged_local` failed before first publication: required
6.88G versus 6.72G reservable. The combined shortfall improved from 2.66G
to about 0.16G, but K=470,253,568 is still not physically accepted. Setup
was 157.704 s, search wall 651.551 s; there is no warm full-layer timing.
The original report is preserved under
`.tmp/v5e8-working-max-20261212/s127-owned-routing/results/`.

The VM was retained within its original lease for direct memory analysis.
One further hypothesis removed two full masked uint32 birth vectors from
the count loop. The closest existing four-rank CPU fixture passed in 7.20 s,
but actual TPU compile-only analysis disproved the expected memory saving:

| Compiler accounting, bytes | Original owned routing | Count-mask variant |
| --- | ---: | ---: |
| Arguments | 3,221,228,032 | 3,221,228,032 |
| Outputs | 3,758,102,528 | 3,758,102,528 |
| Aliased | 3,221,225,472 | 3,221,225,472 |
| Temporaries | 7,920,551,424 | 7,920,551,424 |

No new search was started for that unchanged allocation. The count-mask
edit was reverted byte-for-byte, leaving the previously verified owned-buffer alias.
Compiler accounting and libtpu program-reservation diagnostics are distinct
endpoints; the table must not be relabeled as runtime peak HBM. The next
check is the actual buffer assignment of this program, on the same held VM,
with no large input allocation or lease extension. JSONs and logs live in
`s127-owned-routing/routing-analysis/`.

## 2026-12-12: physical precision reference on the paired native corpus

The existing scorer-only entry completed on the first four local v5e ranks
of the held eight-chip allocation. It used the unchanged 1,048,576-parent
padded corpus, checkpoint and actual native LibTorch CUDA key payload. The
optional `cuda_fp16_reference` mode is FP32-wide emulation of FP16 body
boundaries and FP32 readout, not direct FP16 MXU execution.

| Pre-Hash128 diagnostic | Production BF16 | FP16-boundary reference |
| --- | ---: | ---: |
| Flat top-K overlap with CUDA, K=1,048,576 | 988,214 (94.2434%) | 1,044,866 (99.6462%) |
| Absolute integer-key delta, p50 / p95 / p99 | 223 / 687 / 948 | 10 / 31 / 44 |
| Best move agreement | 86.9861% | 98.6939% |
| Differing keys out of 31,457,280 | 31,418,956 | 30,580,196 |
| Warm keys ready, p50 | 0.143729 s | 0.573523 s |

Reference mode has twelve warm key samples, range 0.573505-0.573617 s,
raw-Q p50 0.568186 s, first raw Q 11.752847 s and first key call after scorer
warmup 0.711734 s. Its useful dense rate is about 90.28 TFLOP/s; no BF16
nominal peak ratio is assigned to FP32 emulation. Reference cutoff is 15,942
versus CUDA 15,941. The numerical policy explains much of the observed
ranking difference, but exact keys still disagree and no native post-dedup
ordered frontier or solve-rate equality follows from these flat metrics.
The ordinary BF16 speed profile is unchanged. This check is component-level
inference, not a new complete-search timing.

Report and logs:
`.tmp/v5e8-working-max-20261212/s127-owned-routing/scorer-precision-results/`.
Raw reference keys were emitted for direct comparison and retrieval. The
new scorer-only benchmark ran as a staged file with the frozen production
modules; the original failed S127 report/archive were not overwritten.

Reference cold logs attribute XLA compilation separately: `prefix_local`
11.0473845 s, `head_local` 0.3325176 s, key quantizer `local` 0.6589653 s.
These are actual reference-mode compilation intervals, distinct from the
first synchronized calls above and from the much larger cold full-search
finalization compilation. They do not retroactively attribute the historical
682-747 s complete first search step to neural inference.

## 2026-12-12: actual singleton-carrier allocation improvement

The direct route read removed the identified metadata slice and relayout,
but the total arena stayed unchanged because the peak moved to the Pallas
request operation. It was retained as a narrower value-equivalent source
read; no end-to-end search was run for that result alone.

The next change keeps the private aliased request carrier `(6,1,N)` with
`(6,1,128)` tiles, squeezing only at the existing two-dimensional wire ABI.
This preserves the external rank-sharded layout and avoids the former
request-output copy. The closest four-rank exact/invalid fixture passed in
10.07 s. Actual eight-v5e compile-only accounting then changed:

| Accounting, bytes | Former owned routing | Singleton carrier |
| --- | ---: | ---: |
| Preallocated temporary arena | 7,382,827,520 | 6,980,174,336 |
| Total compiler temporary bytes | 7,920,551,424 | 7,517,860,864 |
| Planned peak | 11,140,106,240 | 10,737,490,432 |

The arena fell by 384 MiB, from 6.88 to 6.50 GiB, below the prior observed
6.72 GiB reservable. Input/output/alias accounting is unchanged. Actual HLO
places the request output in the donated input with compatible singleton
tiling; a separate 4 GiB route-reduction relayout remains. Neither a full
4 GiB saving nor a new accepted beam follows from this compiler result.
Dumps are preserved under `s127-owned-routing/routing-singleton-carrier/`.

One ordinary numeric retry was therefore started on the same VM/cache,
`singleton-carrier-retry`, K=470,253,568 and unchanged input/geometry. It
requests one full warm layer, at most 1800 s with hard cutoff 22:29:16 UTC.
The previous reports remain unchanged. No extra resource or profile series
was started. The standing UI goal was then cleared; no further automatic
series is planned beyond this already-running bounded job and preservation
of current artifacts, followed by release of the original held VM.

## 2026-12-12: singleton retry publishes depth 1, then downstream HBM failure

The already-running retry terminated after the standing goal was cleared;
no further patch or search was started. It passed the former routing failure
and published all 30 children at depth 1 with host history ready. That step
was 138.9097 s including cold/cache-mixed execution, with setup 25.675 s.
It is not a full-beam or compile-free timing.

At depth 2, input count 30, the next failure was E0100 at
`beam_depth_driver.py:622 -> final_call.stage_paged(...)`: one 224.23 MiB
allocation exceeded 216.96 MiB free on partition 1. This is the immutable
preflight/schedule/history stage before `apply_paged` commits, distinct from
the fixed E0101 routing-program reservation. The requested size matches
235,126,784 B, one uint32 vector of rank capacity 58,781,696; several stage
vectors have that size, so the existing trace does not identify a leaf.
Teardown separately aborted while waiting for one pending executable;
guest shell exit was 134 and its shared worker lock was verified free.

Allocator high-water was 16,590,388,736 B on rank 0 and 13,696,764,416 B on
other ranks. Saturated K=470,253,568, warm full-layer speed and terminal
sampled replay remain unverified. The earlier S64 K=236,978,176 physical
result remains an observed lower bound, rather than a universal hardware
maximum. The new source is an improved partial integration, not a fully
accepted large-beam build.

Terminal JSON/log/worker and exact two source overlays are preserved in
`.tmp/v5e8-working-max-20261212/s127-owned-routing/singleton-carrier-retry/`.
Raw reference-key retrieval may resume now that timed work has drained.
The current lease will be released after result preservation; no new
optimization series is planned after the cleared goal.

## 2026-12-12: closure after the cleared goal

All current GCP diagnostic/search processes drained and the full reference
key artifact was retrieved: 125,829,120 B, verified SHA256
`1e05059ad8d0aa1b4e7f9375b0577f0268fd8f459820d797ae582330806356e3`.
Root released the held allocation. The existing supervisor confirmed both
the queue and TPU VM NOT_FOUND at 2026-12-12T22:16:58.4155651Z. Its log is
`s127-owned-routing/cleanup.log`. Admission-to-deletion bounds this lease's
TPU time at $3.97 before credits; actual billing was not queried. No new
cloud resource or optimization series followed the cleared goal.

Private Kaggle notebook v1 remained QUEUED without runtime output. Its
watcher was stopped. Cancellation could not be completed with the installed
supported SDK: CancelKernelSession requires an exact session ID, whereas
metadata/status/output and the pending live-log lookup expose no such ID.
Kernel ID 151667036 was not substituted; neither a replacement version nor
DeleteKernel was issued. An independent SDK schema inspection agreed. The
pending session must not be reported as stopped; exact Kaggle cache hits,
replay, host storage and actual runtime compatibility remain unverified.
The prepared source notebook/input ZIP and queue metadata are preserved in
`.tmp/kaggle-tpu-cache-20261212/`. A Stop from the Kaggle session UI or a
supported exact session-ID source is needed for confirmed cancellation;
computer use remains prohibited.


## 2026-12-13: local strict cache-replay guard

Decision: keep notebook cache compatibility and exact harness replay as two
scopes. A seeded key that misses and later hits must fail strict acceptance;
subtracting hits from misses erased this failure. The standalone notebook
will distinguish seeded misses, new unseeded compilation and unused seed
entries. The unchanged replay workload in the existing harness must still hit
every prewarm-used key. This preserves optional unused branches without
weakening exact replay coverage. CPU tests exercise the real notebook result
cell and existing harness consumer; no TPU/provider work is authorized here.

The earlier cache-artifact search covered the two checkout roots, not the
visualization delivery directory. The old 415,395,660-byte archive exists in
`C:/Users/Иван Литвак/.codex/visualizations/2026/11/06/01a1b003-4159-7b41-b68c-bc0218ac4e1d/TPUBeamSearch-Kaggle`.
Its 609c22d2 cache, e728 source and S32 profile remain frozen and separate from
the new 00d59 source/S64 package. They are not lost and are not rewritten.

The local change is implemented in the permanent cache launcher and current
notebook. Strict mode rejects every miss of a used seed key even after a later
hit. New unseeded used-program compilation is reported separately and also
fails strict mode; permissive fallback retains both diagnostics without failure.
Unused seed entries no longer force unrelated branches to execute. The harness
independently requires the complete prewarm-used key set and cannot promote a
cache receipt after a seeded miss followed by a hit.

The two affected nodeids in `tests/test_cube555_tpu_notebook.py` passed all nine
cases: `test_notebook_result_guard_preserves_misses_and_unused_seed_scope`
(five) and `test_cache_harness_requires_exact_seed_replay` (four). The latter
calls the existing `build_and_verify`, archive writer and receipt boundary with
CPU report fixtures. The miss-then-hit input has only its required seed, so the
old guard would accept it; unused branches have their own distinct case.
Invocation used `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` to avoid unrelated globally
installed Zarr/CuPy plugin discovery. All checks were local CPU work. Frozen
source/input/cache bundles and prepared private-v1 source were left unchanged;
no provider lookup, cancellation retry, version or cloud execution was issued.

## 2026-12-13: owned four-word selection and real stage CPU acceptance

The full-port goal is active again by Ivan's explicit instruction; cloud
execution remains paused. This source iteration is local only. It narrows the
private projected owned final selection to `[parent_lo,parent_hi,route,ordinal]`.
Under the existing signed32 K contract, ordinal `0xffffffff` is padding and
`0xfffffffe` is a live unrepresentable ordinal. The latter fails common
validation before any request can be sent. The six-word and full eleven-word
callers remain available; the history/store/replay ABI has not changed.

The live-tile compactor writes the fourth word directly. Owned request routing
aliases the same plane count through the existing singleton Pallas carrier,
then exposes the unchanged four-word wire view. At the observed S127 width
N=2^27, this removes two retained logical planes, 1,073,741,824 B per rank
(3 GiB to 2 GiB selection/request storage). Actual HBM layout, compiler
reservation and runtime fit are unmeasured for this source revision.

The existing four-CPU-rank birth fixture compared four/six-word outputs,
request ordinals, complete and balance chunk wire, padding and mesh-common
failure for invalid high/K/PAD-colliding live ordinals. It passed. The existing
two-rank split-selection fixture then executed real `stage_paged` using the
threaded TPU interpreter, checked local counts `[2,1]`, zero outgoing/error,
exact parent/route history, and preserved the old publication after the injected
post-stage exception. Both closest fixtures passed together before the real
stage extension (2 in 23.47 s); the extended stage fixture passed in 11.18 s.
Boolean HLO interpretation lacks remote semaphore signalling, so it was not
used to claim execution of this boundary.

The existing `.tmp/v5e8-working-max-20261212/routing_memory_analysis.py` now
also accepts `--program stage --planes 4 --shape-only`. A fresh process with
eight CPU devices traced the actual S127 adapter and stage with abstract arrays
only: no giant frontier allocation, executable compilation or invocation.
Named stage outputs include both `schedule.lane_moves` and `schedule.locator`,
each 235,126,784 B per rank, plus three-plane history and page controls.
Their total logical output is 1,182,981,650 B per rank. This confirms why the
old 224.23 MiB failed allocation cannot be attributed to one leaf from size
alone. The optional TPU compile-only mode can inspect the same real stage's
memory analysis/buffer assignment during a future authorized run; it has not
been executed in this iteration. No new capacity or performance result follows.

## 2026-12-13: bounded history queries in paged rollback

Local continuation adds `RankHistoryStore.read_many(rank, layer, indices)`:
owned NumPy uint64 parents and uint32 routes, input order/repeats preserved,
empty 1-D requests supported. Rank/layer and signed/unsigned index bounds
are checked before narrowing or touching storage. Compact words are gathered
before decoding; file-backed reads do not create an expanded `.wide` layer.
Canonical memory and wide file-backed layers retain parent64, including values
above 2^63. No stored file or device history ABI changed.

Paged rollback now uses these per-rank queries for each bounded recovery batch
instead of iterating all canonical rank/depth arrays in advance. It still
waits for accepted history transfers before consuming readable old arena
leaves. This avoids eagerly expanding compact layers but does not reduce
existing wide paged D2H or establish lower TPU peak memory.

The owner ran the two nearest history suites: 24 passed in 2.26 s, including
full-resolve prohibition, exact selected compact decode, parent64, duplicate
queries and independent writable return arrays. Root ran the existing two-rank
recovery and late disk-failure/retry nodeids: 6 passed in 3.73 s. Four recovery
variants cover wide/compact and RAM/disk with one-row batches, prohibit eager
layer iteration, preserve exact six cross-rank queries and replayed child bytes,
and leave compact disk without `.wide`. ENOSPC still recovers automatically;
interruption still defers recovery to the caller, followed by a successful
same-session retry. All runs were local CPU work; cloud execution is paused.

## 2026-12-13: timing projection uses ordinary measured prefix

The scale runner now shares the same ordinary-publication and warm-full-layer
predicate between timing summaries and capacity acceptance. Both profile types,
failed publications, repeated/regressed depth attempts and output-only
saturation are excluded from warm timing. The measured ordinary prefix stops
at a gap/interruption and preserves its real elapsed times, including cold
compilation on a saturated depth. Only missing future depths use a measured
compile-free, untraced K-to-K median. Setup is included once; compilation
already in a measured layer is not added again or replaced by that median.

The report keeps the existing call signature and timing fields, adds explicit
measured prefix/sample depths and projection status, and returns null for an
unmeasured future suffix without a warm baseline. The existing capacity
consumer requires no new field. Historical JSONs are unchanged. This corrects
future estimates; it does not produce a new physical timing or a Kaggle limit.

One CPU report fixture passed in 4.68 s. Hand-derived inputs give setup 7 s +
measured prefix 140 s (including the 100 s cold saturated layer) + three
missing layers at median 5 s = 162 s. A fully measured depth-4 target remains
141 s; with no warm sample, a missing depth has unavailable timing. The fixture
also distinguishes both profile modes, an output-full/input-underfull layer
and retry. Together with the store and actual paged rollback cases in the
preceding entry, this local iteration passed 31 CPU cases. No provider work
or new immutable deployment/cache artifact was issued.

## 2026-12-13: checked five-byte disk history and cloud resumption

The existing file-backed RankHistoryStore now accepts an exact five-byte
Cube555 record when checked publication supplies previous-rank counts and a
move bound: parent26/move5 in little-endian uint32, source3/owner3 in one byte.
Every live record is checked against the actual source-parent bound before
narrowing. Unsupported bounds retain wide12, existing compact uint32 retains
priority, and RAM/device history plus paged D2H remain unchanged. Sparse reads
and rollback decode only requested records; explicit wide iteration can still
create a separately accounted compatibility sidecar.

The ordinary and paged publishers forward their existing count/move bounds.
Scale --history-directory reaches the same per-search store, including numeric
capacity children. Reports separate transport12, retained5, RAM/file scopes and
actual accepted-store file lengths after readiness. Four nearest runner cases
passed; a real two-row store totals 10 bytes, or 34 after an explicit 24-byte
wide sidecar, while excluding neighboring files. The same 16-record projection
is 80 bytes on disk versus 192 in RAM; transport remains 12 bytes per record.

Owner history/publication suites passed 26 cases in 2.32 s. Seven root-run
public-search, paged recovery and late disk-failure/retry cases passed in
26.59 s. Public session search/replay works for two distinct starts; forcing
wide device history exercises actual five-byte files (20/35 bytes) rather
than only the codec. Cross-rank bounded recovery restores exact bytes and
keeps disk compact; ENOSPC and interruption retain the existing recovery and
retry policy. These CPU results establish storage/integration behavior, not
TPU memory savings or throughput.

Ivan explicitly reauthorized cloud runs. A provider list found no READY TPU,
only one preserved TERMINATED v5e4 and old SUSPENDED queues. One bounded
4500-second Flex-start v5e8 admission was submitted for the unchanged
S127/K470253568/P256/16/peer4/chunk4096 geometry with the four-plane carrier,
file-backed history and compile logs. No new scorer, S3 or tie policy is
included. Physical stage_paged acceptance and one warm K-to-K remain pending.
The frozen bundle and supervisor are under
.tmp/v5e8-working-max-20261213/s127-compact4-disk5/.

## 2026-12-13: S127 capacity passes; startup initializer is separately fixed

The frozen combined four-plane carrier/file-history source completed ordinary
Cube555 search on eight physical v5e ranks. K470253568 -> K470253568 at depth8
took1179.404212817s, with no backend compilation, ready history, all32 pool slots
Free and exact sampled byte replay through eight history links. The sample is
one rank0 midpoint path; it is not an exhaustive audit of470M records or a
returned solution. The process exited0. The previously failing depth2
stage_paged boundary is passed; the run published30/736/17790/428613/10310404/
247818360/470253568/470253568 across eight depths. The private source carrier
and file-backed history were tested together; their separate contributions
to the full search peak or time were not isolated.

Configuration: S127, B524288, P256,16 rings/window, peer batch4, chunk4096,
packed moves, one96B/state frontier. Every full rank holds58781696 states.
Largest reported allocator high-water16589816320B (rank0); other ranks
13696261632B. This is allocator high-water, not a phase-specific live-range or
physical traffic measurement. Cold setup451.1294595s included the old global
initializer OOM and sequential host-upload fallback; first depth560.044756361s
included470.677542925s of backend compilation. Full-search process wall was
3223.066943893s. Do not compare these cold totals with a warmed layer.

File history retained5995415345B in64 files for1199083069 accepted records,
exactly5B each; paged device/wire history remains12B. Existing projection
preserves setup and eight observed ordinary depths, then extrapolates103
missing full depths from this one untraced K-to-K sample. For111 depths it
reports124699.378805223s (34.6387h) and248176002865B retained history payload.
This profile fails the11.5h time target, even though its capacity is now a
verified lower bound. It is not the absolute hardware/Kaggle maximum. A host
stack late in grow-depth7 pointed at waiting for apply_paged; no whole-layer
phase attribution or device trace was collected from that snapshot. The full
depth8 sample had no profiler active.

Source and primary receipt: .tmp/v5e8-working-max-20261213/s127-compact4-disk5/
bundle.tar.gz and results/beam_cube555_scale_physical_gate.json. The run uses
the fixed model/input from prior scale receipts; the bundle hash is already
recorded once at transfer in create.log. Original reports/cache are unchanged.

The observed cold fallback motivated a separate startup-only change in the
current source: make_initial_paged_depth uses a Pallas zero+root writer for
TPU arena output, with fixed small tiles, no arena input or whole-arena scatter.
CPU/GPU reference, locator/page IDs, validation and genuine resource-exhausted
fallback remain. Three Pallas-interpret equivalence cases plus the existing
public nonzero-root/fallback/recovery case passed4/4 in4.62s.

On the same now-idle v5e8, a distinct source copy called the actual public
initializer once at58781696/rank, root_rank7, page128. It completed in
0.747720959s including0.527149439s backend compilation, no warning/fallback.
Imports2.167422102s and device discovery6.743000095s are separate. All ranks'
allocator peak5880274432B. First/middle/last sampled packed tiles, root bytes,
locator and page IDs matched the host reference on all eight ranks; D2H
sample16608B. It exited0. This verifies the changed startup boundary, not a
second full search or a speed ratio against451s of broader setup. Artifacts:
.tmp/v5e8-working-max-20261213/tiled-initializer/report.json, run.log and
source-inputs.zip (exact current source). Original running bundle stayed intact.

No new large search was started. Saved results before releasing this lease.
Read-only follow-up: S64/B1048576 could avoid the S127 directory slow path,
but remains a new, unverified geometry. Shared bank guards currently capB at
524288; B1M reaches2GiB bank/frozen arrays and a2M-record fallback sort, despite
fixed VMEM tile sizes. Compiler allocation/runtime must precede any claim of
support or speed. The old private Kaggle notebook remainsQUEUED, no new
version or session was launched.

## 2026-12-13: S64/B1M ordinary full-depth acceptance

The subsequent S64/B1048576 run is now locally recovered at
`.tmp/v5e8-working-max-20261213/s64-bank1m-profile/results/beam_cube555_scale_physical_gate.json`.
It supersedes the preceding *unverified geometry* statement for this exact
profile. The original receipt remains unchanged. Eight physical v5e ranks,
K470253568, P256, sixteen rings/window, peer batch4, chunk4096, packed moves,
one96-byte frontier and five-byte file history completed nine published depths.
The requested beam has58781696 records per rank. Depth8 and depth9 both have
that full input and output, history ready and no backend compilation. Depth8
was diagnostic at1045.483526147s; depth9 was ordinary at1027.244943153s.
All32 pool slots are Free. One rank0 midpoint record has exact150-byte replay
through all nine accepted history links. This is sampled frontier correctness,
not an exhaustive470M-record comparison or a solution to the scrambled task.

The diagnostic phase boundaries preserve the ordinary split finalizer and add
no waits. Their host wall times include dependent asynchronous work:

| Existing completion boundary | Seconds |
| --- | ---: |
| Candidate S1-S5 and drain | 736.320522396 |
| Freeze and retire A/B | 19.957291662 |
| Compact and route dispatch | 3.966013668 |
| Birth stage and routed-input readiness | 23.747236856 |
| Apply, materialize and readiness | 236.541601366 |
| Synchronous history publication | 24.252632064 |
| Residual history wait | 0.000015669 |

These are not individual kernel timings. The raw XPlane was212080743B on the
guest, but disk-full interrupted retrieval. Its sole preserved66404352B prefix
ends inside the first `/host:metadata` plane, whose payload alone is141761003B.
It provides no complete device planes. The report's sixteen sampled windows
(256 logical rings plus a leading prefetched window) establish host capture
scope, not eight-rank device coverage. Do not infer S4/ICI dominance from that
partial file. A compact guest-side device summary must survive before a future
raw transfer can be treated as performance evidence.

Maximum reported allocator high-water is16673082368B on rank0 and
13755308032B on each other rank, against16909332480B per-rank allocator limits.
This is not phase-specific liveness or a hardware traffic counter. Retained
history is8346683185B across72 files, exactly five bytes per accepted record;
the paged history transport remains twelve bytes. Setup13.413829343s,
first search depth525.715510s and observed backend compilation440.061756s
remain separate from the warm full-depth sample.

The report's111-depth extrapolation is108347.999032s (about30.10h), using the
seven ordinary measured growth depths and depth9 as the compile-free full-layer
sample, excluding profiled depth8. This does not meet11.5h, nor establish an
absolute memory maximum or actual Kaggle execution. The recorded S64 warm time
is12.9% below the earlier S1271179.404213s sample; geometry, source and accepted
depth differ, so this is not isolated proof of a bank-size effect. The physical
working-capacity lower bound is now470253568 under both tested profiles.

## 2026-12-13 — S64/B1M compact comparator and sharded reset

The ordinary Cube555 run on eight physical v5e ranks passed at K=470,253,568
(58,781,696 states per rank). It used 64 shards, bank capacity 1,048,576,
256 parents per rank and ring, 16 rings per window, four-peer batches,
4096-record final chunks and packed moves. The baseline above used the same
geometry, model, input and runtime versions. The measured build combines
the compact seven-word comparator for eligible wide single-bank S4 sorts
with the rank-sharded bank reset.

| Reported measurement | S64 baseline | Updated S64 |
| --- | ---: | ---: |
| Untraced depth 9, full input to ready history (s) | 1027.244943153 | 811.893849246 |
| Profiled depth 8, full input to ready history (s) | 1045.483526147 | 890.761610237 |
| Depth 8 candidate S1–S5 and drain (s) | 736.320522396 | 582.156987364 |
| Depth 8 materialize and ready (s) | 236.541601366 | 236.562030319 |
| Maximum reported allocator high-water (bytes) | 16,673,082,368 | 14,638,451,200 |

Depths 8 and 9 both published the full beam with ready file-backed history
and no backend compilation events. The ordinary depth 9 wall time fell by
20.96% (1.265× speedup). All 32 pool slots ended Free. A sampled midpoint
state replayed byte-for-byte through nine accepted history links. Its state
SHA and complete sampled route chain matched the baseline. This verifies
one history chain against its published frontier state.

The depth 8 device summary verifies 16 of 14,351 candidate windows on each
of eight ranks, about 0.11% of the windows. The saved operation metadata
identifies collector and ICI exchange work in the sample. No S4 sort, merge
or writeback was identifiable there. The timings establish the combined
build's full-layer improvement. Per-change attribution and the share
of the layer spent in S4 remain open.

Setup took 12.952492591 s before the first depth. The first depth took
520.957131431 s, with 423.081243753 s summed across its backend compilation
events. These durations are separate from the warm depth 9 measurement.
The 111-depth scenario projects 85,808.445 s (23.84 h), using the untraced
measurements, and 248,176,002,865 bytes of retained history payload.
The completed run retained 8,346,683,185 bytes across 72 history files.

The frozen execution bundle is
`030e3eb158e262cc5ace6eb5cc2dad643faee3514be272d276847b6619468cab`.
The later WIP source checkpoint `18a02f24fb9e447810eeafc51cc62e4d3f7b10db`
also includes host parser and notebook changes made after that freeze.
The terminal report and detailed device summary are under
`.tmp/v5e8-working-max-20261213/s64-compact-wide-profile/retry-1/results/`.
SSH/SCP transport failed to retrieve the raw trace and complete new
compilation cache. The partial cache transfer is retained as
`cache.tar.partial`. The existing K100M GCP cache with 77 verified hits
remains available under its original source and runtime scope.

### 2026-12-13 — early S4 wave captured at K470,253,568

The ordinary 8-v5e run `s64-s4-window472-r2` completed depth 8 with
470,253,568 input and output states, ready file-backed history and all 32
pool slots Free. The sampled eight-link CPU replay exactly matched its
150 logical state bytes. This is a sampled frontier replay, not a goal hit
or a full-width ordered audit.

| Measured boundary | Seconds |
| --- | ---: |
| Diagnostic full depth 8 | 897.445714403 |
| Candidate S1–S5 | 589.092208426 |
| Materialize and ready | 236.329173299 |
| Publish history | 24.334303371 |
| First depth, including compilation | 530.181562725 |
| Backend compilation events in first depth | 433.319006205 |

The diagnostic depth has no backend compilation events, but is excluded
from untraced projections. Keep 811.893849246 s from the earlier matching
ordinary build as the clean baseline. The maximum measured allocator
high-water was 14,638,451,200 bytes per rank, not an HBM traffic counter.

The native profile covers windows [472,488), with one leading window and
all sixteen consumer windows on every rank. Each rank executed 64 ordinary
S4 networks with seven comparison planes and width 1,048,576. The 6,720
bitonic events equal 64 networks of 105 calls; their clipped interval
union is about 8.345 s, against 20.435 s of consumer module union. Confirmed
collector and ICI operation unions are about 0.0458 s and 0.0066 s.
The 1,024 pmax events match four base decisions per ring. Their 11.234 s
summed duration includes waits and must not be added as independent
network work. These are first-wave measurements, not full-depth shares.

The first dirty trigger is 918,528 records, so a half-width sort cannot
hold this first wave and there is no clean prefix to merge yet. An opt-in
512-column tile now forwards through the ordinary packed-seven-plane
selector while retaining the same comparison and winner rules. The
existing CPU interpret test with 1,024 records matches the complete NumPy
order across both local and external exchanges. Default remains 128;
physical lowering and speed for tile 512 are still pending. Full-parent
fallback, final selection, request 2 and winner-prefix tiles are unchanged.

The immutable run source is `bee9bc29b0e244976836b55a22d7fdf0de080c526cad7cdfdbcfd6f2e2161e62`.
The later opt-in tile change was not part of this run. Terminal JSON and
native summary are saved under
`.tmp/v5e8-working-max-20261213/s64-s4-window472-r2/`.
Unlike the earlier failed SCP delivery, this run's source-side exporter
successfully preserved its 226,071,737-byte native XPlane, 35 trusted cache
entries (423,165,320 bytes) and terminal outputs in a 649,369,600-byte private
GCS archive at
`gs://tpubeam-suite-464602775770-ecd8fac3/tpubeamsearch/s4-window472-20261213/artifact-export-50f7kvlo/scale-artifacts.tar`.
GCS metadata and the pre-export terminal report were read back. This cache
snapshot alone does not establish fresh-process hits or Kaggle portability.

### 2026-12-13 — ordinary notebook fresh-process cache verification

The unchanged ordinary notebook and cache harness were run after the above
numeric worker exited, on the same 8-v5e VM. Source remained exact
`bee9bc29b0e244976836b55a22d7fdf0de080c526cad7cdfdbcfd6f2e2161e62`.
The ordinary stop-on-found path returned `f1,-f3,f0,d0` for row 40; both
processes replayed the path exactly to the goal. The last published layer
contains 17,790 states. K470,253,568 is the static capacity profile here,
not the number of input or published states in this short search.

| Notebook phase | Search seconds | Whole process seconds |
| --- | ---: | ---: |
| First process using existing main cache | 554.337406765 | 572.960628082 |
| Fresh process from exported seed | 134.536779086 | 154.854854913 |

The first process had 14 seed hits and 84 misses. Fresh replay had 98/98
required hits, zero misses and no unseeded used compilation. Thus this
closes fresh-process loading for the ordinary notebook's own workload,
not universal reuse of every program used by a future full-width search.
The ordinary `stop_on_found=True` is preserved; scale uses False.

The matching 421,663,197-byte cache and small reports were exported to the
private GCS run prefix `postjob-notebook-18944/`. The report archive was
read back and extracted locally under
`.tmp/v5e8-working-max-20261213/s64-s4-window472-r2/postjob-notebook-18944-reports/`.
Its cache-verification JSON records source, loader, checkpoint, graph,
JAX/jaxlib 0.10.2, libtpu 0.0.42.1, flags and physical topology.
The prepared delivery is separate from the original verified K100M/77-hit
kit. Actual Kaggle-runtime compatibility and the maximum time-feasible
beam remain unverified. In particular, the current K470M clean full-depth
baseline projects 23.84 h for the documented 111-depth scenario, so this
maximum-width cache is not an 11.5-hour recommendation.

Optional ordinary-S4 changes are disabled pending native measurements:
T512 instead of T128, and direct reconstruction from six sorted words
instead of seven. The latter preserves admitted-mask handling, exact
record bytes, winner ordering, neutral tails and the existing seven/nine
word fallbacks. Its nearest independent CPU comparator fixture passed;
physical row padding, compilation size, peak and speed remain open.

## 2026-12-13 — native ordinary S4 alternatives rejected

One bounded v5e-8 run compared the existing ordinary
`_prepare_single_resident_s4` on all eight chips. Each rank had one A/B
pair with capacity 1,048,576, 918,528 dirty rows and no clean prefix;
the active sibling alternated by rank. Independent NumPy ordering checked
the complete eight-word output, compact histogram and count on every rank.
Each accepted variant had two warmups and seven synchronized samples.

Frozen source: `d71ef25efa1e7ecb120586f4875d0d2bf0af1c02b94bb83f0576f6ed11f2cc8f`.
Bundle: `be61777d7a0756d904370a45066007a26a74c7a01e4301a3e3d0ab65199fa1ae`.
Receipt:
`.tmp/v5e8-working-max-20261213/s64-s4-tile-direct/results/probe/s4_ordinary_wide.json`.
JAX/jaxlib 0.10.2 and libtpu 0.0.42.1; physical device kind TPU v5 lite.

| Ordinary S4 option | Exact on eight ranks | Warm median ms | p10–p90 ms | Lower / backend compile seconds |
| --- | --- | ---: | --- | --- |
| T128, seven words | yes | 140.720175 | 140.675705–140.777566 | 11.612 / 37.377 |
| T512, seven words | no executable | — | — | 9.962 / rejected |
| T128, six-word reconstruction | yes | 175.114416 | 175.041110–175.167928 | 12.163 / 36.975 |

Both executable variants returned 861,183 winners per rank and identical
record/histogram/count digests. Six-word reconstruction was **24.44% slower**.
Its compiled temporary estimate also increased from 1,077,096,448 to
1,077,386,752 bytes. Logical plane reduction did not establish a physical
traffic or memory improvement. JAX's cumulative allocator counter reported
151,443,968 / 157,837,824 bytes respectively; this is a different scope
from the compiled temporary estimate and is not a complete HBM peak.

T512 failed in Mosaic with `Multiple source vregs along gather dimension`
on `tpu.dynamic_gather vector<7x512xi32>`. Its CPU interpretation result
therefore did not establish target lowering. The next local correction is
static 128-column block permutation plus single-register lane gathers,
preserving the T128 path and the exact comparator. It still requires a
native compile and measurement before promotion.

Neither candidate qualified for the predeclared separated 3% improvement,
so the launcher skipped the expensive full K470,253,568 rerun. Production
defaults remain T128/seven words; no end-to-end speed improvement is
claimed. Small reports were exported to the existing private GCS bucket
under `tpubeamsearch/s4-tile-direct-20261213/small-reports.tar.gz` and
recovered locally. The controller confirmed the owned queue and VM both
`NOT_FOUND` at 2026-12-13 11:56:54.538 UTC.

## 2026-12-13 — corrected T512 ordinary S4 accepted locally on eight TPUs

The correction keeps the T128 gather unchanged, uses independent 128-column
lane gathers for low XOR strides in wider tiles, and statically permutes
128-column blocks for higher strides. The previous Mosaic 7-by-512 gather
failure no longer occurs. On the same production single-sibling prepare
fixture (capacity 1,048,576, dirty 918,528, no clean prefix), both versions
returned the exact complete eight-word records, compact histogram and counts
against the independent CPU oracle on every rank: 861,183 winners per rank.

| Seven-word ordinary S4 tile | Warm median ms | p10–p90 ms | Lower / backend compile seconds |
| --- | ---: | --- | --- |
| T128 control | 140.735566 | 140.640308–140.780548 | 11.041 / 37.180 |
| Corrected T512 | 56.030502 | 56.003405–56.060109 | 10.113 / 37.821 |

This is a 2.51177-fold operation speedup. Both compiled temporary estimates
are 1,077,096,448 bytes, with no aliases. The cumulative allocator peak is
151,443,968 / 152,543,232 bytes in this isolated scope; it is not the memory
peak of a full search. JAX/jaxlib 0.10.2, libtpu 0.0.42.1, eight physical
v5e chips. The full ordinary K470,253,568 integration on the same VM is
still running; production defaults remain T128/seven words until that
result is accepted. Six-word reconstruction remains disabled.

Receipt: `.tmp/v5e8-working-max-20261213/s64-s4-tile-static/results/probe/s4_ordinary_wide.json`.
Frozen source: `0305dfa21603d4cb5e6e2555ebc21ce17bc4a7a90c54557a02059d764b4cefda`.
Bundle: `7cf1131886c5d05f1e93b4206f78b5301fe5f97d0e17c45cc6b5563cc3da4783`.
The small receipt was exported before the full run and recovered locally.

## 2026-12-13 — corrected T512 full ordinary depth accepted

The subsequent ordinary public search completed depth 8 with exactly
470,253,568 input and output states on eight v5e chips. The untraced,
compile-free full depth took **682.14949424 seconds**, including ready
frontier and history. All 32 pool slots were Free. The sampled eight-link
backpointer replay matched all 150 logical state bytes; this is a sampled
frontier audit, not a goal hit or a complete audit of 470 million states.
The maximum reported JAX allocator high-water was 14,638,934,528 bytes.

The first depth took 637.479 seconds including cold work. Backend compile
duration events over the whole run total 438.627 seconds; this does not
attribute the complete first-depth delay to any single program.

Receipt: `.tmp/v5e8-working-max-20261213/s64-s4-tile-static/results/beam_cube555_scale_physical_gate.json`.
The frozen source and bundle are the same as the preceding T512 table.
The report and 121 cache files were saved to the private GCS export
`tpubeamsearch/s4-tile-static-20261213/artifact-export-olddh3_p/scale-artifacts.tar`
before the worker exited successfully. This cache snapshot has no
fresh-process portability claim.

The prior clean 811.893849-second reference is depth **9**, whereas the new
682.149494-second result is depth **8**, on different leases. Their ratio
is contextual and is not a matched-input full-layer A/B. The paired S4
2.51177-fold operation speedup above does use identical inputs and hardware.
The new profile projects about 20.09 hours for the recorded 111-depth
scenario and therefore does not meet the 11.5-hour target at this width.

After this full-depth acceptance, ordinary packed S4 now defaults to T512
for bank capacity at least 1,048,576. Smaller profiles retain T128, and
six-word reconstruction remains disabled. Separately, the already measured
live-tile response exchange is wired into the ordinary paged response
caller. Raw request-metadata exchange is unchanged. The existing packed96
paged-delivery integration passed (1 test, 20.26 seconds), including exact
frontier/history and late failure. The full-depth receipt above predates
this response wiring and is not a measurement of the combined source.

The corrected two-rank fixture preflight now passes flattened Zobrist words
only at the production hash-call boundary. Its physical retry and the new
T512 notebook prewarm/fresh-process check were prepared but not launched
before the lease expired. They remain pending. At 2026-12-13 13:54 UTC the
provider reported the VM NOT_FOUND and its queue SUSPENDED; the remaining
queue was deleted and its subsequent describe returned NOT_FOUND.

## 2026-12-13 — two-rank fixed-key owner publication accepted

The subsequent eight-v5e lease ran the frozen fixture on two physical chips
through the ordinary owner-placement depth. All nine S2 epochs were checked,
including the `[30, 0]` tail, and all four reusable slots were Free at drain.
The publication contained exactly 4,097 states, split `[2049, 2048]`.

The existing host comparator accepted **4,097/4,097 ordered states, parent64,
packed routes and complete one-transition byte replays**. Both ranks used
cutoff 1,181: 4,096 records below it and one selected from four equal keys.
The source-to-publication-destination matrix was
`[[1045, 1048], [1004, 1000]]`; this is owner placement, not birth balancing.

The initial post-capture failure was a host packaging dependency: the
comparator tried to load the original four-rank archive tree, which was not
on the VM. Its corrected input loader uses the staged frozen fixture.
Every parent, key, generator and Zobrist word was separately matched to the
archived oracle input; the source-ring, final-selection and replay oracle
were unchanged. The saved physical publication was verified without a
device rerun.

Fixture: `22948d60f12add97bad9ac24ee95d9ac43c6548c31e7a544972f762233079748`.
Ordinary source: `2cb6d6af7b386d68064e42b57bf97f3a47b738a6140fa091104300492a30dcbe`.
Physical receipt and captured publication:
`.tmp/v5e8-working-max-20261213/t512-delivery-parity/results-owner/tpu-owner/`.
The accepted host result is `host-compare.json` in that directory.
Physical birth placement and the matched native CUDA run remain pending;
this result makes no native-GPU parity or trained-scorer performance claim.

## 2026-12-13 — ordinary T512 notebook cache accepted on eight v5e

The same bounded lease independently executed the prepared notebook through
the public session/search path, then repeated it in a fresh Python process
using the exported persistent cache and a new writable cache directory.
The existing harness accepted **98/98 seed hits, zero seeded misses and zero
unseeded compilations**. Both processes solved Cube555 row 40 with the byte-
verified path `f1,-f3,f0,d0`; the last committed depth was 3 with 17,790 states.

Source remains `2cb6d6af7b386d68064e42b57bf97f3a47b738a6140fa091104300492a30dcbe`.
Runtime is JAX/jaxlib 0.10.2, libtpu 0.0.42.1, zstandard 0.25.0 on eight
v5e chips. The static profile is K=470,253,568, S64/B1,048,576, P256,
16 rings per consume, peer batch 4, chunk 4096 and one packed96 arena.
The small actual row-40 frontier does **not** measure a saturated K470M layer
or prove Kaggle runtime compatibility.

Prewarm search/process elapsed 696.872897/716.687225 s; fresh cached
search/process elapsed 254.545992/276.734344 s. Persistent hits avoid backend
compilation but do not remove Python tracing and lowering from this startup.
These are complete short-search startup times, not warm full-layer latency.
The cache archive SHA is
`217851f37718a48e22a9c6f04408c94e6dd0dac65e40edaa5dcd421facbd3024`.

Receipt: `.tmp/v5e8-working-max-20261213/t512-delivery-parity/results-final/notebook/cache-verification.json`.
Kit instructions: `.tmp/notebook-current-delivery-20261213-t512/RUN.md`.
The independent notebook exit was 0; overall launcher exit 1 preserves the
earlier owner host-checker failure, subsequently resolved from its capture
as recorded above. Birth was not executed. At 14:25:57 UTC the controller
confirmed both this TPU VM and its queued resource NOT_FOUND. Existing
accepted notebook kits were retained separately.

## 2026-12-13 — two-rank fixed-key birth publication accepted

The next bounded eight-v5e lease ran the same frozen fixture on two physical
chips with ordinary birth placement. All nine S2 epochs were checked:
eight `[7680, 7680]` rings followed by `[30, 0]`. All four reusable slots were
Free at drain, with `next_epoch=9`; the accepted publication counts were
`[2049, 2048]`.

The existing host comparator accepted **4,097/4,097 ordered state bytes,
parent64 and packed routes**, with all 4,097 one-transition byte replays.
Both ranks used cutoff 1,181: 4,096 records below it and one selected from
four equal keys. The birth-to-target matrix was `[[2049, 44], [0, 2004]]`:
only 44 surplus states crossed ranks. This is a count of moved states,
not a measurement of wire bytes.

Fixture: `22948d60f12add97bad9ac24ee95d9ac43c6548c31e7a544972f762233079748`.
Frozen physical source:
`0264b2ad6f82f9c16820226a9d10c325ce5a0c39a2a06176aa2d443bdbc6a696`.
Receipt and publication:
`.tmp/v5e8-working-max-20261213/t512-final-apply-profile/results-birth/tpu-birth/{report.json,publication.npz}`.
The accepted comparator JSON is the final line of
`results-birth/tpu-birth.log` in the same run directory. The receipt is
`complete/full_publication_captured` on JAX 0.10.2.

This closes the physical two-rank birth-placement boundary. The matched
native CUDA result remains pending; this is neither native-GPU parity nor
a trained-scorer speed result. The separate local planner ranking change
and its nine arithmetic test passes are separate from this frozen source.

## 2026-12-13 — optional external owned-consumer AOT, CPU only

`beam_owned_aot.owned_consumer_aot_cache(directory, execution_profile, write=False)`
optionally loads a trusted serialized executable for the external
`consumer_block.owned_call`; `write=True` exports it on its first ordinary
invocation. The default JIT and the inner transformable consumer are unchanged.
The explicit profile must bind complete static semantics, source/runtime,
topology and flags; argument PyTree/aval/sharding mismatches fail before
execution/donation. Execution failures are not retried through JIT.

The existing `tests/test_beam_frontier_scheduler.py::test_owned_consumer_window_aliases_only_banks_and_histograms`
passed in **8.15 s** on CPU JAX/jaxlib 0.10.1. A fresh process loaded without
original consumer trace/lower and preserved exact output/PyTree/sharding and
bank donation; mismatches and execution-failure propagation were checked.
This addresses the startup boundary where the accepted 98/98 backend-cache
hits still incurred 135.033 s tracing and 44.410 s lowering for `call_owned`.
Actual TPU/Pallas serialization and loading on 0.10.2 remain pending: this is
neither confirmed TPU speed nor an accepted AOT-enabled Kaggle notebook.

## 2026-12-13 — K470M full-depth apply-profile acceptance

The frozen `0264b2ad6f82f9c16820226a9d10c325ce5a0c39a2a06176aa2d443bdbc6a696`
source passed ordinary depth 9 on eight v5e: **470,253,568 input and output
states in 622.543946413 seconds**, with history ready, no observed backend
compiles and all 32 pool slots Free. Geometry remained S64/B1,048,576/P256,
window 16, peer batch 4, chunk 4096 and one packed96 arena. The nine-link
rank-0 sample replay exactly matched the frontier bytes; it was neither a
goal hit, an exhaustive audit nor a cross-rank backpointer sample. This
remains the largest verified width, not an established hardware maximum.
The later local AOT and automatic-geometry changes are outside this source.

Profiled depth 8 took 935.010 seconds, including **254.027 seconds of profiler
export**, so it is not a warm-speed sample. Existing host-boundary scopes
reported candidate work 374.123 s, apply/readiness 234.205 s, stage 23.745 s
and history publication 24.897 s. Inner device attribution and per-rank trace
coverage remain pending. The maximum allocator high-water was 14,638,934,528
bytes; this is not a hardware HBM traffic counter. Setup took 12.683 s and
the first depth 657.397 s; observed backend compilation over the run totalled
441.894 s, without attributing all cold latency to compilation.

Retained file history already uses **5 bytes/state**, while device/wire
history remains 12 bytes/state. From one untraced full-layer sample, the
recorded 111-depth scenario projects 66,127.64 s (18 h 22 min) and
248.176 GB of retained history payload. It misses 11.5 hours; 111 is a
scenario horizon, not a proven Cube555 diameter or a measured Kaggle limit.

Receipt: `.tmp/v5e8-working-max-20261213/t512-final-apply-profile/results-gcs/scale/beam_cube555_scale_physical_gate.json`.
The report records the profile/cache artifact export as `uploaded` to GCS.
The run's `cleanup.log` confirms both the TPU VM and queued resource
**NOT_FOUND at 2026-12-13 15:53:23.611 UTC**. Native CUDA parity and actual
Kaggle execution remain separate pending results.

## 2026-12-13 — native apply attribution and local counted-materialization patch

The retained 2,775,971,840-byte profile archive was fully restored and checked
against its existing whole-object CRC32C `FYRPZw==` before atomically exposing
the 1,709,927,957-byte `.tmp/t512-apply-native/apply.xplane.pb`.
Results are beside it in `apply.xplane.summary.json` and `apply.rank1-detail.json`.
All eight native planes contain one observed `jit_materialize` module. This is
module presence, not complete inner-event coverage: observed spans range from
8.048–8.243 s on ranks 0/2/5/6/7 to 196.090–196.136 s on ranks 1/3/4.
Missing balance/surplus events remain unknown, and the 234.205 s host apply/ready
interval is not fully accounted for by this trace.

On rank 1, observed balance is 189.370 s. Raw HLO/tf_op detail separates
**82.766 s of outgoing-row preparation**: arena gather 46.205 s, packed-move
source gather 23.883 s and prefix-end gather 12.678 s across 1,607 calls.
Request gathering is 1.339 s; history gathering is 1.674 s. Outer pmax 41.841 s
includes an all-reduce event family of 32.548 s; nested timings are not additive
and do not establish network bandwidth as the bottleneck.

This selects the existing counted **128-row** packed materialization patch:
pass the validated remote count, retain the dense reference, and avoid the
whole-chunk 32,768×58 intermediate. The owner's targeted CPU checks passed
**3 cases in 28.73 s**, including exact live bytes, zero tails and two-rank
delivery/history behavior. TPU speed, allocator effect and any net gain or
regression from the tile loop remain **physically pending**. No additional
provider action, capture, packaging or QA was performed for this ledger entry.

## 2026-12-13 — counted materialization and K505M physical acceptance

Source commit `ef3a37dd377d13e409aaebe8df26a38903a1410f`, frozen source archive
`60dbd4d6a52e979fc1bb341e5acde147b3a5d01abeee123761bbd9ccb7615914`, passed the
existing read-only counted/dense byte fixture on physical TPU (10.836 s including
setup, lowering, compilation and comparison). Counts 0/128/129/257 exercised
reordered pages, zero padding and invalid live locators. This small fixture
checks lowering and bytes; it does not measure throughput or distributed ICI.

The same deployment then passed ordinary trained Cube555 depth 8 with
**505,413,632 input and output states in 620.487832357 s**, no observed backend
compiles or profiler, ready history and `[63,176,704] * 8` counts. All 32 pool
slots were Free, final epochs 373015–373046. Geometry was eight v5e ranks,
S64/B1,048,576/P256, window 16, peer batch 4, chunk 4096, packed moves and one
96-byte arena. The rank-0 midpoint sample replayed eight links to exactly the
published bytes. All parent/destination links stayed on rank 0; differing S3
owners are not proof of remote backpointers. No goal or exhaustive replay is
claimed. This raises the largest verified width, not the hardware maximum.

Lifetime allocator peaks by rank were 14,039,925,248 / 14,039,664,640 /
14,039,664,640 / 14,039,664,640 / 14,039,664,128 / 14,039,664,640 /
14,039,664,128 / 14,039,664,640 bytes. Every allocator limit was 16,909,332,480
bytes; after-search largest free blocks were 2,147,759,104 bytes. The difference
between limit and peak is not guaranteed allocatable headroom. The older
K470M/depth-9 622.544 s receipt differs in width, input, depth and profiling
history: it is not a paired speed or memory comparison for this patch.

The first depth took 661.996 s, including 444.640 s of registered backend
compilation events; all backend events totalled 447.638 s. Main-process setup
was 13.640 s and wall time 1,944.927 s, excluding the external launcher, runtime
installation, seed transfer, small physical fixture and terminal export.
Trace/lower time was not separately aggregated. Device/wire history remained
12 bytes/state; retained history was 5 bytes/state, 6,347,015,985 bytes in 64
accepted files. The full layer retained 2,527,068,160 bytes. The ordinary prefix
plus this single warm sample projects **65,851.139 s (18:17:31) for 111 depths**
and 266,635,036,465 retained payload bytes. It misses 11.5 hours; this is an
extrapolation, not 111 executed depths, a proved Cube555 diameter or Kaggle
execution. Request-2/job/receive counters, phase times and measured ICI/HBM/D2H
traffic were not captured in this uninstrumented run.

Receipt: `.tmp/v5e8-working-max-20261213/t512-counted-cap505/results/scale/beam_cube555_scale_physical_gate.json`.
The report and 162 experimental persistent-cache files were durably exported
as `uploaded` (1,488,107,520-byte archive; fresh-process cache hits unverified)
to `gs://tpubeam-suite-464602775770-ecd8fac3/tpubeamsearch/t512-counted-cap505-20261213/artifact-export-9beun1z8/scale-artifacts.tar`.
Full frontier/history/weights are excluded from this export. The bounded
controller exited 0 and confirmed both VM and queued resource **NOT_FOUND at
2026-12-13 17:52:59.413 UTC**. No second capacity probe or replacement was run.

Source audit also distinguishes the present software support cap from memory:
S32/B2M would keep `2*S*B = 134,217,728`, the compact power-of-two width and
raw A/B bytes unchanged relative to S64/B1M. Its scalar record-cap is
521,142,272 at P256, but its S4/full-union sort scratch grows and current bank,
histogram and union guards reject it. It is an unverified extension candidate,
not a measured fit. S64/B2M instead violates the real signed histogram bound
`2*R*S*B <= INT32_MAX`. No support guard was lifted on arithmetic alone.


## 2026-12-13 — larger banks and source-phase admission (local)

The historical bank<=1M guard is replaced by the largest power of two admitted
by signed sibling prefixes (2**29); sessions still enforce2*R*S*B<=INT32_MAX
and reserve resident+local+all incoming before S3. New standalone histogram,
locator and prefix guards preserve their actual integer domains. Capacity
arithmetic passed17cases/1.54s without large arrays. S4 adds intermediate1M
and subsequent powers only above1M, retaining the old <=1M branches and the
32768 dirty-sort cap; selector/partial commit checks passed2cases/3.46s.

The ordinary planner preserves its historical named-buffer total and now
reports separate source-phase live arrays. Split compact metadata is retired
before birth routing, the four-plane request carrier aliases once, and stage
retains prepared requests while returning history and the page schedule. The
S64->S65 carrier step is checked before preparation. These are source-visible
admission estimates, not measured allocator upper bounds: compiler copies,
layout, index/prefix temporaries and executable allocation remain unresolved.
The exact max search inverts each fixed-bank/layout interval separately.
Thirteen focused arithmetic geometry cases passed3.21s, including manual
S32/B2M/P256 K521142272 reserve exact/+1 and the S65 route budget exact/-1.
No new physical fit or speed is established by these checks.

Optional notebook owned-AOT delivery now uses the existing public session and
adapter: export, a clean backend-cache seed with loadedAOT, then fresh replay.
Skipped backend lookups are not counted as hits; fallback cannot pass strict
AOT acceptance. Notebook/harness16cases passed5.13s, the final seed-only archive
guard2cases0.62s and final geometry/AOT JSON consumer2cases4.45s. TPU AOT
serialization/load/startup and actual Kaggle execution remain pending. The
latest one-time Kaggle checks at18:16:36UTC returned QUEUED for both existing
v1 native-T4 and TPU notebook jobs; no replacement versions were submitted.

The physical K505413632/620.488s source above remains the measured baseline.
The next candidate S32/B2M has the same selected carrier width but larger
single-shard sorting workspace; it requires a normal physical full K-to-K
layer before acceptance. No resource was allocated for these local changes.

## 2026-12-13: larger-bank K521M physical admission failed at program load

The ordinary public path was frozen as source `0079ccc8c1d0d1d29a22635af85f4c445f0b5948ba7b7e28c806f4be611a13c2` and ran on eight physical v5e: K=521142272, S=32, B=2097152, P=256, window=16, peer batch=4, final chunk=4096, one packed96 arena with packed moves. The exact record reserve is 2035712+7680+53760=2097152. This arithmetic/legal-shape result does not establish physical memory fit.

The first depth (input one state) failed before any publication: `RESOURCE_EXHAUSTED E0101`, loading `jit_call_owned`, requesting `3.32G` with `2.09G` free. Those are rounded runtime labels. Tracing took 174.312681437 s, lowering 55.553275585 s, backend compilation 308.275916815 s. Process wall was 564.513641252 s. There is no warm full-layer timing or valid K521M result. The admitted source-visible phase estimate was 14019557436 B/rank versus allocator limit 16909332480 B; it is not a compiler/program-reservation upper bound. Post-failure allocator peak 11967776256 B is a different scope and must not substitute for the failed load's available memory.

Report: `.tmp/v5e8-working-max-20261213/s32-bank2m-cap521/results/scale/beam_cube555_scale_physical_gate.json`. Its existing `artifact_export` points to the durable private GCS archive with the compiled-cache snapshot (168 entries, archive1830338560 B). Fresh-process use and AOT delivery are unverified; optional AOT was skipped after numerical failure. Controller session25450 finished exit1 after preserving results; provider confirmed both own QR/VM `tpubs-v5e8-s32-bank2m-cap521-20261213` NOT_FOUND at19:42:48 UTC. No retry/replacement was launched.

The previous ordinary K505413632 full-layer receipt remains the largest verified width. The new failure bounds this particular S32/B2M program/layout only; it is not the absolute hardware limit. Next work is actual compiled memory/liveness attribution before changing capacity or trying another width.

## 2026-12-13: cached owned-program diagnostic isolates code and neutral literals

The exact failed `jit_call_owned` cache from the K521142272/S32/B2M run was deserialized on a clean eight-v5e backend, without search arguments, frontier/bank allocation, tracing or program execution. Runtime was JAX/jaxlib0.10.2 and libtpu0.0.42.1; deserialization took5.331424834s. This does not establish hardware program load/execution or a working width: tracked allocator bytes remained26624B per rank before/after. The saved API statistics are generated code3569961472B (~3.325GiB, consistent with the earlier rounded3.32G load request), temporary3274127872B, arguments5374468096B, outputs5369444352B and aliases5368774656B. The alias count accounts for the four donated A/B/hist arenas. Compiler/program stats and allocator high-water remain separate scopes.

The TPU statistics API returned an empty serialized buffer-assignment protobuf, so no allocation-to-instruction assignment was inferred from it. Original HloModuleProto was saved909707451B raw/29656471B gzip; its267670instructions in25992computations include731758789literal bytes (80.44%) and101095813backend-config bytes. The dominant constants are full-width neutral records, including u32[8,2097152] with score wordUINT32_MAX and all other words0. A direct consumer trace follows one such constant through a full copy into a masked full-bank prefix scatter in `merge_sorted_dirty(dirty=None)`, then records/histogram outputs. This identifies a concrete source target; host literal bytes are not asserted to equal generated HBM code or runtime traffic.

Two tiny compile-only controls on the same TPU did not reproduce the large constant: unconditional128-column update yielded54784B code with/without an8x1 optimization barrier; conditional empty/update yielded95744/96256B. The barrier was therefore not applied to production. The next local change reuses the existing tiled stable compactor for the actual clean-only TPU filter, preserving the CPU fallback, record order, count and canonical tail. Its code/memory/runtime effect still needs the actual changed executable; this diagnostic is not that acceptance.

Saved files are `.tmp/v5e8-working-max-20261213/s32-bank2m-cache-inspect/{result-direct.json,hlo-size-summary.json,largest-constant-trace.json}` plus compressed original HLO and the small probe archive. The private durable diagnostic archive is `gs://tpubeam-suite-464602775770-ecd8fac3/tpubeamsearch/s32-bank2m-cache-inspect-20261213/small-reports.tar.gz#1797192639503838` (53829151B), with `neutral-probes.tar.gz` alongside it. Controller44373 finishedexit0; provider confirmed both QR/VM NOT_FOUND at20:27:10UTC after release. Largest verified full width remains505413632 on its earlier bundle. Both existing Kaggle v1 jobs still returnedQUEUED at20:05:53UTC; neither was resubmitted.

The narrow local patch now routes aligned uint32 clean-only TPU filtering through the existing `_compact_sorted_tiles` writer, with `interpret` forwarded by the S4 selector. CPU and unsupported-alignment paths retain the previous scatter. The output bank size is unchanged. The production-selector interpreter regression checks holes across128, empty/all-kept cases, all eight words, stable order, high parent/route, exact count, canonical tail and excluded poisoned padding, with a hook confirming the tiled branch executed. Together with the existing reserved S4 dedup/histogram case:4passed/35.63s, exit0 (`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, `JAX_PLATFORMS=cpu`). No broad matrix was repeated. Diff against actual physical source0079 is `.tmp/v5e8-working-max-20261213/s32-bank2m-neutral-compact/patch-vs-0079.diff`. Actual TPU code/memory reduction and a full K521M layer are still pending.

## 2026-12-14 — matched two-rank native CUDA fixed-key publication accepted

The existing private Kaggle job `trydotatwo/tpubeamsearch-native-t4-fixed-k4097-20261213`, kernel 151854792, version 1, completed with immutable output ID **382281239**. Read-only retrieval and the existing `compare_fixed_keys.py compare --fixture two-rank --prefinal-ab` accepted both placements (exit 0); no GPU work was repeated. Native `production_runner_libtorch_stream1` used `libtorch_eager` and real NCCL, world size 2, rank 0/GPU 0 and rank 1/GPU 1 on two distinct Tesla T4 UUIDs, Torch 2.11.0+cu130/CUDA 13.0. The fixed-key and capture overlays replace score outputs and instrument the pinned production runner; this is not unmodified trained inference.

Owner donor is `dfa62e9d05f514b45139bca45498f316a7c48c02`; birth donor is `3afd74a7354c0922546bbf9c2582063db5e14529`. Both accepted **4,097/4,097 ordered state bytes, Hash128, integer keys, parent64 and packed route/history entries**, split `[2049, 2048]`, and all 4,097 one-transition byte replays against the seeded archived parents. Cutoff was 1,181, with 4,096 below plus one of four equal-key records. The unpruned pre-final A/B capture also matched every logical winner per `(owner, shard)`, including off-cutoff provenance: raw live counts `[50933, 50971]`, logical union 101,904, zero intermediate threshold updates. Birth observed exactly **44 full-state inter-rank transfers**, matrix `[[2049, 44], [0, 2004]]`; this is not a wire-byte measurement. There was no divergent stage.

This resolves the native-publication result previously pending for the same frozen two-rank fixture. The separately accepted TPU owner source remains `2cb6d6af7b386d68064e42b57bf97f3a47b738a6140fa091104300492a30dcbe`, under `.tmp/v5e8-working-max-20261213/t512-delivery-parity/results-owner/tpu-owner/`; the TPU birth source remains `0264b2ad6f82f9c16820226a9d10c325ce5a0c39a2a06176aa2d443bdbc6a696`, under `.tmp/v5e8-working-max-20261213/t512-final-apply-profile/results-birth/tpu-birth/`. Those immutable source scopes are preserved; the new native pre-final A/B check is against the independent host oracle, not a new physical TPU bank capture.

Maximum-rank diagnostic depth times were 0.142189 s (owner) and 0.144886 s (birth); native builds took 220/219 s. Each mode executed one capture depth, so these are **not warmed throughput measurements**. No puzzle solution was returned: replay verifies each new parent-to-child transition, not a complete initial-to-goal path or earlier history layers. Numerical native/TPU scorer parity and raw S2 payload ABI equality are not established; final equality does not distinguish historical absolute payload from production ring-relative payload within a source/ring. No new native submission, cloud allocation, source patch or rerun was used for this acceptance.

Compact result: `.tmp/native-result-readonly-20261214/outcome.json`. Full existing-comparator outputs: `.tmp/native-result-readonly-20261214/{owner,birth}-comparison.json`. Original run JSON, rank logs and the small captured frontier/meta/A/B files are under `.tmp/native-result-readonly-20261214/native-fixed-t4-output/{owner,birth}/` (run summaries are adjacent `{owner,birth}-run.json`); the worker log is `.tmp/native-result-readonly-20261214/worker.log`. No models or large input datasets were downloaded.

## 2026-12-14 — K521M full layer accepted after clean-only S4 tile compaction

Frozen source `3f9486de35c5a64d505cf1c4f2e50740bbac5029e9b067dc892305d00a14510a`, bundle `fa443fe812ebef0a2ccc68cd42250dc10e145de4d917c7be3270eb18b2ab0311`, passed the ordinary trained Cube555 path on eight v5e ranks: K=521142272, S32/B2097152/P256, window 16, peer batch 4, chunk 4096, packed moves and one 96-byte arena. Relative to the failed source0079 above, only the clean-only S4 filter reuses the existing ordered tile compactor and its selector forwards `interpret`; the accepted four CPU cases were not repeated.

Depth 7 filled the beam from 247818360 states in 660.997843022 s. Depth 8 then completed **521142272 -> 521142272 in 777.764609769 s**, with ready history, `[65142784]*8` counts and no observed backend compiles or profiler. All 32 pool slots were Free. Cold depth 1 took 729.717244850 s including compilation; main-process setup was 13.463833887 s and process wall 2360.852991250 s, excluding the external launcher/setup, seed transfer and terminal export. This is one warm full-layer sample, not a robustness median. It raises the largest verified ordinary full width; it does not establish the hardware maximum. The earlier K505M/620.488 s run has different geometry and is not a paired runtime A/B for this patch.

Lifetime allocator peak was 13248234496 B against 16909332480 B/rank limits; the difference is not guaranteed allocatable headroom. One rank-0 midpoint state (index 32571392) replayed all eight links to its published bytes. Every source/destination link stayed on rank 0; varying S3 owners do not prove cross-rank backpointers. No exhaustive frontier/history audit or initial-to-goal solution is claimed. The ordinary prefix plus this single sample projects 82465.7022 s (**22:54:26**) for 111 depths, missing 11.5 h. This is an extrapolation, not 111 executed depths or actual Kaggle performance.

The actual new `jit_call_owned-b0b31789aa7b38b80905eaa69043eb63cf5b81953b31eda31bb389036bdeeffd` metadata reports generated code **1043557888 B versus 3569961472 B** previously, while temporary memory increased **3274127872 -> 3596708352 B**. Argument/output/alias bytes remain 5374468096/5369444352/5368774656; new program `peak_memory_in_bytes` is 7526340096 B, a compiler scope distinct from allocator peak. The terminal reader deserialized without arguments or execution; tracked allocator use stayed 26624 B/rank. The assignment API again returned 0 B. Code-size reduction is not a traffic or speedup measurement.

Receipts: `.tmp/v5e8-working-max-20261213/s32-bank2m-neutral-compact/results/scale/beam_cube555_scale_physical_gate.json` and adjacent run-root `owned-terminal-stats.json`. Mandatory report/cache export was uploaded to the private GCS prefix recorded in `artifact_export`: 2248806400 B, 198 cache entries, with no full archive download to C:. Frontier/history/weights are excluded. Optional notebook AOT was skipped; fresh-process cache hits, portable notebook delivery and actual Kaggle execution remain unproven for this bundle. Provider teardown is recorded separately by the owning controller.

A local arithmetic alternative, S32/B2M/P64, is admitted up to 532938752 with the same selected carrier and one arena, but roughly 4.09 times as many rings at that ceiling. Its source-phase estimate 14214245436 B excludes additional program/runtime peaks; it is a candidate, not another verified maximum. No new test, resource action or rerun was performed for this ledger entry.
Provider lifecycle completion: the canonical controller exited0 after saving the ordinary report/cache and terminal module metadata. It confirmed both owned queued resource and TPU VM `tpubs-v5e8-s32-bank2m-neutral-20261213` NOT_FOUND at `2026-12-13T21:24:07.7809712+00:00`. Terminal reader finished21:21:35UTC; release was signalled immediately after the small JSON was saved locally. No new resource was started for cleanup.


## 2026-12-14 — Five-byte parent27 history and trusted AOT seed reuse (local acceptance)

Source checkpoint [f205e7a76cd42c3e34078963439a1fbe912244b4](https://github.com/TryDotAtwo/TPUBeamSearch/commit/f205e7a76cd42c3e34078963439a1fbe912244b4) preserves the two host/delivery changes and their existing focused tests. Root accepted **2 history cases in 5.62 s** and **2 AOT harness cases in 0.48 s**, both exit 0; no full-search rerun was required for these local claims.

Five-byte disk history now supports source-local parents below `2**27`, up to eight ranks and 32 moves, with parent high word zero. New layers above the old `2**26` bound explicitly carry the 27-bit parent layout: parent plus five move bits use all 32 bits of the first word, and source/owner use the remaining byte. Legacy 26-bit layers retain their exact prior bytes and decoding; the format is selected per layer, including mixed histories. Out-of-range capacity or unsupported fields retain the wide fallback. The existing tests cover boundary bytes, source/owner 7, move 31, sparse reads and invalid-record rollback. Packing remains fused with the existing chunked host write; TPU history wire, Hash128, comparison, routing and search semantics are unchanged.

The optional owned-AOT builder now reuses the supplied trusted `--existing-cache` directory for both export and the subsequent AOT-loaded backend seed. Its manifest still lists only actual backend hit/miss event keys, excluding the owned program whose lookup AOT skips. Final verification remains a separate fresh process using only the exported archive; skipped lookups are not reported as backend hits. The focused harness test distinguishes these arguments, loaded versus fallback outcomes and exact manifest exclusion. **Actual TPU AOT export/load, fresh replay/hits and startup saving remain pending**; the earlier ordinary 98-key kit does not establish them.

The next frozen numerical package uses source `9153ab0b386e1196d2840591f36efb20ce3d5dab37c835219be32a8dce4ccf27`, K=562069504, eight ranks, S17/B4194304/P256, window16/peer4/chunk4096. At this entry controller 9852 is allocating; no physical PASS, filled layer or new cache hits are claimed. Optional AOT remains conditional on ordinary numerical acceptance and remaining bounded lease time, with an independent outcome.

## 2026-12-14 — K562M S17/B4M fails consumer workspace admission

The above frozen ordinary run failed **before depth 1 publication**, at input counts `[1,0,0,0,0,0,0,0]`. Loading `jit_call_owned` raised E0101 RuntimeProgramAllocationFailure: rounded runtime reservation 6.38 G versus 3.83 G free. No completed layer, K-to-K timing, history/replay acceptance or notebook/AOT acceptance is claimed. Trace/lower/backend compilation took 237.630385637/68.308342218/265.777671576 s respectively; process wall time was 599.124508656 s. Source-phase estimated peak 15667898556 B/rank did not include enough compiler/runtime workspace. This failure is specific to this geometry, not an absolute frontier or planner limit.

An argument-free, nonexecuting read of the exact newly written `jit_call_owned-d36018caf923ccf5982f8a062eebfacb78f11af327393579437a7230d5ee611a` cache reports code 1094473728 B, temporary 9407916032 B, arguments 5709920256 B, outputs 5704650752 B and aliases 5704288256 B. Compiler-reported peak is 11350939136 B. Compared with accepted S32/B2M, code changed only from 1043557888 B while temporary memory changed from 3596708352 B. These are compiler scopes; neither their sum nor the postfailure allocator peak 12814916608 B equals a measured simultaneously live runtime allocation. All four A/B/hist buffers retain output aliases.

The assignment API returned zero bytes. Full HLO was captured on the VM, but local SSH transfer stalled at 6455296 of 38382173 compressed bytes; that local partial file is unusable and was not parsed. A bounded VM-local protobuf-only analysis was unavailable because system Python lacked `google.protobuf`; the runtime was not modified. No specific instruction, copy, sort, shard padding or live range has therefore been established as the workspace cause. Mandatory terminal report/cache export succeeded before this diagnostic: 204 entries, 2597867520 B archive, excluding frontier/history/weights, at the URI in the ordinary report. No additional HLO/log archive was uploaded to GCS.

Receipts are `.tmp/v5e8-working-max-20261214/s17-bank4m-cap562/results/scale/beam_cube555_scale_physical_gate.json`, run-root `owned-hlo.json` and `cleanup.log`. Local release was signalled at 22:07:58 UTC after the bounded diagnostic; the canonical controller confirmed **both QR and TPU VM NOT_FOUND at 2026-12-13T22:09:42.9590394+00:00**. Controller exit 1 preserves the numerical failure despite successful teardown. Largest physically verified ordinary full width remains **521142272** on its own accepted source. A source scratch-shape inquiry can guide the next attribution point; it cannot substitute for allocation/liveness evidence.

## 2026-12-14 — ordinary trained native CUDA solves the frozen short panel

One private Kaggle submission, `trydotatwo/tpubeamsearch-native-trained-panel-20261214`, kernel **151942832/v1**, completed with immutable output **382451202**. The assigned native owner retrieved the actual `panel-report.json`: **PASS, 3/3 solutions with full independent initial-to-goal byte replay**. Inputs were frozen before execution in `.tmp/native-cuda-trained-panel-20261214/panel.json`: Cube555 rows 36/37/40, K1000, depth caps 2/3/4, all 30 moves and ordinary live-parent masks, K1/K2 touch off. The same `q555_2k_BEST.pt` checkpoint has SHA256 `2b540c3e396f7fb5710ccc44201a698740df1761495ee4059be706374e8e5ac2`.

| Case | Returned native path | Length | Native search s | Process wall s |
| --- | --- | ---: | ---: | ---: |
| row 36 | `-r1,-f0` | 2 | 0.804280 | 4.005582 |
| row 37 | `f0,d4,r4` | 3 | 0.766592 | 3.805511 |
| row 40 | `-f3,f0,f1,d0` | 4 | 0.835434 | 3.805845 |

Execution used two distinct Tesla T4 boards, NCCL world 2 and the ordinary graph-bound `production_runner_libtorch_stream1` at donor `3afd74a7354c0922546bbf9c2582063db5e14529`. The upstream export path uses `NativeEnsemble((ResMLPQ,), (1.0,))`, FP16 features/body/head weights, FP32 bias/readout accumulation and a single clamp/scale/nearest-even conversion. Only the two already exercised CUDA 13 build-compatibility patches were applied; fixed-key, A/B capture and host-timing overlays were absent. Native build took 217 s. Row 40 ordinarily published global counts 30/736/1000 before the fourth-depth solution stop. The direct native runner boundary was exercised, not the public CayleyPy wrapper.

These short searches ran in fresh processes, so the times are not warmed throughput or a paired TPU/GPU speed comparison. The separately preserved TPU cases solved the same three rows in 2/3/4 moves on their original bundles; this adds an actual trained native reference, not a new acceptance of the current strict-request2 source. Numerical key equality, matched-world-size ordered parity with trained keys, broad solve-rate coverage and actual Kaggle TPU execution remain separate open checks. No native retry, second version, paid VM or source change was needed for this result.

Actual report: `.tmp/native-cuda-trained-panel-20261214/received/native-trained-t4-output/search/panel-report.json`; original rank logs, runtime/build metadata and worker output are retained alongside it. The panel packaging, commands and CPU exporter/CLI preflight are in the same run root. The existing TPU notebook v1 still reported QUEUED at 2026-12-13T22:11:10 UTC; it was not resubmitted.

## 2026-12-14 — guarded merge-only exact request2 histogram (local acceptance)

The ordinary pressure path already drains dirty S4 and agrees on its error before constructing the exact logical A/B histogram. The donor implements this histogram by searching the ordered clean banks, with the smaller score for cross-bank duplicate hashes (`source-dfa62e9/cuda/threshold.cu:16–48`; placement dispatcher `exact_pressure` flush before update). Its valid-input contract does not need arbitrary-record sort repair. Previously our bounded union compiled that repair branch even after the ordinary drain.

`bounded_bank_union` now has an explicit static sorted mode with a required invalid-order result. It still checks strict Hash128 order/uniqueness **inside the existing count-selected span**; empty banks remain skipped. `pallas_exact_bank_union_histogram(strict_sorted=True)` turns a failed check into sticky error and zeroes the complete rank histogram. The ordinary preflight alone enables this mode after successful common dirty drain, so exact-error agreement still precedes threshold publication/reservation. Generic callers retain their original unordered/duplicate repair path; final union, comparison, tie order, provenance and frontier publication are unchanged. No unchecked sorted assumption was introduced.

The existing cross-tile histogram case, now parametrized generic/strict, passed **2 cases in 9.06 s**. It checks the independent histogram at keys `[0,2,9]` equals `[1,1,128]`, the shared hash at a tile boundary, high parent/route and a maximal Hash128, plus unordered and within-bank duplicate inputs: generic repair versus strict zero/error. A tracing trap in the strict case proves the general repair-sort function is not traced. Existing request2 success cases (dense/compact, 1/127 shards) and the insufficient-reserve refusal passed **4 cases in 138.32 s**, exit 0. No broad suite or repeated physical regression was run.

Root reviewed the three production paths and accepted those six scoped CPU results without repeating them. Production diff against the actually frozen `9153ab0b...` is `.tmp/request2-strict-sorted-production.diff`; only `beam_ab_union.py`, `beam_histogram_snapshot.py` and `beam_stream3_preflight.py` changed, with the existing histogram test extended. This removes a demonstrably unnecessary compiled branch for the ordinary valid contract. **Actual TPU temporary memory, load success and full-layer runtime remain unmeasured**; it is not yet a physical fix for the K562M OOM. No new paid resource was admitted for this patch.

## 2026-12-14 — actual captured native/TPU keys through the same bounded cutoff oracle

The assigned owner reused the retained real scorer captures, without new inference, GPU work or downloads. All captures bind corpus `d2a3b304...`, checkpoint `2b540c3e...`, the same 30 moves and parent-major `[1048576,30]` key order. The bounded reachable subset selects global parents 0..256 and 524288..524544, 257 per offline source: one 256-parent ring and a one-parent tail, 15,420 legal children. All 514 input states replay their seeded 20-move scrambles. The existing source-ring/A-B/tie/birth oracle was reused unchanged at world size 2 and K4097; its numerical body took 3.123 s.

| Actual captured keys | Exact cutoff | Below + selected equal / available equal | Hash and winning-provenance overlap with native |
| --- | ---: | --- | ---: |
| Native CUDA FP16 | 20369 | 4093 + 4 / 4 | 4097/4097 |
| TPU production BF16 | 20480 | 4017 + 80 / 187 | 3923/4097 |
| TPU `cuda_fp16_reference` | 20373 | 4096 + 1 / 1 | 4092/4097 |

The first numerical divergence is already in S1: global parent 0, move `f0`, integer keys 23628/23680/23614 respectively. BF16/reference changed 15400/14989 of the 15420 keys; ordered identity agreement was 80/1450, with first selected-order differences at ordinals 5/200. Uncut A/B hash identities, ownership and provenance agree because all three evaluations use the same parent/move bytes. This subset has no duplicate hashes; it does not add duplicate coverage to the already accepted physical fixed-key fixture. Birth placement sends only surplus, 113/118/114 states, with destination counts `[2049,2048]`. All 4097 selected transition/backpointer replays per mode passed.

The actual captures used two CUDA scorer ranks versus four TPU scorer ranks. A common two-rank routing view was imposed **offline**, not executed on new devices. This is a bounded numerical/selection diagnosis, not whole-corpus top-K, quality, online request2, a new matched-rank physical dataflow proof or warmed speed. Existing accepted matched-rank fixed-key and trained three-case physical receipts keep their separate scope; this analysis alone requires no repetition of them. Actual S2-to-publication for this particular captured-key cohort has not been run.

Report and ordinary command are `.tmp/offline-native-cutoff-20261214/{report.json,work.md,compare.py}`; the self-contained selected inputs/projections are in `fixture-and-projections.npz` (1736186 B). No whole 30-million-key CPU sort, new validation framework, cloud allocation or notebook version was used.


## 2026-12-14 — ordinary paged96 K1M matched eight-v5e speed (paired phase complete)

Actual frozen source `a531be673f0c15980b4113c60b2e4876d26d06b9857244657e656fd0bf97e97a`, bundle `f41f353964560b89636ccf161060c888b6b0a94d88d2b8a62c0ffb32183c89ba`, runs the existing public prepare/session driver from a genuine seeded root, with one packed96 arena, packed moves, R8/P256/S16/B131072/window16/peer4/chunk4096, seed 20261122, scramble20. Numerical kernels are unchanged from the locally accepted strict-request2 source; only three benchmark paths add exact-input capture, a selectable bounded replay sample and the participant rank-count guard. This run establishes this speed profile, not maximum capacity or actual pressure-case coverage.

The ordinary search published 30/736/17790/428613/1048576 while growing. First depth took 486.688584017 s including cold work. Three subsequent input=output=1048576 depths passed ordinary terminal validation with ready accepted history and sampled exact cross-rank source/backpointer/state replay. Input snapshots were exported on the VM before the existing layer timer; frontier dump, upload and sampled CPU replay are excluded from both ready-layer timing scopes.

| Published depth | Pallas complete layer, s | Participant complete layer median, s |
| --- | ---: | ---: |
| 6 | 1.534429208 | 0.858408185 |
| 7 | 1.563780095 | 0.858311575 |
| 8 | 1.463243995 | 0.858557625 |

Median Pallas 1.534429208 s versus participant 0.858408185 s, ratio participant/Pallas 0.559431599. **This current profile is about 1.79x slower and does not meet the 2x target.** The previous 2.30x/2.01x four-chip wide160 results keep their original source/hardware/ABI scope; they do not establish this paged96 result. History-ready wait alone was 3.27–3.39 ms per ordinary full depth, not the complete history or D2H cost.

The participant executes sequentially after the ordinary TPU process exits, on the exact three actual accepted input files: eight ranks, 131072 parents per rank, same checkpoint 2b540c3e..., single ResMLPQ coefficient1.0, BF16 and all30moves. Its own two warmups and three samples per input include device frontier/rolling hash history plus host4-byte backpointers and goal controls. It starts with empty rolling hash history and unknown incoming moves, so inverse exclusion is off. Pallas includes its accepted paged parent/route history (12-byte transferred provenance). Participant hash64/per-peer quota/local top-K/all-to-all differs from Pallas Hash128/exact global cutoff/ties/surplus-only balancing; output identity is not asserted. All input/model/runtime rank identity checks and participant nonpadding/unique-output checks passed.

Actual paired report is `results/paired-speed.json` under `.tmp/v5e8-speed-20261214/paged-k1m-paired`, with the ordinary scale report and participant depth6/7/8 receipts. At this entry the VM is still executing its bounded notebook phase and the terminal collection is pending. A single existing-driver candidate-window and scalar-final profile on the same VM is the next diagnostic for the observed speed miss; it is not an untraced speed sample. Maximum-width tuning remains stopped by the latest user direction. The current notebook a531 kit has exact source/loader/notebook locally, while its matching warm artifact/fresh acceptance and actual Kaggle execution remain pending.


### Same-run speed profile and terminal collection

One existing-driver profile on the same VM/source/geometry covered all32 consumer windows on every one of8 device ranks. Native XPlane231407221B and all eight device summaries reported verified coverage with no coverage errors; each rank had32 assemble/gather/prefix/head/consumer modules. Rank0 producer union0.142071046s and consumer union0.919451656s, other ranks approximately0.124/0.906s. The parser computes a genuine interval union of producer plus consumer, and on every rank their sum equals the joint union: no producer/consumer overlap was observed in this trace. The observer did not insert readiness waits; this remains a statement about the captured execution.

Each rank recorded2048 pmax events, whose summed intervals are about0.403s. These are operation sums and may include waits; they are not an isolated communication throughput measure or guaranteed removable wall time. Confirmed S4 bitonic union was0.204s,5760 events at9 planes and16384 records; S3 collector union0.026s, peer exchange0.015s and wire ordinal handling about0.020s. Nested conditional/while event sums must not be added as independent costs. The instrumented candidate host interval59.384s includes profile initialization/export/processing and must not replace the untraced1.534s median. Scalar final boundaries include selection/routing0.095s, birth plan0.110s, materialize/readiness0.334s and publication0.049s; asynchronous waits and profiling contention affect their scopes.

Source inspection identifies four sequential ordinary agreements per logical ring: solved level, admission request, append-plan error before bank writes, and S4 completion error. Only the first two have independent local inputs available at the same pre-write boundary and are candidates for one two-lane agreement. Pre-append and post-S4 agreement boundaries remain necessary. The first proposed change stays in the ordinary path and preserves prior-stop versus newly found-goal handling, request2 and late-fatal solved rollback; its speed is not yet measured. Within-window S1 batching already operates on4096 parents per rank, so another implementation of that flattening would be redundant; the participant uses16384-row Dense chunks.

The profile command exited0 and resumed the owned parent; the ordinary worker and controller exited0. Mandatory archive3863357440B contains263 experimental cache entries and the full native profile at `gs://tpubeam-suite-464602775770-ecd8fac3/tpubeamsearch/paged-k1m-speed-20261214/artifact-export-yvf33kzs/scale-artifacts.tar`. The SSH report receiver then rejected the legitimate nested profile JSON path. All36 small report/log files were recovered from the already-uploaded356202B small archive, with normalized contained paths and no links; no TPU rerun was needed. The receiver predicate now accepts safe relative directory segments under results for its same report basename; two actual recovered reports pass and four traversal/wrong-basename cases fail. The native profile remains in its complete private archive, rather than downloading another3.86GB cache snapshot to C. **Provider readback confirmed queue and TPU VM both NOT_FOUND at2026-12-13T23:18:11.6185392UTC.**

### Current K100M notebook: actual AOT and strict fresh archive replay

The matching frozen source remains a531be67..., exact source archive675210B. The existing public notebook helper, on the same eight v5e chips, completed owned export, loaded seed and a fresh archive-only loaded-AOT run. Strict fresh verification reported72/72 seeded key hits, zero seeded misses and zero unseeded backend compilations; the existing cache receipt status is passed. Export search/process took575.2970/593.6378s, loaded-seed68.7752/84.3230s and fresh33.9184/67.1289s. Every stage solved row40 by `f1,-f3,f0,d0` with full initial-to-goal byte replay.

This is the static K100000000/R8/P256/S32/B524288/window16/peer4/chunk4096 packed96+packed-move profile on JAX/jaxlib0.10.2 and libtpu0.0.42.1. It stopped before publishing depth4; the last frontier had17790 entries, not100M. Consequently it proves compatible warm startup/public search, not saturated K100M throughput. The archive and receipt were actually uploaded to the existing `paged-k1m-speed-20261214/notebook-aot/` prefix. Local delivery uses the exact frozen source/loader/notebook and this accepted archive; the older complete e728/77-key kit is preserved separately. Existing receipt archive SHA256 is8bbb0533c2d530f1be051b2966d1a921bd2097faa8a4e76b655e4e0cacd59ebd.

The existing Kaggle TPU kernel151667036/v1 still returned QUEUED at2026-12-13T23:08:23UTC. No new version, session or resubmission was made. GCP fresh acceptance does not prove execution or runtime compatibility in Kaggle. The current overall port and2x speed objective remain incomplete; maximum-memory tuning is stopped under the user's latest instruction.


### 2026-12-15: actual Kaggle notebook cache and replay acceptance

The previously queued private `trydotatwo/tpubeamsearch-kaggle-tpu-cache-20261212`
version1 is now COMPLETE. Terminal output `381947584` was retrieved without
resubmission into `.tmp/kaggle-tpu-cache-20261212/received/`: the existing
`cache-verification.json`, both search reports and both logs. The worker log
and search device inventory confirm eight actual TPU v5e chips.

| Scope | Result |
| --- | --- |
| Exact source/profile | `00d59e0ba979a4b126fbce1910f7c68418504e6e87a9fbe51bfaa6323215f995`; K100000000, R8/P256/S64/B262144, window16, peer4, chunk4096, one packed96 arena |
| Runtime | JAX/jaxlib0.10.2, libtpu0.0.42.1, zstandard0.25.0 |
| Cold build | 465.057734 s process, 397.649618 s search |
| Fresh seeded process | 92.899631 s process, 68.462638 s search |
| Cache | 77/77 seeded hits, zero miss keys/new compiled shapes; report status passed |
| Search and replay | Row40 `f1,-f3,f0,d0` exactly reached goal in both processes |
| Publication | Stop before depth4 publication; depth3 has17790states, rank counts [2224,2224,2224,2223,2224,2224,2224,2223] |

This closes actual Kaggle execution and fresh-process persistent-cache reuse
for this earlier frozen kit. It does not certify saturated100M throughput or
cache interchangeability with the later a531/S32/72-key GCP AOT kit. No TPU
VM, new kernel version, source export or further compute was started to
retrieve these terminal results.


### 2026-12-15: ordinary ring agreement and 16K S4 changes, local acceptance

The ordinary candidate boundary now combines its independent local solved
level and admission request into one vector MAX. The rank-common append-plan
fatal agreement remains before A/B writes, and post-S4 fatal agreement remains
before accepting the current ring's solved hits. Standalone solved/preflight
callers retain their scalar behavior. The ordinary eight-rank JAX trace now
contains three top-level pmax operands: `(2,), (), ()`, rather than four.

The existing two-CPU-rank candidate regression compares every state/job leaf
with the prior scalar sequence, using the real solved service and full
preflight: goal ring finishes, periodic request, healthy-hit/peer-fatal rollback
with a prior accepted hit, successful exact request2 cleanup, and failed
reservation. That node passed in42.34s; the four affected existing ordinary,
late rollback, standalone fatal and trace checks passed. No full-suite repeat.

The ordinary width16384 S4 preparer now permits the existing exact packed
provenance comparator, with unchanged wide fallback; other widths retain their
previous choice. The existing ordinal fixture also exercises the ordinary
factory, checking all eight output words, count and compact histogram against
the same independent oracle, and confirms the seven-plane branch. It passed
in54.43s, exit0. Packing bounds and wide fallback remain enforced.

The current full candidate trace attributes0.204s union to nine-plane16K S4,
with2048 pmax events across512rings. Event sums include waits/nesting; neither
source edit establishes its physical speed benefit. One finite same-VM
eight-v5e comparison of frozen a531 and changed0f3c38e8 was admitted after
these checks. Reports and provider-confirmed cleanup remain pending. No
capacity search, new participant run or notebook rebuild is part of this
comparison.

### 2026-12-15 — eight-rank K1M, late arrivals at S4 and the ordinary search

The resumed job on Google Cloud used eight v5e, one packed96 frontier,
K=1,048,576, S=16, B=131072, 256 parents/rank/ring, 16 rings/window,
peer waves of four, 4,096-row delivery chunks and packed moves. The model
was BF16 ResMLPQ with the same Cube555 weights and exact_split as the paired
participant inputs. JAX and jaxlib were 0.10.2 and libtpu was 0.0.42.1.

The old XPlane covers all eight ranks and 512 rings with four MAX votes
per ring. TPU0 spent 402.593 ms in these intervals, of which 392.598 ms
was the last vote. Summing the time from the latest arrival to the latest
exit of each vote across the 512 rings gives 3.241, 3.181, 3.373 and
3.283 ms respectively. The final vote included substantial waiting for
other ranks. In all 123 rings with more than 100 microseconds of arrival
spread, the last rank had the largest number of S4 sort passes, including
ties. Those were precisely the rings with differing pass counts. Across
the other 389 rings the arrival spread summed to 1.059 ms. The sum of
per-ring maximum sort times was 423.338 ms, compared with 204.010 ms
on TPU0. These overlapping intervals cannot be added to derive a speedup.

A is the original `a531be67` source. The first comparison stopped partway
through compiling B (`0f3c38e8`, checkpoint `605c464a`). The new run
finished B on another VM of the same type. A and B differ by less than
the observed range across depths. Fusing the initial agreement and packing
the 16K comparator did not show a clear benefit on this pair.

C uses B with four production files changed. The 131072-row resident
bank now uses an XLA sort at width 16384 for both fresh and merged jobs.
The compact tie key uses 21 parent bits and 3/3/5 source/owner/move bits.
Out-of-range live fields take the full-width comparator. Equal high
Hash128 halves with different low halves trigger an exact full-hash sort.
The private paged request consumer also uses count-bounded DMA for chunks
over 128 through 16384. It masks unspecified tails before using the rows.
The generic exchange contract is unchanged. Local tests covered the wide
fallback, high-half collisions, all eight record words, poisoned tails,
partial-page balancing and history. Both targeted tests passed.


The B and C processes ran in sequence on the same VM. Each ran the public
paged search from the seeded root. The first five publication counts were
30, 736, 17,790, 428,613 and 1,048,576. Each measured layer processed
31,457,280 live moves, published 131,072 rows/rank and finished its history.
The full input snapshots were taken before the timer. The sample replays
were performed after it. No profiled or compiling layer entered the median.

| Source | Setup s | Depth 1 s | Backend compile events in depth 1, s | Depths 6 / 7 / 8, s | Median s |
| --- | ---: | ---: | ---: | --- | ---: |
| A, earlier VM | 13.028 | 487.145 | 316.399 | 1.536354 / 1.561385 / 1.463422 | 1.536354 |
| B, resumed | 12.836 | 494.915 | 316.891 | 1.528691 / 1.554928 / 1.457960 | 1.528691 |
| C, XLA sort and paged request spans | 13.154 | 483.514 | 310.988 | 1.415576 / 1.432862 / 1.340174 | 1.415576 |

All three C layers were 113–122 ms faster than their respective B layers.
Median latency fell 7.4%, equivalent to 1.080× throughput. This comparison
measures both changes together. The first layer includes tracing, lowering,
backend compilation and first execution. For C the JAX compilation log
records 190.619 s for `call_owned`, 67.431 s for `select_paged_local`,
30.041 s for `prepare_paged_local`, 10.801 s for `stage` and 8.896 s
for `materialize`. Both processes missed the cache for the main programs.
The experimental K1M cache was saved separately from the notebook kits.

All three measured input frontiers matched A and the archived participant
inputs in both physical and logical bytes. The six sampled cross-rank
histories and their reconstructed state bytes matched A. All 32 pool slots
were free after the search. This verifies every input snapshot and a sample
of output paths. Exhaustive provenance for all three outputs was not checked.

The archived eight-v5e participant median remains 0.858408 s. Its hash64,
peer quotas, selection and rolling history differ from the ordinary port.
C took 1.65× as long. Reaching 0.429204 s requires a further 3.30× throughput
gain. At 49,377,280 dense model operations per parent, C gives 36.58 useful
TFLOP/s over a whole layer, a model-based rate rather than a hardware
counter. The prior four-chip wide160 result and the two K100M notebook
caches belong to their original configurations.

To reproduce C on an installed eight-chip host with the same weights and
loader, use fresh output and capture directories. JAX compilation logging
helps distinguish a cache hit from the first execution.

```bash
JAX_PLATFORMS=tpu JAX_ENABLE_X64=0 JAX_LOG_COMPILES=1 JAX_EXPLAIN_CACHE_MISSES=1 \
PYTHONPATH=src:. python -B benchmarks/beam_cube555_scale_physical_gate.py \
  --dataset "$DATASET" --artgor-source "$ARTGOR" --output "$OUT" \
  --chips 8 --beam 1048576 --parents 256 --shards 16 --rings 16 --final-chunk 4096 \
  --s3-peer-batch-size 4 --packed-frontier-moves --scramble-seed 20261122 --scramble-depth 20 \
  --warmup-limit 32 --full-layers 3 --_capacity-probe --projection-depth 111 \
  --deadline-seconds 1500 --reuse-frontier --paired-frontier-directory "$SNAPSHOTS"
```

The saved comparison is `.tmp/v5e8-speed-20261215/resume-fused-s4/matched-layers.json`.
The two scale reports are in the sibling `results/scale` and `results/speed2`
directories. The per-rank profile analysis is `prior-k1m-rank-timing.json`
and refers to A. The archived participant report remains the paired reference
recorded on December 14.

### 2026-12-15 — paired full-input check and S4 tail sorting on eight v5e

An experimental change grouped two or four ready jobs whenever each whole
sibling fit in 16,384 rows, including fresh siblings just over 8,192 dirty
rows. Local serial and grouped tests agreed on all records and controls.
The physical search still published 1,048,576 rows, released all slots
and reconstructed its sampled paths, but its first full frontier contained
only 1,011,033 distinct states. The control had 1,048,576. Against control,
37,774 logical rows differed at depth 5. Inverting the 30 legal moves on
those rows found only eight parents covering all 240 differing child
patterns. The comparison used all 150 logical bytes per state. The physical
point at which the parent information diverged remains unresolved.

Reverting the broader grouping alone restored all three measured inputs and
the six sampled output paths on the same VM. The 1.386382 s grouped median
is excluded. The control kept the paged balance duplicate check that skips
sorting for zero or one received row, otherwise sorting only a covering
prefix with sentinel padding. The control median of 1.416404 s is close to
C on the previous VM. No speed gain is attributed to the duplicate check.

Paired runs now accept `--paired-reference` pointing at an earlier successful
scale report. Before timing the next layer, the driver compares rank counts,
shape and the existing digests of the ordered logical and storage bytes.
It compares sampled paths after synchronization outside the timer. The check
rejected the archived grouped report before depth 6 and accepted C. The
first comparison run without a reference remains supported. With paired
capture, `--profile-paged-phases` samples the last full layer only and
excludes it from the ordinary median. A trailing candidate XPlane instead
uses `--candidate-trace-after-full-layers 3 --candidate-trace-windows 32`
with four requested layers. It skips snapshot capture on that final layer.

The separate diagnostic XPlane of the rejected variant covered all 32
windows on all eight ranks. The per-ring maximum of named S4 intervals
summed to 496.607 ms. The corresponding total for the nested bitonic
intervals was 308.565 ms. On rank 0 there were 4,032 passes for 112 sorts
on nine planes of 16,384 rows. The source still sorted the dirty tail this
way before merging it into a sorted prefix in a 32,768-row job. These
intervals identify a candidate for replacement. They are overlapping
observations on a different trajectory and cannot predict a speedup.

For B=131,072, a sorted clean prefix and a nonempty dirty tail with a
16,384-row sort span, the service now sends just the dirty rows through
the single-job native S4 sort. The original clean/dirty merge and histogram
commit still run. Unsorted clean prefixes fall back to sorting the full
live extent. The local regression uses 16,900 clean and 8,205 dirty rows,
cross-boundary duplicates, collisions in the high hash half, a cutoff and
poisoned padding. It checks all eight words and the complete score row.

| Run | Setup s | Depth 1 s | Backend compilation s in depth 1 | Depths 6 / 7 / 8 s | Median s |
| --- | ---: | ---: | ---: | --- | ---: |
| Control, original S4 | 12.167 | 494.068 | 325.868 | 1.416404 / 1.434505 / 1.342395 | 1.416404 |
| Native tail, replacement VM | 13.264 | 476.622 | 302.256 | 1.089632 / 1.069486 / 1.019158 | 1.069486 |

Both runs used the same eight-v5e device layout, model, input, runtime
versions, seed and geometry. The original lease had expired. No result
from its unfinished transfer is counted. Across the two VMs, latency fell
24.49% and throughput rose 1.324×. Each timed depth consumed and published
1,048,576 states with ready history and zero recorded compilation events.
The accepted input bytes on depths 6 through 9 include the complete
ordered outputs of depths 5 through 8. All eight sampled cross-rank paths
matched the control, two per layer. All 32 pool slots were free. These
checks do not establish every parent pointer in the full beam.

Depth 9 was measured separately at the existing driver boundaries.
Candidate S1–S5 took 590.42 ms, final selection/routing 80.68 ms, birth
planning 16.60 ms and materialization through readiness 238.22 ms. The
remaining wait for history was 3.22 ms. Its 952.56 ms total is excluded
from the three-layer median. The archived participant's 858.41 ms on
the same first three inputs remains faster, with different selection and
history rules. The port needs 2.49× more throughput to reach 429.20 ms.

To reproduce the native tail measurement with the command above, replace
`--full-layers 3 --_capacity-probe` with `--full-layers 4 --profile-paged-phases
--paired-reference "$CONTROL_JSON"`. For an initial reference use four
ordinary full layers without either option. The control and new results
are under `.tmp/v5e8-speed-20261215/{grouped-s4/results/control,dirty-tail/results/scale}`.
The first eight-chip notebook cache and subsequent AOT archive remain
separate frozen profiles.

### 2026-12-15 — register gathers for 96-byte packed moves

The full-search measurement immediately above refers to `dbbd42ad`.
Its last profiled depth spent 238.22 ms in materialization through the
ready boundary. After numerical search, the same VM ran a paired check of
the local page writer on one v5e chip. Both variants used identical old
arenas and retirement schedules, a donated writer, the 30 real Cube555
moves, 128 rows per page, seed 555 and 262,181 live children.

| Local writer | Compile s | Three synchronized samples ms | Temp bytes | Alias bytes |
| --- | ---: | --- | ---: | ---: |
| Original packed | 0.3163 | 194.890 / 194.882 / 194.884 | 551,424 | 26,255,360 |
| Pallas register gathers | 0.2823 | 52.057 / 52.042 / 52.036 | 551,424 | 26,255,360 |

Median **writer** throughput rose 3.745×. Each variant matched the labelled
permutation oracle for every child. The complete arena, locator and page
IDs also matched between variants. This experiment changed only the
packed-move operation bound into the existing writer. It measured neither
distributed ready-layer latency nor a Kaggle run. The terminal console
observation is preserved in `.tmp/v5e8-speed-20261215/dirty-tail/register-observation.txt`.
The automatic archive started before the writer finished and contains
only the start of that separate log.

The public codec now selects the same operation for TPU calls with 128
rows and at most 128 operation groups. One 8×128 u32 tile keeps independent
children in its eight rows. The source gather, inclusive prefix and word-end
gather stay within a register. The real plan has 58 operations including the
zero sentinel. Other widths, larger plans and other platforms keep the
original XLA implementation. The input and arena remain 24 words per row.

The local interpreted regression checks nonzero padding bits, identity,
mixed moves and the dispatch fallback. The existing two-rank delivery test
also passed with the real Cube555 permutations and the register kernel
forced in CPU interpretation, checking 130 rows per destination, three
surplus rows, complete history words and invalid-parent rejection. A new
full eight-rank compiled measurement with this dispatch is pending.

### 2026-12-15 — integrated packed moves on eight v5e

Source `5e134f98cc28a5b94cf61f1ce9e7cde851d7d402` changed only the
packed Cube555 move implementation relative to the native-tail measurement.
The same single-host profile uses R8, K=1,048,576, S16/B131072, P256,
16 rings per window, peer waves of four, chunk 4096 and one 96-byte arena.
Run the scale command above with `--full-layers 4 --candidate-trace-after-full-layers 3
--candidate-trace-windows 32 --paired-reference "$CONTROL_JSON"` in place
of the phase profiling options. The reference is the native-tail run.

| Production path | Depth 6 s | Depth 7 s | Depth 8 s | Median s |
| --- | ---: | ---: | ---: | ---: |
| Previous packed implementation | 1.089632 | 1.069486 | 1.019158 | 1.069486 |
| Register gathers | 0.912893 | 0.904265 | 0.863242 | 0.904265 |
| Archived participant, different selection/history | 0.858408 | 0.858312 | 0.858558 | 0.858408 |

The change reduced the median time through publication and history readiness
by 15.45% across two VMs of the same type. Setup took 13.151 s. The first
synchronized depth took 494.162 s, including 313.219 s of logged backend
compilation. Each timed layer processed 31,457,280 moves from 131,072
parents per rank and published the same width with no further compilation.
All three ordered input snapshots and six sampled cross-rank replay chains
matched the control. All 32 slots were free at completion. There is no
exhaustive check of the output on depth 8 in the traced variant.

The separate depth 9 native XPlane covered 32 windows and 512 rings on
each of eight ranks. It shows 123.70–140.92 ms of producer modules and
411.63–424.43 ms of consumer modules with no measurable same-chip overlap.
The S3 ICI exchange interval was 13.84–16.72 ms per chip, including waits.
The final MAX vote per ring had 212.024 ms cumulative arrival spread and
3.276 ms from last arrival to last exit. On each ring's latest rank, S4
operations covered 177.159 ms of the spread, including 48.789 ms of native
dirty sorting and 39.503 ms in the merge. On rank 0 the separate ordinal
scatter at `beam_s4_merge.py:293` took 17.021 ms across 112 calls. The
gather on the following line took 5.602 ms. These durations overlap with
the module intervals. The trace layer is excluded from ordinary timings.

Local evidence under `.tmp/v5e8-speed-20261215/register-flow` includes
`results/scale/beam_cube555_scale_physical_gate.json`, `critical.json`
and `scopes.json`. The 0.904265 s result is 5.34% longer than the archived
participant median. The four-chip wide160 result has a different scope.

### 2026-12-15 — one native sort for the bounded 32K sibling

The same VM then ran the same root, model and geometry. For a 131,072-row
resident bank, the single-job 32,768-column branch with a sorted clean
prefix and 1–16,384 new records now sorts the complete bounded sibling.
It skips the separate tail gather and sort, co-ranking, ordinal scatter
and record gather. The one-job tile compactor accepts this span. The
Hash128 collision check, full-width fallback for provenance, grouping,
S4 commit, request 2 and final selection are unchanged. The existing CPU
fixture on 16,900 clean and 8,205 dirty rows passed with the new span,
including all eight output words, neutral padding and the score row.

Use the native-tail phase timing command above, with the same control
JSON as the register build. The two processes used one VM and persistent
cache. The second process logged 73 hit events and 14 misses. The main
consumer and final programs were recompiled, so this is not a warm-start
cache result. Setup took 12.430 s and the first depth took 480.555 s,
including 306.511 s of backend compilation. The main consumer compilation
accounted for 192.574 s.

| Depth, K=1,048,576 | Register gathers and tail merge, s | Register gathers and one 32K sort, s |
| --- | ---: | ---: |
| 6 | 0.912893 | 0.821335 |
| 7 | 0.904265 | 0.803711 |
| 8 | 0.863242 | 0.771585 |
| Median | 0.904265 | 0.803711 |

The median fell another 11.12%. Compared with the 1.069486 s native-tail
baseline before both changes, latency fell 24.85% and throughput rose
1.331×. The new median corresponds to 64.42 useful dense TFLOP/s across
the whole search at 49,377,280 model operations per parent. This estimate
includes time outside inference and is not an MXU counter.

All four full attempts through depth 9 matched the native-tail control
on the complete ordered inputs, including the output bytes of depths 5
through 8. Two cross-rank chains per attempt also matched the control
and replayed to their published children. All four layers had ready
history, 131,072 parents and children per rank, and no backend compile
events. All 32 ring slots were free at the end. The checks cover sampled
provenance and do not establish a new solve-rate result.

The separate phase measurement at depth 9 took 728.00 ms. Candidate
S1–S5 took 517.19 ms, final selection and routing 80.71 ms, birth planning
16.68 ms, materialization through readiness 86.55 ms and remaining history
wait 2.89 ms. The previous native-tail depth 9 spent 238.22 ms in
materialization. Both timings exclude capture and CPU replay. Phase
timing uses existing driver boundaries and stays outside the median.
The native XPlane above describes the earlier tail merge, not this build.

The archived eight-chip participant median on the same inputs is 858.41 ms.
The throughput ratio is **1.068×** with the selection and history differences
described above. The 2× goal still requires 429.20 ms per layer, a further
1.873× increase in throughput. Even the separate candidate phase exceeds
that budget. Evidence is in
`.tmp/v5e8-speed-20261215/register-flow/whole32/results/whole32/beam_cube555_scale_physical_gate.json`
and the corresponding `whole32.log`.

### 2026-12-15 — eight-rank S3 ordinal packing with a paged Cube555 frontier

The trained BF16 run on eight v5e chips uses the previous `056eb43e`
control and the implicit S3 admission and wire packing change in
`beam_external_sort.py`. Two increasing ordinal sorts replace destination
scatters at the measured geometry. The wire keeps its peer gaps and the
full Hash128, score, parent and route words. Both runs use the existing
parent reader, S4, threshold service and surplus-only placement. A separate
reader probe returned exact states, but three aligned slices took 20.574 ms
for scattered parents against 1.679 ms for the original. Neither full
search used the slower reader.

Reproduce the P256 search with the ordinary scale driver. For a standalone
timing, omit the optional comparison file and capture directory. The paired
comparison uses the retained full-input checks in the control JSON.

```bash
PYTHONPATH=src:. python -B benchmarks/beam_cube555_scale_physical_gate.py \
  --dataset "$PAYLOAD" --artgor-source "$ARTGOR" --output "$RESULTS" \
  --chips 8 --beam 1048576 --shards 16 --parents 256 --rings 16 \
  --final-chunk 4096 --s3-peer-batch-size 4 --reuse-frontier \
  --packed-frontier-moves --scramble-seed 20261122 --scramble-depth 20 \
  --warmup-limit 32 --full-layers 4 --projection-depth 111 \
  --paired-reference "$CONTROL" --paired-frontier-directory "$CAPTURE" \
  --candidate-trace-after-full-layers 3 --candidate-trace-windows 32
```

For timing only, remove both trace options and use `--full-layers 3`.
The gate disables immediate solution termination to measure full layers.
All three timed inputs matched the control's complete ordered physical
and logical states. Two cross-rank history chains per timed output also
matched and replayed. All 32 slots were free after the run. Each timed
depth processed 1,048,576 parents and 31,457,280 logical moves, published
131,072 children per rank and finished history with no compilation. Depth 9
with tracing is excluded. Its publication has no paired full-output check.

| Depth | Prior 32K S4 build, s | Native S3 ordinal packing, s |
| --- | ---: | ---: |
| 6 | 0.821335 | 0.786962 |
| 7 | 0.803711 | 0.767447 |
| 8 | 0.771585 | 0.737125 |
| Median | 0.803711 | 0.767447 |

The observed median fell 4.51% across separate allocations of the same
accelerator type. This represents 67.47 useful dense TFLOP/s including
all other search work. The archived participant median is 0.858408 s,
or a 1.119× throughput ratio. The participant uses a different filter and
rolling history. The 2× budget is 0.429204 s. Setup took 13.782 s and
the first depth took 487.755 s, including 312.849 s of backend compile
events (189.864 s in `call_owned`).

The separate XPlane captured 32 windows of 16 rings on each chip. The
summed arrival spread before the last vote was 149.11 ms. On the last
arriving rank, S4 occupied 120.40 ms within those intervals, including
77.88 ms in the 32K sort. The sum from last arrival to vote completion
was 3.27 ms. These nested measurements describe the traced run. They
cannot be added to the ordinary layer times or interpreted as guaranteed
savings.

### 2026-12-15 — 448 parents per ring on the same eight v5e chips

For the second process on that VM, change `--parents 256` to
`--parents 448`, set separate output and capture directories, and replace
both trace options with `--profile-paged-phases`. Keep the same control
JSON, seed, model and 16 shards. The count of logical rings drops from
512 to 293 and the number of 16-ring windows drops from 32 to 19.
The final ring contains 256 parents per rank. The pitch grows from
8,192 to 16,384. The nominal per-shard reservation is 8,192 resident
plus 13,440 local plus 94,080 incoming, leaving 15,360 slots.

| Depth | P256, s | P448, s |
| --- | ---: | ---: |
| 6 | 0.786962 | 0.702294 |
| 7 | 0.767447 | 0.688343 |
| 8 | 0.737125 | 0.656746 |
| Median | 0.767447 | 0.688343 |

The P448 process matched all four full inputs, covering the ordered
physical and logical outputs of depths 5–8 against `056eb43e`. The eight
sampled cross-rank history chains also matched and replayed to the selected
children. All four full layers published K with ready history and no
backend compilation. All 32 slots were free. The timing improvement is
10.31% over P256 in the same allocation and 14.35% over the prior build
before both changes. At 75.22 useful dense TFLOP/s across the search,
throughput is 1.247× the archived participant. A further 1.604× is needed
to reach the 2× goal. This is a full-layer comparison on GCP. The existing
Kaggle notebook and precompiled artifacts retain their original profiles.

Setup took 11.640 s. The first depth took 379.966 s including 209.935 s of
backend compilation. The second process reused the same writable cache,
with 197.881 s compiling `call_owned`. The separate depth 9 took 633.12 ms
including 421.03 ms in candidate processing, 83.37 ms in selection and
routing, 16.55 ms in birth planning, 87.33 ms in materialization through
readiness and 3.27 ms in the remaining history wait. These component
timers are from depth 9 only. The XPlane above describes P256.

The local planner also compares the one-tile directory when the first
two-tile paged eight-rank geometry has less than one 128-lane tile of
nominal slack. It accepts the deeper layout only within the phase budget
and lane work estimate at P256. For that eligible S16/B131072 family,
the default 16-ring, 4096-entry chunk profile then widens to P448 only
when its reserve fits. Only K=1,048,576 was timed. At K=1,048,576, switching from 32 shards of
65,536 to 16 of 131,072 keeps the same total number of bank slots. At
P256 the reserved count per shard is 8,192 resident plus 7,680 local plus
53,760 incoming, leaving 61,440 slots. The runtime still checks real
skew and request 2. The change applies to the automatic plan. Supply
both axes to reproduce a historical run. The physical comparison pins
S16 throughout and does not measure S32. Changing shard count can change
tie traversal. The CPU planning cases include the lower-memory
31-shard fallback for K=1,000,000. The two CPU wire cases cover all eight
words at both pitches with the seven remote spans and their alignment gaps.

Evidence is under `.tmp/v5e8-speed-20261215/packed-window/results/` in
`scale/beam_cube555_scale_physical_gate.json`,
`wider/beam_cube555_scale_physical_gate.json`, `critical.json` and
`gather.json`. The private archive is
`tpubeamsearch/packed-window-20261215/small-reports.tar.gz` in the
project's results bucket. The local S4 filtering experiment is excluded
from both measurements and the public implementation.


## 2026-12-15 — Eight-rank speed, pressure and trained comparison

The ordinary runs below use the public permutation session, a single
packed 96-byte frontier, birth placement, surplus-only state balancing
and a completed host history. The private run folders are below
`.tmp/v5e8-speed-20261215/`. Each speed row refers to a particular
source bundle and its `beam_cube555_scale_physical_gate.json`. Results
across rows do not automatically carry over to a combined build.

### Paired K1M inputs and the critical path

All speed rows used 8 v5e, K=1,048,576, 16 shards per rank, 131,072
entries per physical sibling, final chunks of 4,096 and a peer wave of
four. The start used 20 moves at seed 20261122. Compare ordinary depths
6–8 after the accepted depth-5 frontier. Each layer expands 31,457,280
logical children. Reference inputs and sampled cross-rank replay are
checked outside the timed interval. The separate ninth layer measures
phases or captures a trace. It never contributes to a median.

| Run and variant | Parents | Depth 6 / 7 / 8 (ms) | Median (ms) | First depth / observed backend compile (s) |
| --- | ---: | --- | ---: | ---: |
| overlap-final, scale | 448 | 679.28 / 627.88 / 610.52 | 627.88 | 488.26 / 320.22 |
| overlap-final, extra S4 filtering | 448 | 684.65 / 627.37 / 620.43 | 627.37 | 362.71 / 198.61 |
| trace-p448, control | 448 | 683.86 / 630.63 / 614.86 | 630.63 | 487.50 / 315.84 |
| trace-p448, p512 | 512 | 592.66 / 546.86 / 523.98 | 546.86 | 365.27 / 198.93 |
| s4-ordinal, single 32K sibling | 448 | 608.51 / 546.62 / 535.95 | 546.62 | 496.85 / 319.12 |
| wave-scatter, issue outgoing data before incoming counts | 448 | 677.34 / 625.52 / 609.11 | 625.52 | 496.61 / 325.90 |

Each paired variant passed the recorded comparisons. The additional
S4 filter lost on two of three layers and stays out of the engine.
The exchange change was smaller than the variation between the two
P448 controls. It preserves separate receive counts, bounded spans,
semaphores and completion waits. The single-sibling sort packs a
34-bit prefix of Hash128, score, parent, route and source ordinal into
three unsigned 32-bit keys. It gathers the full eight-word records,
verifies monotonicity of the complete hash and uses the previous exact
sort on inversion or unsupported fields. The 32K change cut the phase
timed S1–S5 interval from 415.06 to 349.12 ms at depth 9. The selector
and routing boundary was 75.26 and 75.27 ms respectively.

`trace-p448/critical.json` covers 19 windows and 293 ICI exchanges on
each rank. Rank 0 recorded 123.633 ms producer and 276.515 ms consumer,
400.147 ms combined with rounding. No same-chip overlap was observed.
The S3 exchange interval there was 12.690 ms including waits. At the
third rendezvous, summing the earliest-to-latest arrival differences
over rings gave 131.461 ms, with 1.871 ms from the last arrival to
completion. Within that spread, the last rank spent 107.064 ms in S4
including 74.983 ms in its 32K sort. Those nested intervals are already
part of the critical path. The trace-instrumented 44.5 s layer includes
the profiler and is excluded from ordinary timing.

P512 produced 256 rings in 16 windows with 16,384 candidate lanes per
source. Its nominal reserve used 8,192 resident, 15,360 local and 107,520
incoming slots per shard. The runtime still checks skew before writes.
Depth 9 took 378.10 ms in S1–S5 and 30.24 ms in selection and routing.
P448 and P512 had identical request tables on this layer. The full
schedule had 918,136 remote requests in six epochs, 14,690,176 logical
bytes and 14,739,456 tile-rounded bytes. The surplus schedule covered
42,958 children and 39,480 remote requests in three epochs, 631,680
logical and 645,120 tile-rounded bytes. These are request payload sizes.
The timing difference cannot be attributed to fewer final requests.
Hardware ICI traffic and MXU idle counters remain unmeasured.

### Exact pressure and quality

`r8-pressure-wide/pressure-result/owned-pressure.json` passed on all
eight chips. Four ranks were empty. After an exact cross-bank threshold
of 2, round 18 rejected 384 incoming records at limit 383. The accepted
sibling counts remained 2 and 1. Retry with 383 completed 18 rings,
including the second consumer window. The published parents were
(source 1, owner 2, destination 0, parent 2053) and (3, 2, 4, 2053).
The test is in `benchmarks/beam_owned_pressure_physical_gate.py`.

The [profile matrix](TPU_SUPPORTED_PROFILES.md) separates raw-key,
fixed-key and solution quality evidence. The trained CUDA comparison
uses the native two-T4 result from private kernel 152337795 v1 and
`wave-scatter/small-reports/quality/tpu-panel-report.json` from two
v5e ranks. All 24 paths passed CPU replay, with 12/12 matched lengths
and 8/12 identical paths. The model difference is visible already at
the embedding table in the separate CPU diagnostic.

On the previously matched frozen full layer recorded on 12 December,
51.77583075328 useful TFLOP per input divided by host-ready time gives
14.77 TFLOP/s on 2 T4 (11.36% of nominal FP16 peak) and 72.86 TFLOP/s
on 4 v5e (9.25% of nominal BF16 peak). The isolated score-key endpoint
gave 13.94% and 45.71%. These count logical Dense work only.

### Working width

`r8-pressure-wide/results/scale` ran K=236,978,176 with S32, B1,048,576,
P256, 16-ring windows and file-backed history. The seventh layer had
29,622,272 parents on each chip and published all K in 253.144344 s
without compilation. The sample replay was exact and all 32 slots
were free. Allocator peak was 9,576,722,944 B on the busiest rank.
Setup took 13.963 s. The first depth took 557.961 s including 369.087 s
of backend compilation. The previous S64/B524288 run took 385.514 s
at this width on an earlier build. The difference includes code changes.

The measured seven-layer prefix took 900.643 s. Adding setup and 104
full-layer estimates gives 27,241.617 s, about 7 h 34 min over 111 depths.
At five retained bytes per record the projected payload is
125,652,221,145 B plus filesystem overhead. This is a GCP estimate for
a fixed horizon and requires sufficient storage. The Kaggle notebook's
short replay does not test that amount of history.


### Eight-v5e combined search and standalone executable reuse

The integrated source is in commit `19bf513f`. The default P512 run combines
the packed ordinal sort, the guarded retirement key, disjoint outbound
DMA and the one-arena materializer. The second arm changes only input
feature extraction via `TPUBS_EXPERIMENTAL_WORD_FEATURES=1`. It reads
compact words in the window producer. This option is off by default.

| Run | Depth 6 / 7 / 8 (ms) | Median (ms) | Setup (s) | First depth including compile (s) | Backend compile (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| wave-notebook/scale, ordinary | 577.69 / 531.81 / 507.19 | 531.814 | 12.190 | 482.608 | 316.873 |
| wave-direct/scale, word features | 568.53 / 520.26 / 498.81 | 520.264 | 13.737 | 501.942 | 333.461 |

Both runs had 16 windows of 16 rings on every full layer. Both matched
the paired input check, completed publication and sampled byte replay,
and drained the 32 slots. The archived participant median of 858.408 ms
gives 1.614× and 1.650×, with different selection and retained history.
The direct variant is 91.060 ms over the 429.204 ms target. It won on
all three inputs. A single pair per input cannot establish the variance.
Dividing the same 51.776 useful Dense TFLOP by the full layer gives
97.36 and 99.52 TFLOP/s, or 6.18% and 6.31% of the nominal BF16 peak
of eight chips. These are workload ratios, not measured MXU occupancy.

The extra ninth layer ran with phase barriers. On the ordinary path
it took 497.38 ms, including 366.19 ms in candidates, 25.61 ms in
selection and routing, 15.37 ms in birth planning and 63.28 ms in
materialization. Waiting for history took 2.94 ms. The direct path
took 488.24 ms overall, including 358.85 ms in candidates. The prior
P448 trace found only 5.55 ms in three votes after the last chip joined,
summed over 293 rings. Removing votes would leave the S4 work and move
the wait to another collective. Genuine device overlap remains open.

The first combined launcher (`wave-fusion`) requested incompatible
capture and trace options and produced no timed layer. Later runs kept
phase measurement outside the three timing samples. The separate 32-ring
attempt in `wave-direct` stopped in validation before compilation because
the shipped scheduler admits at most 16 rings per window.

### Two full 300-million-parent searches

Both used 8 v5e, S64/B1048576, 16 rings, peer waves of four,
4,096-row final chunks, a paged 96-byte frontier and five-byte disk
history. The fixed scramble had 4,096 moves at seed 20261204. The only
Python source difference between these bundles was the K=1,048,576
default P512 choice. Both jobs pinned K=300,000,000 and their own P.
Thus the new small-width branch was inactive. This pair also predates
the integrated outbound DMA change. Compare these two arms to each other.

| Run | P | Setup (s) | Cold depth 1 / backend (s) | Depth 8 (s) | Max rank allocator bytes | Projected wall time for 111 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| wave-geometry | 448 | 13.325 | 586.169 / 396.656 | 358.281228 | 11,800,146,944 | 10:37:47 |
| wave-bank-p256 | 256 | 13.704 | 592.751 / 397.427 | 412.386996 | 11,789,646,848 | 12:12:29 |

Each chip began and ended the measured layer with 37,500,000 records.
Both jobs scored 9 billion live children, passed the sampled byte replay
and had ready history, 32 free slots and zero compile events on depth 8.
P448 took 13.12% less time at this width. This compares complete searches
at two ring sizes. Different grouping can affect the active threshold
and tie provenance. Exact equality of all 300 million records across
these two runs was not tested.

The P448 projection is 13.325 + 1,351.185 + 103 × 358.281228 seconds.
P256 is 13.704 + 1,459.812 + 103 × 412.386996 seconds. Both retained
4,292,879,665 bytes through depth 8 and would need 158,792,879,665
payload bytes by depth 111 plus filesystem overhead. Single measured
full layers leave no spread estimate. The 111-step horizon is empirical.
The time-only frontiers among measurements are K=236,978,176 within
nine hours and K=300,000,000 within 11.5 hours. These estimates do not
establish absolute maxima, available Kaggle disk or wall time in Kaggle.

After selecting the sibling layout the host planner now widens P256
to P448 on the same automatic S64/B1M family when the balanced resident
is above 524,288 and at most 585,938. The latter is the measured upper
occupancy, including frontier alignment. It still checks the full local
and seven-peer reserve, obeys explicit pins and keeps the previous plan
for the maximum-width query. The regression covers the selected layout,
an explicit P256 and the next wider tile. This host-only policy update
postdates the frozen executable kit. The kit's fixed K100M profile
continues to use P256 and is distributed with its exact input archive.


### Frozen S32 K100M notebook

The input ZIP in `19bf513f` supplies `source.tar.gz` with digest prefix
`d6931acb`. The precompiled profile uses Python 3.12, JAX and jaxlib
0.10.2, libtpu 0.0.42.1 and zstandard 0.25.0. The eight-chip fingerprint
is 4820510258993224468. Its static profile is S32/B524288, P256, window
16, peer batch four, packed moves and 4,096-row chunks. Loading the
separate owned AOT executable is part of this profile.

On Google Cloud the export process took 557.337 s (537.621 s search).
The subsequent backend-cache build took 81.495 s. A new process with
the resulting trusted archive in a fresh writable cache took 63.017 s,
including 30.259 s search. The owned program loaded, 72/72 required
cache keys hit and the search compiled no new programs. Row 40 reached
the target via `f1,-f3,f0,d0` and passed CPU replay. There were 17,790
live states in the last published frontier. The result measures startup
and correctness on a short search at capacity K100M.

Kaggle Datasets recursively expanded the uploaded archives on the first
import. The second dataset revision retains both byte streams under
filenames ending in `.bin`. The only change in the import notebook is
attachment discovery, which still rejects ambiguous inputs. The two
forms pass the actual notebook loader with the bundled public API. This
packaging fix does not regenerate the source archive or compiled seed.


### Rejected 32-ring experiment

`wave-compact` ran two experiments with the same direct word inputs and
an alternative two-key sort. W16 passed the three paired inputs, sample
replay and slot drainage, with a median of 519.969 ms (567.36 / 519.97 /
498.81). This improves on 520.264 ms by less than 0.3 ms. The two-key
code was kept out of the release.

W32 bypassed the 16-ring limit only in that experimental build. Both
arms published 30, 736, 17,790, 428,613 and 1,048,576 states. The paired
input check rejected the W32 frontier before the depth 6 timer. Its
logical digest starts with `4f4355d2`, compared to `8f0670ec` in W16.
The two local captures were compared on the TPU host before teardown.
Both had 1,048,576 unique 150-byte states. Their intersection contained
1,048,567 states, so nine in each set differed. 498,004 ordered rows
differed, starting at zero-based row 128,916. All W32 rows were valid
permutations. This is a real selection difference, beyond padding and
order. There was no eligible W32 timing. The first divergent stage
inside the producer or selection has not been isolated. A future study
should compare fixed 16-ring scorer batches under both consumer widths
before changing the neural batch shape.

The supported scheduler limit stays at 16. Both the geometry planner
and scale CLI now reject unsupported windows before preparing a search.
The direct CLI check returned 2 for `--rings 32`. The default and an
explicit 16 still produced the same accepted geometry. The frozen
notebook calls the existing 16-ring path.


### 2026-12-15 — Eight-rank P512 profile and paired changes

The [completion plan](TPU_R8_COMPLETION.md) uses the three paired, full
K=1,048,576 Cube555 inputs from depths 6–8. Every comparison here includes
ready history, 8 × 131,072 parents, 31,457,280 live children and
33,554,432 storage lanes. The runs use 16 shards per rank, two siblings
of 131,072 rows, 512 parents per ring, 4,096-row chunks, packed moves,
peer waves of four and one packed96 arena. All times exclude input dumps,
profile capture and host verification. The first-depth and compilation
columns overlap. Setup and first depth are outside the warm median.

| Run | Depths 6 / 7 / 8 (ms) | Median (ms) | Setup / first depth / backend compile (s) |
| --- | --- | ---: | --- |
| wave-direct, W16 control | 568.53 / 520.26 / 498.81 | 520.264 | 13.737 / 501.942 / 333.461 |
| direct-critical, W16 control before profiling | 571.85 / 523.50 / 501.02 | 523.502 | 14.099 / 492.183 / 321.100 |
| fast-balance, direct response slots | 562.76 / 515.78 / 495.45 | 515.776 | 13.566 / 489.677 / 318.293 |
| split-score, W32 transport with W16 scorer halves | 566.62 / 517.45 / 496.59 | 517.449 | 10.753 / 502.599 / 326.176 |
| route19, two-key S3 with prefix collision fallback | 575.77 / 527.70 / 505.43 | 527.698 | 13.377 / 489.360 / 318.826 |

Results are under `.tmp/v5e8-speed-20261215/<run>/` in the scale report.
All three timed depths in each row had zero backend compilations,
full input and output, the expected logical frontier digest, ready
history and two sampled cross-rank paths per layer. The terminal replay
was exact and all pool slots were free. These checks cover input bytes in
order and sampled provenance. They cannot prove every history byte.

Direct 150-label feature extraction is selected for the public paged
parent-Q K1M/R8/P512/W16 profile. S2 still receives 160 bytes including
its zero tail. `TPUBS_EXPERIMENTAL_WORD_FEATURES=0` retains the previous
decoder. The raw factory and other automatic shapes keep their default.
The fast-balance experiment routed each response directly to its stable
peer and subepoch slot. In the separate depth-9 measurement, materialization
fell from 62.288 to 59.510 ms. The measured scope includes readiness.
The code keeps the previous implementation outside the verified packed
R8 layout. The recipient still checks source, owner, move and target.
Local retirement and the ready/ACK protocol are unchanged. The local
regression covers a full chunk plus a tail, padding and an invalid final
record which must suppress the first transfer too.

The `route19` experiment sorted a 24-bit hash prefix, 7-bit route,
19-bit score and 14-bit ordinal. An alias among distinct hashes triggers
the complete comparison. It passed the forced-collision CPU checks, then
lost on every TPU input. The wider production comparison stays in place.

#### Scorer shape and the nine changed states

The `split-score` control kept the 32-ring experimental consumer from
`wave-compact` and split each rank's inference into two calls of 8,192
parents. It compared both scorer shapes at depth 5 outside timing.
`scale/window-s1.json` covers 428,613 parents and all 12,858,390 live
moves. The 150-byte inputs were identical. Raw Q differed in 839 positions
and 839 integer keys differed. The first difference in ring/source/parent/move
order was ring 3, source 3, parent 1,847, move 0, live ordinal 424,050.
The narrow call returned 30.625 (key 31,360) and the wide call 31 (31,744).
The split version restored the reference frontiers through the measured
layers. This localizes the first measured difference to inference before
S2 selection. It does not identify the responsible Dense or reduction.
The 517.449 ms median is close to W16 timing variation and the two-key
S4 experiment also differs from the production code. Keep the W16 guard.

#### Critical path including pressure retries

The direct-critical search completed. Its auxiliary fixed-three-vote
script then exited 1 because the second window contained 52 votes. The
native 250,525,190-byte XPlane was replayed offline. The integrated
[analyzer](../benchmarks/beam_candidate_xplane_summary.py) matches each
exchange to its preflight and two later votes, allowing exactly four
additional votes for a completed pressure retry. It reports pressure
coverage only when all device timelines have matching ring IDs. The
original trace and the older auxiliary failure are preserved.

Every chip covered all 16 windows and 256 exchanges. Each chip performed
784 votes. Request 2 occurred on zero-based rings 18, 42, 93 and 194.
The table is for rank 0 on the instrumented ninth depth. Each nested
interval is already included in its parent.

| Scope | Device time (ms) |
| --- | ---: |
| Producer modules | 126.641 |
| Consumer modules | 227.283 |
| Producer + consumer union | 353.924 |
| S3 exchange including waits inside consumer | 6.093 |
| Four pressure paths inside consumer | 119.465 |
| Dirty drain before first extra vote | 55.886 |
| Exact Hash128 A/B score union before second extra vote | 33.081 |
| Threshold publication and clean drain | 29.584 |
| Reserve recheck | 0.006 |
| Four groups of four extra votes, including waits | 0.908 |

The exact union includes 16.103 ms in scatter and 9.991 ms in the
score merge. The last regular vote's cumulative arrival spread was
9.809 ms, with 6.042 ms of S4 on the late ranks inside that spread.
The three regular votes combined took 4.839 ms from last arrivals
to completion. On this profile, dirty and clean processing under
pressure dominate the earlier S4 load imbalance. The diagnostic
53.426 s wall time includes profiling. It is excluded from the speed
comparison. No transfer byte rate is inferred from these intervals.

### 2026-12-15 — Bounded pressure drain and direct balance

`drain-live` uses the direct input and response paths above. With the
same 8-v5e inputs, resident storage, reserve, exact threshold, final
selection and history, the only additional experiment is the S4 drain.
The materializer, S3 grouping and model are unchanged from fast-balance.

| Depth | Fast balance (ms) | Bounded drain (ms) |
| --- | ---: | ---: |
| 6 | 562.76 | 504.92 |
| 7 | 515.78 | 458.85 |
| 8 | 495.45 | 437.11 |

All four full inputs, including the one before the separate phase profile
on depth 9, matched the reference logical and padded frontier digest.
Each layer published K, had ready history and completed sampled cross-rank
replay. All 32 slots were free. Setup took 12.837 s. Depth 1 took
494.624 s including 321.417 s observed backend compilation. There were
no backend compilation events on the measured layers. Allocator high
water was 1,843,098,112 bytes. The median fell by 56.922 ms to
458.854 ms. This is 1.871× the archived 858.408 ms comparison.
The separately synchronized ninth layer took 428.278 ms including
301.471 ms in S1–S5, 25.562 ms in selection and routing, 15.390 ms in
birth planning, 59.791 ms in materialization, 1.920 ms in publication
and 2.805 ms of outstanding history transfer. Using that depth as the
median would incorrectly claim the 2× target.

The bounded path enumerates only pending physical siblings in shard
and A/B order. It stages at most 16,384 or 32,768 records per job,
uses the existing full-hash-checked winner sort for dirty input and
the ordered-run filter for clean input, then commits the new histogram
version and count. The fallback handles larger live ranges, invalid
controls and epoch limits. The distributed request, exact A/B threshold,
reserve retry and publication checks are unchanged. The release gates
this path on the ordinary R8/P512/S16/B131072 capacity plan and rejects
invalid selectors from the shortcut. The experiment used a broader
static selector. The release gate is covered by the
[CPU Pallas comparison](../tests/test_beam_r8_pressure_drain.py) with
the general drain, including parent64 and both sibling versions.

### 2026-12-15 — Paired batched pressure histogram

The first `batch-union` bundle mixed an older frontier gather with the newer
scheduler and stopped at import, before the search. The corrected
`union-abi` archive ran the ordinary CLI after an import check on the
packaged source. Of the 137 included Python modules in `src/tpu_beam_search`,
only `beam_histogram_snapshot.py` differed from the published `6f33d61`
checkpoint, ignoring line endings. This is a comparison with `drain-live`,
whose release guards were tightened when publishing that checkpoint.

The trial combines 16 local shard unions in the pressure histogram when
both clean runs on every shard fit 16,384 entries. The 48-bit prefix and
15-bit slot number give a compact sort key. A live maximal key sorts
before padding. Distinct full hashes that share the prefix force the
general union. The strict input order check rejects a duplicate within
one sibling. Across siblings the lower score contributes once. The
experiment keeps the original full-width path for larger runs and keeps
the same global threshold and admission protocol.

| Depth | Bounded drain (ms) | Batched union (ms) | Change (ms) |
| --- | ---: | ---: | ---: |
| 6 | 504.92 | 523.14 | +18.22 |
| 7 | 458.85 | 479.57 | +20.71 |
| 8 | 437.11 | 457.90 | +20.79 |

All four paired inputs matched the reference and every full layer had
ready history, exact sampled replay and zero backend compile events.
All eight sampled route chains matched the bounded drain through depth 9.
All 32 slots were free. Setup took 13.441 s and the first depth took
500.952 s including 329.643 s of observed backend compilation. Allocator
high water was 1,848,370,688 bytes. The separate depth-9 profile measured
451.623 ms with 321.104 ms in S1–S5, up 19.633 ms from the corresponding
bounded-drain phase. These measurements do not isolate the time spent
in the extra sort, verification or fallback.

Reject the batched implementation. Every timed layer regressed and
the median rose from 458.854 to 479.568 ms. Keep the bounded drain and
the existing exact per-shard histogram. The paired reports are under
`.tmp/v5e8-speed-20261215/{drain-live,union-abi}/` in the scale outputs.
The best verified ratio is 1.871× on this eight-chip comparison. The
remaining gap to the 429.204 ms target is 29.650 ms per median layer.
