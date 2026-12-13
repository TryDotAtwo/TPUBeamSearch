# Whole-architecture TPU port acceptance ledger

The user's completion condition is the whole architecture plus a GPU/TPU
comparison, not isolated kernels. No complete-port or performance claim yet.

Current status, 2026-11-18: a live GitHub API recheck found `main` at
MultiGPUBeamSearch `7583717a1089809d526d880d0ea3e34f2afac0da`, 17 commits past
the `9bbf23d17ac05a70d0d854e409f6d646bcc4fa51` refresh. Those changes are in
CNOT/Rust integration and documentation; all five permutation CUDA stream
files have identical blob hashes to the 9bb pin. The intervening Stream 4
dirty-merge option predates that pin, is off by default and has no accepted
full-step gain; it is not the TPU target. Details and hashes are in
`docs/research/2026-11-18-upstream-refresh.md`. The R10 v5e-4 probe passed one
forced S3 refusal after a real pre-S3 S4 commit and found unchanged A/B
histogram rows on all ranks. The stricter R11 rerun then failed: only
`hist_active` differed, with lane 0 on ranks 0 and 2 changed; the other 26 array
fingerprints matched. The decoded selectors and raw artifacts are in
`docs/research/2026-11-18-v5e4-s4-histactive-r11.md`. R10 therefore did not
establish selector rollback. The R14 diagnostic overlay is pinned to all 143
R11 source paths and hash-verified locally; its physical run is not done.
No TPU VM is active; `tpu-vm list` is empty and the only queued resource is
suspended. Its describe reports `maxRunDuration=36000s` and
`terminationTimestamp=2026-11-18T04:07:33.748699080Z`, after a
`2026-11-17T18:07:02.605342921Z` creation, so it reached the full ten-hour
maximum. At `$0.60` per chip-hour, that adds about `$24` for the four TPU chips.
Together with the previous `$105.63` TPU-only estimate, the rate-based total is
about `$129.63` of the `$130` ceiling before ancillary charges. This is not an
invoice; actual billing and credit attribution remain unverified. No new paid
run has been started. The S4-during-peer-DMA path's
matched benchmark remains 2.2362% slower, so it stays experimental and
disabled. Full architecture and end-to-end CUDA/TPU acceptance are still
open. See also
`docs/research/2026-11-18-v5e4-s4-rollback-after-commit.md`.

## TPU Builders allocation and capacity notes

The [November 16 award email](https://mail.google.com/mail/u/?authuser=vanya.litvak%40gmail.com#all/1a1e4f6d4a4968ff)
confirms that $1,000 in GCP credits was applied to the project's billing
account, usable for 365 days starting November 16, 2026. The email says a pool
of Flex-start TPUs was reserved for the program.
The linked Builders guide clarifies that Flex-start capacity is shared among
Builders in specific zones; when allocated, a TPU request is assigned to the
project for its exclusive use. The guide recommends Flex-start for up to
seven uninterrupted days and says Spot can use the same pool at lower cost,
with preemption risk. It lists v5e in `us-west4-a` through the legacy queued-
resource API and warns that provisioning can fail with backend `Code 13`.

There is a documentation distinction to preserve: the Builders guide says
Spot uses the same capacity pool as Flex-start, while current general Cloud
TPU documentation describes Flex-start as a dedicated pool and Spot as
discounted excess capacity. Treat the Builders guide as the program-specific
allocation guidance; availability equivalence across the two modes remains
unverified. R11 itself ran on Flex-start, not Spot. Current published prices
for `us-west4` are $0.60 per chip-hour for Flex-start ($2.40/hour for v5e-4)
and $0.342218 per chip-hour for Spot (about $1.37/hour for v5e-4); Spot pricing
is dynamic. Sources: [TPU Builders Getting Started Guide](https://docs.google.com/document/d/1u2W79sxupb1Nm53zONbsnjyHzwcjuu-76urThl-MhRs),
[Cloud TPU pricing](https://cloud.google.com/tpu/pricing), and
[Spot TPU pricing](https://cloud.google.com/spot-vms/pricing).

The $1,000 credit award does not change the authorized $130 experiment-spend
ceiling. Actual billed usage and credit attribution have not been reconciled;
the existing conservative estimate leaves no safe room for another physical
run. No instance is active and no new TPU request has been submitted.

A source-bound v5e-4
session subsequently checked two 128-lane transport rounds at 129 and 255 moves
with cross-tile duplicates and forced pressure against CUDA kernels run
serially on one GPU. It also checked a tied-score 524,288-position input,
full synthetic K2 first-solution searches with 34 and 255 moves, and the
trained 20-move Megaminx case at beam 16,384. The receipts and precise limits
are in `docs/research/2026-11-15-many-move-port-design.md` and
`test_results/v5e4-many-a1b3129f/`. The physical node and queue were deleted.
This is not an end-to-end multi-GPU CUDA/TPU parity or performance acceptance.
The older entries below describe earlier snapshots and must be read as history.

Three consecutive fixed-score depths now also agree with the pinned CUDA
S2/S3/S4 and final-materialization kernels for all 192 selected records per
depth; final histories independently replay to their states. Four physical v5e
devices carry the published frontier between depths. The CUDA side used one
GPU with four serial virtual ranks and host global selection, not the original
multi-GPU dispatcher or NCCL. The source-bound physical receipt is
`test_results/v5e4-four-7d74bf55/verified-cuda-four-rank-three-depths.json`.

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
| S1 MOVE_COUNT score producer | existing inference engines only | exact selected-model integration, quantization without HBM float-Q |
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

### 2026-11-06 — pinned CUDA main, response packing and logical A/B selection

The September hardware archive isolates a byte-lane mismatch in the wire-to-planes
adapter. The updated adapter replays the archived input locally. Final selection
now merges both clean banks per logical shard and computes a fresh global cutoff.
Online S5 takes the maximum of the two physical CDFs before summing across
disjoint domains. Six current single-GPU CUDA cases have recorded inputs,
metadata winners, thresholds and output ordering. The CPU simulator matched all
33 response epochs across eight logical ranks. A complete two-rank FINAL also
replayed the published frontier and history at 150/160/256-byte geometry.
The next hardware check is an eight-v5e execution of the corrected adapter,
composed exchange and full depth.
[Implementation and evidence](research/2026-11-06-cuda-main-parity.md)
· [Native CUDA fixtures](../tests/fixtures/cuda_logical_union/one_rank.json)
· [Eight-rank CPU replay](../test_results/beam_ab_parity_20261106/cpu_response_epochs.json)

### 2026-11-06 — pre-S3 admission and pressure threshold

The multi-rank stream round agrees on 0/1/2 before local or incoming appends.
Pressure flushes both banks under the old cutoff, computes the global K-th
score over each logical A/B union, then flushes under the published cutoff.
Admission checks the configured local batch plus the receive slot on every
logical shard. It includes empty senders and rejects irreducible ties before S3.
The rank-local native oracle exposes the two physical sweeps, threshold slots,
queue choice and receive boundaries on a single RTX 3070 Laptop.
[Implementation, replay and hardware scope](research/2026-11-06-pre-s3-pressure.md)

### 2026-11-14 — bounded model search on four physical v5e chips

The checked publication API now splits actual addressable rank shards into
single-device final states before history export. BF16 MLP scoring, expansion,
pressure, final selection, publication and history replay are connected in
`beam_search_api.search_model_frontiers`. A one-parent/three-empty-rank search
and a full-frontier two-layer search reached and replayed their goals on v5e-4.
For the one-parent case an independent oracle checked all unique states in both
layers. A 32,768-slot model fixture and a 131,072-slot fixed-score fixture
triggered the full-buffer threshold path on every rank and matched their
respective host oracles. These do not establish CUDA parity or throughput.

The 120-class tiled hash also matched an independent byte oracle on four v5e
chips. A real Megaminx graph and an exported trained FP16 Q model, converted to
BF16 for TPU, solved and replayed a two-move scramble. Model dtype conversion
and the small puzzle depth mean this does not establish ranking or solve-rate
parity against the native FP16 GPU implementation. Physical source hashes,
logs and further test scopes are in `test_results/v5e4-depth2-20261114/`.

### 2026-11-14 — multi-tile frontiers and native command-line inputs

The bounded API allocates frontier, history and coverage tiles according to
the requested beam instead of stopping at 128 rows per rank. On one four-v5e
node, a synthetic two-layer test retained and replayed 1000, 8192, and finally
32,768 global rows, including 8192 rows per rank. Its model assigns identical
scores and its first depth had 65,536 candidate slots in the largest case.
The native export loader and CLI separately solved an eight-move Megaminx
scramble with a trained model converted from FP16 to BF16. These are bounded
correctness tests, not end-to-end CUDA parity or throughput claims. Exact
source manifests and scoped evidence: `test_results/v5e4-wide-20261114/`.

### 2026-11-14 — bounded K1/K2 search integration

The main API and CLI now optionally build the K1 inverse neighborhood and K2
suffix table from the supplied goal, generators and Zobrist words. The model
depth forwards those tables to the candidate round. All recorded hits are
reconstructed across rank histories, projected through the suffix, checked
against the K1 hash and replayed to the actual goal. A detected Hash128
collision is never returned as a solution; if no recorded hit replays, it is a
depth error. K1 lookup's program identifier was moved outside a nested Pallas
loop after an outer-JIT failure.

Single-rank Pallas interpreter tests completed one fixed-score depth with K1
and with K1/K2, including solved-record replay. Both compositions were also
abstractly lowered for four v5e devices. Those are local checks, not physical
execution of this source. The K2 scan is statically unrolled, and table and
solved-record capacities remain bounded. The exact physical test outcome and
frozen sources belong in `test_results/v5e4-touch-20261114/`.

The first four-v5e physical compilation of K1 failed: Mosaic could not prove
that a dynamically selected HBM DMA start was a multiple of 128. The failed
source snapshot, log and four-device inventory are retained in that directory.
The current source masks the low seven offset bits and marks the resulting
offset as a multiple of 128; a multi-tile lookup passed in the Pallas interpreter
and the hint appears in the abstractly lowered Mosaic module. These checks do
not yet establish physical compilation or execution. Source review also found
that CUDA supports K2 without K1. That mode now has local candidate, full-depth
and replay tests, but it likewise lacks a physical execution result.

### 2026-11-14 — physical K1 pass and K2 compiler abort

The snapshot in `test_results/v5e4-touch2-20261114/input-bundle.tar.gz`
(SHA-256 `c141f5c088b1527947b8a80b90592c6e38d38a116b2ace80e5afa750e40beb42`)
ran on four distinct TPU v5e chips. The first case expanded 256 parents per
rank, 2,048 candidate slots total, with K1 radius one. It found moves `(1, 1)`
from rank 2, parent 128 and independently replayed them to the goal. Its K1
table covered 512 words across four 128-word HBM tiles.

The next K1+K2 case aborted in the native compiler in `VectorLayout::join` /
`inferElementwise` at 05:32:27 UTC. The report remained `running` because the
process could not flush after the abort; the external timeout later killed the
process with exit 137. The failing K2 expression is not isolated. The K2-only
case was prepared but not executed. This is not K2 hardware acceptance or a
performance measurement. The current source subsequently changed host-side
solution selection to prefer CUDA's shorter total path and metadata tie order,
so the archived hardware source and current tree are not identical.

`validation/verify_v5e4_touch2_evidence.py` checked all 117 bundled source
entries against the report and all eight downloaded result objects against GCS
lengths and MD5s; `integrity-check.json` records the outcome. Cloud audit events
show the TPU-side guard requested deletion at 05:34:32 and the operation
completed at 05:38:30; local DNS had failed during this interval. The node,
queued resource, guard queue and bucket were confirmed absent, and the
temporary IAM binding was removed. The conservative catalog bound for six
runs' TPU READY charges is $9.834843; actual billing, credits and small non-TPU
charges have not been established.

The current K2 code exposes its unchanged immediate/suffix composition
expression as a separate Pallas operation. The isolated probe runs projection,
composition, merge, K2-only and K1+K2 in separate bounded subprocesses,
preserving partial reports after a native abort. This is preparation for a
future physical diagnostic, not evidence that K2 compiles.

### 2026-11-14 — scalar child scoring, local acceptance

The native one-output MLP path scores each generated child in parent-major,
move-minor order and adds `STREAM1_SINGLE_OUTPUT_SCORE_OFFSET = 3.0f` before
clamping and quantization. Its final scalar head accumulates in FP32 instead
of rounding the head matrix to BF16 first. The bounded TPU API now detects a
one-output head, materializes the padded children, and applies those rules;
the original per-parent, per-move model path is unchanged. CLI loading now
takes the puzzle move count independently from the scalar model output width.
The TPU FP32 reduction order is not guaranteed to match the CUDA scalar loop.

Focused CPU/Pallas-interpreter score and CLI tests passed, as did abstract
four-v5e lowering. An independently computed 8,192-score CPU fixture matched
every key and zero padding (`local_scalar_score_large_20261114.json`). The
scalar model's complete one-rank interpreted depth matched an independent
fixed-score depth across all outputs (`local_scalar_depth_retry_20261114.xml`).
An earlier attempt hit a local JAX `SystemError`; the unchanged fixed-depth
control and isolated retry passed. Neither execution is physical TPU evidence.

The initial `v5e4-scalar-preparation-20261114.json` describes a prepared
32,768-candidate fixture, not a physical run. At that point child tensor size
scaled with padded parent count times move count. The subsequent optional
bounded-inference path and revised physical fixture are described below.

### 2026-11-14 — replayed solution collection, host integration

The bounded API and CLI now expose `solution_mode=collect`,
`collect_extra_depths`, and `max_collected_solutions`. Each solved depth is
independently replayed and ordered using CUDA `SolveBucketRecordLess` before
path deduplication and capacity enforcement. The host continues through the
extra-depth window and reports capacity, window, frontier exhaustion or depth
limit. The shortest accepted path remains the primary result. In the API's
multi-root extension, identical move sequences from distinct initial frontier
entries remain distinct. An initial goal returns at depth zero. The existing
128-record-per-rank per-depth device limit remains fatal on overflow.

The replay, comparator, deduplication, control validation, CLI depth-zero
behavior, and real host loop with stubbed device/publication boundaries passed
local tests (`local_collection_host_20261114.xml`). This does not validate a
physical TPU run. `validation/tpu_v5e4_collect_search.py` prepares a larger
four-rank, two-depth hardware check with independent path replay; it was not
executed on TPU because the approved budget is nearly exhausted.

The one-node continuation suite and runner were prepared but not deployed.
The suite's local tests check continuation after a simulated compiler abort,
missing or false evidence, stale files, and actual subprocess timeout. Its
121-source archive and runner hashes are in
`test_results/v5e4-suite-package-20261114.json`. The budget and guard plan is
`docs/research/2026-11-14-v5e4-next-suite.md`.

### 2026-11-14 — bounded model inference, local validation

The API and CLI expose optional `inference_batch`, a positive multiple of the
candidate `parent_batch`. The default remains the previously tested
whole-frontier mode. With this option, the model scores a fixed-size parent
group, then the existing candidate-round scan consumes its scores before the
next model group. A short final group is padded only for inference: padded
candidate batches do not invoke the candidate round or advance its collectives.
This works for scalar child scoring and multi-move output models; it makes no
claim of asynchronous overlap or measured TPU memory/throughput improvement.

The complete one-rank Pallas-interpreted scalar depth, both for a full group
and for a full group plus a short tail, matched independent fixed-score depth
runs across all output leaves (`local_streamed_full_depth_20261114.xml` and
`local_streamed_full_tail_20261114.xml`). The short-tail composition also
abstractly lowered for a four-v5e mesh; this is not physical TPU compilation.
Schedule checks compared scalar and multi-move scores in reference and Pallas
interpreter modes, and the focused local regression passed 57 tests with four
expensive/specialized cases deselected (`local_streamed_regression_20261114.xml`).

An independent CPU oracle checked all 8,160 scalar scores for 4,080 parents,
including a short tail, with zero score or padding mismatches. For this
score-only CPU fixture, compiled temporary allocation was 554,880 bytes for
whole-frontier evaluation and 11,240 bytes for bounded evaluation. These values
are neither full-search memory figures nor TPU HBM measurements; inputs and
outputs were unchanged. See `local_streamed_scalar_memory_20261114.json` for
the exact fixture, compiler analysis and source hashes.

The current physical fixture plans 32,640 candidate slots, beam 16,320, and a
short final group of 112 parents on each rank. Its preparation report and the
121-source frozen package are `test_results/v5e4-scalar-streamed-bf16-preparation-20261114.json`
and `test_results/v5e4-suite-package-bf16-20261114.json`. This fixture has not
run on a physical TPU. The earlier suite archives remain historical.

The subsequently downloaded TPU audit records contain create/delete operations
but no exact transitions into or out of READY; they do not justify lowering
the $9.834843 conservative READY-only estimate. Google states that TPU node
charges accrue in READY: https://cloud.google.com/tpu/pricing. The estimate is
not actual billing and excludes credits, taxes and minor other services.

### 2026-11-14 — native BF16 exports and precision sensitivity

The model loader and CLI accept the pinned MultiGPU exporter's `bf16` manifest
and `.bf16` arrays without converting their values. FP16 input retains the
previous FP16-to-BF16 conversion. The CLI records the input dtype, conversion
and hashes; malformed sizes and nonfinite BF16 values are rejected. A synthetic
checkpoint was exported by the exact `export_stream1_mlp.py` blob from
`c6d2d92b1f6c60ef75f0103e28271495be4c4c0c`. All ten loaded weight and bias
arrays matched independent PyTorch folding and BF16 bit conversion. Evidence:
`test_results/native-bf16-exporter-20261114/report.json`. This checks a native
export and host loader, not physical TPU inference. Identical input BF16 values
do not guarantee identical GPU and TPU accumulation or search decisions.

The prepared large scalar hardware fixture now passes its model through the
native BF16 loader. Its suite accepts a scalar PASS only with four distinct v5e
device identities, the specified 32,640 candidate slots, 16,320 replayed unique
frontier rows, zero score mismatches and the BF16 source declaration. This is
a future hardware gate, not a claim that it has run.

On 256 unique legal Megaminx states generated by 8-, 16-, 24- and 32-move
scrambles, CPU simulations compared the trained FP16 export to its BF16
conversion with corresponding intermediate rounding. Among 6,144 candidate
scores, 5,467 quantized keys differed; flattened stable-index top-k overlap
was 79/80, 251/256 and 1,018/1,024. The BF16 simulation exactly matched the
JAX CPU reference for all 384 logits in a 16-state control. These are CPU
diagnostics before candidate deduplication and routing, not CUDA/TPU results,
full-search parity, or solve-rate evidence. Reproducible scores, legal paths,
source and input hashes are in `test_results/megaminx_cpu_precision_drift_20261114.json`
and its companion `.npz`; the independent control is
`test_results/megaminx_cpu_precision_reference_20261114.json`.

### 2026-11-14 — native CUDA versus JAX CPU Megaminx scoring

The exact `cuda/stream1.cu` and dependent headers from MultiGPUBeamSearch
`c6d2d92b1f6c60ef75f0103e28271495be4c4c0c` were compiled against NVIDIA's
`nvidia-cutlass==3.5.1.0` wheel and executed on a local RTX 3070 Laptop GPU.
The checked source blobs, CUDA probe, binary, model and outputs are identified
by digest in `test_results/native-cuda-megaminx-20261114/report.json`. The
probe runs only native Stream1 scoring, not the CUDA search pipeline. Its
FP16 and BF16 outputs were independently converted to keys on the host.

For 4,096 distinct Megaminx states obtained by independently replayed legal
8/16/24/32-move scrambles, native CUDA and the port's JAX CPU BF16 reference
scored all 98,304 parent/move pairs. The BF16 model was rounded from the same
exported FP16 weights; it is not an independent BF16 checkpoint export. Native
CUDA BF16 versus JAX CPU BF16 had 850 differing keys, seven different per-parent
argmins, and stable-index global top-4,096 overlap of 4,091/4,096. Native CUDA
FP16 versus JAX CPU BF16 had 87,625 differing keys, 164 different per-parent
argmins, and top-4,096 overlap of 4,044/4,096. Ties use flattened candidate
index in this diagnostic, and all comparisons precede move filtering,
deduplication, routing and search. Numerical drift is demonstrated; its effect
on solved cases or solution quality remains unknown. Data and input hashes:
`test_results/native-cuda-megaminx-wide-20261114/report.json`.

The same model, states and GPU/JAX baselines are frozen for a future physical
four-v5e scorer comparison in
`test_results/v5e4-megaminx-wide-precision-package-v2-20261114.json` (archive
SHA-256 `aa345c3304e850f2f9e75f92ac09746177ca0291d4b53110c01b4702d9f0cc9c`).
All 129 archived members were independently checked. The fixture-only check
replayed every parent and checked all baseline keys; a four-CPU-rank Pallas
interpreter test checked the probe's rank/move ordering. Full real-model
four-v5e shapes abstractly lowered, which does not establish physical TPU
compilation or execution. Evidence:
`test_results/megaminx-wide-fixture-check-20261114.json`,
`test_results/local-megaminx-wide-probe-regression-20261114.xml`, and
`test_results/local-megaminx-wide-precision-abstract-v4-20261114/report.json`.
This precision package is a separate follow-up to the previously frozen
search/K2 suite; it has not been run on TPU.

### 2026-11-14 — K2 tiled gather and bounded-graph scan

Deserializing the saved pre-layout Mosaic IR found three one-dimensional
`dynamic_gather` operations from `vector<256xi32>` to `vector<128xi32>` in the
previous physical K1+K2 projection. The separate composition stage contains a
two-dimensional `2x128` gather. Earlier, a different physical packing kernel
with a rank-one gather triggered the same `VectorLayout::join` assertion, while
an isolated split rank-two 128-column gather executed exactly on one TPU.
That history suggests a possible cause but does not prove which K2 operation
triggered the physical failure. Extracted IR and source/input digests are in
`test_results/k2-mosaic-ir-20261114/manifest.json`.

Added experimental tiled projection and immediate/suffix composition, including
state widths above 128. Both use rank-two gathers within 128-column source
tiles. The projection's abstract Mosaic IR contains three `2x128` gathers;
it has not passed the physical TPU compiler. The optional `loop_tiled` K2
scan visits suffixes in the same first-hit order with a fixed-size loop body,
and is connected to the bounded depth and CLI (`--k2-scan loop_tiled`). The
existing unrolled path remains the default. The loop still performs multiple
device operations per suffix, so bounded graph size is not a throughput claim.

Independent host-chain, Pallas-interpreter and component tests passed
(`test_results/local-k2-integrated-20261114.xml`: 63 passed). The experimental
scan additionally completed both K2-only and K1+K2 one-rank full-depth tests,
with solved-record replay; both variants abstractly lowered for four v5e
(`test_results/local-k2-loop-depth-20261114.xml`: four passed). A baseline
full-depth test initially aborted during local JAX CPU compilation, including
one isolated retry. With third-party pytest plugin autoload disabled, the
baseline and the two new full-depth tests passed. This does not identify the
specific abort cause and is not evidence of TPU compilation.

The two radius-three K2 probes also passed with four distinct simulated CPU
devices. Each rank received a different parent permutation and its own
independently ordered expected outputs; no cross-rank results were exchanged.
Evidence: `test_results/local-k2-four-cpu-20261114.xml` (two passed). This is
not a physical four-TPU execution or a full distributed depth.

For identical abstract four-rank, five-move inputs and suffix storage, the
unrolled graph contains 9 and 45 TPU custom calls at 3 and 15 suffixes;
the loop graph contains four custom calls and one while at 3, 15 and 156
suffixes. The recorded StableHLO graphs and measurements are in
`test_results/k2-graph-scaling-20261114/report.json`. This checks graph size,
not runtime, TPU compiler acceptance, execution or speed.

The next frozen v5e-4 suite includes original and tiled isolations plus two
full-search fixtures with 1,024 parents per rank, 8,192 candidates, radius
three (15 suffixes), and a 4,096-wide beam. Host preparation found no
immediate hits and independently found four K2-only or six K1+K2 suffix hits;
the requested solutions were separately replayed. Fixture preparation and
suite tests: `test_results/k2-loop-large-fixture-k2-only-20261114.json`,
`test_results/k2-loop-large-fixture-k1-k2-20261114.json` and
`test_results/local-k2-large-suite-final-20261114.xml`. The frozen archive
SHA-256 is `2a78b830d65326b7eff907520f81a0e3ae9c6f253539548f962db2366fee21cf`;
125 members and the runner match the worktree according to
`test_results/v5e4-suite-k2-loop-package-check-20261114.json`. No new TPU was
created: current project/zone VM and queued-resource listings were empty, and
the $10 series cap leaves insufficient conservative allowance for this suite.

### 2026-11-14 — reflected search on the bounded API

`beam_reflection.py` adds `after_original` and `only` orchestration around the
existing bounded search, following the native adapter at MultiGPUBeamSearch
`c6d2d92b1f6c60ef75f0103e28271495be4c4c0c`. Reflection requires one initial
state, equal initial/goal multisets and inverse-closed generators. A provided
source must solve the initial state. Each reflected solution is replayed in
both the reflected and original frames; repeated colors can give a stabilizer
that makes an otherwise valid reflected path invalid in the original frame.
Such a path raises instead of being published. Duplicate converted paths keep
the later reflected metadata as in the reference. The combined result keeps
per-run summaries; its depth/counts/published frontier describe the final run.
The CLI accepts move names in `--reflection-source`.

`validation/compare_reflection_reference.py` executed the exact pinned Git
blobs for the native reflection and graph contract against the new host
orchestrator with scripted search results. All 12,090 cases agreed, including
9,672 repeated-color cases and 3,120 matching stabilizer rejections. The
source and validator hashes and full coverage counts are in
`test_results/reflection-reference-parity-20261114.json`. This is a host
orchestration comparison, not a real TPU search or a proof for arbitrary graphs.
The related search, CLI, replay and K2 regression passed 58 tests
(`test_results/local-reflection-final-20261114.xml`).

The next v5e-4 suite adds one small physical reflection case: original and
reflected searches each expand two depths and independently replay both paths.
An independent CPU oracle verifies that the fixture has exactly one shortest
path in either orientation. The fixture and suite evidence guards passed 13
local tests (`test_results/local-reflection-suite-20261114.xml`); the physical
case itself has not run. The 13-case suite and all source hashes are frozen in
`.local/tpubeam-v5e4-suite-reflection-20261114.tar.gz`, SHA-256
`1c7898a760e45861b70645c92eddeb2b81cdcdcb44c54bc5748827cddaa1c50c`.
Archive/worktree integrity was independently verified for 127 source files in
`test_results/v5e4-suite-reflection-package-check-20261114.json`. The earlier
125-file K2 archive is a historical snapshot, not the current worktree.

### 2026-11-14 — native folded-input LayerNorm model

The bounded model search now accepts the native folded-input ResMLP LayerNorm
export from MultiGPUBeamSearch commit `c6d2d92b1f6c60ef75f0103e28271495be4c4c0c`.
The pinned exporter blob is `e6554a904914b7e27a120a34dae53f6257549bed` and
the CUDA implementation blob is `4bbdbab85c941caf7012cb0fe3a53ccc3928643f`.
The implementation follows the two initial dense/LayerNorm/ReLU stages and
residual blocks, with FP32 bias and LayerNorm and BF16 stage boundaries. It
supports both the per-move head and scalar child head with the native +3
offset. FP16 exports are converted to BF16; BF16 exports retain their values.
This native architecture differs from the existing Artgor LayerNorm model.

The exact pinned exporter was run on a generated checkpoint for both FP16 and
BF16; folded input tables matched bitwise. On 4,096 reachable parents (8,192
scores), a staged PyTorch CPU comparison against the JAX CPU path found maximum
absolute score differences of 0.01953125 and 0.0234375 respectively, with
125/128 and 124/128 top-candidate overlaps. Exact quantized keys matched for
3,822 and 3,864 of the 8,192 scores respectively. The tolerance gate passes,
but ranking or exact-key equivalence does not follow. Full input hashes and
results are in `test_results/native-layernorm-export-source-parity-v3-20261114/report.json`.
These are synthetic CPU comparisons, not CUDA/TPU parity measurements.

Both physical fixtures are prepared at 1,024 parents per rank, 8,192 candidate
slots and beam 8,192, with independent NumPy score comparisons and full replay
of the published frontier. On CPU, the per-move and scalar score probes both
matched 127 of 128 best candidates; maximum key differences were 24 and 22
out of 1024 per unit respectively. Exact key matches were 2,119/8,192 and
591/8,192. See `test_results/native-layernorm-large-fixture-cpu-v2-20261114.json`
and `test_results/native-layernorm-scalar-large-fixture-cpu-20261114.json`.
The two complete four-rank variants abstractly lowered; the tests report no
physical compiler or runtime result (`test_results/local-native-layernorm-abstract-20261114.xml`).
The final focused local regression passed 57 tests, with those two previously
run abstract cases deselected (`test_results/local-native-layernorm-final-20261114.xml`).

The earlier four-CPU reflected search diagnostic timed out after 120 seconds
without producing a result (`test_results/reflection-four-cpu-attempt-20261114.json`).
It is neither a pass nor a physical TPU result. The new 15-case archive
`.local/tpubeam-v5e4-suite-native-ln-20261114.tar.gz` has SHA-256
`833857e955ff493557a0e23709c673f69dff6f42ea5a62fbf19f1db2c85baf27`;
129 source members and the runner matched that worktree in
`test_results/v5e4-suite-native-ln-package-check-20261114.json`. The 127-file
reflection archive and this 129-file archive are historical snapshots; see
the later Hamming section for the current package. Neither new native
LayerNorm case, the reflection case, nor the experimental K2 loop has yet run
on physical TPU. The conservative previous-run TPU-only estimate is $9.834843
of the approved $10; it is not an actual invoice and excludes other charges.

### 2026-11-14 — unnormalized native MLP and Hamming artifact

The MultiGPU native adapter can create a scalar Hamming model with
`normalization=none` and `hidden1`, `hidden2`, `residual_count` fields. The
TPU loader now accepts this unnormalized format as well as native dimension
aliases, rejects conflicting aliases or normalization metadata, and preserves
the model's graph fingerprint. Unnormalized execution shares the affine/ReLU
stages used for already-folded BatchNorm. The CLI computes MultiGPU's graph
fingerprint from the ordered permutations and goal, checks any model-declared
fingerprint before search, and records it separately from the puzzle file hash.
Missing model fingerprints are reported as absent, not inferred as matches.

`validation/validate_native_hamming_export.py` executed the exact exporter
and graph-contract blobs from commit `c6d2d92b1f6c60ef75f0103e28271495be4c4c0c`.
For 4,096 distinct-label and 4,096 repeated-label reachable parents, all 16,384
scalar score keys matched an independent Hamming calculation on JAX CPU,
including the native +3 offset. Pinned source, model and state hashes are in
`test_results/native-hamming-export-source-parity-v2-20261114/report.json`.
The local Pallas interpreter matched the reference for a small input; the
streamed full-depth graph abstractly lowered for four v5e devices
(`test_results/local-hamming-abstract-20261114.xml`). Neither result is a
physical TPU compiler or runtime result.

The prepared physical Hamming case uses the byte-identical exported artifact,
4,096 parents on each rank, 32,768 distinct candidates and beam 16,384. It
checks the best-score multiset and replays every published state. All 32,768
scores of this fixture matched an independent CPU oracle
(`test_results/native-hamming-large-fixture-cpu-v3-20261114.json`). The physical
case has not run. The focused regression passed 67 tests, with three separately
run abstract-lowering cases deselected
(`test_results/local-hamming-final-regression-20261114.xml`).

The then-current 16-case suite archive was
`.local/tpubeam-v5e4-suite-hamming-20261114.tar.gz`, SHA-256
`1667dc69d7d98e4e1e6916b9fd5cc8a30660c609ca4dd9c5491762229df71b97`.
Its 130 source members and runner match the worktree according to
`test_results/v5e4-suite-hamming-package-check-20261114.json`. This verifies
package integrity only. The case timeouts total 105 minutes before setup and
cleanup; launch remains subject to the current $10 total-series cap.

### 2026-11-14 — 150-position state storage and current MultiGPU refresh

The bounded search now accepts logical states through 150 positions, with
storage 128 for lengths through 124 and 256 for lengths 125–150. The four-byte
final target remains outside the logical state. Host admission, native model
and graph loading, CLI initialization, depth allocation and multi-depth frontier
handoff use the selected storage width. The 128-byte S2 hash kernel remains a
separate existing path. The new 256-byte S2 kernel uses 128-element tile reads
and equality/reductions for sources crossing the tile boundary; its CPU Pallas
interpreter output matches independently computed 128-bit hashes and exact
goal flags for both six and 150 classes, including invalid candidate tails.

One complete fixed-score, single-rank interpreter depth also deduplicated
repeated children, materialized 256-byte states and published matching history
for both six and 150 classes. The 150-class result is recorded in
`test_results/local-wide-state-depth-150classes-20261114.xml`.
The CPU test does not validate collectives. The host two-depth handoff test
stubs device execution, and a model-based depth with 150 classes, 30 moves and
four abstract v5e ranks lowered to JAX TPU IR; it did not invoke the Mosaic
compiler or run on hardware. The focused prior-path regression passed 64 tests
(`test_results/local-wide-state-regression-20261114.xml`), and the abstract
and handoff cases passed in `test_results/local-wide-state-abstract-20261114.xml`.

The source-pinned native Hamming exporter produced 150-position artifacts for
1,024 distinct-label and 1,024 repeated-label parents. All 4,096 scalar child
score keys matched an independent CPU Hamming calculation; artifact hashes and
source pins are in `test_results/native-hamming-wide-export-source-parity-20261114/report.json`.
The 150-position large-fixture tensor files match the distinct-label exporter
tensor hashes; the manifest differs because its graph is different.

The new physical case prepares four rank frontiers of 4,096 parents, 30 moves,
491,520 distinct children and beam 16,384. It requires four real v5e chips,
checks every returned row by history replay and compares the complete selected
score multiset. The CPU fixture preparation is recorded in
`test_results/v5e4-wide-state-preparation-v2-20261114.json`; this case has not run
on TPU. Its random permutation graph and synthetic Hamming model do not validate
the Cube555 graph or trained Transformer/ResMLP families.

The 18-case archive `.local/tpubeam-v5e4-suite-wide-state-v4-20261114.tar.gz`
has SHA-256 `1fb35ec6c7f0ea0afd8f0541a2f8da41fb76a7a483fb7108eed8af5dad7c4256`.
Its 133 source files and runner were independently verified against the current
worktree in `test_results/v5e4-suite-wide-state-package-v4-check-20261114.json`.
Its case timeouts total 145 minutes before startup, installation and cleanup;
preparation or abstract lowering does not authorize spending above the $10 cap.

Current upstream `main` was fetched as `d60977cc1888955db6ffad37b61cf4658587fa22`.
The source comparison, default-off experimental sort changes and nine renewed
CPU C++ oracle checks are documented in
`docs/research/2026-11-14-current-multigpu-audit.md`. Full TPU parity and physical
validation for all post-snapshot changes are not established.

### 2026-11-14 — experimental Cube555 ResMLPQ search integration

The programmatic bounded-search API can now take a Cube555 `ResMLPQ` state
dict converted by `cube555_mlp_from_state_dict`. It preserves the upstream
150-position, 150-class, 30-action embedding/input/residual structure and
FP32 Q-head accumulation. To target TPU, FP16-rounded source body and head
weights are converted to BF16; the FP16-rounded Q-head bias remains FP32.
Nonfinite Q scores mark a live model batch fatal, as required by the upstream
ensemble readout, and the padding suffix does not trigger this guard. The
caller is responsible for graph/checkpoint provenance: neither native
`features.ts` bundles nor the CLI are connected to this path.

The current upstream `tools/cube555/models.py` source was loaded at commit
`d60977cc1888955db6ffad37b61cf4658587fa22` for a synthetic CPU comparison:
1,024 random 150-position permutations yielded 30,720 Q values. JAX/BF16
versus PyTorch/BF16 had maximum absolute score difference about 0.00101 and
30,681 identical quantized keys. Versus PyTorch/FP16, 12,171 keys matched;
the result is not a trained-checkpoint or GPU/TPU numerical-quality measure.
All source/model/input hashes, score-only top-128 comparison and the precise
scope are in `test_results/cube555-mlp-source-parity-v2-20261114/report.json`.

The interpreter test in `test_results/local-cube555-mlp-final-20261114.xml`
ran one model-driven depth on one CPU-interpreted rank and reconstructed the
eight selected states from published history. The same report includes
four-rank abstract TPU lowering and model/admission checks. After model-specific
error-guard dispatch was isolated from other model paths, 24 further checks
passed in `test_results/local-cube555-mlp-post-refactor-20261114.xml`; strict
dispatch selection is in `test_results/local-cube555-mlp-strict-20261114.xml`.
The v4 suite adds a large synthetic ResMLP case with four times 4,096 parents,
30 moves, 491,520 unique candidate states and beam 16,384. Its independently
derived expected keys are exactly reproducible for all 16 binary patterns in
the four positions 0, 127, 128 and 149 on CPU; a physical run would first probe
3,840 scores and then replay every published row. Preparation of the complete
fixture is recorded in `test_results/v5e4-cube555-mlp-preparation-20261114.json`
and 21 suite/fixture checks in `test_results/local-v5e4-18-cases-20261114.xml`.
This is still a random graph and synthetic model, not trained Cube555. The
planned case has not executed. Four-rank hardware, Mosaic compilation, learned
weights and the Transformer/ResMLP ensemble have not been validated, and this
does not establish production-search parity.

Read-only Google Cloud checks found no TPU VM or queued resource in project
`tpubeamsearch`, zone `us-south1-a`
(`test_results/v5e4-project-resource-check-20261114.json`). No new resource was
created. A BigQuery dataset listing for the project was empty, so that check
cannot establish actual spend or applied credits
(`test_results/cloud-billing-export-discovery-20261114.json`).

### 2026-11-14 — portable native Cube555 ResMLP artifact

The experimental ResMLP is now connected to the CLI by an offline converter
for the MultiGPU `cube555_mlp` feature bundle. It verifies the source file
hashes, identity-centered graph, layout and ordered move names, then extracts
the FP16 body and uses the separately exported Q-head files. The resulting
artifact loads without PyTorch and records both source and portable hashes.
This is a parameter conversion for trusted upstream-exported TorchScript, not
proof that arbitrary script behavior or historical training provenance match.
The Transformer and ensemble remain unsupported.

The checked-out exporter and model blobs matched main commit `d60977cc` and
created a synthetic source fixture. Its Windows TorchScript save was routed
through a file object to avoid a Unicode-path failure; upstream source was not
modified. Local tests covered conversion, a PyTorch/JAX BF16 score comparison,
authoritative readout files, invalid source metadata and checksums, changed
move names and portable loading without Torch. The CLI's recorded run reached
depth zero only (`test_results/cube555-native-synthetic-cli-20261114.json`).
The current result is 29 passed and one opt-in slow interpreter test skipped
in `test_results/cube555-native-portable-final-20261114.xml`.

One attempted full interpreter step with this exported fixture aborted inside
JAX CPU compilation before publication; no JUnit receipt was produced. During
that run a concurrent Python import also reported `MemoryError`. The precise
cause of the abort was not established. The older one-rank interpreter result
in the preceding entry remains a distinct, previously passed model fixture,
not validation of this particular converted export.

The future large ResMLP case now loads a portable artifact made by the pinned
upstream exporter, verifies it against the exact synthetic fixture and checks
its source and graph hashes. CPU preparation generated 491,520 distinct
candidate states and an independent top-16,384 score oracle
(`test_results/v5e4-cube555-native-portable-preparation-20261114.json`). This
is preparation, not a TPU run. The updated 137-file v5 archive has SHA-256
`8678d1225480b73e65088c03f0a9882a284dcd52e8b3845e2c3b9c60ab5d87ec` and was
verified in `test_results/v5e4-suite-wide-state-package-v5-check-20261114.json`.
The 18-case and priority two-case plans are marked prepared, not passed.
At the end of this work the local C: drive had approximately 250 MiB free;
heavy CPU compilation was not repeated. No paid cloud instance was launched.

### 2026-11-14 — Cube555 Transformer and explicit ensemble

The portable Cube555 search path now also admits the upstream
`PieceTransformerQ555` model and an ordered ensemble of Transformer and/or
ResMLP members. The offline Transformer converter checks serialized layout
indices against the source layout and uses the separately exported FP16 Q-head
weights and FP32 bias. The CLI verifies every member's graph and move order,
requires explicit coefficients, and records those coefficients and artifact
hashes. The JAX ensemble accumulates the weighted Q-head logits in FP32 before
one clamp and nearest-even score quantization. These are experimental BF16
ports: source checks do not establish arbitrary TorchScript semantics or
trained-checkpoint provenance, and FP16-to-BF16 conversion can change rankings.
This entry supersedes the earlier statements that Transformer and ensemble
were not connected.

On CPU, a synthetic upstream-exported Transformer with width 32, four heads,
two blocks and a multi-orbit layout was mixed with a synthetic ResMLP. For 256
random 150-value permutations, the 7,680 JAX BF16 ensemble values differed
from PyTorch BF16 by at most 0.001358; 6,489 quantized scores were equal and
125 of the score-only best 128 positions matched. Against the source FP16
model, 5,304 keys and 123 of the best 128 positions matched. Both comparisons
had score ties at the top-128 boundary. The inputs are not established as legal
reachable cube states; this is neither a TPU nor full-search result. Source,
weights, input and implementation hashes are in
`test_results/cube555-ensemble-source-cpu-v2-20261114/report.json`.

The Transformer full search was abstractly lowered for four v5e devices in
`test_results/cube555-transformer-rich-20261114.xml`; that is not physical
Mosaic compilation or execution. The ensemble scorer was also abstractly
lowered, and a later focused regression run passed 42 checks, with one slow CPU
interpreter test skipped and the earlier full-search lowering deselected:
`test_results/cube555-current-v6-20261114.xml`. No assertion here extends the
earlier single-rank ResMLP interpreter result to the converted ensemble.

A large synthetic ensemble case is prepared for four ranks with 491,520 unique
candidates, beam 16,384, 3,840 exact probe scores and full history replay:
`test_results/v5e4-cube555-ensemble-preparation-20261114.json`. The verified
144-file v6 source archive has SHA-256
`3dee053117003a48b72db4d34a3f5e3f487c2ef7484b1a6c7e05245152944eac`; see
`docs/research/2026-11-14-v5e4-next-suite.md` for its two-case and complete
suite plans. These are prepared only. At this entry, the conservative estimate
for earlier TPU use is $9.834843 against the user's $10 total-series limit;
actual billed use and applied credits remain unknown. No new paid instance was
created, and C: had approximately 169 MiB free during the last checks.

### 2026-11-14 — experimental multiple resident shards

`search_model_frontiers` and the CLI now accept 1–64 resident hash shards per
rank, defaulting to the previously exercised single shard. Each owns distinct
A/B metadata banks, controls and two publication versions of each physical
histogram. The admitted global beam is at most both four times the padded
per-rank frontier capacity and eight times `shards * bank_capacity`; this is a
necessary aggregate storage bound, not a per-shard fit guarantee. The existing
B+R reservation still checks every shard before a multi-rank S3 round. Selection
merges A/B within each shard and applies one global cutoff and one beam across
all ranks and shards; no shard-local beam cap was introduced. A concentrated
hash distribution can still cause an explicit depth failure.

The focused local result `test_results/multishard-final-20261114.xml` has 44
passed and one resource-intensive full-depth interpreter test skipped. The
separate component run `test_results/multishard-components-20261114.xml` has
34 passed and one skipped; it includes three-shard collector admission,
all-shard reserve checks and two-shard global final selection. A four-rank
two-shard fixed-score depth was traced with `jax.make_jaxpr`
(`test_results/multishard-trace-20261114.xml`); tracing is neither TPU lowering
nor compilation. During an attempted one-rank full-depth CPU interpreter run,
two other PowerShell processes reported fatal memory errors. Ctrl-C was sent to
the test, after which Python reported an abort during JAX compilation. The
ordering does not establish the cause; the run produced no JUnit result
(`test_results/multishard-interpreter-attempt-20261114.json`). The heavy test
is opt-in rather than run by the ordinary local suite. No complete multi-shard
depth has been verified on CPU or physical TPU. A verified redundant Google
Cloud CLI installer ZIP was subsequently removed to recover disk space; the
installed CLI was retained (`test_results/gcloud-installer-cache-cleanup-20261114.json`).

The prepared large ensemble fixture retains four ranks, 4,096 parents each and
491,520 unique candidate states, now with two shards per rank. Its gate requires
the correct integer shard count as well as four physical chips, 3,840 exact
score probes and replay of all 16,384 final rows. Preparation is recorded in
`test_results/v5e4-cube555-ensemble-multishard-preparation-20261114.json`.
The verified v7 archive has SHA-256
`668aa64150ca91e8e85757276095a7db31a8a74c5c41d431fb137bd1865ed6f3`;
the v6 archive is a historical snapshot. No new cloud resource was created.
See `docs/research/2026-11-14-v5e4-next-suite.md` for the archive receipt and
cost boundary. During these checks local C: fell below 100 MiB free; no further
heavy local compilation is safe until the machine has more free space.
### 2026-11-14 — physical v5e-4 continuation and pressure regression

The user added $20 to the previous $10 series authorization, making the
total-series cap $30. A single Spot v5e-4, label `ecd8fac3`, was reused in
`us-south1-a`; the source-pinned v7 suite used archive SHA-256
`668aa64150ca91e8e85757276095a7db31a8a74c5c41d431fb137bd1865ed6f3`.
The conservative budget schedule and three deletion guards are recorded in
`test_results/v5e4-suite-run-ecd8fac3.json`; actual billed spend and applied
credits were not available from an export. The node must be deleted and its
absence verified after testing or by the recorded earliest deadline.

The initial physical suite completed with 15 of 19 cases passing; the final
source-bound report is `test_results/v5e4-suite-ecd8fac3/suite.json`. The
two-shard synthetic Transformer/ResMLP ensemble processed 491,520 distinct
one-depth candidate slots and replayed all 16,384 selected states. The separate
synthetic ResMLP case also replayed 16,384 results. These inputs were synthetic,
not a trained Cube555 checkpoint. K1/K2 loop-tiled and combined K1/K2
loop-tiled four-rank searches passed with 8,192 candidate slots, radius three,
and replay of the resulting solution. Three diagnostic legacy K2 variants and
the wide-state native MLP case failed compilation; the suite's nonzero exit
is preserved rather than reported as a complete pass.

The native 150-position model failure was reproduced at both ordinary and
fused folded-input kernels. The kernels now perform gathers within 128-column
source banks. Before/after physical device probes are in
`test_results/v5e4-suite-ecd8fac3/extra-folded-original.json` and
`test_results/v5e4-suite-ecd8fac3/extra-folded-patched.json`. The patched
synthetic native Hamming search then passed on the same four chips with
491,520 unique one-depth candidates, beam 16,384 and full replay:
`test_results/v5e4-suite-ecd8fac3/extra-wide-state-patched.json`. The test
does not establish trained Cube555 quality or general performance parity.

The independent two-shard pressure test filled 262,144 physical A/B slots,
with 49,152 unique logical keys and 16,384 keys shared between A and B. It
verified an exact union cutoff of 89, versus 76 for the intentionally wrong
per-bank histogram calculation, and checked 512 incoming records, retained
record bytes, histogram counts and four-rank fatal rejection on a concentrated
tie overflow. See `test_results/v5e4-suite-ecd8fac3/extra-multishard-pressure.json`.
This is a physical single-round pressure test, not a full-search proof.

The public search API and CLI now default to the bounded-graph `loop_tiled`
K2 path which passed the physical search above. The formerly failing unrolled
path now shares the tiled projection and 128-column composition; local
regression results are `test_results/k2-gather-regression-green-20261114.xml`.
The changed unrolled path then passed four-v5e K2-only and combined K1/K2
searches with 8,192 candidate slots and solution replay, and a separate
256-position K2 projection/composition check. See the `k2fix-touch-k2_only`,
`k2fix-touch-k1_k2` and `k2fix-wide-k2` JSON files in the same results folder.
A separate synthetic search ran two depths with two shards per rank, beam
16,384, and replayed all 16,384 final rows; see
`test_results/v5e4-suite-ecd8fac3/k2fix-multishard-two-depths.json`.
The first attempt to rerun four isolated K2 probes failed before compilation
because the direct subprocess omitted the project root from `PYTHONPATH`; their
logs are retained and the launcher was corrected for a separate rerun.

All four corrected isolated K2 probes subsequently executed on the same four
chips with exact outputs: projection, composition, K2-only and K1+K2. Their
individual source-bound files use the `trained-k2-` prefix in
`test_results/v5e4-suite-ecd8fac3/`; the consolidated dispatch records zero
exit status and exact comparisons. The initial suite remains 15/19, with its
failed results preserved.

The trained Megaminx ResMLP from the recorded native FP16 export was converted
to BF16 and searched on the same four chips, with beam 4,096 and two shards per
rank. It solved the selected eight-move scramble in eight moves and the returned
sequence was independently replayed against the goal. The source, graph and
weight hashes, geometry and layer counts are in
`test_results/v5e4-suite-ecd8fac3/trained-megaminx-search.json`. This is one
fixture, not a general solution-rate or CUDA-parity result.

On 4,096 separately prepared parent states and 98,304 candidate scores, the
training-model inference comparison found a 4,038/4,096 stable-index global
top-4096 overlap with the saved native CUDA FP16 run and 4,078/4,096 with CUDA
BF16. Mean absolute score differences were approximately 0.02496 and 0.00320,
respectively. These comparisons occur before move filtering, deduplication and
routing; they do not establish identical beam-search results. The raw results
and methodology are in `trained-megaminx-precision.json` and its NPZ neighbor.

### 2026-11-17 — S4 service during an in-flight peer DMA

The new `experimental_s4_during_peer_dma` hook was compared on one reused
four-chip v5e-4 Flex-start node. A TPU trace found 74 long peer-start-to-done
windows per rank and S4 kernels inside every one. The matched benchmark used
393,216 candidate slots, replayed 16,384 winners, and produced the same 27
output fingerprints in both modes; the S4-window mode was 2.2362% slower across
three timed runs. The collect and tied-score pressure fixtures also matched.

The 524,288-slot oversubscribed tied-score fixture passed its individual fatal
and empty-final-state assertions in both modes. The strict cross-mode comparator
still fails: only `hist_active` differs; all 26 other arrays match, including
both histogram banks. R11 reran this comparison after the post-commit rollback
probe and reproduced the mismatch on the same four-chip node. Decoding the
selector fingerprints gives rank lanes outside the S4-DMA mode as
`[(1,0),(1,0),(1,0),(1,1)]`, and inside the mode as
`[(0,0),(1,0),(0,0),(1,1)]`; lane 0 differs on ranks 0 and 2. The R10 probe
checked only A/B rows, so it did not verify the selector snapshot/restore. R12
captures the saved selector, pre-restore selector and restore flag; it has not
yet run. This is not accepted as full internal-state parity. The option remains
experimental and disabled by default. See
`docs/research/2026-11-17-s4-peer-dma-physical-results.md` for hashes, per-rank
trace timings, decoded selector bits, costs and cleanup evidence. The Flex-start
queue and TPU node were deleted, and fresh describe requests returned
`NOT_FOUND` for both resources.

### 2026-11-18 — full trained search at beam 65,536

On the same reused four-chip v5e-4 Flex-start instance, a trained 20-move
Megaminx search was run with beam 65,536, parent capacity 16,384 per rank,
two resident shards per rank and bank capacity 8,192. Runs with one and four
experimental S2-ready queues both solved at depth 20, returned 16,384 states
per rank, had no solved-record overflow, and passed independent CPU replay.
The reports matched in every field other than the configured S2-ready count.
The one-shot wall times were 150 seconds and 155 seconds respectively; no
warmed speedup or physical overlap is established.

Source/model/graph hashes, runner/comparator hashes, exact report hashes and
the GCS evidence prefix are recorded in
docs/research/2026-11-18-v5e4-beam65536-s2-ready-search.md. This strengthens
trained-search and width evidence, but does not close the documented gap
between the TPU S2-ready work queue and CUDA's reusable outer ring_count
pool, nor establish per-depth CUDA parity.

### 2026-11-18 — full trained search at beam 131,072

On the same reused four-chip v5e-4 Flex-start instance, the same trained
20-move Megaminx search was run at beam 131,072, parent capacity 32,768 per
rank, two resident shards per rank and bank capacity 16,384. Runs with one and
four experimental S2-ready queues both solved at depth 20, returned 32,768
states per rank, had no solved-record overflow and passed independent CPU
replay. The reports matched in every field other than the configured queue
count. Whole-process times were 206 and 216 seconds; they include compilation
and do not establish a warmed speedup.

Source/model/graph hashes, runner/comparator hashes, exact report hashes and
the complete GCS evidence prefix are recorded in
docs/research/2026-11-18-v5e4-beam131072-s2-ready-search.md. This establishes
trained-search execution at twice the previous beam width, but does not close
the gap between TPU's experimental S2-ready work queue and CUDA's reusable
outer ring_count pool, or establish per-depth CUDA parity.

### 2026-11-18 — full trained search at beam 262,144

On the same reused four-chip v5e-4 Flex-start instance, the same trained
20-move Megaminx search was run at beam 262,144, parent capacity 65,536 per
rank, bank capacity 16,384 and four resident shards per rank. Runs with one
and four experimental S2-ready queues both solved at depth 20, returned
65,536 states per rank, had no solved-record overflow and passed independent
CPU replay. The strict comparator found identical reports except for the
configured ready-queue count. Whole-process times were 382 and 388 seconds;
they include compilation and show no warmed speedup.

The same beam was rejected at depth 5 with two resident shards per rank by
the explicit reserve check: B had 1,484 free entries against a 1,536-entry
reserve, while A had 903. The device rejected the admission on all ranks before
an HBM overflow. Four shards passed the trained search. Exact controls, source,
model and graph hashes, report hashes, per-run timings and GCS evidence are in
docs/research/2026-11-18-v5e4-beam262144-shards4-s2-ready-search.md. This
establishes trained-search execution at beam 262,144 with the tested four-shard
geometry; it does not establish CUDA dispatcher parity, physical overlap, or
benefit from four experimental S2-ready queues.
