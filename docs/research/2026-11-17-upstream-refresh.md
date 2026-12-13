# Upstream refresh: 17 November 2026

The CUDA reference inspected here is MultiGPUBeamSearch `main` at
`f83b5b658358c5df5067f03dfbb970b2e7551e4e`, checked during the active run.
The immediately preceding refresh was pinned to
`4a16113cd376ed99fcdda2afa341d3270e6d78df`. The previous audit was pinned to
`7c25b3c6ecd0becdcbd8d819a71bb575eaad3912`. The exact upstream comparison is
`git diff --name-only 7c25b3c6ecd0becdcbd8d819a71bb575eaad3912 4a16113cd376ed99fcdda2afa341d3270e6d78df`.
This is a snapshot, not a promise that the upstream branch cannot move again.

The changes between these revisions do not touch `cuda/stream1.cu` through
`cuda/stream5.cu`, `cuda/dispatcher.cu`, `cuda/static_memory.cu`,
`cuda/final_materialize.cu`, `src/config.hpp`, `src/history.cpp`, or
`tools/production_runner.cu`. Consequently the prior source-bound audit of
those files remains applicable to this revision; this is not a claim that the
entire upstream repository was unchanged.

The newer `4a16113..f83b5b65` comparison likewise has no changes under
`cuda/`, `src/` or `tools/production_runner.cu`. Six commits add and connect
standalone Rust-owned and borrowed-device CNOT domain operations, including
borrowed expansion, unseen/selection and Rust record-exchange integration.
The current upstream documentation still describes some CNOT stages and scorer
lifetimes as awaiting migration. TPUBeamSearch has no corresponding CNOT
domain, so these additions widen the explicitly unported CNOT feature surface;
unchanged permutation-dispatcher files do not establish full-repository parity.

## Host control versus resident candidate data

In the pinned permutation dispatcher, `append_stream3_ready_queue` copies the
ready count and a bounded list of ready physical shard identifiers from GPU to
host, and clears that count on the device (`cuda/dispatcher.cu:3239` onward).
The inspected local donor file matches the pinned `4a16113` dispatcher after
CRLF-to-LF normalization; the normalized SHA-256 is
`c87f4f58ded37f59c99efcc9422a0a282832e77672b546df511228bdad5e8c91`.
The host maintains the pending/free/busy S4 queues, queries completion events,
and launches S4 graphs on independent slot streams (`cuda/dispatcher.cu:2554`,
`3666`, `3712`). Its main loop can advance ring producers, S3 and those S4 slots
independently (`cuda/dispatcher.cu:4085` onward). Thus the donor keeps the
candidate records and major computation device-resident, but its control plane
is not entirely host-free. This observation is specific to the inspected
permutation dispatcher; it does not imply that debug readbacks are normal-path
candidate transfers or that every donor configuration has identical overlap.

The present TPU ring moves readiness and error decisions into a compiled graph,
but ordinary S3 admission and S4 service are still sequenced in that graph.
The independent-pair experiment below does not resolve that architectural gap:
it enables independent S4 pair jobs only after S3, and the request-2 pressure
path remains serialized. It is not evidence of the CUDA dispatcher's full
asynchronous stage concurrency.

## Independent pipeline ring dimensions

The current permutation dispatcher has two different ring dimensions. In the
pinned upstream source, `b_micro`, `inference_parallelism`,
`stream3_batch_candidates`, `stream4_active_sort_slots`, `ring_count`,
`shard_buffer_count`, and `final_materialize_chunk_candidates` are independent
configuration values (`src/config.hpp:65-82`). The inner
`ring_slot_count` is derived from `stream3_batch_candidates / (b_micro *
move_count)` after checking divisibility (`src/config.cpp:56-61`). The outer
`ring_count` sizes the dispatcher's physical ring-state pool; each entry moves
through `Free`, `Stream1Running`, `ReadyForStream3`, and `Stream3Running`, with
separate S1-running and S3-ready queues (`cuda/dispatcher.cu:2062-2070`).
`launch_free_rings` launches work into free outer rings, and the main scheduler
advances ring producers and S3/S4 consumers independently
(`cuda/dispatcher.cu:3100-3105`, `4045-4132`). Thus neither the number of
inference microbatches nor the number of inner S3 slots determines the outer
ring pool.

In TPUBeamSearch, `experimental_ring_slots` is the inner S3 slot count: it
groups S2 batches into one S3 transaction in `beam_fixed_score_depth.py:489-535`
and sets the logical S3 reservation in `beam_search_api.py:676-681`. The local
`num_rings` is the number of frontier groups to admit in an ordered `scan` or
`while_loop` (`beam_fixed_score_depth.py:95-103, 492-493, 566-629`); it is not a
pool of physical buffers. `experimental_split_peer_s2_overlap` prepares the
next ring's S2 batches during the current ring's peer-transfer window, then
admits them only after the current ring's common decision
(`beam_fixed_score_depth.py:115-202`, `beam_ring_exchange.py:151-170`). That is
one speculative producer payload, not the CUDA outer ring state machine.

The next implementation must introduce an independently bounded outer
producer/ready-ring pool and keep its capacity separate from `ring_slots`,
`inference_batch`, S3 admission size, S4 sort slots, S5 send/receive buffers,
and the final materialization chunk. Every physical slot needs a ring ID,
generation, owner and completion state. The first safe increment can run S1/S2
producers ahead while retaining ordered S3 collective epochs; it must not be
reported as full CUDA `ring_count` parity until S3/S4 scheduling, backpressure,
reuse, common failure rollback and the physical TPU timeline all match.

The update includes the separate CNOT search and distributed rank supervision.
It moves CNOT expansion, selection, radix, goal and exchange operations into
C++ ATen stages and moves stage orchestration, distributed goal/error
coordination and Stream 5 communicator ownership into Rust/native runtime.
Upstream `integrations/cayleypy_native/CNOT.md` specifies packed binary matrix
states and CNOT row-XOR actions. This is a distinct state/action contract from
the permutation generators currently consumed by
`src/tpu_beam_search/native_artifacts.py`. The TPU implementation has no
corresponding CNOT pipeline or cluster supervisor. Passing permutation-search
tests therefore does not establish feature parity with the whole current
upstream repository.

The CNOT path cannot be represented as the permutation port's fixed 128- or
256-byte state plus the existing Hash128 deduplication. Its packed matrix is
`int64[batch,n,ceil(n/64)]`, for 2–256 wires, and a gate XORs one row into
another. The upstream checks every possible one-gate completion before applying
the model shortlist. It routes shortlisted matrices to hash owners, resolves
hash collisions by comparing the *entire* matrix, rejects closed matrices,
scores distinct children, and uses finite raw `V` plus lexicographic gate
history for the distributed cutoff. Winner matrices are redistributed; the
returned construction-order gates are independently replayed from identity.
The upstream documents that this path materializes and exchanges full matrices
and uses layer barriers. A TPU CNOT port requires its own packed-domain,
owner-side full-equality, closed-set, scorer, history and replay contracts;
the permutation tests in this repository establish none of these.

## Full buffers and tied scores

For the permutation dispatcher, `cuda/dispatcher.cu` reserves
`stream3_batch_candidates + stream5_recv_slot_capacity` in a single writable
physical bank of each logical shard before a multi-rank S3 round. A request 2
performs a physical S4 flush, exact A/B threshold update, then another physical
flush. If the local bank still cannot meet the reservation, the dispatcher
throws `Stream3 round cannot reserve local plus remote capacity before launch`.
`cuda/stream4.cu` keeps scores equal to the threshold; it does not silently
discard ties to make space. The final logical A/B merge is a later operation.

The TPU `beam_round_reservation.py` makes the same B+R bank-room check and
collectively propagates denial after pressure. This source comparison does not
prove that a particular physical TPU failure had that cause, nor does it
prove full CUDA parity. In the recorded 524,288-slot diagnostic with 18,975
distinct candidates tied at the cutoff, aggregate bank capacity was 16,384;
the run reported coordinated candidate/final errors with score/peer overlap
both enabled and disabled. Further physical checks distinguish a legitimate
capacity rejection from an implementation defect in cases that should fit.

### Follow-up physical run

On the same owned four-chip v5e machine, the 524,288 allocated-candidate-slot
fixture was rerun with 2,185 distinct candidates tied at the cutoff and with
18,975 tied candidates in larger banks. Both the serialized and experimental
score/peer-overlap variants passed for both capacities. Each run checked
pressure, the next depth, one empty rank, and collective rejection of a parent
count overflow; 1,024 selected records were checked against the host oracle.
The initial three-byte fixture's second-depth oracle incorrectly required the
cutoff to split a tie at *every* depth; that requirement is now restricted to
the first intended tie fixture, while second-depth winner identity and order
are still checked. The initial oracle failures are retained in the result files.

The previous 18,975-tie failure with 2,048 entries per bank is consistent with
the original dispatcher's reserve rule: one rank's recorded fuller-free bank
had 510 slots available while the next local-plus-remote reservation required
512. This is an inference from recorded counters and source; the failed run did
not directly trace the branch that produced the error.

`validation/verify_v5e4_tied_followup.py` verifies source archives, download
checksums, physical device identities, the four fixture outcomes and the
following bounded-loop comparison. Its receipt is
`test_results/v5e4-flex-f29b7e01/tied-and-bounded-live-verified.json`.

### Bounded live ring schedule

The opt-in `experimental_bounded_live_loop` replaces iteration through the
unused tail of a capacity-sized ring scan by a loop with the same rank-agreed
live limit. It requires both the experimental ring and the common live
schedule; the default remains the static scan. Ranks still visit the same
ordered live rings and must collectively propagate failures. It does not
implement independently scheduled S1, S2, S3 and S4 or remove the host
publication boundary.

On four physical v5e chips, a one-depth trained Megaminx comparison allocated
393,216 candidate slots but used 9,600 live candidates from rank counts
`[128,256,16,0]`. The 27 returned array fingerprints matched, and each run
independently replayed all 1,024 winner histories. After one warm-up, three
synchronized executions had medians of 72.589 ms for the static scan and
72.287 ms for the bounded loop. This small difference is not evidence of a
meaningful speedup, and these are not full-search or CUDA measurements.
The bounded and static versions also passed the 524,288-slot, 2,185-tie
pressure fixture described above.

The same machine then ran the full 20-move Megaminx search with both loop
settings. Both returned identical reports apart from the opt-in flag; the
20-move solutions were independently replayed. These process-level runs
include compilation and are not a search-performance comparison.

### Logical parent bound before final DMA

Final materialization now receives each source rank's actual parent count and
rejects requests outside that count before reading the parent arena. Previously
it checked the allocated arena bound at that point and the logical count later
when publishing history. An invalid request on rank 2 was observed as a common
error on all four physical ranks, and no final frontier record was published.
The corrected path also passed the 524,288-slot pressure fixture and returned
the same trained 20-move search report as the preceding version. Source and
runtime evidence are checked by `validation/verify_v5e4_parent_bounds.py`.
The separate host history-publication validation remains necessary; this
change does not establish that all history invariants are device-validated.

### Private S2 preparation during split-peer exchange

The opt-in `experimental_split_peer_s2_overlap` schedules construction of the
next private S2 ring in the existing work interval between a peer start and
wait. Current-ring solved records are still admitted in order; the next ring
is admitted only after the current rank-agreed result. If reservation or a
collector rejects the ring, the work payload can remain unchanged, and the
common error must prevent admission of the stale speculative data. For that
reason this mode requires independent S2 and split-peer score prefetch. In
first-solution mode it requires depth-boundary stop; in collect mode it now
also checks the rank-agreed fatal status before admitting the next ring.

On four physical v5e chips, source-identical versions with the flag off/on
processed 393,216 live Megaminx candidates in one trained depth. All 27 return
array hashes matched and all 16,384 winning states in each run were replayed.
With one warmup and three synchronized calls, the medians were 537.767 ms and
544.099 ms respectively; this measurement shows no speedup. A separate
524,288-slot pressure fixture with 2,185 tied candidates at the cutoff checked
the next depth, an empty rank, and collective parent-count overflow rejection;
its outcomes matched with the flag off/on. The archive, four-device reports,
source checks and comparisons are verified by
`validation/verify_v5e4_s2_prefetch.py`. These runs do not establish actual
ICI DMA-engine overlap or a complete CUDA dispatcher pipeline.

The option was then exposed through the experimental API and CLI and checked
with two full first-solution searches on the same four-chip machine. With beam
width 16,384 and a 20-move Megaminx scramble, both modes returned the same
20-move solution and matching reports apart from this flag. Each solution was
also replayed locally from the source-pinned puzzle graph by
`validation/verify_v5e4_s2_search.py`. The process wall times, 122 and 123 s,
include compilation and are not a throughput benchmark. K1/K2 touch modes,
collection mode and complete CUDA dispatcher equivalence are not established
by this comparison.

A small, source-pinned XProf trace captured one depth with 64 parents per rank
and one ring per score group. On each of four chips the XLA-op trace contained
up to four S2 hash/goal operations between a paired peer start and wait. The
211,968,717-byte profile archive and its source/device evidence are checked by
`validation/verify_v5e4_s2_trace.py`. These are recorded XLA intervals, not
measurements of concurrent physical ICI DMA activity.

A separate deliberately oversubscribed fixture used 524,288 candidate slots,
2,048 entries per bank and 18,975 equal-score candidates at the cutoff. Both
S2-prefetch modes returned a common error on all four ranks after three
pressure updates per rank; final frontier and history arrays were empty, and
all 27 returned array fingerprints matched. This check is captured by
`validation/verify_v5e4_s2_denied.py`. It does not identify the precise
internal failure branch, although it is consistent with insufficient room for
the reserved local and incoming records.

The same S2-prefetch boundary was subsequently enabled in collect mode. Two
source-identical searches on four physical v5e chips processed 262,144 initial
candidate slots, continued for two depths and each reproduced all 262,138
unique final states through an independent complete state-set oracle and
two-layer history replay. Ordered frontier hashes, both history layers and the
solution records matched with prefetch disabled/enabled. A 524,288-slot,
18,975-tie oversubscribed case again returned a common error and empty final
frontier/history in both modes; it does not trace the internal rejection
branch. The frozen sources, device identity and downloaded results are checked
by `validation/verify_v5e4_collect_s2.py`, with the receipt at
`test_results/v5e4-flex-c17ea904/collect-s2-verified.json`. This is TPU-to-TPU
comparison, not validation against the native CUDA dispatcher or proof of
physical compute/ICI overlap.

### Combined local admission and speculative S2

When both split-peer transport and local-admission overlap are selected, the
first peer start now precedes local A/B admission. Independent next-ring work
and the local admission are placed inside the same start/wait boundary, with
the peer source, receive destination and semaphores retained until completion.
The updated A/B/control and any speculative S2 payload remain private until the
existing all-rank agreement succeeds; a rank-wide error prevents stale
speculative work from entering the next ring. The legacy fused local-transport
path is unchanged when split-peer is disabled. These are graph and ownership
claims, not evidence that TPU execution engines actually overlap.

The source-identical combined boundary and its preceding serialized local
admission passed on four physical v5e chips. Each collect run matched and
replayed every one of 262,138 final states over two depths. A separate fixture
with 524,288 candidate slots and 2,185 cutoff ties checked pressure, a second
depth, an empty rank and an invalid parent count; outcomes matched. An
oversubscribed 18,975-tie case returned a common error and an empty final
frontier/history in both paths. These are bounded TPU-to-TPU comparisons, not
complete native dispatcher parity or a proven internal refusal branch.
The archive, source checks, devices and results are verified by
`validation/verify_v5e4_split_local.py` and
`test_results/v5e4-flex-c17ea904/split-local-verified.json`.

A trained Megaminx depth with 393,216 live candidates returned identical
hashes for all 27 result arrays and replayed all 16,384 winning histories in
each mode. With one warmup and three synchronized calls, median times were
544.184 ms for the preceding boundary and 549.280 ms for combined local
admission; this experiment did not show a speedup. Two complete searches with
beam width 16,384 returned the same 20-move solution and matching reports,
apart from the selected experimental flag; both solutions were independently
replayed. Source archives, physical devices, measurements and replay checks are
recorded by `validation/verify_v5e4_split_local_perf.py` and
`test_results/v5e4-flex-c17ea904/split-local-perf-verified.json`. These are
TPU-to-TPU results; they do not establish a speed comparison with CUDA.

A captured XProf trace from the same combined boundary had 64 parents per
rank and one ring per score group. After checking the 212,067,171-byte archive
against its report hash, `validation/inspect_v5e4_split_local_trace.py`
found on each of four devices both S2 hash/goal and local scatter XLA-op
intervals between a paired peer-start and peer-wait interval. The analysis is
saved in `test_results/v5e4-flex-c17ea904/split-local-trace-analysis.json`.
These are XLA operation timestamps; they do not measure physical ICI DMA-engine
occupancy or establish a performance benefit.

### Independent S4 pair prototype

`beam_s4_parallel_experimental.py` constructs independent per-pair S4 jobs
from a shared captured threshold and preassigns non-overlapping completed-job
counter positions. All ranks agree on fallback when any local input is already
fatal or the counter has insufficient space; fallback uses the original
serialized service. A further rank-wide agreement rejects unexpected commit,
claim or counter mismatches. Pair and histogram ownership remain exclusive;
the output of a fatal transaction must not be published.

On four physical v5e chips the standalone prototype, with two pairs per chip,
matched every returned array from the serial service for ready/empty-rank,
one-rank prior fatal, one-rank counter overflow, and completely empty jobs at
the maximum counter. Source archives and device-bound results are checked by
`validation/verify_v5e4_s4_parallel.py` and the receipt at
`test_results/v5e4-flex-c17ea904/s4-parallel-verified.json`. This is a small,
isolated service test: it does not establish full-search equivalence, S3/S4
overlap, simultaneous physical S4 execution, or speedup.

An experimental integration flag now selects that prototype for ordinary ring
service and final drain; request-2 pressure retains its serialized service. The
flag defaults to off. The first physical integrated comparison is recorded
below. It validates selected fixed-depth and collection cases, not the full
CUDA dispatcher or simultaneous S3/S4 execution.

### Integrated independent-S4 v5e-4 comparison

Source archive
`test_results/v5e4-flex-package-b4126c90.json` (SHA-256
`2d990c030aff31c6df2f5bfc0e67581dc6ed89b46f370d376330bf55feedb45f`) ran on
four distinct v5e chips. The frozen comparator and local verifier pass at
`test_results/v5e4-flex-b4126c90/independent-s4-verified.json`; downloaded
Cloud Storage objects were checked by generation, MD5 and SHA-256.

The two-depth collect fixture generated 262,144 candidate slots and replayed
262,138 unique winners. Independent S4 on/off produced identical final counts,
frontier and history hashes, and solution paths. This fixture used four
logical A/B pairs per chip. A trained Megaminx fixed-depth fixture used two
pairs per chip and 393,216 candidate slots. It replayed all 16,384 winners and
all 27 output-array fingerprints matched. With one warmup and three synchronized
executions, the medians were 549.536 ms serialized and 559.965 ms with the
independent-S4 option, about 1.9% slower in this run. Compile times were
118.3 s and 161.8 s. This comparison shows no speedup and does not establish
physical parallel execution.

Separate four-rank request-2 pressure and overflow cases also passed with the
flag off/on: a 524,288-candidate fixture exercised tied cutoff pressure,
continued to the next depth, included an empty rank, and rejected an invalid
  parent count; a second fixture rejected an 18,975-candidate tied cutoff that
could not fit. These paths use the existing serialized pressure service, so
they do not validate independent S4 while pressure is active. A larger
four-pair-per-chip pressure fixture was prepared and abstractly lowered, but
its physical launch did not occur: Google Compute API requests timed out before
SSH command execution.

The two-rank CPU-interpreter depth diagnostic also remains unresolved. It
crashed in the Mosaic interpreter while lowering the serialized baseline,
inside JAX `expand_dims`, before the experimental S4 path ran. It is not a
failure result for independent S4.

The TPU and its queued resource were both independently confirmed absent after
the series. The conservative TPU-only estimate is $90.03 across the approved
$130 series budget; it is a catalog-rate upper estimate, not an invoice, and
excludes storage, networking and taxes. Full comparison artifacts and cleanup
receipt are in `test_results/v5e4-flex-b4126c90/`.

### S4 service inside the split-peer DMA window

The next opt-in path adds a service callback after the first peer DMA starts
and before local S3 admission. It uses the resident A/B, control and histogram
buffers while the peer future owns only its wire source, receive destination
and semaphores. The normal post-S3 S4 service remains, so records admitted by
this ring are still serviced after collector completion. Request-2 pressure
still runs during reservation before either service window.

The callback is wired through fixed/model depth, search API and CLI as
`experimental_s4_during_peer_dma`; it requires tiled split-peer transport and
local-overlap transport. On failure after the callback, the ring round keeps
the callback's committed S4 state and epoch and rejects provisional S3 output.

Local checks: the hook-specific TPU lowering passes, the full depth graph
lowers with two S4 service sites, and API/CLI validation and propagation tests
pass. A four-chip v5e physical run then captured 74 long peer-start-to-done
windows per rank; S4 kernels intersected each one. Collect and pressure outputs
matched. The matched benchmark had identical inputs and 27 output fingerprints,
but the S4-window variant was 2.2362% slower across three timed runs. Each
oversubscribed tied-score probe passed its fatal/empty-final-state checks, but
the strict cross-variant comparator failed on the `hist_active` selector array;
all other 26 array fingerprints, including both histogram banks, match. Keep
the option experimental and disabled by default. These results establish
physical component overlap, not full dispatcher parity or end-to-end speedup.
Detailed artifact hashes and trace measurements are in
`docs/research/2026-11-17-s4-peer-dma-physical-results.md`; the implementation
plan is `docs/superpowers/plans/2026-11-17-s4-peer-dma-overlap.md`.
