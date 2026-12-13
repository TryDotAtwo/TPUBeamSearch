# Flex-start run: history publication and tiled peer DMA

Source baseline: MultiGPUBeamSearch `7c25b3c6ecd0becdcbd8d819a71bb575eaad3912`.
The earlier architecture and ownership audits remain the acceptance boundary.
The experiments below do not implement or demonstrate CUDA's complete S1–S5
pipeline.

## TPU Builders capacity

The 2026-11-16 TPU Builders award email says that a pool of Flex-start TPUs is
reserved for builders, and that $1,000 in credits were applied to the specified
billing account for 365 days from that date. The program's
[getting started guide](https://docs.google.com/document/d/1u2W79sxupb1Nm53zONbsnjyHzwcjuu-76urThl-MhRs/edit)
describes the pool as shared among builders in specific zones. For v5e it lists
`us-west4-a` and `europe-west4-b`, legacy queued resources, and serving slices
of at most 2x4. These are pool offerings, not proof that an individual project
has an eight-chip quota. The program says to contact support when other capacity
or assistance is needed. No message was sent.

This run's existing v5e-4 used `FLEX_START` in `us-west4-a`, matching the
guide's request mode and zone. The returned queued-resource metadata did not
prove which backend pool supplied capacity. The project billing account matches
the account in the award email, but the actual remaining credit balance and
which charges used credits were not independently retrieved. The guide says
Flex-start machines cannot be stopped and restarted and must be deleted when
finished. Credits do not change the user's explicit spending limit.

## Experimental changes

* `experimental_async_history` schedules the history device-to-host copy, then
  stages the previous depth on one background worker while the next depth may
  execute privately. Publication and solution replay still wait for the same
  validation, and a failed preceding depth prevents publication of later ones.
  At most two pending depth publications are retained. This does not remove all
  host communication or establish device-compute overlap from host timestamps.
* `experimental_pipeline_tiles` starts all live, independent 128-record peer
  transfers for an epoch before waiting. It uses separate tile send/receive
  semaphores and waits for both transfer directions, the local snapshot, and the
  peer acknowledgement before reuse. It overlaps transfer requests inside one
  exchange; the S1/S2, S3, S4, and S5 computations remain serialized.

Both switches are opt-in. Base overlay SHA-256:
`5d04a3f9dc63a565dd8bad4ba9cc870acc572fccc11a3dc714d50a56d96f882b`.
DMA overlay SHA-256:
`3517feb006431e1fb0fcfd1b5a33a6b1dbdc94e69bf0da4822cc5f605bdc65bb`.

## Four physical v5e results

* An independent reachable-state and complete parent-history oracle compared
  synchronous and asynchronous publication over three depths. For 65,536
  initial candidate slots, all four baseline/async runs produced 65,528 unique
  final states with identical state-set and history hashes. A smaller 4,096-slot
  case also passed.
* The whole, tiled, and pipelined-tile transports passed 12 count patterns each
  across four ranks, including empty and uneven transfers. A 524,288-candidate
  fixed-score pressure run agreed with the earlier TPU path on all checked case
  fields except execution time and input padding hash. It exercised pressure,
  a subsequent depth, an empty rank, and parent-count overflow.
* The 20-move trained Megaminx search produced the same result before and after
  enabling the tile DMA flag. Both solutions were independently replayed using
  the graph's permutations; graph and weights were verified by SHA-256.
* On a warmed synthetic fixed-score depth of 524,288 candidate slots, after one
  warm-up and three timed executions on the same TPU, median time was
  2.118039 s for tiled exchange and 2.118363 s for pipelined tile requests.
  This does not demonstrate a speedup and is not full model-search throughput.
  Compiler memory analysis reported 10,772,992 argument bytes, 261,120 output
  bytes, 6,391,296 temporary bytes, and zero alias bytes for both executables;
  this is the compiler report for this workload, not a measured HBM peak.

The corresponding receipts are under `test_results/v5e4-flex-d3845e29/`.
`validation/verify_v5e4_async_pipeline.py` rechecks the source hashes, downloaded
object hashes, physical chip identities, pressure cases, and trained replay. It
passed after transient GCS download failures were retried; its receipt is
`test_results/v5e4-flex-d3845e29/async-pipeline-verified.json`.

The remaining central work is actual concurrent stage execution with bounded
device-buffer ownership, timeline evidence, HBM accounting, and comparison to
the complete MultiGPU dispatcher on matching inputs. The four-chip tests do not
cover an eight-chip or multi-host run.

## Independent S2 and score-group prefetch

Two additional options are disabled by default:

* `experimental_independent_s2` builds each ring's S2 batches from the same
  initial error state, while retaining ordered, rank-agreed solved admission.
  Any later fatal result makes the whole attempt private and unpublishable.
  A four-v5e ring test matched the sequential implementation for two solved
  slots, an invalid first or second slot, and an error already set on one
  rank; earlier private solved records may still exist after a fatal result.
* `experimental_prefetch_score_groups` permits the following model-score group
  to be computed independently of the current ring's admission. It currently
  requires an inference group aligned to a whole number of rings. A speculative
  score group is never admitted after a prior ring fails. Local tests include
  padded groups, empty/asymmetric ranks, and a simulated common mid-depth
  failure. This is a graph scheduling experiment, not a claim of overlap.

The independent S2 path passed a 524,288-slot, four-v5e fixed-score test against
the existing independent oracle, including request 2, a second depth, an empty
rank and rejected parent-count overflow. For the same synthetic workload, one
warm-up and three timed runs yielded medians 2.118121 s sequential and
2.118099 s independent: no measured speedup. A separate 131,072-slot XProf
trace contained 256 occurrences of each of four named S2 operations per chip.
None of the 1,024 named S2 XLA-op intervals on any chip overlapped another S2
interval in either variant. This observation is limited to the exposed XLA
event intervals and does not identify activity inside a fused kernel.

On the same four v5e chips, the trained 20-move Megaminx search produced the
identical result before independent S2, after independent S2, and after enabling
score-group prefetch. The solution was independently replayed from the frozen
graph and the model/graph hashes were checked. This is a correctness example,
not proof of equal search behavior on every input or of CUDA scorer parity.
`validation/verify_v5e4_independent_prefetch.py` verifies the source overlays,
receipts, physical chips, trace hashes, and replay for these results; its output
is `test_results/v5e4-flex-d3845e29/independent-prefetch-verified.json`.

On a separate trained-model depth with 393,216 candidate slots, 4,096 parents
per chip, beam width 16,384, and the frozen FP16-precise Megaminx weights, all
returned arrays matched between serial scheduling and score-group prefetch. All
16,384 retained parent/move records were replayed against the generated input.
One warm-up followed by three synchronized timings gave medians 6.244576 s and
6.238932 s respectively. This approximately 0.09% difference is not sufficient
to establish a speedup. Compiler-reported temporary memory was 32,868,352 and
35,964,416 bytes respectively; this is not a measurement of peak HBM.

Another trace used 98,304 candidate slots and the same model. Model matrix
operations were found by the source location of `jnp.matmul`, where XLA
reported them as convolution fusions, rather than by matching `dot` in their
names. On each of four chips, 64 such model intervals and 256 named S2 intervals
were present. No model/S2 interval pair overlapped in either scheduling variant.
The source-attributed analysis, raw traces, and hashes are retained in
`prefetch-model-source-overlap.json` and the corresponding profile archives.
This conclusion covers XLA Ops event intervals, not inner-kernel execution or a
complete hardware-engine timeline.

The same trace identified four `beam_hist_sorted_ranges` calls per chip, each
approximately 0.556 s in that traced run. The existing diagnostic histogram
sorts records, then scans score-bin windows and performs binary lookups. The
CUDA reference instead sorts and reduces score keys before scattering the
unique counts into the inactive histogram, then publishes it. A separate
experimental scatter histogram is available behind an opt-in flag in the S4
and pressure paths. Its integration into whole depths, A/B publication, and
memory behavior still require physical TPU validation.

The isolated four-chip test of that scatter histogram used 8,192 records per
chip and 307,201 legal score bins. It covered random keys, 8,192 identical keys,
an empty rank, truncated input, invalid/out-of-domain keys, and repeated boundary
keys. Both implementations matched an independently reconstructed NumPy
histogram in both cases. After one warm-up and five synchronized timings, the
medians were 0.557099 s for the existing histogram and 0.000288 s for the JAX
scatter experiment. These times are for the isolated histogram, not for a beam
depth. The compiler reported 1,229,312 output bytes and zero temporary bytes
for each executable; it is not a measured HBM peak. The experimental scatter
is a JAX operation compiled for TPU, rather than a Pallas kernel. v5e does not
have SparseCore, so SparseCore-specific scatter APIs are not applicable to this
machine. See the [JAX TPU hardware reference](https://docs.jax.dev/en/latest/pallas/tpu/hardware.html).

`validation/verify_v5e4_histogram_scatter_probe.py` validates the source-bound
receipt and independently rebuilds the two NumPy reference cases. On a later
four-v5e allocation, the opt-in scatter variant also passed a 524,288-candidate
pressure fixture: request 2 on all four ranks, a subsequent depth, an empty
rank and rejected parent-count overflow. The 393,216-candidate trained-model
depth returned identical arrays with both histograms, including 16,384
independently replayed parent-history entries. After one warm-up and three
synchronized timings, the medians were 6.244621 s and 0.678714 s respectively
(9.20x for this one workload). Compiler-reported temporary bytes were
32,868,352 and 43,545,088; these are not measured peak HBM. A 20-move
Megaminx search matched the previous TPU result and was independently replayed.
`validation/verify_v5e4_histogram_suite.py` checks the frozen source archive,
downloaded receipts and solution replay. Scatter remains opt-in and has not
established numerical scorer parity or complete dispatcher parity with CUDA.

A separate, opt-in building block places the local resident A/B append between
the start and completion waits of peer tile DMAs in one Pallas call. Its caller
must still reserve capacity, own the banks and collectively agree failures
before publication. Interpreter tests included four ranks, an empty local
partition, an overloaded rank and peer-slot reuse. The physical four-v5e
component test compared balanced traffic, asymmetric and empty sends, and
local overflow with both the sequential implementation and NumPy arrays.
Seven synchronized timings gave medians 0.387 ms (separate) and 0.396 ms
(combined): no speedup was demonstrated. The trace exposes the combined call
as one XLA event and does not show inner DMA/compute engines, so it cannot
establish physical overlap. `validation/verify_v5e4_overlap_probe.py` checks
the source-bound receipt and these trace limitations. The block has since been
wired into the ring search behind `experimental_overlap_local_transport`.
Two-rank interpreter tests cover local and remote records in the same round,
multi-tile input, and common refusal without changing the banks. Both the
immediate-DMA and execute-on-wait modes of the TPU interpreter passed with race
detection; the isolated component also passed with four virtual ranks.
On four physical v5e chips the wired path passed the 524,288-slot request-2
fixture, and a 393,216-slot trained depth produced the same 27 array hashes and
16,384 replayed winning histories as the non-overlapping version. One warm-up
and three timed runs gave 0.541357 s versus 0.532793 s for that one depth. The
20-move trained search produced the same result apart from the explicit option
in its JSON report. `validation/verify_v5e4_integrated_overlap.py` verifies the
source-bound results. This is one S3 boundary; it does not reproduce S1/S2/S4
concurrency or establish simultaneous DMA and compute-engine activity.

The later XProf trace of the 393,216-slot trained depth shows that the old
`beam_hist_sorted_ranges` accounts for approximately 5.56 s of named XLA-op
intervals on each chip. With the scatter histogram, those calls disappear. On
each chip, the 1,024 candidate/hash operations sum to approximately 0.153 s and
the 257 histogram-row packing calls to approximately 0.138 s. These are sums of
named XLA-op intervals, not a critical-path decomposition: control-flow
intervals overlap or contain their children. The raw source-bound traces and
analysis are stored with the `74ac03d1` results.

The public search now checks the small solution-control arrays before reading
the solved-record arena to the host. On the four-v5e trained search above, an
audit of explicit `jax.device_get` calls observed 19 depths with zero solution
attempts and no solved-arena readback, followed by one readback on depth 20.
The resulting output was byte-identical to the earlier TPU result. The audit
does not measure the entire physical bus, and scalar controls and some history
still cross the host boundary. `validation/verify_v5e4_solved_readback.py`
checks the frozen overlay, downloads and this limited observation.

The serialized ring can now avoid rebuilding the histogram row arrays when
no S4 job committed. This decision compares both the completed-job count and
the S5 update count; checking version bits alone is insufficient because the
two pressure sweeps can toggle a version twice. On four v5e chips, a matching
393,216-slot trained depth returned the same 27 array fingerprints and replayed
all 16,384 winning histories in both source-isolated runs. One warm-up and
three synchronized runs gave medians 0.678678 s before and 0.541445 s after.
The same overlay passed the 524,288-slot request-2 fixture, including the next
depth, an empty rank, score ties and rejected parent-count overflow, and the
20-move search was byte-identical to the earlier result. The checks and their
scope are recorded by `validation/verify_v5e4_histogram_reuse.py`. The timing
is for one specific depth on TPU and does not establish CUDA parity.

## S3 inner trace and split-operation experiment

An XProf `TRACE_COMPUTE_AND_SYNC` trace of the isolated S3 local-append/peer
exchange component recorded synchronization events on all four v5e chips, but
did not expose independent physical VPU and DMA-engine activity lanes. Its
source hashes, downloaded archives and per-chip events are checked by
`validation/verify_v5e4_overlap_engine_trace.py`.

A second, profiling-only source overlay added three named Pallas regions and
enabled custom-call region tracing and LLO debug metadata. On each chip the
three profiled executions contained the expected three peer epochs, with the
`beam_peer_start`, `beam_local_append`, and `beam_peer_wait` regions in that
order. The first epoch's active local append occupied approximately 17.4–18.2
microseconds in this instrumented component. The other epochs' append is
inactive by construction. The tracing flags alter the executable; those values
are not an uninstrumented beam-search benchmark. The trace does not time the
ICI DMA engine separately, so command ordering is not evidence that the
physical DMA and compute engines were simultaneously busy. The source overlay,
test cases, and per-chip scope sequences are verified by
`validation/verify_v5e4_overlap_regions_trace.py`.

The JAX design note on [decomposed Pallas async operations](https://docs.jax.dev/en/latest/pallas/design/async_note.html)
also describes a possible next step: pass DMA semaphores between separate
Pallas calls and constrain independent work between start and wait. It warns
that scheduling, preserving the source buffer lifetime, and defensive copies
must all be handled. `validation/tpu_v5e4_split_dma_mxu_probe.py` is an isolated
diagnostic for this idea, not a search implementation. It retains the source
through the done call, uses private output, and adds explicit optimization
barriers. It lowered abstractly for four TPU ranks; the local JAX 0.10.1 TPU
interpreter cannot initialize returned semaphore dtypes, with either default
or zero initialization. Thus local lowering is not runtime acceptance.

On the same four physical v5e chips, the separate-call diagnostic transferred
4 MiB per rank around the ring while multiplying 512×512 BF16 matrices with
FP32 output. Both the serialized and start/compute/wait schedules matched
NumPy for the wire data and matrix result. In all three profiled calls on each
chip, the matrix XLA operation was between the DMA-start and DMA-wait custom
calls in the latter schedule; in the serialized schedule it was after the
wait. The wait itself still occupied about 87–89 microseconds in the former
schedule, while the matrix operation occupied about 3.1 microseconds. This is a
synthetic component with profiling flags enabled, and the trace does not
independently time physical ICI DMA-engine activity. It is not evidence that
the beam-search S1/S3 pipeline is implemented. The raw archives and checks are
covered by `validation/verify_v5e4_split_dma_mxu.py`.

The trace also exposed full 4-MiB payload layout copies before and after the
transaction. A separate source-frozen run donated the input and the compiler
reported 4 MiB of input/output aliasing, but the trace still contained full
payload copies (including a copy-start/copy-done pair). The output remained
correct against NumPy, yet donation alone did not remove these copies in this
setup. `validation/verify_v5e4_split_dma_mxu_donate.py` checks both the
four-chip execution and the copy evidence. Compiler memory analysis does not
measure the application's actual peak HBM consumption.

The split operation was then adapted to the actual eight-word, 128-record
S3 tile format and separately tested across all three peer epochs on four
v5e chips. Fifteen count patterns, including empty and asymmetric transfers
and boundaries 1, 127, 128, 129, 4095 and 4096, matched both the existing
tiled transport and a NumPy wire oracle. The primitive retains send buffers
and semaphores until completion; the caller must agree matching counts and
reserve private buffers before starting an epoch.

An additional isolated probe placed one trained Megaminx S1 score group
between the first peer's start and wait. The same fifteen patterns matched the
existing transport and the wire oracle, while scores remained identical. On
each chip XProf recorded eight source-attributed matrix operations in that
interval for each of three profiled transactions. Profiling was enabled and
physical DMA-engine occupancy was not independently timed. The two medians,
0.918890 ms and 0.890090 ms, cover only this one group and exchange, with one
warm-up and seven measurements. They are not whole-search throughput and do
not demonstrate an integrated S1/S3 pipeline. Source archives, four-chip
results, and the traces are checked by `validation/verify_v5e4_split_peer.py`
and `validation/verify_v5e4_split_peer_s1.py`.

The split peer exchange is now opt-in in the actual S3 ring, initially with
each start followed immediately by its wait. On four physical v5e chips the
same frozen source ran a 393,216-candidate trained depth in both modes: all
27 returned array hashes matched and all 16,384 winning histories were
replayed for each mode. The split path also passed a 524,288-candidate
fixed-score fixture with request-2 pressure, ties, a subsequent depth, one
empty rank, and coordinated parent-count overflow. A trained 20-move search
matched the earlier result. One warm-up and three timed executions of the
single trained depth gave medians of 0.541367 s and 0.539440 s. This is not
evidence of a meaningful speedup or an S1/S3 pipeline. The frozen-source and
downloaded-result verifier is `validation/verify_v5e4_split_integration.py`.

## Experimental S1 placement inside the S3 exchange

An additional opt-in path passes one private prefetched score group through
the first split-peer start/wait boundary. It is disabled by default; a failed
ring prevents the speculative result from being admitted. The path retains
the peer future and dependencies across both optimization barriers. This is
not the full independently scheduled CUDA S1/S2/S3/S4 pipeline.

The source-frozen overlay with SHA-256
`1595429ff5e270da828ceeb0961ea69a8c2de9f11317e17a3c8779cc35ce258a`
ran a 393,216-candidate trained Megaminx depth on four physical v5e chips
with the option both off and on. All 27 returned array fingerprints matched;
each run replayed all 16,384 winner histories. The medians from one warm-up
and three timed executions were 0.535408 s and 0.539601 s. Profiling flags
were enabled; this is one depth, and these numbers do not establish a speedup.

The attempted 524,288-slot pressure test failed with coordinated error and
stop flags on all four ranks. A control run with the score-overlap option off
failed on the identical input. That fixture has 18,975 distinct candidates at
the tied score cutoff, versus 16,384 combined A/B slots across the four ranks;
the exact cause of the error is not yet isolated. A second fixture using a
different score distribution was rejected by the host oracle before device
execution because its beam cutoff did not split a tie. Neither result is a
successful pressure test of the new option. The earlier split-peer-only
pressure test above is a separate result. A third prepared fixture did not
execute: its generated shell runner had CRLF line endings. Its launch log was
preserved, and that launch is not counted as a physical test. A subsequent
CPU-only preparation of its three-byte score variant reports 2,185 candidates
at a cutoff of zero, with 1,024 retained. An LF-only runner was prepared for a
later physical test; neither preparation proves device execution or pressure
handling.

An XProf capture of a smaller depth collected 1,000,127 events, showing two
three-peer ring exchanges per chip, while a score group spans eight rings in
that configuration. The capture therefore ended before the relevant prefetch
and gives no conclusion about integrated S1/S3 overlap or physical DMA-engine
occupancy. Start/wait events are paired by their compiled suffix because the
compiler may interleave distinct peers. `validation/inspect_v5e4_score_peer_trace.py`
and `validation/verify_v5e4_score_peer_partial.py` record the limited evidence;
the all-or-nothing suite verifier must not pass for this incomplete run.

## Follow-up with an earlier score group

A new four-v5e run reduced the profiling-only configuration to one ring per
score group (64 allocated parents per rank; inference batch 16) so the next
group occurs within the captured part of the execution. The source-frozen
depth completed, replaying its 256 winner histories. Its 1,000,127-event XProf
trace contains six matched split-peer start/wait pairs per chip. On each chip,
up to eight source-attributed S1 matrix operations occur between a paired start
and wait. The profile archive SHA-256 is
`d77deedd081ddd90f8deca3af097c297c2e735e75ed00655db0de5ad4e47b799`;
`validation/inspect_v5e4_early_score_peer_trace.py` checks the archived trace.
This demonstrates the exposed XLA operation ordering in this small,
instrumented configuration. It does not independently measure ICI DMA-engine
occupancy, demonstrate a whole-search speedup, or prove a fully concurrent
S1–S5 pipeline.
