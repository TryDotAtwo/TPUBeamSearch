# Donor-Faithful TPU Outer Ring Plan

## Goal

Port the current MultiGPUBeamSearch candidate ring into the TPU path. Preserve
the donor's `B_MICRO * MOVE_COUNT` slot size, independent per-slot parent counts,
one S3 threshold/dedup pass over the completed ring, and the outer ring's
producer/consumer lifetime. Keep candidate data on device. The donor contract
is pinned in `docs/superpowers/specs/2026-11-19-donor-faithful-outer-ring.md`.

## Implementation stages

1. **Per-slot validity and S3 contract**
   - Build a device-side candidate validity mask from each slot's parent count.
   - Reject malformed count vectors and any count above `B_MICRO` fail-closed.
   - Let the existing S3 threshold/dedup/split path consume that mask, so
     inactive intervals never compete at the threshold or enter dedup.
   - Preserve each candidate's donor payload ID through global S3 ordering.
2. **Completed-ring assembly**
   - Produce each fixed slot through S1/S2 and preserve its payload base.
   - Assemble the slot SoA outputs into one fixed-shape S3 input and run S3
     once per completed ring.
   - Keep solved-candidate flags aligned with the original slot payload IDs.
3. **Outer ring lifetime**
   - Model `Free -> Stream1Running -> ReadyForStream3 -> Stream3Running -> Free`.
   - Publish a ring only after all configured slots finish. Release it only after
     local collection and all incoming exchange/collection work completes.
   - Preserve the fixed collective schedule on every rank; do not claim overlap
     until TPU execution traces establish it.
4. **One-depth orchestration and acceptance**
   - Join the rank-sharded scheduler, exact request-2 final flush,
     frozen selection/materialization, and atomic frontier/history publication.
   - Reset only per-depth A/B, collector, histogram, threshold, and final
     materialization state; carry solved records and whole-run error/stop.
   - Keep rank-local frontier arrays on their owning devices when constructing
     the rank-leading input to the next call.
   - Local oracle tests: one-slot equivalence, multiple active slots, a partial
     final slot, zero-count slots, cross-slot duplicate hashes, invalid counts,
     and no A/B mutation on overflow.
   - Trace the full shape at four and eight ranks without host data readback.
   - [x] Run the maximum configured request-2/serialized-round pressure and
     fail-closed overflow gate on the existing four-device v5e-4 VM. v11 passed
     with exact pre-reserved equivalence; the output archive and HLO are pinned
     in `docs/TPU_PORT_LEDGER.md`.
   - [x] Physically exercise the outer-ring producer/consumer lifetime and
     consumer-gated reuse on v5e-4. This synthetic gate uses 64 parents per
     slot to fit the then-current exact A/B reservation bound.
   - [x] Physically exercise the donor-default one-slot `B_MICRO=256` geometry
     and four-rank worst-case reservation on v5e-4. It reserves 8,192 local
     plus 24,576 incoming candidates in a 32,768-entry A/B bank. Retry 6 also
     validates the donor's full 64 logical local A/B shards per rank.
   - [x] Run the full Artgor tensor-shape scorer through 20 donor S2 rings and
     separately compose the external `score_ring` ABI through donor S2/S3,
     request-2, and final-bank CPU oracles on v5e-4. Both use synthetic
     weights/scores; see the 2026-11-20 ledger entry.
   - [ ] Run a model-backed full search and replay. No real
     `q555_2k_BEST.pt` or `p900.json` was found in the worktrees, the original
     project folder, connected Drive, or the five TPUBeamSearch Cloud Storage
     buckets; only synthetic `.pt/.pth` parity fixtures are local. Kaggle has
     not been used, per the user's instruction.
   - [x] Source-audit the current donor's CNOT checked-stage preparation
     failures, fixed-gather validation, and coordinated cancellation against
     the TPU driver's common error/stop path; the platform mapping and limits
     are recorded below. This is not physical cancellation acceptance.
   - [ ] Run the two-depth oracle gate from the exact current source bundle on
     four physical v5e chips. The current bundle is ready, but its first remote
     attempt stopped at checksum validation before TPU code ran. Manifest
     comparison shows the only source change from the earlier successful
     two-depth run is `beam_stream3_preflight.py`; the same current preflight
     was separately exercised by the v40 physical overflow/recovery gate.

## Constraints and non-goals

- Do not call S3 separately for each slot or concatenate an unbounded frontier.
- TPU may use a fixed validity mask or a bounded device compaction to represent
  the donor's per-slot prefixes, provided candidate order and payload IDs are
  preserved and the completed ring still has one global S3 pass.
- Do not infer CUDA stream overlap from JAX async dispatch or CPU Pallas
  interpretation.
- Do not create, delete, or resume cloud resources as part of local stages.
- Local interpreter, JAXPR, and lowering checks do not count as physical TPU or
  complete-search acceptance.

## Current donor control-path audit

At the verified donor `main` SHA
`7a64b79524ec0a81d7fa8c08bf0082639a9a8a40`, the new CNOT work coordinates
rank-local host preparation failures over its CPU/Gloo control group before
the next NCCL data collective, checks Stream 5 gather buffers before NCCL, and
propagates `KeyboardInterrupt` at checked-stage boundaries. The donor's own
`ARCHITECTURE_NEED.md` says these changes preserve ranking, scoring, rank
ownership, payload layout, and data-plane collective order; its evidence is
CPU/Gloo and installed-wheel execution, with physical CUDA/NCCL recovery still
unverified:
<https://github.com/TryDotAtwo/MultiGPUBeamSearch/blob/7a64b79524ec0a81d7fa8c08bf0082639a9a8a40/ARCHITECTURE_NEED.md>.

The TPU path has one Python process driving four local SPMD ranks, so it has no
independent per-rank host workers that need a Gloo error vote. Equivalent
device-side admission uses the common request exchange in
`beam_s5_request.py`; `beam_stream3_preflight.py` agrees dirty-drain, exact
union, clean-drain, and retry errors before branching, then writes a common
sticky fatal control on failure. `beam_frontier_scheduler.py` registers the
new consumer error/stop controls after every ring, reads only ready lane-zero
controls before issuing later rings, and drains consumers before returning.
`beam_depth_driver.py` checks error/stop before final selection and only
publishes the next frontier after successful exact finalization. The local
ready-stop regression is in `tests/test_beam_frontier_scheduler.py`; physical
stop/publication evidence is separately recorded in the ledger.

This maps search-level stop and fail-closed admission. A user SIGINT remains a
single-process Python cancellation, not a device logical-stop value; no claim
is made that a TPU collective can recover from process loss or a blocked XLA
collective. Those runtime failure boundaries have not been physically tested.

## Status

- [x] Pinned donor ring contract and documented the TPU-specific boundary.
- [x] Add S3 support for per-slot validity and its local parity tests.
- [x] Assemble all slots into one candidate ring and connect it to solved/S3.
- [x] Add explicit outer ring lifetime state and reuse guard.
- [x] Compose one rank-sharded depth through final publication and reset its
  per-depth state while preserving solved state.
- [x] Decode the K2 suffix, join it to stored history, and replay source-index
  moves against the complete goal-state bytes; six targeted test modules pass.
- [x] Physical v5e-4 request-2 and serialized-round pressure gate, including
  overflow fail-closed behavior, passed on the existing four-device VM.
- [x] Physical outer-ring lifetime and request-2 gate passed on v5e-4 for the
  tested 64-parent slots; the report and HLO hashes are in
  `docs/TPU_PORT_LEDGER.md`.
- [x] Donor-default one-slot 256-parent geometry and the full four-rank
  reservation passed on v5e-4 with the full 64-shard local A/B state; report
  and HLO hashes are in `docs/TPU_PORT_LEDGER.md`.
- [x] Full-shape Artgor scorer-to-S2 gate and external scorer-to-S3 composition
  gate passed on v5e-4; these use synthetic weights and scores, not a trained
  checkpoint. Evidence and the unverified HLO-overlap boundary are documented
  in `docs/TPU_PORT_LEDGER.md`.
- [x] Complete the physical one-depth external-scorer gate through final
  request-2 selection, materialization, exact CPU-oracle comparison, and atomic
  frontier/history publication. v32 passed on four physical v5e chips using
  the current CUDA donor pin `ccd0657789e26ade55b5b5060dc9a409c44b8da1`;
  the report, runtime log, manifest, and hashes are recorded in
  `docs/TPU_PORT_LEDGER.md`. This is one published layer with deterministic
  external integer score keys, not trained-model or multi-layer acceptance.
- [ ] Run model-backed full search and replay. The required public GitHub
  checkpoint/input bundle is now local and hash-verified: `q555_2k_BEST.pt`
  SHA-256 `2b540c3e396f7fb5710ccc44201a698740df1761495ee4059be706374e8e5ac2`,
  with Artgor source files matching their pinned hashes. The existing notebook
  validation entrypoint requires eight TPU devices, so this gate needs a
  four-chip runner through `run_sharded_search`; checkpoint availability is no
  longer the blocker.

Stages 1–3 have a local functional path. `CandidateOuterRingPool` tracks the
four donor states per `RING_COUNT` entry, keeps the completed JAX ring alive
while its consumer is pending, and releases it only after the updated round
state and consumer jobs report ready. It checks async readiness without
blocking or reading candidate values on the host. JAX still allocates the
fixed-shape output arrays; this does not prove stable physical buffer identity
or producer/consumer overlap. The single-rank `run_frontier_depth` rejects
multi-rank use. `beam_frontier_scheduler` wraps producer and consumer calls in
`shard_map`, selects each device's published count with `axis_index('core')`,
and queues one common ring sequence from host metadata. It strips and restores
the size-one local rank axis at the mapped boundary. A four-device CPU trace of
the real candidate-round producer/consumer ABI passes; the physical benchmark's
preflight and round wrappers now use the same axis handling. Exact request-2
final flush is connected to frozen selection/materialization.
`beam_depth_driver.run_sharded_beam_depth` now composes the rank-sharded
candidate scheduler, finalization, and single-host atomic frontier/history
publication. It resets per-depth scratch without clearing the solved arena or
run-level stop/error flags, and it reconstructs the rank-leading frontier from
rank-local device arrays. Its tests cover reset boundaries, terminal-stop
bypass, and the publication handoff. `run_sharded_search` repeats depths to
stop, exhaustion, error, or a configured cap. These host checks do not execute
TPU Pallas kernels or remote DMA. Solved hit controls gate metadata copying;
fixed solved-arena overflow is explicit and stored history can reconstruct the
move prefix. `beam_solution.replay_move_sequence` now checks the replayed state
byte-for-byte against the goal; this is local source evidence, not a physical
search result. The synthetic physical gates cover the four-entry outer-ring
lifetime and request-2 A/B path at both the two-slot 64-parent geometry and the
default one-slot 256-parent geometry. The latter now runs the full 64 logical
local A/B shards per rank and matches the final CPU bank oracle. These gates do
not establish physical producer/consumer overlap. Model/checkpoint loading and
full search/replay acceptance remain open.
