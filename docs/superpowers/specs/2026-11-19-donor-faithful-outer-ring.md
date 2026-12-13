# Donor-Faithful TPU Candidate Ring

## Intent

Implement the MultiGPUBeamSearch per-depth candidate ring on TPU without
changing candidate ordering, per-slot validity, S3 threshold/dedup semantics,
or the point at which ring storage can be reused. The TPU data path must keep
parent states, quantized scores, hashes, and candidate metadata in accelerator
memory. Host code may submit work and static counters; it must not read candidate
scores, hashes, or payload records back to decide which candidates survive.

## Current Evidence

The current donor `main` was rechecked at
[`7a64b79524ec0a81d7fa8c08bf0082639a9a8a40`](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/7a64b79524ec0a81d7fa8c08bf0082639a9a8a40)
on 2026-11-20 UTC. The latest physical TPU gate used donor
`ccd0657789e26ade55b5b5060dc9a409c44b8da1`; live main is 28 commits ahead.
That interval changes CNOT Rust/Python compatibility selection, collective
preflight/error coordination, cancellation handling, Stream 5 fixed-gather
buffer validation, workflows, and evidence/docs. The GitHub compare lists no
CUDA dispatcher, Stream1–5 kernel, or scorer-kernel changes. The new control
checks have CPU/Gloo or installed-wheel evidence and do not establish physical
CUDA/NCCL failure recovery. The restored architecture describes an event-driven
host dispatcher outside CUDA Graph: it
submits bounded ring jobs and checks readiness without moving candidate or
frontier arrays to the CPU in the hot path. Solved metadata is copied for early
stop, and history has its own per-depth host transfer. Thus “no host connection”
means no candidate/frontier readback in the hot path, not absence of host
dispatch or control metadata. Current `src/config.hpp` defaults are
`B_MICRO=256`, `STREAM3_BATCH_CANDIDATES=256*MOVE_COUNT`,
`inference_parallelism=1`, `RING_COUNT=4`, and `shard_count=64`.
`src/config.cpp::derive_config` defines `candidates_per_slot = B_MICRO *
MOVE_COUNT` and requires `STREAM3_BATCH_CANDIDATES` to be an exact multiple,
producing `RING_SLOT_COUNT`; the default therefore has one 256-parent slot.

`cuda/dispatcher.cu` keeps each outer ring in one of `Free`, `Stream1Running`,
`ReadyForStream3`, and `Stream3Running`. Each ring slot carries its own
`parent_base` and parent `count`; S1 and S2 write score/hash data into that
slot's fixed candidate interval. S3 waits for the completed ring and masks each
interval using its slot count. Candidate payload IDs retain the slot interval,
so dedup survivors recover `ring_slot` and `parent_local` without a host lookup.
The outer ring becomes reusable only after its Stream3 consumer has completed.

The local TPU path now has `produce_scored_ring` (a compiled Stream1 scorer per
slot), `produce_slot`/`produce_ring`, a fixed per-slot validity mask, one
assembled S3 input per ring, and `consume_outer_ring`.
`CandidateOuterRingPool` tracks the four lifecycle states independently for
each configured `RING_COUNT` entry. It retains the ring and consumer outputs
until they report ready, and it reads no candidate values on the host. The
same validity mask gates S2 solved flags before the solved collector. The
single-rank `run_frontier_depth` remains a local convenience path and rejects
multi-rank use. `make_sharded_frontier_calls` wraps the local producer and
collective consumer with the project's `shard_map` ABI; the local rank selects
its published count with `axis_index('core')`, and the host scheduler submits
one common static ring sequence. The wrapper strips the local size-one rank axis
before calling local kernels and restores it on rank-sharded outputs. The
consumer state remains sequential while later producer inputs stay independent.
These are local functional and ownership contracts, not physical TPU evidence.
The sharded host loop checks only ready lane-zero `error`/`stop` arrays before
submitting another ring. Once a ready stop/fatal is observed, new S1/S2
submission halts while the already launched ring pool drains. While controls
remain unresolved, outstanding work stays bounded by the configured ring pool;
no candidate value is read back for the decision.

`make_stream_round_call.flush_final_threshold` reuses request 2 for a forced
exact A/B union threshold refresh without reserving another S3 buffer.
`make_final_depth_call.from_stream_round` runs that flush before frozen final
selection and materialization. Callers must pass the globally published rank
counts consistently and complete the prior ring consumers; the depth
scheduler waits for those completions before returning.
`make_sharded_final_depth_call` wraps these final stages in the same
rank-leading `shard_map` boundary as candidate scheduling and exposes a
publication adapter to the existing atomic host snapshot commit.
`beam_depth_driver.run_sharded_beam_depth` now composes the scheduler, exact
final call, and atomic publication for one depth. It clears per-depth A/B,
histogram, threshold, and materialization state while preserving the solved
arena, solved control, and sticky run-level error/stop state. It assembles the
rank-leading frontier from rank-local device arrays without stacking candidate
bytes through a host buffer, and reads only lane-zero terminal controls.
The supplied `score_one_slot` closure is where the selected model is attached.
`run_sharded_search` now repeats the one-depth transition to exhaustion, stop,
error, or a configured depth limit. Model/checkpoint loading, puzzle-specific
K2 suffix decoding, and replay remain separate integration work. On terminal
return the driver copies solved records only after reading hit controls, reports
fixed-arena overflow explicitly, and can reconstruct the recorded move prefix
from published history. Solved depths are one-based move counts; published
depths count completed parent layers.

## Selected Design

Represent one completed outer ring as fixed-shape JAX device arrays for score
keys, Hash128 words, parent bases, and parent counts. Each slot has exactly
`B_MICRO * MOVE_COUNT` candidate positions. S1 inference and S2 hash/goal
production write the slot's interval; the payload ID is
`ring_slot * candidates_per_slot + parent_local * MOVE_COUNT + move`.
S3 processes the full ring once, using `parent_local < count[ring_slot]` as the
validity condition before thresholding and global Hash128 deduplication.

The TPU scheduler uses JAX dependencies and explicit host-side slot epochs
instead of CUDA streams and events. The pool retains each ring object until all
consumer outputs report ready; only then can its `epoch % RING_COUNT` index be
reused. JAX manages the physical array allocations, so this does not prove
stable buffer identity or overlap. The first acceptance gate proves slot
contents, per-slot masking, payload recovery, and logical ring lifetime. It
makes no throughput claim; physical scheduling and overlap are measured
separately on TPU after the full multi-slot path compiles.

## Goals

- Preserve `B_MICRO`, `MOVE_COUNT`, exact `RING_SLOT_COUNT`, and independent
  `RING_COUNT` semantics from the pinned donor.
- Keep candidate values device-resident from S1 through S3/collector.
- Preserve partial final slots without treating padding as live candidates.
- Preserve slot-specific parent bases through dedup and route recovery.
- Prevent ring reuse before the whole S3/collector consumer completes.
- Keep common overflow/fatal handling and continue the fixed collective
  schedule on every TPU rank.
- Stop issuing new producer rings after ready solved/fatal controls, then drain
  every already submitted consumer before finalization.

## Non-Goals

- No replacement whole-depth algorithm that expands all parents into one
  unbounded batch.
- No host score/hash/payload readback, host-side threshold selection, or
  per-slot S3 calls that change global ring selection semantics.
- No claim of CUDA stream overlap from JAX dispatch or CPU Pallas
  interpretation.
- No model/checkpoint loading interface, puzzle-specific suffix decoding or
  replay, or performance claim. The one-depth runner and bounded-depth host loop compose
  candidate rings through final frontier/history publication; physical
  TPU/RDMA behavior and whole-search acceptance remain separate gates.

## Constraints

- Keep the current Pallas/JAX stack and S2/S3 SoA metadata ABI.
- Keep score keys as uint32 with `SCORE_SCALE=1024` and `SCORE_MAX_Q=300`.
- Validate products, capacities, parent counts, payload IDs, and slot epochs
  before writes; errors fail closed across ranks.
- Physical TPU runs reuse the existing TPU Builders v5e-4 Flex-start node for
  the currently authorized $100 test series. The v5e allocation in
  `us-west4-a` uses the legacy Cloud TPU queued-resources API; the node is
  `v5litepod-4`, linked to queued resource
  `tpubs-v5e4-depth-20261120`, and its metadata has `preemptible=false`. This is
  Flex-start capacity, not Spot; the TPU Builders guide describes the regional
  capacity pool as shared. Reuse this node while it remains available. Do not
  silently create a replacement node or queued request after its configured
  termination. Do not use Kaggle for these gates.

## Acceptance

Local Pallas tests establish only ABI, masking, payload recovery, and fatal
behavior. Physical acceptance requires one large v5e-4 run with at least two
slots, a partial last slot, duplicate hashes across slots, equality with an
independent CPU oracle, no A/B mutation on overflow, and explicit verification
that a ring is not reused before consumer completion. Full MultiGPUBeamSearch
parity and overlap remain separate gates.
