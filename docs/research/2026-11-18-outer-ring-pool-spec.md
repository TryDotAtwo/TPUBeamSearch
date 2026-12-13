# TPU outer-ring pool: first local implementation boundary

## Source contract

The current MultiGPUBeamSearch dispatcher at
[`7583717a1089809d526d880d0ea3e34f2afac0da`](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/7583717a1089809d526d880d0ea3e34f2afac0da)
owns a bounded set of reusable
physical rings. It tags work with a stable ring ID, launches independent
producers, admits S3 in source order, and releases a ring only after its
consumer work has completed. CUDA host code schedules launches and waits on
events; candidate records stay on the device.

The current TPU `scan` and `experimental_s2_ready_rings` queue are not that
outer pool. The latter stores private S2 results in source order inside one
compiled depth call. Its queue length is not a physical-ring count, and XLA
graph independence does not prove TPU execution overlap.

## First component

Add a host-side bounded lifecycle scheduler with these invariants:

1. Pool capacity is a separate integer from inner S3 slot count.
2. Ring IDs are submitted contiguously and consumed in that same order.
3. A successful physical slot is `FREE -> PRODUCING -> READY -> CONSUMING -> FREE`;
   a failed producer moves to `FAILED` and is never reused.
4. Slot ID is `ring_id % capacity`; generation is `ring_id // capacity`.
5. The producer readiness callback completes before `READY` and before S3
   receives the payload.
6. The consumer readiness callback completes before the slot is reusable.
   TPU integration must provide a JAX tree waiter that blocks on device
   completion without copying candidate arrays to the host.
7. Submitting into a full pool is backpressure. The caller drains the head
   ring before submitting more work.
8. Stop admission prevents new work; already submitted producers are cancelled
   when possible and otherwise drained before their slots are released.
9. Producer completion callbacks close admission as soon as any producer fails.
   Earlier source-order rings may still be consumed; the failed ring reports its
   original error when it reaches the head. Consumer failure also closes
   admission and leaves its slot owned.

The component is a scheduler primitive only. It does not yet replace the
single compiled fixed-depth scan or claim a physical TPU overlap. The next
integration task must split ring production from ordered S3 consumption in
`beam_fixed_score_depth.py` / `beam_ring_candidate.py`, then measure the actual
v5e timeline when budget is reconciled.

## Local implementation status, 2026-11-18

`src/tpu_beam_search/beam_ring_pool.py` implements the lifecycle and
`tests/test_beam_ring_pool.py` has six passing host tests. The three targeted
S2/ready-queue suites also passed 29 tests earlier in this turn. A repository
pytest run collected 2,011 tests and reached 25%; it recorded five Pallas
lowering failures in candidate-round, S2-prefetch, resident-scatter and
final-depth fixtures. All five named cases passed when rerun in isolation or
as a four-test group with a repository-local `--basetemp`. The cumulative-run
failure source remains unknown; this is not a full-suite PASS.

`src/tpu_beam_search/beam_ring_producer.py` now extracts the existing per-slot
`pallas_stream2_batch` calls and is wired into `prepare_ring` for the current
split-peer S2 path. Its shape checks preserve per-slot score capacity, parent
base and ring-local payload offset. Producer and collect-mode integration
tests passed (`2 passed` and `8 passed`). This is a callable S2 seam inside the
current compiled depth; the host `BoundedRingPool` still does not drive
production or ordered S3 consumption.

## Non-goals for this increment

- Do not change default search behavior, score semantics, S3/S4/S5 ordering,
  bank capacity, or A/B reservation.
- Do not use `device_get` for candidate arrays in the scheduler.
- Do not claim MultiGPU dispatcher parity, TPU overlap, speedup, or a completed
  TPU port from CPU tests of the scheduler.
- Do not start paid TPU resources while the $130 estimate is unreconciled.

## Open physical question

Concurrent JAX dispatches may still serialize on TPU execution resources. A
source-level pool proves ownership and order only. A TPU trace must show
producer/consumer overlap and the reuse barrier before any performance claim.
