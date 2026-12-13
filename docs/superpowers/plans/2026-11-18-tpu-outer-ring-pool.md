# TPU Outer-Ring Pool Implementation Plan

> **For agentic workers:** Execute inline in the current session. Do not use subagents.

**Goal:** Add a bounded host scheduler that models MultiGPUBeamSearch outer-ring ownership and can later drive TPU producer and S3 consumer calls.

**Architecture:** A Python `ThreadPoolExecutor` launches at most `capacity` independent producer callbacks. A FIFO consumer waits for producer readiness, consumes one ring, waits for consumer completion, and only then frees its generation-tagged slot. A caller-supplied readiness callback supplies TPU completion barriers without exposing candidate arrays to the host.

**Tech Stack:** Python 3.11 standard library, pytest.

**Spec:** `docs/research/2026-11-18-outer-ring-pool-spec.md`.

## Global Constraints

- Preserve the existing fixed-depth scan and default search behavior in this increment.
- Do not treat `experimental_ring_slots` or `experimental_s2_ready_rings` as outer-pool capacity.
- Do not transfer candidate arrays to host memory; the readiness callback is a completion barrier only.
- Do not claim TPU overlap or full port acceptance from host-side unit tests.
- Preserve all pre-existing dirty files; change only the scoped `prepare_ring`
  body and add new files for this milestone.
- Do not commit or push; this checkout has no standing commit authorization.

## Review Focus

- Full pool: verify submission fails without overwriting an occupied slot.
- Slot reuse: verify reuse happens only after consumer readiness and increments generation.
- FIFO: verify a later producer cannot be consumed ahead of the head ring.
- Producer failure: verify admission stops and pending work is drained without slot reuse.
- Stop: verify new producers are rejected while already submitted work is safely drained.

---

### Task 1: Bounded ordered ring lifecycle

**Files:**
- Create: `src/tpu_beam_search/beam_ring_pool.py`
- Test: `tests/test_beam_ring_pool.py`
- Read: `docs/research/2026-11-18-outer-ring-pool-spec.md`

**Interfaces:**
- `RingTicket(ring_id: int, slot_id: int, generation: int)` identifies stable work ownership.
- `RingPhase` enumerates `FREE`, `PRODUCING`, `READY`, `CONSUMING`, and `FAILED`.
- `BoundedRingPool(capacity: int, *, wait_until_ready: Callable[[object], None], first_ring_id: int = 0)` owns producer futures and ring slots.
- `submit(ring_id: int, producer: Callable[..., object], *args, **kwargs) -> RingTicket` rejects noncontiguous IDs and a full pool.
- `consume_next(consumer: Callable[[RingTicket, object], object]) -> tuple[RingTicket, object]` waits for the head producer, consumes it, waits for consumer completion, then releases the slot.
- `stop_admission()`, `close()`, and `snapshot()` provide bounded shutdown, drain, and inspectable lifecycle state.

- [x] Write tests for bounded concurrency, source-order consumption, generation-tagged reuse after readiness, stop/drain behavior, asynchronous producer failure, and a later ring becoming `READY` before the head.
- [x] Run the new tests and confirm expected failures before implementation.
- [x] Implement the smallest scheduler that satisfies the tests and the spec.
- [x] Run the new tests: `6 passed`. This is host-side lifecycle evidence only.
- [x] Run the three related S2/ready-queue test files: `29 passed` before the later scheduler-only refinement.
- [ ] Complete the full local pytest suite. The run collected 2,011 tests and was stopped at 25% after five Pallas lowering failures. All five failing test IDs passed in isolation/grouped runs with a repo-local `--basetemp`; the cumulative-run cause is unresolved.

**Ruling:** The available managed-worktree tool created a checkout that the sandbox cannot operate on (`git status` reports it is not a work tree). Continue in the authorized project root and add only new files; do not alter or stage existing dirty files. The managed checkout is left untouched because the app marks it as the primary checkout.

**Ruling:** Do not spend the additional ~75% of a 2,011-test CPU suite after five cumulative lowering failures when each failing case passes in isolation. The scoped pool tests are green; the full-suite order/resource interaction remains open and must not be reported as passing.

### Task 2: Extract the existing per-slot S2 producer seam

**Files:**
- Create: `src/tpu_beam_search/beam_ring_producer.py`
- Test: `tests/test_beam_ring_producer.py`
- Change: only the existing `prepare_ring` body in `beam_fixed_score_depth.py`

- [x] Test per-slot score and payload identity plus malformed score capacity.
- [x] Extract the unchanged `pallas_stream2_batch` calls with static geometry checks.
- [x] Route the current split-peer S2 `prepare_ring` through the helper.
- [x] Run producer and collect-mode integration tests: `8 passed`.
- [ ] Factor host-callable ring production, ordered S3 consumption, and depth finalization so `BoundedRingPool` can drive the actual search.

This seam remains inside the single compiled depth call. It does not establish
outer-ring overlap, TPU timing, or full dispatcher parity. The next task must
also preserve rank-common error/stop collectives when a producer fails.
