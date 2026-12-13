# Donor-Faithful Stream3 Admission Plan

## Goal

Port current MultiGPUBeamSearch Stream3 backpressure to TPU while preserving
its reservation and collector boundaries. Donor source pin checked on
2026-11-19: `6e1c2d422e0cd1ea9e5b9769c7e8e2616d4f18ad`. The current CUDA
dispatcher matches the earlier `04d99cba55a4d65dea2d3785da12d5dc2c8c0d74`
pin; later donor commits do not change its Stream3/4/5 pressure schedule.

## Required behavior

1. Before S3, compute `required = local Stream3 batch capacity + aggregate
   incoming receive-slot capacity`.
2. Every logical shard must have one nonprocessing A/B sibling with at least
   `required` free entries. If any local shard lacks room, the rank requests
   level `2`; every rank enters the same MAX collective.
3. Common request `2` drains S4 work before the exact A/B threshold update,
   publishes the update, drains S4 again, then rechecks capacity. Failure after
   retry is coordinated and never admits a partial round.
4. Local candidates are one collector invocation. All incoming peers form one
   separate aggregate collector invocation after the receive exchange. The
   local and remote invocations are not merged.
5. Incoming aggregate count is bounded by the receive-slot reservation. A
   per-peer capacity does not imply that the aggregate fits.

## Current local implementation

- [x] Keep local and incoming A/B collector invocations separate.
- [x] Preserve all incoming peer snapshots and restore ascending sender-rank
  order before one remote aggregate preflight/scatter.
- [x] Enforce an explicit aggregate receive count bound; callers can set the
  donor default `30,720` independently of the padded `16,384` per-source shape.
- [x] Keep the Stream3 wire count ABI aligned at `[epochs,128]` when payload
  capacity exceeds 128; add JAXPR coverage through capacity 16,384.
- [x] Add a Pallas predicate and reservation for worst-case writable A/B
  capacity across all logical shards; connect it to a common pre-S3 request
  decision.
- [x] Use the donor's `max(CDF_A, CDF_B)` lower-bound histogram for ordinary
  periodic threshold updates; direct histogram summation can double-count
  hashes present in both banks.
- [x] Add an exact clean-bank union histogram primitive: concatenate valid
  A/B prefixes, sort by Hash128 then score, retain one minimum-score record per
  hash, and build per-score counts. The bounded reference requires
  `2 * bank_capacity <= 16384`.
- [x] Add request levels 1/2 and their coordinated MAX admission before S3.
- [x] Add the full request-2 pressure path: S4 drain, exact A/B threshold
  recomputation/publication, second S4 drain, capacity recheck.
- [x] Integrate the pre-S3 decision into the fixed collective schedule without
  a rank-local early return.
- [ ] Validate maximum-geometry overflow and recovery on four physical TPU
  chips, then implement and profile the resident outer ring/lifetimes.

The current donor audit found that periodic request 1 also occurs before the
next S3 reservation. The TPU preflight now carries the configured period and
publishes its conservative A/B threshold before S3 when due. Local
interpretation for this path passes; physical validation remains pending.

## Acceptance boundary

CPU Pallas interpretation and JAXPR shape tracing establish only local
semantics and static ABI. They do not establish TPU lowering, RDMA execution,
outer-ring overlap, CUDA parity, or a full beam-search run.
