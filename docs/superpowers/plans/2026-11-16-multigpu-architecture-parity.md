# MultiGPU architecture parity on TPU: execution plan

**Goal:** Preserve the current MultiGPUBeamSearch algorithm, device-resident
pipeline, bounded buffer ownership and observable failure behavior on TPU,
with numerical and performance differences explicitly measured.

**Architecture:** Use the pinned native dispatcher and its S1–S5/final contracts
as the reference. Build an HBM-resident TPU execution path with separate
inference microbatches, bulk accumulation and transport/materialization slots;
implement synchronization with supported TPU/JAX/Pallas primitives. Introduce
each path behind correctness and memory-ownership gates, rather than equating
the existing serialized four-chip reference with the finished architecture.

**Tech Stack:** JAX, Pallas/Mosaic, TPU v5e, native CUDA oracle, NumPy replay.

**Spec:** `docs/research/2026-11-16-architecture-gap-audit.md`.

## Global constraints

- Preserve work already present and the validated bounded path until replacements pass.
- Current reference commit `f83b5b658358c5df5067f03dfbb970b2e7551e4e`, checked
  on 2026-11-17. This plan's S1-S5 permutation scope uses CUDA sources that
  remain unchanged from the prior `7c25b3c` audit; current upstream also has a
  separate CNOT domain and supervisor that this plan does not yet port.
- Preserve Hash128, original payload ID, A/B union and deterministic tie rules.
- Every rank participates in the same collectives, including empty/failing ranks.
- A failed admission, transport, history or final stage never publishes a partial depth.
- Honor the user's $130 total series limit (the original $30 plus the additional
  $100 authorized on November 16); no Kaggle or computer-use. TPU Builders
  credit is not additional authorization to spend. GCP Awards email on
  2026-11-16 confirms $1,000 in credits applied for 365 days and access to a
  Flex-start TPU pool; the Builders guide says capacity is shared among
  builders, so this is not an exclusive TPU reservation and does not change the
  $130 spend ceiling. The guide says Spot uses the same pool at lower cost but
  can be preempted, matching the active physical-Spot acceptance objective. It
  identifies v5e as a legacy queued-resource path and warns about backend quota
  failures; public Cloud TPU docs list `us-west4-a` for v5e Flex-start. This is
  access to a shared capacity pool, not proof that a 4-chip request is already
  allocated.
- Four physical TPU v5e chips are the current hardware acceptance boundary.

## Review focus

- Uneven or zero rank counts must retain identical collective order.
- First hit must not publish a partial depth or overwrite prior history.
- Resident templates, weights and pending copies must not be mutated or reused early.
- Equal scores, capacity pressure and hash duplicates must preserve native winners.
- TPU padding, layouts, MXU rounding and DMA semantics must be validated on device.

## Task 1: Immutable per-search device inputs

- [x] Write a failing host-loop test proving model weights, immutable graph inputs
      and reset templates are placed once for multiple depths; only counts,
      depth and frontier change. Verify first-hit and failure paths retain their
      existing publication behavior.
- [x] Place immutable weights/inputs and a clean non-donated state template on
      the correct shard once; reuse handles without host reconstruction per depth.
- [x] Run focused host-loop, publication and geometry tests. Preserve byte-level
      source and test receipts; do not claim asynchronous depth execution.
- [x] Compare the real trained search and fixed-score multi-depth cases on four
      physical chips against the prior source-bound baseline in one guarded VM.
      The trained search matches the prior TPU source byte-for-byte and both
      solutions replay independently (`v5e4-architecture-b7e6c421/verified.json`).
      The separate fixed-score report saved all four cases as passed, but its
      wrapper exited 1 after the SSH connection dropped, so the fixed-score
      run is not a clean acceptance (`pressure-fixed-verified.json`). A later
      clean run covered the same cases in `v5e4-live-cb52a91e/verified.json`.

## Task 2: Active work schedule and independent accumulation

- [x] Skip rank-local scoring of entirely empty inference groups without
      skipping any collective epochs. This is not a live collective schedule.
- [x] Prototype an opt-in global maximum live-batch bound; keep the original
      schedule as default. The four-chip comparison passed fixed-score and one
      trained CLI fixture, but it is not yet native dispatcher/pressure parity.
- [x] Prototype whole-ring S3 dedup across padded S2 slots with logical CUDA
      payload IDs and validate against NumPy and the source CPU S3 helper.
      Add tiled wire packing, bounded ring exchange and the opt-in serialized
      depth path. Four-v5e fixed-score pressure and trained-model fixtures now
      pass; this does not establish the full dispatcher or overlapped pipeline.
- [x] Implement depth-boundary first-solution collection, which finds a shorter
      later K1 solution in a real interpreted fixture; the earlier batch stop
      returned a longer path. The same difference was verified on four v5e,
      including whole-ring paths with one and two slots.
- [x] Feed an independently sized inference group through multiple serialized
      rings without rescoring it. Interpreter and scheduler tests cover a real
      small model, partial rings and empty ranks; trained search and fixed-score
      scenarios have also run on four v5e.
- [ ] Specify rank-uniform work scheduling and device-side agreement, including
      empty ranks, partial final groups and first-solution termination.
- [ ] Replace capacity-wide redundant work with bounded live work without
      changing the order of valid candidates or collective rounds.
- [ ] Separate inference microbatch, accumulated S3 transaction, ring-slot pool,
      receive slots and final chunk. Derive total/peak HBM before allocation.
- [ ] Compare live/tied/empty/pressure cases and retained history against the
      pinned CUDA dispatcher and physical TPU before enabling by default.

## Task 3: Device-resident overlapped pipeline

- [x] Validate standalone bounded A/B writes on four v5e and add the path to S3
      behind an experimental flag. A four-chip fixed-score pressure run and a
      trained search match the prior TPU path; an interpreter test checks
      cross-rank rollback after a provisional append. This does not establish
      overlapping S4 access, actual buffer reuse, or native dispatcher parity.
- [x] Prototype count-bounded, 128-record peer DMA and expose it as an opt-in
      whole-ring transport. Four-rank interpreter tests check asymmetric and
      empty messages, three peer epochs and tile races; the integrated S3
      passes a two-rank 150-record and capacity-failure test. Four-v5e tests
      exercise empty, asymmetric, boundary and full messages over three epochs.
- [x] Record a buffer ownership and lower-bound memory contract in
      `docs/research/2026-11-16-tpu-ring-ownership.md`; it is not an implemented
      overlapped pipeline or a verified peak-HBM estimate.
- [x] Profile the opt-in S4 service inside split-peer DMA windows on all four
      v5e chips. The trace confirms component overlap, but the matched depth was
      2.24% slower and the oversubscribed failure comparator found one
      `hist_active` mismatch; keep this option disabled. R10 only verified that
      A/B histogram rows stay unchanged after one forced post-commit S3 refusal.
      R11 strict physical revalidation still differs in selector lane 0 on ranks
      0 and 2 after the current rollback change; all other array fingerprints
      match. Root cause is unresolved, and the R12 saved/raw/restore-flag probe
      is pending. See `docs/research/2026-11-18-v5e4-s4-histactive-r11.md`.
- [ ] Specify producer/consumer ownership, DMA start/wait/ack and slot reuse for
      every frontier, score, candidate, S4 bank, exchange and history buffer.
- [ ] Add an outer TPU producer/ready-ring pool as an independent capacity from
      `experimental_ring_slots`, inference batch, S3 transaction, S4 jobs, S5
      buffers and final chunks. Preserve ring ID and generation through
      backpressure and reuse; keep S3 collective epochs ordered for the first
      implementation.
- [x] Add the first bounded producer slice as `experimental_s2_ready_rings`
      (capacity 1-4): keep private S2 results in source-ring order, replenish
      during the current ring's split-peer DMA window, and roll back the queue
      on common S3 failure. One-versus-four comparisons at beam widths 65,536,
      131,072 and 262,144 matched the complete reports; the trained paths
      replayed independently. The largest run took 382 s versus 388 s including
      compilation, so these observations show no speedup. This is a functional
      FIFO, not CUDA outer `ring_count` parity or proof of physical overlap;
      see `docs/research/2026-11-18-v5e4-beam262144-shards4-s2-ready-search.md`.
- [ ] Re-run the strict four-chip pressure comparison after the rollback fix;
      the prior physical receipt is evidence for the old source only.
- [ ] Implement bounded overlap with common stop/fatal decision and persistent
      compiled executables. Preserve the prior valid frontier on error.
- [ ] Validate independently owned slots, backpressure, DMA completion and
      cross-rank failure on the TPU; profile actual overlap.

## Task 4: Session, history and full acceptance

- [ ] Add bounded asynchronous history copy/publication and reusable model/
      executable session ownership with exact snapshot identity.
- [ ] Reduce per-depth host control synchronization where the TPU device graph
      can safely carry agreement forward. Keep history, replay and failure
      publication checks explicit; CUDA's dispatcher also uses host control,
      so the target is resident candidate data and stage concurrency, not a
      claim of a host-free control plane.
- [ ] Cover K1/K2, collection, reflection, model families, >31 moves and CNOT;
      document any intentional wire-format differences.
- [ ] Run matched multi-depth multi-GPU dispatcher versus multi-TPU comparisons,
      replay paths, characterize score drift, and benchmark warmed saturated
      depths with memory peaks, stage time and throughput. Never infer speed
      from compilation-inclusive startup or isolated kernels.
