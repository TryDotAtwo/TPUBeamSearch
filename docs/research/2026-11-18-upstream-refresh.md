# Upstream refresh: 18 November 2026

The checked source is `TryDotAtwo/MultiGPUBeamSearch` `main` at
`9bbf23d17ac05a70d0d854e409f6d646bcc4fa51` (commit time
2026-11-18 05:07:41 +02:00). The local public-source checkout fetched this
remote ref without checking it out or changing its working tree. The previous
project pin is `f83b5b658358c5df5067f03dfbb970b2e7551e4e`. The comparison
contains 95 commits and 69 changed paths.

## Changes relevant to the TPU port

Only one CUDA source path changed:

| Path | Change scope |
| --- | --- |
| `cuda/cnot_stream5_bridge.cu` | CNOT-domain stream-5 bridge |

The following permutation-search sources have no changes between the two
pins: `cuda/stream1.cu` through `cuda/stream5.cu`, `cuda/dispatcher.cu`,
`cuda/static_memory.cu`, `cuda/final_materialize.cu`, `src/config.hpp`,
`src/history.cpp`, and `tools/production_runner.cu`. Therefore this refresh
does not reveal a newer fix to the permutation score, expansion, byte packing,
deduplication, S3 admission, S4 pressure, S5 exchange, dispatcher scheduling,
or final-materialization logic.

Most other changed paths add or integrate the CNOT search domain: Rust/native
stages, its runtime and scorer dispatch, workflows, tests, and documentation.
That domain uses packed binary matrix states and row-XOR CNOT actions. It has a
different state, equality, closed-set and replay contract from the permutation
search. It remains outside this TPU port; the current update is not a reason to
mix CNOT work into the permutation implementation.

No CUDA build or CUDA runtime comparison was performed for this refresh. The
claims above are a source-path comparison only. The prior pinned dispatcher
analysis remains the source of its detailed ring and pressure semantics.

## Rechecked outer-ring boundary

In the unchanged permutation dispatcher, `config.ring_count` sizes an outer
pool of physical rings. Each has a state in `Free`, `Stream1Running`,
`ReadyForStream3`, or `Stream3Running` and a stable ring ID. `launch_free_rings`
assigns frontier work to each free ring, queues S1/S2 completion, and publishes
the ring to the S3-ready queue after its CUDA completion event. The dispatcher
allows multiple S1/S2 producers, while its `stream3_active` gate admits one S3
consumer at a time. Once that ring's S3/S5 work completes, its slot becomes
free. This outer dimension is distinct from `ring_slot_count`, inference
lanes, S4 sort slots, S5 buffers and final-materialization chunks.

The TPU implementation still does not have that physical pool. In
`beam_fixed_score_depth.py`, `num_rings` is the number of frontier iterations
inside one ordered `scan` or `while_loop`; each iteration carries and updates
one search state. `experimental_ring_slots` controls the inner candidate slots
per S3 transaction. `experimental_s2_ready_rings` bounds a queue of prebuilt
S2 payloads inside the compiled program and is available only with the
split-peer-S2 experiment. Its default is one and S3 consumes entries in source
order. It has no free/running/ready state machine, generation-tagged physical
slot reuse, or independent host scheduler. The recent one-versus-four ready
queue full-search runs did not show a speedup (the 262,144-beam comparison was
382 s versus 388 s).

The next faithful increment is not another alias for either TPU parameter. It
needs a separately bounded outer slot pool whose capacity is independent of
the inner S3 slot count and score-group size. Each slot needs a ring ID,
generation, owner, producer completion and consumer completion. The TPU-safe
first stage should allow S1/S2 production ahead of the head ring while keeping
S3/S5 collective epochs in source order across ranks. A ring cannot be reused
until all S3 readers and any transfer that references it have completed. On a
common failure, speculative producer payloads stay private and cannot advance
the next ring's admission state.

The first implementation gate is a bounded local scheduler plus a
source-ordered TPU consumer, with backpressure when the outer pool is full and
explicit cancellation/drain rules after stop or failure. Before claiming the
CUDA overlap architecture, measure a physical TPU timeline and compare live
ring outputs, errors, A/B histograms, frontier publication and replay against
the ordered TPU baseline. No such implementation or timing is included in this
refresh.

## Recheck of current `main`, 2026-11-18 17:04 UTC

The GitHub API reported `main` at `7583717a1089809d526d880d0ea3e34f2afac0da`,
17 commits after the `9bbf23d17ac05a70d0d854e409f6d646bcc4fa51` pin above. The
compare lists changes in CNOT/Rust integration, controls, workflows and
architecture documentation. None changes the permutation CUDA pipeline.
Exact GitHub blob SHAs for `cuda/stream1.cu` through `cuda/stream5.cu` at both
pins are, in order:

| Source | Blob SHA |
| --- | --- |
| `cuda/stream1.cu` | `4bbdbab85c941caf7012cb0fe3a53ccc3928643f` |
| `cuda/stream2.cu` | `f7956b2cfb2520588245025d0456699026482c8c` |
| `cuda/stream3.cu` | `07e00811a436987dae199e568aaee011ecbb827d` |
| `cuda/stream4.cu` | `8ae169bdeb7ee508a19a7333b028bec67dd1a9e6` |
| `cuda/stream5.cu` | `93269155433314d3b7546f57b0b45468e22cebc5` |

An older comparison against the 2026-11-14 `d60977c` snapshot found an
intervening Stream 4 option, `BEAM_EXPERIMENTAL_DIRTY_MERGE`, plus
`cuda/stream4_merge.cuh`. It sorts the dirty run and merges it with the clean
run before the existing deterministic winner reduction. The current CMake
option is off by default; the repository's current Stream 4 rule remains the
fixed-scratch CUB sort/reduce path. The experiment's own two-RTX-3060 synthetic
Hamming-96 report did not show a 5% full-step gain or memory reduction and
leaves bounded-graph sanitizer findings unresolved. It is not a reason to
change the default TPU target.

Sources: [current `main`](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/7583717a1089809d526d880d0ea3e34f2afac0da),
[Stream 4 dirty-merge report](https://github.com/TryDotAtwo/MultiGPUBeamSearch/blob/1e6a57b9d9386bf80f8222d5548e61073a993013/test_results/refactor_20261114/STAGE_STREAM4_DIRTY_MERGE.md),
[current architecture contract](https://github.com/TryDotAtwo/MultiGPUBeamSearch/blob/7583717a1089809d526d880d0ea3e34f2afac0da/ARCHITECTURE_NEED.md),
[current build options](https://github.com/TryDotAtwo/MultiGPUBeamSearch/blob/7583717a1089809d526d880d0ea3e34f2afac0da/CMakeLists.txt).
