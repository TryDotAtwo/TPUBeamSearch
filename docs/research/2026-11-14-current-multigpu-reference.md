# Current MultiGPUBeamSearch reference for the TPU port

On 2026-11-14 the remote `main` head was fetched separately from the worktree:
`c6d2d92b1f6c60ef75f0103e28271495be4c4c0c` (2026-11-08). The prior TPU
comparison used `0eafb19369262a7d254058a0b4839bea7dfa3334`. This note compares
those exact commits; it is not a GPU/TPU execution comparison.

* In `cuda/dispatcher.cu`, the default single-GPU finalization now assigns
  `final_global_keep_count = final_request_count`. Natural-growth calibration
  must receive the selected global count even when there is one rank. The TPU
  final depth exposes target counts and keeps, but a complete search/calibration
  caller is still needed to consume and validate the corresponding global count.
* Stream 3 and Stream 4 use shared sort-buffer views. Full Hash128 radix sort,
  Stream 4 index sort/scan, bounded score radix sort, and the Stream 3 owner
  radix partition are build-time experiments disabled by the normal build.
  Hash128 ordering and the winner's score/parent/route semantics remain part of
  the comparison; CUDA's CUB implementation and scratch sizes are not TPU APIs.
* The experimental owner-radix path now latches its first fatal error, reports
  required and available counts, and suppresses outgoing writes/counts on
  overflow. The TPU path already has coordinated fatal admission and capacity
  reservation; its present error tile does not expose that detailed diagnostic.
* CUDA arena initialization now initializes the allocated union of CUB scratch
  before use and rolls back failed arena rebuilds. TPU scratch ownership and
  failure atomicity need their own guarantees and target-hardware tests.
* The Rust/C ABI transition adds an experimental `NativeSession(engine="rust")`.
  The default `NativeSession()` remains on the existing Python-owned path. The
  experimental owner handles rank lifetime, cancellation, history and result
  verification; model preparation and calibration are still partly in Python.
  The TPU port needs equivalent observable search behavior, not CUDA's process
  or CUB implementation. Returned paths must be independently replayed.

The 2026-11-13 physical v5e-4 run validated the production S3/collector/S4/S5
pressure round on four devices, including exact A/B threshold and safe rejection
when ties leave no room. It did not validate the complete depth or search. The
new fixed-score depth joins candidate generation, pressure handling and final
materialization, with padded schedules and private outputs; its full functionality
still needs physical acceptance. Model inference, publication, multi-depth search,
solved/collection modes, K1/K2, scalable capacity and end-to-end parity against
the CUDA implementation remain separate work.

## Later on 2026-11-14: bounded physical search

The earlier pending hardware gate above is now partially closed: a four-v5e
single-host bounded implementation ran model scoring, a complete depth,
checked publication, and two-depth solution replay. It was also exercised
from one parent with three empty ranks. A larger model-scored depth generated
32,768 candidate slots and triggered pressure on all four ranks; the independent
oracle checked scores, surviving states, routing and history. A separate
fixed-score depth generated 131,072 slots. These are correctness fixtures, not
an end-to-end GPU comparison or a performance benchmark.

At that gate the API was limited to 128 published states per rank. A later
frozen-source run removed that particular limit and replayed 8192 final states
per rank over two depths on four physical v5e chips with a synthetic model.
The trained native Megaminx model, converted from FP16 to BF16, also solved and
replayed an eight-move scramble via the CLI. The live implementation remains
limited to BF16 folded-BN parent/move MLPs, 128-byte storage, one resident
shard and bounded banks. K1/K2 were subsequently integrated locally; consult
the physical evidence for their hardware status. Scalable multi-host search,
CUDA parity across model types and production beam widths remain open. See
`test_results/v5e4-depth2-20261114/` and `test_results/v5e4-wide-20261114/`.

Source inspection commands: `git ls-remote --heads ... main`, `git log` over
the commit interval, and path-limited `git diff --no-renames` for
`cuda/dispatcher.cu`, `cuda/stream3.cu`, `cuda/stream4.cu` and
`tools/resident_search.hpp`; also the pinned `ARCHITECTURE_NEED.md` and
`rust/beam-core/src/search.rs`.
