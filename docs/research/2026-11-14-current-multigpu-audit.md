# MultiGPUBeamSearch main refresh, 2026-11-14

The remote `main` was fetched as
`d60977cc1888955db6ffad37b61cf4658587fa22`. The checked-out upstream tree
remains at `0eafb19369262a7d254058a0b4839bea7dfa3334`; the new head is 29
commits ahead. The previously pinned native Hamming and graph-contract source
is `c6d2d92b1f6c60ef75f0103e28271495be4c4c0c`; main is five commits ahead of
that revision, and its `contracts.py` and `hamming.py` files are unchanged.
These are source identities, not evidence of equivalent GPU/TPU execution.

The old and new commits have the same `src` Git tree,
`20bce43f6a9d6121de05177b8c455c95ece66127`; the local copy was clean in that
directory when checked. A new C++ source oracle was built against those files
and nine local hash, routing, Stream3 and Stream4 differential cases passed in
`test_results/local-main-d609-oracle-20261114.xml`. The adapter is built for
120 logical / 128 physical bytes and is CPU evidence, not a 150-byte TPU test.

`src/config.cpp` uses `std::lround` for the CPU score helper, whereas the
CUDA Stream1 and ensemble readouts use round-to-nearest-even (`rintf` or
`__float2uint_rn`). They therefore differ at exact half-key values. The TPU
model scoring path uses nearest-even, following the CUDA device readout; CPU
source-oracle results must not be treated as a tie-rounding oracle for it. A
local half-key regression is recorded in
`test_results/local-cuda-tie-score-20261114.xml`.

Between the older snapshot and main, CUDA adds optional Hash128 radix sorting,
Stream4 index sort and scans, owner radix partition, and score-key bit limits.
The corresponding CMake switches default OFF. Stream4's default and
index-sort winner both compare score, full parent index, then packed route;
the index reducer also bounds candidate indices against the immutable compact
count. TPU's validity-first full-record ordering keeps the equivalent winner
order, but is a different implementation and needs hardware validation. The
public opt-in index-sort result is a bounded synthetic two-RTX-3060 result,
not a TPU or general trained-model performance claim.

Other changes include a capacity/fatal trace for the experimental owner-radix
path, initialization and rollback for CUDA CUB scratch, single-GPU global keep
accounting, Rust session work, and optional NCCL library-identity handling. The
TPU collector has its own count/reserve checks and coordinated failure path;
this comparison does not prove equivalent behavior for every capacity or
failure. CUDA CUB scratch lifecycle and NCCL identity mechanisms do not map
directly onto the current JAX/TPU runtime. Full main-commit functional parity,
production-scale buffering, multi-host support, trained Cube555 models, and
the 256-byte-state physical run remain open.
