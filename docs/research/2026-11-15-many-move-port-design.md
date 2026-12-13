# Port of large move sets

The pinned CUDA configuration accepts at most 255 moves. At the start of this
change the TPU end-to-end path accepted 32: its solved-metadata and input gates were narrow,
and its transport admits at most 128 candidates per collective round. The
native K1/K2 host suffixes additionally use five bits per move; the inspected
CUDA builder does not reject move IDs above 31 before packing them. That is a
separate source limitation, not a safe interpretation of moves 32..254.

The local implementation extends admission to 255 moves while keeping the existing path for
up to 32 moves byte-compatible:

1. Score and hash a padded batch of at most 256 parent/move candidates. Keep
   parent-major, move-minor identities, true move IDs and S2 solved records.
2. Feed those records to S3 in consecutive 128-lane collective rounds. Every
   rank executes the same number of rounds, including empty ranks. Each round
   reserves the maximum local slice and three incoming slices; preserve fatal
   and first-hit behavior and never publish a partially failed depth.
3. Retain native five-bit K2 suffix encoding for at most 32 moves. For larger
   move sets use an internal eight-bit encoding; radius remains at most three,
   the enumeration order and suffix IDs stay unchanged, and replay uses the
   same encoding. K1 stores Python move tuples instead of silently truncating.
4. Expand graph/model admission, final request validation and reconstruction
   consistently. Reject 256 moves because the pinned CUDA configuration does.

Tests must cover move IDs around 31/32, 127/128 and 254, scoring, padded
capacity, repeated symbols, K1/K2 projection and replay, a first hit in the
second tile, two transport rounds including an empty sender or error, and final
publication against an independent oracle. Existing <=32 workloads must keep
their behavior. Physical TPU compilation, multi-rank execution, memory and
performance remain separate acceptance gates.

## Local evidence and limitations

On 2026-11-15, the local regression selection reported `94 passed, 1
deselected`; it includes the previous <=32 encoding, host input, graph/model
admission and the following interpreted Pallas test. This is one CPU device,
not TPU execution:

* Real Stream2 processed 255 distinct permutations in two padded tiles, with
  independent NumPy checks of all 255 Hash128 values, scores, parent and
  payload fields, move IDs, padding, and a sole goal hit at move 254.
* A separate real fixed-score depth with 129 distinct moves passed in 220.34 s
  including CPU compilation. It exercised Stream2, two consecutive S3
  rounds, final selection and publication. The independently expected
  winning move IDs were 65..128; all 64 history entries and reconstructed
  states matched. This is one depth and one rank, not a distributed test.
* Three additional transport-control tests use mocked S2/S3 boundaries. They
  check the intended 128/127 split, empty counts and first-round error gating;
  they do not establish four-rank collective behavior.

At the time of those local checks, neither K1/K2 search with >32 moves nor a
two-round CUDA/TPU comparison had run on physical TPU. The later bounded
physical cases and their limitations are recorded below. The S2 kernel unrolls
the generators in the graph: successful compilation for the 255-move fixture
does not establish compilation or performance for every supported shape.
The [JAX TPU Pallas documentation](https://docs.jax.dev/en/latest/pallas/tpu/details.html)
permits a block dimension that spans its whole array dimension even when it is
not divisible by the usual tile multiple. Thus the 255-row generator dimension
is not, by itself, a documented block-shape violation. That rule does not
establish the memory use, lowering or compilation of this complete graph.

Upstream `main` advanced from `4fad51d7a9dfccb5938ca1a1249f3d6e2b95f494` to
`678d3d69cac42398f849b7722b776b2b8562ef43`. The one intervening commit changes
the Rust resident session's one-shot terminal-result transfer, session
metadata and tests; it changes no CUDA source. TPU does not implement that
persistent Rust session. This note does not claim parity for that interface.
The subsequent `cfba6e472093735dad0acfcb6fcf26bbb135be6b` reference adds
experimental Rust model validation and Stream 4 tests but leaves the `cuda/`
and `src/` trees unchanged from `678d3d6`; see the parity review for limits.

## Cross-tile reference, 2026-11-15

The actual pinned CUDA Stream2 and Stream3 kernels were compiled for 129 moves
and run with four virtual source-rank inputs on one physical GPU. All 387
live candidate hashes, routes, and per-batch duplicate winners matched an
independent scalar oracle. The fixture has one empty source, shared parents,
uneven ownership, and identical moves 0 and 128 with different scores. Four
owner partitions were then run serially through actual CUDA Stream4 A/B union.
Their 64 globally selected records and score cutoff 82 matched both the CUDA
Stream3 capture and the independent union oracle. This is not an NCCL or
four-GPU dispatcher test. The source and input hashes, raw outputs, and checks
are under `test_results/many-moves-4rank-20261115a/`.

The matching four-logical-CPU Pallas replay was interrupted when available
system memory fell to about 3.2 GiB; it did not produce a pass or fail. A
source-pinned physical v5e-4 run was subsequently prepared to compare the
same selected states and history to the CUDA union, with request 2 forced
before both 128-lane transport rounds. Preparation and the CUDA reference are
not evidence by themselves of physical TPU execution. The run also included a
524,288-position, tied-score buffer-pressure test on the current source.

The subsequent physical run did complete on four distinct `TPU v5 lite`
devices. The 129-move and 255-move cases each selected 64 exact CUDA-reference
records, with two request-2 updates on every rank and a cutoff of 82. The
255-move case included selected moves 128 and 254. CUDA kernels and owner
unions were executed serially on one GPU; neither reference is a four-GPU or
NCCL run. The 524,288-position case passed pressure and tied-cutoff checks,
a second depth, an empty source rank and coordinated count-overflow rejection.
The independent receipt `test_results/v5e4-many-a1b3129f/verified-source-bound-results.json`
binds these results to the archived source and fixture hashes.

An additional first-solution K2 search intentionally used all-zero model
scores, 34 moves and 512-row physical banks. It aborted before the expected
solution because all retained candidates tied at cutoff zero. On rank 0 the
two clean bank counts were 498 and 410; neither left the 136 entries required
for the next local-plus-incoming reservation. The common fatal was propagated,
with no solution records, as recorded in `high-k2-controls.json`. Thus this run
is evidence of a pressure rejection, not of a failed K2 lookup or a
successful K2 search. The controls do not show that all buffers were unchanged
throughout prior pressure sweeps.

With the same fixture and sufficient room, the first-solution K2 search passed
on four physical v5e chips. With 64 parents per rank and banks of 4096 rows,
the input had 8,704 direct candidate positions and the unique expected path
was `[33, 32]`. A second run with 256 parents per rank, banks of 16,384 rows
and 34,816 available direct candidate positions returned the same two moves for the
independently expected parent. The host oracle checked respectively 304,640 and
1,218,560 direct-plus-suffix positions and independently replayed the solution.
Both runs use a synthetic zero-weight BF16 model and K2 radius one; first-stop
execution need not consume every available candidate position. They are not
trained-model quality or throughput tests.

An isolated K2 projection test also passed on each of the four chips for 128
selected suffixes and 128 state positions per case: 34 moves at radius three
and 255 moves at radius two. This is a projection test, not an end-to-end
search at these radii. The receipt
`test_results/v5e4-many-a1b3129f/verified-high-k2-results.json` binds the
physical reports to the archived source, the drivers and independently
regenerated fixture and projection hashes. It does not establish CUDA K2 byte
compatibility or full distributed parity.

The same physical session also passed a full first-solution K2 search at the
upper bound of 255 moves. It supplied 32 parents per rank (32,640 possible
direct positions), a zero-weight BF16 model and K2 radius one. The independent
host oracle checked 8,355,840 direct and suffix positions and found exactly one
path, `[254, 128]`, at rank 2, parent 31. The TPU returned that path and it was
replayed to the goal. First-stop execution may process fewer than all available
positions. The source- and fixture-bound receipt is
`test_results/v5e4-many-a1b3129f/verified-high-k2-255-search.json`; this is not
a trained-model or CUDA K2 byte-parity test.
