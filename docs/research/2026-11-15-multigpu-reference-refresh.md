# Reference refresh and bounded four-v5e checks

The reference checked for this work is MultiGPUBeamSearch
`df696b736099330a83e5c2802a7e9bb959cdf3ff`. Relative to the earlier audit at
`d60977cc1888955db6ffad37b61cf4658587fa22`, the `cuda` tree is unchanged.
The changes under `src` add host-side MLP artifact binding. The integration
also adds snapshot reuse and ownership/lifetime handling in its Python and Rust
runtime. The TPU implementation does not implement that session interface;
unchanged kernels do not imply whole-program API or execution parity.

The local CUDA fixture
`tests/fixtures/cuda_logical_union/df696b7_one_rank.json` was generated on one
RTX 3070 Laptop GPU from the pinned CUDA sources and records their hashes and
the built binary hash. Seven cases matched the TPU Pallas interpreter, including
two full 128-row physical banks, 86 shared hashes, and a beam cutoff through a
group of equal scores. This is a single-rank Stream4/threshold/final comparison;
it does not execute NCCL, a complete GPU beam depth, or a physical TPU.

`test_results/v5e4-correctness-b5a1c83d/fixed-depth-large.json` records a
separate physical test on four distinct v5e chips. Its first fixed-score depth
provides 4,096 parents per rank and 32,768 candidate slots, with a beam of
1,024. All four ranks report a pressure update. An independent host oracle
checks the exact cutoff, all selected records and reconstructed frontier rows;
the next depth, an empty input rank, and coordinated rejection of an oversized
parent count also pass. Scores above the winning range include many ties; the
winning cutoff in this particular four-rank fixture has distinct scores.

`test_results/v5e4-correctness-b5a1c83d/fixed-depth-halfmillion.json` records
the same fixture at 65,536 parents per rank, or 524,288 candidate slots, on
the same VM. Its complete JSON reports all four cases passed, including one
pressure update on every rank and 1,024 winners checked against the oracle.
The SSH connection closed after execution and its wrapper wrote `0n` instead
of a numeric exit marker because its newline escape was lost; consequently the
complete per-case JSON and captured log, rather than that marker or SSH's exit
status, are the evidence for this run.

The later `test_results/v5e4-tied-6c2d5f04/` run deliberately cuts through
equal-score winning groups on four v5e chips. With 524,288 candidate slots it
selects 32 of 498 equal-score candidates after the 992 lower-scored winners;
the 32,768-slot case selects 26 of 500 after 998 lower-scored winners. Both
check exact rank/hash order and destination slots, all four pressure updates,
the following depth, an empty rank and coordinated parent-count rejection.
`integrity-check.json` verifies the source bundle and downloaded reports. The
rank/hash oracle also matches the pinned one-rank CUDA tie-cutoff fixture;
there is still no complete multi-rank CUDA execution comparison.

`test_results/v5e4-correctness-b5a1c83d/first-stop-suite.json` records four
additional physical cases. The asymmetric case uses the automatic geometry
and a native-format Zobrist table, and confirms that a hit on rank 3 replays
while the incomplete new frontier remains unpublished. The flood case checks
the same stop boundary when hits are abundant. These stop on the first admitted
hit batch, so the 4,096 available parents on each rank are not all expanded.
Two further cases check solved-record overflow and a 384-record capacity with
synthetic roots. These results do not establish trained-model numerical parity.

Open work includes a four-rank CUDA-versus-TPU full-depth comparison,
production-scale memory and throughput measurements, support beyond the bounded four-chip single-host API,
and broader trained-checkpoint end-to-end acceptance. One trained Megaminx
fixture has solved and replayed an eight-move scramble on four v5e chips; it
does not establish general model or search parity. Scores and rankings can differ
between GPU and TPU arithmetic even when the candidate and selection contracts
match.
