# FP16 scoring on v5e: experiment and limits

The experimental `fp16_precise` path preserves native FP16 weight values in
FP32, executes the multi-output unnormalized/folded-BN MLP, and explicitly
rounds the appropriate intermediate stages to binary16. It is opt-in; BF16
remains the default. LayerNorm, scalar-output, Cube555 and ensemble models are
not supported by this mode. Matching the rounding stages does not ensure the
same matrix accumulation or rankings as CUDA.

## Physical results

The tests used one Spot v5e-4, JAX/jaxlib 0.10.2 and libtpu 0.0.42.1. On a
corpus of 100,057 FP32 values evaluated on one chip, a JAX FP32→FP16→FP32
cast disagreed with NumPy FP16 on 100,043 inputs; `reduce_precision` disagreed
on 40,702, mostly subnormal values. The explicit integer/float rounding helper
matched this entire corpus, including the covered ties, subnormals, signed
zeros and special values. This is a result for this hardware, compiler and
corpus; it is not an exhaustive proof over every FP32 input. The OpenXLA
StableHLO specification states that `reduce_precision` flushes underflowed
values to zero: https://openxla.org/stablehlo/spec#reduce_precision.

An independent output-grid check found that 98,286 of 98,304 TPU outputs from
the earlier cast-based scorer were not FP16-representable after subtracting
the exact FP16 output bias; the corresponding CPU calculation had zero. The
check detects the effect, not the compiler transformation that caused it.
See `test_results/v5e4-fp16-03b9e6a7/fp16-output-grid.json` and
`test_results/v5e4-fp16-03b9e6a7/bitround-probe.json`.

For 4,096 fixed reachable Megaminx states, the explicit-rounding TPU scorer
and the native CUDA FP16 scorer produced 4,489 different score keys out of
98,304; five row argmins differed. Their flattened stable-index top-4,096
overlapped in 4,092 positions. For the same inputs, the previous TPU BF16
scorer differed from CUDA FP16 on 87,621 keys and overlapped in 4,038
top-4,096 positions. These top-k figures are calculated before move filtering,
deduplication and routing; they are not frontier or full-search parity.

On these same parents, an earlier JAX CPU scorer using an FP16 cast had
4,460 key differences from CUDA. CPU and the explicit-rounding TPU scorer
matched each other but differed from CUDA on 3,670 positions; each matched
CUDA alone on a further 819 and 790 positions, respectively. All three keys
matched on 93,025 positions. The explicit-rounding TPU outputs were all on
the FP16 output grid after bias removal. These observations do not identify
which layer causes the remaining differences. The hash-checked three-way
analysis is `test_results/v5e4-fp16-03b9e6a7/three-platform-analysis.json`.

To locate the CPU/CUDA difference, the unchanged CUDA inference was rerun
with zero through three residual blocks on 512 saved parents. Its full-model
keys and raw outputs exactly matched the earlier CUDA fixture. The input-layer
activations matched the CPU scorer in all 1,048,576 positions. The first
hidden layer differed in 1,439 of 524,288 positions, before any residual
blocks; differences then propagated through the residual stages. The
instrumented CPU logits were checked against the integrated scorer. This
localizes a CPU/CUDA difference to the hidden-layer calculation, but does not
show where TPU diverges because TPU intermediate layers were not captured.
Source-bound snapshots and counts are in
`test_results/native-cuda-stages-20261115/stage-comparison.json`.

An additional native CUTLASS call used the saved, identical input activations
and the same FP16 hidden weights. Its rounded matrix product differed from the
JAX CPU product in 4,664 of 524,288 elements. Applying the CUDA bias and ReLU
to the captured native product exactly reconstructed the saved CUDA hidden
layer; after that activation, 1,439 differences remained. For the differing
products, an independent FP64 sum followed by FP16 rounding agreed with CPU
4,274 times, CUDA 296 times and neither 94 times. This FP64 calculation is a
numerical reference, not a formal exact-real proof. It supports a matrix
arithmetic explanation for this CPU/CUDA case, but does not establish the
TPU layer-level cause. See
`test_results/native-cuda-stages-20261115/hidden-gemm-comparison.json`.

Using four chips, a trained 20-move Megaminx scramble was solved at depth 20
with beam 16,384, two resident shards per rank and a bounded inference batch of
128. The returned path was independently replayed to the target. The physical
driver supplied `stream1_fp16_bitround.stream1_fp16_precise_logits` directly;
the integrated `stream1_fp16_precise` module now re-exports that same function.
This validates that physical scorer and one end-to-end search, not an actual
physical invocation of the final CLI. The earlier scalar overflow case was
also tested on the target, including infinity, NaN and CUDA-style ReLU.

Independent verification, score comparisons, replay, hardware metadata and
source/package hashes are in
`test_results/v5e4-fp16-03b9e6a7/verified-bitround.json`. Raw outputs and the
rounding corpus are in the same directory; the uploaded bitround source
package is recorded in `test_results/v5e4-fp16-bitround-package-03b9e6a7.json`.
The physical input was the native FP16 model bundle with SHA-256
`07d89f7bf4c7dc368603a9b3852932046655de0d04253d56c1cd4934080bfeb4`.

The four-chip fixed-score comparisons against CUDA kernels cover specific
pressure and three-depth cases, but the native multi-GPU dispatcher, NCCL,
eight physical chips, wider model families, peak HBM and production
performance remain unverified. They must not be inferred from this Megaminx
success. The Spot node and its queued resource were verified absent; an
upper estimate of TPU charges, excluding other charges and credit application,
is recorded in `test_results/v5e4-fp16-03b9e6a7/cloud-cleanup.json`.
