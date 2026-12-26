# Shapes, layout and pipelines

Checked: 2026-08-31. Use for Pallas block geometry, normalization padding,
reductions, DMA or VMEM allocation questions.

## Start with the consuming tile

Which values can go straight into the next operation or iteration? Derive
the answer from the [individual update](operation-to-step.md), target core and
lowered layout. Recompute grouping, data movement and synchronization for
that target. CUDA occupancy and warp rules cannot determine a TPU layout.

1. **Vector and matrix work.** Map each logical element, packed field and validity bit to its tile coordinates and next consumer. Pick trailing dimensions from the vector operation or MXU input and accumulator. Consider whether the output can feed the next epilogue directly. Count tile padding and the permutations, reductions and conversions needed to get there. Preserve the graph and rounding points. Check the cost of transposes and singleton broadcasts on this layout.
2. **Live state.** Trace one tile from first read to last use. Keep the recurrent state or partial reduction local when possible. Price old and new values that coexist, vector spills, VMEM scratch and pipeline buffers. Use scalar memory for suitable small controls on the chosen backend. Compare a shorter live range or a smaller tile if a resource threshold is crossed. Compiler allocation and required reloads matter more than source-level variable count.
3. **DMA and exchange.** Issue an eligible transfer early, execute independent work, and wait before the first dependent read. Keep a source live through send completion and protect the receive slot until its last consumer. A small descriptor can replace a full record only if the receiver can recover the exact value. Preserve order and common failure handling in collectives. Latest-value sampling from an asynchronous neural model would lose events in an exact search.
4. **HBM and full step.** Count full passes, temporary layouts, actual aliases, simultaneous outputs and the largest per-core allocation. Check what survived through the next compiled caller. For instance, a request with four logical words can keep six physical planes live when it aliases a selection buffer. Slicing the first four can retain the original or create a copy. Inspect the producer, routing and materialization together before claiming a saving.

When deciding between shapes, compare the same useful input, valid tail and consumer first. Separate that timing from the largest legal shape of each implementation. Inspect a short relevant trace for overlap and use an untraced synchronized full step for speed. For a memory fault, isolate the first failing allocation and its live predecessors. Equal-sized arrays need allocation evidence to tell them apart.

[TPU execution and vector layout](https://docs.jax.dev/en/latest/pallas/tpu/details.html) · [Pallas distributed transfers](https://docs.jax.dev/en/latest/pallas/tpu/distributed.html)

## Three shape contracts

Keep logical model dimensions, allocated storage dimensions and kernel tiles
distinct. For a logical width 130 stored at width 256, LayerNorm statistics
use only the 130 valid values: masked sum divided by 130, then masked squared
deviations divided by 130. A plain mean over 256 changes the operator even
when the tail is zero. This describes centered variance; numerical matching
also preserves the reference estimator, reduction order and rounding.
Centered variance versus `E[x²] - E[x]²` is a separate A/B choice. Preserve
epsilon, statistic dtype, affine parameters and residual/activation order.
Zero invalid output lanes again if the affine bias makes them nonzero.

For Dense reduction padding, initialize finite neutral tails (normally zero
inputs and weights). Do not depend on multiplication by zero to sanitize
uninitialized NaNs. Padded output lanes are not additional actions: slice or
mask them, using positive infinity for minimizing selection or negative
infinity for maximizing selection. Preserve logical move count and validity.
See [numerical validation](numerical-validation.md).

[TPU kernel details](https://docs.jax.dev/en/latest/pallas/tpu/details.html)
qualify the common trailing `(8, 128)` layout: for blocks of rank at least two,
the last two block dimensions must be divisible by 8 and 128 respectively,
**or equal the corresponding whole-array dimension**. Thus a whole width
130 is not automatically illegal. Legal block shape does not guarantee every
operation or layout compiles efficiently; rank-one cases and dtype/layout
constraints need their own check. Transposes and reductions on trailing axes
may be expensive. CUDA warp/occupancy rules do not describe this layout.

## Verify the actual DMA windows

With default blocked `BlockSpec` indexing, `index_map` returns tile
coordinates. Pallas multiplies each coordinate by its block dimension.
For `block_shape=(8, 128)`, a block coordinate of `(1, 1)` starts at
element `(8, 128)`. Pre-scaling the map would start it at `(64, 16384)`.
Use element offsets in explicit element-indexing modes or DMA slices whose
API takes offsets. Check the pinned runtime before switching modes.
[Grids and BlockSpecs](https://docs.jax.dev/en/latest/pallas/grid_blockspec.html#blockspec-a-k-a-how-to-chunk-up-inputs)

Check the mapped starts and sampled contents of the first, second, and last
blocks on each partitioned axis. Give adjacent blocks distinct values so a
single zero-index tile cannot hide an indexing error. Also check partial live
tails and physical output `BlockSpec` legality. For example, group one-row
counters into an eight-row tile when slicing the row axis of a larger
`(rows, 128)` output, then mask inactive rows. Check lowering and execution
on the target TPU because an interpreter run can miss an illegal layout.

## Fixed windows at a nonaligned tail

JAX adjusts an overhanging [dynamic slice](https://docs.jax.dev/en/latest/_autosummary/jax.lax.dynamic_slice.html)
so its full static window fits. A validity mask alone cannot restore the
original start. For 1,025 stored rows and a 256-row window, a requested
start at 1,024 reads from 769. The first live lane can then be labeled
with the correct absolute parent while carrying another parent's bytes.

Pad physical storage once to the window boundary or use an explicitly
masked gather of absolute indices. Maintain distinct validity and
identity, avoid repadding the full frontier per window, and cover
physical storage shorter than a window if supported. Test an aligned
control, distinctive rows at a partial tail and an empty peer.

## Follow compaction through the compiled consumers

A prefix/scatter can create a short valid prefix in a resident-sized output.
A subsequent fixed-shape sort, transpose or payload expansion still processes
the full physical width. Prove a static bound on compacted output, keep
upstream input limits separate, and check the optimized HLO of the composed
caller for the sort and its operands, scratch and returned arrays. Materialize
masks and provenance at the smaller shape where the ABI permits. Use a
matched wide/narrow A/B and require exact record order and bytes before
attributing a speedup to the new layout.

From the HLO shape, calculate logical bytes and explain the kernel schedule.
Use one full device track to time that schedule. Logical bytes do not measure
HBM traffic. Report a static module peak, a device allocation snapshot and a
dynamic allocator peak with their separate scopes.
[XProf Memory Viewer](https://openxla.org/xprof/memory_viewer),
[XProf Memory Profile](https://openxla.org/xprof/memory_profile).

## Lifetime, not cache intuition

VMEM/SMEM are software-managed on-chip SRAM, not CUDA-style transparent
caches. Budget input/output windows, accumulators, scratch, pipeline buffers,
and overlapping lifetimes. `pl.ANY` means unconstrained placement, not
guaranteed HBM. Default pipelines already stage transfers; explicit double
buffering or lookahead is an A/B candidate, not an automatic improvement.
Wait for asynchronous transfers before consuming destinations or reusing
sources/buffers/semaphores. See [TPU pipelining](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html).

[Buffer donation](https://openxla.org/xla/aliasing) concerns a computation's inputs
and outputs. If a trace shows large copies inside a hot loop, locate their producer
in the optimized loop body. If an admission branch returns an entire unchanged
buffer, try gating the work count or writes while carrying the buffer once.
A refused iteration must preserve state and required collective participation.
Measure the change on the warmed full step; copy events can overlap other work.

Ordinary TPU `pallas_call` grid traversal is sequential lexicographic execution,
except explicitly parallel multicore dimensions. Consecutive input-window
reuse can avoid transfers. Updates to one output window must stay consecutive:
place a reduction dimension so partial sums are initialized once, accumulated
across that window, then finalized before advancing. See
[grid semantics](https://docs.jax.dev/en/latest/pallas/tpu/details.html) and
[matmul tiling](https://docs.jax.dev/en/latest/pallas/tpu/matmul.html).
BM/BK/BN tiles need not equal one hardware MXU array.

A compiler's scoped-VMEM allocation limit is not a measurement of total
physical VMEM. Save the rejection and allocation context; compare runtime
parameter arguments with captured weights when caller lowering differs.
Historical limits and negative buffering experiments are in
[case studies](case-studies.md), not universal tuning constants.
