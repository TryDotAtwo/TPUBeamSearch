# From one operation to a ready TPU step

Start at an observable result. For new code follow one update outward. For a
slow program, first locate the expensive interval and work inward to the
update that could change it. The examples below illustrate decisions. Use
only the levels that affect the task.

## Instruction dependencies

For one output, write the exact input addresses, operation, accumulator,
rounding point, validity condition and last reader. Mark independent reads
and recurrences separately. Track values that coexist at a join. For
example, old state may need to survive until both a residual add and a
later consumer have read it. A shorter live range can allow another tile
in flight even if the operation count stays constant.

On a dense TensorCore, think of scalar control and addresses in SREGs,
vector data in VREGs, on-chip scalar and vector storage in SMEM and VMEM.
Vector arithmetic, permutations/reductions and matrix accumulation use
different resources. The compiler schedules work on these units. In
Pallas choose the decomposition, memory spaces, windows, types, order of
uses and explicit transfers. In JAX express the graph and sharding and
inspect its lowering. Neither interface promises particular physical
register numbers, per-op latency or issue order. A logical mask does not
prove skipped execution. Count a dependency chain separately from the
possible throughput of several independent chains.

For a verified v5e, Google lists one dense TensorCore per chip, four MXUs,
a vector unit and a scalar unit. The JAX table lists 128 MiB VMEM, 1 MiB
SMEM and no SparseCore for V5E. A scoped compiler allocation can be smaller.
The 8 sublanes × 128 lanes example below is a chosen 32-bit tile. Check
actual layouts, element packing and generation before drawing conclusions.
A 2D register model supplies no thread scheduling or occupancy rule.
[Google v5e](https://docs.cloud.google.com/tpu/docs/v5e) ·
[JAX hardware](https://docs.jax.dev/en/latest/pallas/tpu/hardware.html) ·
[Pallas TPU execution](https://docs.jax.dev/en/latest/pallas/tpu/details.html)

## From one packed field to the VPU

Take the five-bit ordinal at position `p` of a 150-symbol state stored in
24 little-endian u32 words. For a valid position set `w = (5*p) >> 5`
and `s = (5*p) & 31`. Broadcast the position plan across eight parents.
The two addresses depend only on p, so both loads can be prepared together.

~~~text
a = words[w] >> s
b = words[min(w+1, 23)] << ((32-s) & 31)
ordinal = (a | select(s > 27, b, 0)) & 31
~~~

The 32-bit shifts stay in range even when both select operands execute.
At p=6, bits 30 and 31 of word 0 supply the low two bits, and bits 0..2
of word 1 supply the upper three. With words 0x80000000 and 0x00000005
the result is 22. At p=128 use word 20, shift 0. At p=149 use word 23,
shift 9 and a safe second address. Inactive positions still need safe
addresses and a neutral output.

At the join, a and b must coexist. Once ordinal is ready, the position's
offset lookup and face computation can proceed independently. A computation
using the chosen offset must wait for the lookup. For logical row i and
position p the sublane is `i % 8`, lane `p % 128` and tile `p // 128`.
The second tile uses 22 columns. Thus 150/256 logical positions contribute.
Eight parent rows hold 768 useful bytes. The padded input `u32[8,128]`
represents 4 KiB and two output tiles represent 8 KiB before conversion
to 1,200 bytes of labels. At 8,192 rows the padded output is 8 MiB.
These are representation sizes. Check if a slice, conversion or gather
survived to an HBM write and next read before proposing fusion.

A hash consumer may instead want position-major blocks with 128 parents
across lanes. Count the transpose and the lifetime of both layouts.
For sparse moves, reusing an unchanged parent's XOR reduction is valid
when the exact changed terms are removed and added. Update the independent
goal predicate too. A dense floating dot cannot generally replace XOR.

[Decoder and plan](https://github.com/TryDotAtwo/TPUBeamSearch/blob/8c022f6ea934074163a1cc3342819b9916a63fd0/src/tpu_beam_search/beam_score.py#L19-L57) ·
[Position-major consumer](https://github.com/TryDotAtwo/TPUBeamSearch/blob/8c022f6ea934074163a1cc3342819b9916a63fd0/src/tpu_beam_search/beam_stream2_sparse.py#L98)

## From one multiply to an MXU tile

One output depends on its previous partial sum across K. Adjacent M and N
outputs can reuse the operands. Keep reduction visits to a given output
consecutive and initialize the accumulator once. Finish bias, rounding
and activation at their required points. A normalization across N must
see the correct full population. A residual connection keeps its old
value live through the branch.

For `M=256,K=1024,N=128`, BF16 A and B occupy 512 and 256 KiB,
and FP32 partial sums 128 KiB. If both operands are double-buffered
while a single accumulator stays live, that subtotal is 1,664 KiB.
Add simultaneous outputs, scratch and layout changes only where live.
These sizes follow the chosen blocks. Hardware array dimensions and
actual buffering require separate evidence.

An example 30-output head uses 30 of 128 columns. For a model with
3600×1024 input weights and twenty 1024² internal matrices, the logical
head is only 30,720 of 24,688,640 MAC per parent. The adjacent 8,192×1024
BF16 hidden tensor represents 16 MiB. If the head is expensive, distinguish
a separate dispatch or hidden-state transfer from wasted arithmetic.
A new fusion must preserve the numerical boundary. See
[matmul](https://docs.jax.dev/en/latest/pallas/tpu/matmul.html) and
[numerical validation](numerical-validation.md).

## From a tile to a stream

Draw the lifetime of block j from source readiness through issue, receive
completion, consumption and last use. A prefetch of j+1 can help only
if useful independent work runs between issue and wait and there is
room for both blocks. Do not overwrite the source before send completion,
read the destination before receive completion, or reuse a destination
while an earlier consumer can still read it. Track semaphore reuse for
the same slot and epoch. Check the fill and drain cost as well as the
steady-state initiation interval. A pipeline with a recurrence remains
limited by that dependency even when aggregate bandwidth looks spare.

Use [actual DMA windows](layout-pipelines.md#verify-the-actual-dma-windows)
and [buffer lifetime](layout-pipelines.md#lifetime-not-cache-intuition).
An array select between two reads can lower to two loads. If both survive
and cost time, compare a local branch around the reads. Keep collective
participation identical. To bound steady-state work, use the maximum
of dependency, resource and traffic bounds for overlapping work. Add
independent terms only when the schedule serializes them. A bound below
the measured interval does not identify its cause.

## Several chips

For irregular exchange count payload bytes, distinct source blocks that
can be shared, and peer messages on each sender and receiver. A shared
source tile can feed several local permutations only if the receiver
can reconstruct each exact contribution with its order and multiplicity.
For n records of b bytes and independent peer spans rounded to a rows,
the requested bytes are `b * a * ceil(n/a)` per span. With 32-byte
records and 128-row tiles, 129 records cost 8,192 requested bytes.
Two separate one-record messages cost as much as one span of 129.
Merging spans is legal only when their visibility and commit boundaries
permit it. Include descriptors, regrouping and receiver work in the
comparison with a dense collective. Reconsider the choice at saturation.

Compare maximum outgoing and incoming bytes and topology contention.
A chip-wide bidirectional ICI figure is not a one-way peer bandwidth.
Observe ready, count, DMA, completion and slot release in the actual
protocol. For a vote, distinguish earliest arrival, latest arrival and
last completion on aligned clocks. For arrivals 2 and 9 ms with completion
at 10 ms, there are 7 ms of skew and 1 ms after the last arrival.
Charging the earlier rank's 8 ms wait again on top of the late rank's
work double counts it. Keep empty ranks in the same collective sequence.

A full BFS layer expands every required state. A saturated beam has K
input states and may legally prune. Match the relevant work and result
before transferring performance conclusions between them. For a beam
separate owner selection, parent source and publication destination.
With quotas q and selected counts b by parent source, the minimal number
of full states moved by surplus-only balancing is `sum(max(b[r]-q[r],0))`
when totals agree and any surplus can fill any deficit. Metadata requests
have another routing matrix. Compare actual response counts to the plan.

[Distributed Pallas](https://docs.jax.dev/en/latest/pallas/tpu/distributed.html) ·
[Trace coverage](benchmarking-scaling.md#verify-trace-coverage-and-sustained-input) ·
[Profile decisions](specialization.md#select-on-the-requested-workload)
