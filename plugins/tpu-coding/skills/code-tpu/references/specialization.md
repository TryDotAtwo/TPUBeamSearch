# Exact specialization and measured choice

## State what the first consumer can observe

An encoding is sufficient when inputs that map to the same representation
are interchangeable for this consumer and every later read of retained
state. Specify the reachable domain, invalid and empty cases, ordering,
identity, multiplicity, numerical precision and tie breakers. Keep original
payloads accessible through the last reader. A lossy index can guide a
search if ambiguity is detected and resolved exactly before a visible write.

Examples from adjacent workloads illustrate the distinction.

- An event bit can identify a destination. It cannot represent a sum of
  several contributions. Even zero emitted events may leave a changed
  continuous state. Verify that state or its next read at the right time.
- Local top-K before dedup may discard a required unique record. In a
  minimizing search, a witness of K eligible distinct identities can justify
  dropping strictly worse keys if those identities remain eligible. Keep
  equal keys and preserve the specified provenance until ties are resolved.
- Compression of a score for comparison does not change the key required
  by the histogram, threshold, wire record or history.

## Worked example of a shape-dependent branch

With implicit source positions, a score k and ordinal i can use
`k * pitch + i` if `0 <= k < bins`, `0 <= i < pitch` and
`bins * pitch <= 0xffffffff` with the last u32 reserved for padding.
Evaluate the bound in wide arithmetic before converting. Pitch bounds
the original positions, including holes, and can exceed the live count.
For 307,201 bins and 30 moves per parent, P448 gives 4,128,781,440.
P512 gives 4,718,607,360 and selects the generic comparison. A flag for
packing the transport directory can still be true. Follow the actual
caller into the sort and inspect the optimized branch.
[Source](https://github.com/TryDotAtwo/TPUBeamSearch/blob/8c022f6ea934074163a1cc3342819b9916a63fd0/src/tpu_beam_search/beam_external_sort.py#L833-L887)

### A smaller comparison domain

Suppose the actual producer returns BF16 Q, promoted to FP32, clipped
to [0,300], scaled by exactly 1024, and rounded to nearest even. Live
nonfinite values follow the existing error path. Integers through 256
are BF16-exact. Above 256 this power-of-two scaling already yields
integral BF16-representable values. The saturation endpoint 307,200 is
also representable. For positive values the BF16 bit code is ordered.
Subtract `0x4280` from the bit code starting at 256 (`0x4380`) to
continue the dense ranks after 255.

This small CPU example covers the finite nonnegative bit patterns.
Finite negative inputs map to zero by clipping. No device run is needed
to establish the representation bound.

~~~python
import numpy as np

def rank_for_sort(k):
    k = np.asarray(k, dtype=np.uint32)
    b = k.astype(np.float32).view(np.uint32)
    ok = (k <= 307200) & ((b & 65535) == 0)
    hi = b >> 16
    rank = np.where(k < 256, k, np.maximum(hi, 0x4280) - 0x4280)
    return rank, ok

bits = np.arange(0x7f80, dtype=np.uint32)
q = (bits << 16).view(np.float32)
k = np.unique(np.rint(np.minimum(q, np.float32(300)) * 1024).astype(np.uint32))
r, ok = rank_for_sort(k)
assert ok.all() and np.array_equal(r, np.arange(1559))
assert rank_for_sort([255, 256, 257, 258])[1].tolist() == [True, True, False, True]
~~~

The rank needs 11 bits. Arbitrary integer keys 256 and 257 would merge
if the guard were ignored. A BF16 body alone does not prove that the final
head, bias or ensemble blend emitted BF16 Q. Establish the contract from
the actual producer or require all live keys to pass before taking this
path. Preserve the earlier check for malformed live keys. Valid values
outside the specialization take the original full comparator.

### A candidate, pending device timing

For a 7-bit route, high hash word h3, 11-bit rank r, and 14-bit original
ordinal i, one possible unsigned lexicographic comparison is

~~~text
hi = (route << 25) | (h3 >> 7)
lo = ((h3 & 127) << 25) | (r << 14) | i
~~~

Keep the full Hash128 and original records addressable through i. A live
hi may equal `0xffffffff`. A live lo cannot, since r ≤ 1558. Mask
padding explicitly. Compare **every adjacent live pair** within each
(route,h3) run on the remaining three hash words before discarding any
duplicate. Any mixed run contains an unequal adjacent pair. On mismatch
take the full exact comparison for that local batch before routing. When
all runs are uniform, order by route, Hash128, score and original position
is preserved. This proof uses source-ring ties by ordinal. A resident
merge using parent64 and route needs its own proof.

A cheaper key can increase gathers or idle time. Check prefix collisions,
fallback frequency, retained layout, sort duration and time through the
consumer. Retain the ordinary comparator unless the integrated result
wins. The earlier [24-bit prefix trial](case-studies.md#eight-device-search)
already lost on the measured inputs. No speedup is established for this
32-bit-prefix proposal.

## Select on the requested workload

Eliminate infeasible variants first. Preserve requested K, input, operator,
precision contract, pruning order, prior publication on error and replay.
Budget the maximum *simultaneously live* memory per rank, including executable
load, staging and alias decisions. A named-array estimate alone is an
initial screen. Keep a safe general path for skew, tails and other shapes.

Then compare shape families near actual discontinuities such as tile
padding, batch rounding, directory size, sort width, fallback or program
load. Consider increasing rows per shard as well as shard count. Smaller
shards can cost more synchronization. Larger ones can cost more sort
and scratch. Rank any legal choices by the critical path including fill,
drain, ICI and final delivery. Include saturation and a skewed case only
when the intended workload needs them. A measured default should keep
its scope and allow a manual override.

For a repeated job, separate warm cost and setup. With additional setup C
(including compilation and tuning probes) and positive saving d per warm
step, the first strictly cheaper integer step count is `floor(C/d)+1`.
If compile is already included in the first step, charge it once. For an
improvement target, subtract the target time from the current comparable
time. Compare that gap with the removable, non-overlapped interval.
If even its removal cannot close the gap, decide whether partial progress
is worthwhile or pick a larger lever. Avoid summing savings on overlapping
intervals. Distinguish a faster kernel, a faster ready step, and a shorter
request including setup.
