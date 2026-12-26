# Numerical and consumer contracts

Checked: 2026-08-31. Use when replacing operators, changing fusion/precision,
or deciding whether outputs remain suitable for their consumer.

## Separate boundary error from candidate error

Compare monolithic JAX, separately jitted JAX blocks, and the exact compiled
JAX suffix used after a replaced prefix. Compare the hybrid against that
same-suffix control, including a zero-replacement path. JIT transformations
can change floating-point outputs: [JAX numerical FAQ](https://docs.jax.dev/en/latest/faq.html#jit-changes-the-exact-numerics-of-outputs).

Complete CPU boundary-control example; requires JAX and NumPy. It makes no
TPU-performance claim and need not produce nonzero differences:

```python
import jax
import jax.numpy as jnp
import numpy as np

def block(x, w, b):
    return jax.nn.relu(x @ w + b)

step = jax.jit(block)
suffix = jax.jit(lambda h, w, b: block(block(h, w, b), w, b))
whole = jax.jit(lambda x, w, b:
                block(block(block(x, w, b), w, b), w, b))

with jax.default_device(jax.devices("cpu")[0]):
    rng = np.random.default_rng(4)
    x, w, b = [jnp.asarray(rng.normal(size=s), jnp.bfloat16)
               for s in [(4, 8), (8, 8), (8,)]]
    h = step(x, w, b)
    segmented = step(step(h, w, b), w, b)
    control = suffix(h, w, b)
    monolithic = whole(x, w, b)
    hybrid_zero = suffix(h, w, b)  # no replaced prefix yet
    for name, a, ref in [("boundary", control, segmented),
                         ("whole", control, monolithic),
                         ("zero", hybrid_zero, control)]:
        a, ref = [np.asarray(t.block_until_ready(), np.float32)
                  for t in (a, ref)]
        assert np.isfinite(a).all() and np.isfinite(ref).all()
        print(name, np.max(np.abs(a - ref)), np.array_equal(a, ref))
```

For attribution, cross JAX/Pallas Dense and LayerNorm independently. BF16
dot-result rounding before bias and FP32 accumulated bias before BF16 casting
are different expression contracts. The project's CPU witness does not prove
either caused the measured TPU discrepancy; target A/B and lowered-code
inspection remain necessary. See the [pinned audit](https://github.com/TryDotAtwo/TPUBeamSearch/blob/f17eedff869f2cb23535c99b63ae024c6aa602cc/docs/research/2026-08-31-tpu-coding-research.md).

## Validate the actual decision

For a proposed compression, lookup table, sparse execution or shape dispatch,
use [exact specialization](specialization.md) to derive the reachable values,
ordering, masks and safe fallback. Include state visible to the next step.

Use the consumer's min/max direction, action order and exact validity mask.
Check whether the ordinary caller masks inverse moves. Report an alternative
mask as a sensitivity test. Row argmin/argmax alone does not establish flattened global top-K
agreement. Compare selected identities, overlap/order, ties, best/second-best
and K/K+1 margins, invalid-slot leakage and valid count. When fewer than K
valid candidates exist, preserve that count; sentinel-filled slots remain
invalid. Choose task-specific acceptance and downstream replay checks.

Keep search dataflow and scorer accuracy independently reproducible. With
recorded producer keys and masks held fixed, use an independent integer
oracle for routing, collection and selection. An underfilled layer without
intended pruning should conserve every valid unique record. After that gate
passes, compare the same reachable inputs and checkpoint on the intended
reference backend and precision, including cutoff ties and downstream replay.
CPU FP32 can diagnose a TPU BF16 discrepancy. A matched CUDA execution is
needed when the stated reference is the CUDA scorer.

Before comparing backends, replay a captured trained producer packet along
with its exact live mask, rank-local parent rows, padded batch, sharding and
score-to-key boundary. Match keys by explicit parent/action identity and
Hash128. Validate any compact or differently batched diagnostic against that
control at the relevant shapes. A checkpoint match alone leaves export
rounding, feature dtype, head accumulation, blend order and quantization
open. Record the actual native executor and artifact hashes when naming it
as the reference. Keep flat-ID, whole-layer dedup metrics separate from
stage-scoped dedup and donor cutoff traversal.

Exercise both floating scores and prequantized integer keys through
the same producer entry point. Assert the logical parent/action shape,
its exact reshape into the padded metadata ABI, the live key domain,
and empty or partial tiles. For multi-ring replay, index the score
packet by ring ordinal and test different keys at the same local slot.
Publish the tested ring and layer counts with the result.

Keep a fixed score packet keyed by depth, depth-local ring ordinal,
source rank, absolute rank-local parent and action. Record the
monotonic pool epoch separately. Use different byte rows and different
keys in the same local slots across epochs. Check first and last live
parent, partial final ring and a rank that has already exhausted its
frontier. Compare emitted Hash128, score, payload and parent/move
fields at S2. A mock scorer that ignores parent rows or a checksum of
rank counts cannot detect a misaddressed frontier.

Test reachable legal scrambles/recorded frontiers separately from random
categorical stress inputs; valid dtype/range does not prove reachability.
Track finite values, max/mean absolute error, RMSE and task metrics. Matching
aggregates against an oracle do not establish pairwise equality: compare the
two tensors directly. See [case studies](case-studies.md) for evidence scope.
