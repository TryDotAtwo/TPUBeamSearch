"""Exact single-ring-slot S2/fixed-score -> S3 identity assembly."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from .beam_final_error_summary import pallas_final_error_summary


def _call_s2_with_controls(kernel, data, controls, *, in_specs, **kwargs):
    """Keep scalar controls for one ring, tile them across lanes under vmap.

    Mosaic cannot slice a [window, 1] operand by a single row. Replicate
    each control word over the 128 lanes only when batching rings, so the
    mapped dimension precedes the two complete tile dimensions.
    """
    def call(*args):
        control_specs = tuple(pl.BlockSpec(x.shape, lambda i: (0, 0)) if x.ndim == 2
                              else pl.BlockSpec(x.shape, lambda i: (0,))
                              for x in args[len(data):])
        return pl.pallas_call(kernel, in_specs=(*in_specs, *control_specs), **kwargs)(*args)

    batched_call = jax.custom_batching.custom_vmap(call)

    @batched_call.def_vmap
    def batch(axis_size, in_batched, *args):
        axes = tuple(0 if mapped else None for mapped in in_batched)
        wide = tuple(jnp.broadcast_to(x[..., None], (*x.shape, 128))
                     for x in args[len(data):])
        result = jax.vmap(call, in_axes=axes, axis_size=axis_size)(*args[:len(data)], *wide)
        return result, jax.tree.map(lambda _: True, result)

    return batched_call(*data, *controls)


def pallas_candidate_metadata(hashes,scores,valid,parent_count,parent_base,payload_base,*,
                              move_count,score_bins=None,emit_payload=True,interpret=False):
    """Return meta8, payload IDs, admitted child count and error summary.

    Child order is parent-major/move-minor. parent_base is uint32 low/high;
    payload_base identifies this slot in the S3 ring payload numbering. S3
    subsequently restores source/owner route fields; this stage writes move.
    Scores are supplied uint32 keys, not floating model outputs. Solved flags
    are deliberately not consumed: they bypass the ordinary pruning path.

    Validity must be exactly the logical child prefix. Any identity overflow,
    count/validity disagreement rejects the whole batch (count zero). Metadata
    must never be consumed ignoring that count/error result. No x64 is needed.
    With emit_payload=False the payload result is None. The same ID overflow
    checks still apply when the consumer uses implicit candidate ordinals.
    """
    if (type(move_count) is not int or not 1 <= move_count <= 256
            or hashes.ndim != 2 or hashes.shape[0] != 4
            or not hashes.shape[1] or hashes.shape[1]%128 or hashes.shape[1] > 0x7fffffff
            or scores.shape != (1,hashes.shape[1]) or valid.shape != scores.shape
            or parent_count.shape != (1,) or parent_base.shape != (2,) or payload_base.shape != (1,)
            or any(x.dtype != jnp.uint32 for x in (hashes,scores,valid,parent_count,parent_base,payload_base))):
        raise ValueError('invalid candidate identity ABI')
    if (score_bins is not None
            and (type(score_bins) is not int
                 or not 0 < score_bins < 0xffffffff)):
        raise ValueError('score_bins must be a positive uint32 bin count')
    capacity = hashes.shape[1]
    def kernel(h,s,v,n,b,p,out,*outputs):
        if emit_payload:
            payload,reasons = outputs
        else:
            reasons, = outputs
        lane = pl.program_id(0).astype(jnp.uint32)*jnp.uint32(128)+jnp.arange(128,dtype=jnp.uint32)
        bad_count = n[0] > jnp.uint32(capacity//move_count)
        expected = lane < n[0]*jnp.uint32(move_count)
        low = b[0]+lane//jnp.uint32(move_count)
        carry = (low < b[0]).astype(jnp.uint32)
        high = b[1]+carry
        identity = p[0]+lane
        parent_overflow = (carry != 0)&(b[1] == jnp.uint32(0xffffffff))
        payload_overflow = identity < p[0]
        if score_bins is None:
            bad_score = jnp.zeros_like(expected)
        else:
            bad_score = expected & (v[0] == 1) & (s[0] >= jnp.uint32(score_bins))
        reason = (bad_count.astype(jnp.uint32)
            | ((v[0] != expected.astype(jnp.uint32)).astype(jnp.uint32)<<jnp.uint32(1))
            | ((expected&parent_overflow).astype(jnp.uint32)<<jnp.uint32(2))
            | ((expected&payload_overflow).astype(jnp.uint32)<<jnp.uint32(3))
            | (bad_score.astype(jnp.uint32)<<jnp.uint32(4)))
        live = expected&(v[0] == 1)&~bad_count&~bad_score
        fields = jnp.concatenate((h[...],low[None],high[None],s[...],
                                  (lane%jnp.uint32(move_count))[None]),axis=0)
        neutral = jnp.where(jnp.arange(8)[:,None] == 6,jnp.uint32(0xffffffff),jnp.uint32(0))
        out[...] = jnp.where(live[None],fields,neutral)
        if emit_payload:
            payload[...] = jnp.where(live[None],identity[None],jnp.uint32(0))
        reasons[...] = reason[None]
    tile = lambda rows:pl.BlockSpec((rows,128),lambda i:(0,i))
    result_rows = (8,1,1) if emit_payload else (8,1)
    results = _call_s2_with_controls(kernel, (hashes,scores,valid),
        (parent_count,parent_base,payload_base),
        out_shape=tuple(jax.ShapeDtypeStruct((rows,capacity),jnp.uint32) for rows in result_rows),
        in_specs=(tile(4),tile(1),tile(1)),
        out_specs=tuple(map(tile,result_rows)),grid=(capacity//128,),
        interpret=interpret,name='beam_candidate_identity')
    words,reasons = results[0],results[-1]
    payload = results[1] if emit_payload else None
    error = pallas_final_error_summary(reasons,interpret=interpret)
    count = jnp.where(error[0, 0] == 0, parent_count * jnp.uint32(move_count),
                      jnp.uint32(0))
    return words,payload,count,error
