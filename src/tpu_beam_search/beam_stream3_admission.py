"""Pre-S3 A/B capacity check and serialized round-bank reservation."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def pallas_stream3_has_writable_buffer(controls, *, capacity, required,
                                       interpret=False):
    """Check donor-style worst-case room in one idle sibling per shard.

    ``required`` is the complete round bound: local S3 candidates plus the
    aggregate incoming receive-slot capacity. Every logical shard must have
    one nonprocessing A/B sibling with that much free capacity. The predicate
    does not reserve or mutate controls. All ranks must reduce its negation
    before any rank starts S3; request-2 flush/update/retry is a separate layer.
    """
    if (controls.ndim != 3 or controls.shape[1:] != (8,128)
            or not 1 <= controls.shape[0] <= 256
            or controls.dtype != jnp.uint32
            or type(capacity) is not int or not 0 < capacity <= 0xffffffff
            or capacity % 128
            or type(required) is not int or not 0 <= required <= 0xffffffff):
        raise ValueError('invalid Stream3 round reservation geometry')
    shards = controls.shape[0]

    def check(c,out):
        all_fit = jnp.bool_(required <= capacity)
        for shard in range(shards):
            clean_a,clean_b = c[shard,0,0],c[shard,1,0]
            dirty_a,dirty_b = c[shard,2,0],c[shard,3,0]
            used_a,used_b = clean_a+dirty_a,clean_b+dirty_b
            valid_a = (clean_a <= capacity)&(dirty_a <= capacity-clean_a)
            valid_b = (clean_b <= capacity)&(dirty_b <= capacity-clean_b)
            fit_a = valid_a&(c[shard,4,0] == 0)&(capacity-used_a >= required)
            fit_b = valid_b&(c[shard,5,0] == 0)&(capacity-used_b >= required)
            healthy = c[shard,7,0] == 0
            all_fit &= healthy&(fit_a|fit_b)
        out[...] = jnp.where(jnp.arange(128)[None] == 0,
                             all_fit.astype(jnp.uint32),jnp.uint32(0))

    return pl.pallas_call(check,
        out_shape=jax.ShapeDtypeStruct((1,128),jnp.uint32),
        in_specs=(pl.BlockSpec(controls.shape),),out_specs=pl.BlockSpec((1,128)),
        grid=(),interpret=interpret,name='beam_stream3_round_has_writable_buffer')(controls)


def pallas_stream3_reserve_writable_buffer(controls, *, capacity, required,
                                           interpret=False):
    """Pin each shard's current A/B selector to a bank holding the full round.

    This is a serialized reservation: callers must exclude S4 and other
    collectors until local candidates and the aggregate receive group finish.
    Existing collectors then use the pinned current bank for both invocations.
    """
    if (controls.ndim != 3 or controls.shape[1:] != (8,128)
            or not 1 <= controls.shape[0] <= 256
            or controls.dtype != jnp.uint32
            or type(capacity) is not int or not 0 < capacity <= 0xffffffff
            or capacity % 128
            or type(required) is not int or not 0 <= required <= 0xffffffff):
        raise ValueError('invalid Stream3 round reservation geometry')
    shards = controls.shape[0]

    def reserve(c,out,fit_out):
        current = c[...]
        result = current
        all_fit = jnp.bool_(required <= capacity)
        shard_ids = jnp.arange(shards,dtype=jnp.int32)[:,None,None]
        rows = jnp.arange(8,dtype=jnp.int32)[None,:,None]
        lanes = jnp.arange(128,dtype=jnp.int32)[None,None,:]
        for shard in range(shards):
            clean_a,clean_b = c[shard,0,0],c[shard,1,0]
            dirty_a,dirty_b = c[shard,2,0],c[shard,3,0]
            valid_a = (clean_a <= capacity)&(dirty_a <= capacity-clean_a)
            valid_b = (clean_b <= capacity)&(dirty_b <= capacity-clean_b)
            fit_a = (valid_a&(c[shard,4,0] == 0)
                     &(capacity-(clean_a+dirty_a) >= required))
            fit_b = (valid_b&(c[shard,5,0] == 0)
                     &(capacity-(clean_b+dirty_b) >= required))
            healthy = c[shard,7,0] == 0
            current_b = (c[shard,6,0]&jnp.uint32(1)) != 0
            current_fits = jnp.where(current_b,fit_b,fit_a)
            choose_b = jnp.where(current_fits,current_b,~fit_a&fit_b)
            shard_fit = healthy&(fit_a|fit_b)
            all_fit &= shard_fit
            update = ((shard_ids == shard)&(rows == 6)&(lanes == 0)&shard_fit)
            selected = jnp.where(choose_b,jnp.uint32(1),jnp.uint32(0))
            result = jnp.where(update,selected,result)
        out[...] = result
        fit_out[...] = jnp.where(jnp.arange(128)[None] == 0,
                                 all_fit.astype(jnp.uint32),jnp.uint32(0))

    return pl.pallas_call(reserve,
        out_shape=(jax.ShapeDtypeStruct(controls.shape,jnp.uint32),
                   jax.ShapeDtypeStruct((1,128),jnp.uint32)),
        in_specs=(pl.BlockSpec(controls.shape),),
        out_specs=(pl.BlockSpec(controls.shape),pl.BlockSpec((1,128))),
        grid=(),interpret=interpret,name='beam_stream3_round_reserve_writable_buffer')(controls)
