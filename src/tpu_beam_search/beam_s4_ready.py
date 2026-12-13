"""Serialized physical-sibling reservation; not a resident S4 execution proof."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def clean_ready_threshold(*,capacity,logical_shards,stream3_batch):
    """Static reserve geometry; wide host arithmetic avoids uint32 round-up wrap.

    Production dimensions must still be checked against allocation limits.
    No runtime candidate counts are read on the host.
    """
    if not all(isinstance(x,int) and 0 < x <= 0xffffffff
               for x in (capacity,logical_shards,stream3_batch)):
        raise ValueError('ready dimensions must be positive uint32 integers')
    average = (stream3_batch+logical_shards-1)//logical_shards
    reserve = min(0xffffffff,average+(average+3)//4)
    return capacity-min(capacity,reserve)


def _s4_ready_choice(clean_a,clean_b,dirty_a,dirty_b,busy_a,busy_b,write,fatal,*,
                     capacity,clean_ready_threshold,dirty_trigger,receive_reserve,
                     force_dirty,force_clean,force_buffer=None):
    total_a,total_b = clean_a+dirty_a,clean_b+dirty_b
    da = (dirty_a != 0)&(force_dirty|(dirty_a >= dirty_trigger)|(total_a >= clean_ready_threshold))
    db = (dirty_b != 0)&(force_dirty|(dirty_b >= dirty_trigger)|(total_b >= clean_ready_threshold))
    ra = da|((dirty_a == 0)&(clean_a != 0)&(force_clean|(clean_a >= clean_ready_threshold)))
    rb = db|((dirty_b == 0)&(clean_b != 0)&(force_clean|(clean_b >= clean_ready_threshold)))
    if receive_reserve and not (force_dirty or force_clean):
        ra &= jnp.uint32(capacity) - total_b >= jnp.uint32(receive_reserve)
        rb &= jnp.uint32(capacity) - total_a >= jnp.uint32(receive_reserve)
    if force_buffer == 0:
        rb = jnp.bool_(False)
    elif force_buffer == 1:
        ra = jnp.bool_(False)
    current = write&jnp.uint32(1)
    # The donor visits the current bank first, so on equal credit the
    # nonwriting bank takes its place, including when both banks are full.
    tie_b = current == 0
    prefer_b = (db&~da)|((db == da)&((total_b > total_a)|((total_b == total_a)&tie_b)))
    choose_b = rb&(~ra|prefer_b)
    enabled = (ra|rb)&(busy_a == 0)&(busy_b == 0)&(fatal == 0)
    selected = choose_b.astype(jnp.uint32)
    sibling_space = jnp.where(choose_b,total_a,total_b) < capacity
    next_write = jnp.where(enabled&sibling_space,selected^jnp.uint32(1),write)
    return enabled,selected,next_write


def s4_ready_choices(controls, **options):
    """Discover ready pairs, selected siblings and resulting write lanes."""
    return _s4_ready_choice(*(controls[:, row, 0] for row in range(8)), **options)


def ready_s4_pairs(controls, **options):
    """Discover ready logical pairs together from their lane-zero controls."""
    ready, _, _ = s4_ready_choices(controls, **options)
    return ready


def plan_s4_ready_claims(controls, source_active, *, capacity, clean_ready_threshold,
                        dirty_trigger, receive_reserve):
    """Plan ordinary in-ring S4 ownership from the post-local S3 controls."""
    ready, selected, write = s4_ready_choices(
        controls, capacity=capacity, clean_ready_threshold=clean_ready_threshold,
        dirty_trigger=dirty_trigger, receive_reserve=receive_reserve,
        force_dirty=False, force_clean=False)
    ready &= source_active
    busy = controls[:, 4:6, 0]
    claimed = ready[:, None] & (selected[:, None] == jnp.arange(2, dtype=jnp.uint32))
    controls = controls.at[:, 4:6, 0].set(jnp.where(claimed, jnp.uint32(1), busy))
    controls = controls.at[:, 6, 0].set(jnp.where(ready, write, controls[:, 6, 0]))
    return controls, jnp.where(ready, selected + jnp.uint32(1), jnp.uint32(0))


def pallas_claim_ready(controls,*,capacity,clean_ready_threshold,dirty_trigger,
                      receive_reserve=0,force_dirty=False,force_clean=False,force_buffer=None,
                      interpret=False):
    """CUDA ready selection for one logical A/B pair, including drain modes.

    Caller serializes this with collector control publication. Geometry and
    clean+dirty <= capacity are caller contracts. Returns controls and lane-zero
    [enabled, physical_buffer] job descriptor, not a globally compacted queue.
    Sticky fatal blocks new claims even under force flags. Completion of an
    already claimed job is separate; this call never releases its busy flag.
    Ordinary claims leave the other bank enough space for aggregate receives.
    Forced drains bypass this credit check.
    """
    if controls.shape != (8,128) or controls.dtype != jnp.uint32:
        raise ValueError('controls must be uint32 [8,128]')
    if not 0 < capacity <= 0xffffffff or not 0 <= clean_ready_threshold <= capacity or dirty_trigger <= 0:
        raise ValueError('invalid ready geometry')
    if type(receive_reserve) is not int or not 0 <= receive_reserve <= 0xffffffff:
        raise ValueError('receive_reserve must be a nonnegative uint32')
    if force_buffer not in (None,0,1):
        raise ValueError('force_buffer must be 0, 1 or None')
    def kernel(c,out,job):
        enabled,selected,write = _s4_ready_choice(
            *(c[row,0] for row in range(8)),capacity=capacity,
            clean_ready_threshold=clean_ready_threshold,dirty_trigger=dirty_trigger,
            receive_reserve=receive_reserve,force_dirty=force_dirty,force_clean=force_clean,
            force_buffer=force_buffer)
        rows = jnp.arange(8,dtype=jnp.uint32)[:,None]
        lane0 = jnp.arange(128,dtype=jnp.uint32)[None] == 0
        values = jnp.where((rows == 4+selected)&enabled,jnp.uint32(1),c[...])
        values = jnp.where(rows == 6,write,values)
        out[...] = jnp.where(lane0,values,c[...])
        job[...] = jnp.where(jnp.arange(2)[:,None] == 0,enabled.astype(jnp.uint32),
                            jnp.where(enabled,selected,jnp.uint32(0)))*lane0.astype(jnp.uint32)
    return pl.pallas_call(kernel,
        out_shape=(jax.ShapeDtypeStruct((8,128),jnp.uint32),jax.ShapeDtypeStruct((2,128),jnp.uint32)),
        in_specs=(pl.BlockSpec((8,128)),),out_specs=(pl.BlockSpec((8,128)),pl.BlockSpec((2,128))),
        grid=(),interpret=interpret,name='beam_claim_s4_ready')(controls)
