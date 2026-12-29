"""Serialized solved append and common stop/error; not a full depth drain."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from .beam_s5_request import make_s5_request_call
from .beam_solved_collect import pallas_collect_solved


def make_solved_batch_service(mesh, *, local_rank, stop_on_found, interpret=False,
                              reduce_first=False):
    """Every rank participates, including empty, rejected and already-stop ranks.

    Consumes checked Stream2Batch identities, not a second parent-base input.
    Immediate goal batches can omit both solution planes. Their accepted
    hits use the candidate Hash128 and suffix zero.
    Completed/inflight work may still append after a stop request, matching
    the source attempted-count semantics. Caller prevents new job admission.
    Storage overflow remains an observable sticky solved-overflow flag, not
    silently promoted to a different source policy. The attempt count uses
    control[0, 0:2] in low/high order. The remaining flags stay in lane zero.
    Only uint64 wrap becomes a counter fatal before append. Every rank votes
    after local append.

    The graph-only reduce_first mode keeps the first immediate hit in
    source order while retaining every attempt in the existing counter.
    The underlying raw arena is still the small VMEM diagnostic collector;
    this does not establish scalable HBM residency or a scratch/DMA barrier.
    """
    if local_rank is not None and (type(local_rank) is not int or not 0 <= local_rank <= 255):
        raise ValueError('local rank must fit solved owner byte')
    agree = make_s5_request_call(mesh, interpret=interpret)

    def prepare(arena, control, batch, depth, prior_error):
        n = batch.words.shape[1]
        immediate = batch.solution_hashes is None
        if immediate != (batch.suffix_ids is None):
            raise ValueError('solution hashes and suffix IDs must be supplied together')
        solution_args = () if immediate else (batch.solution_hashes, batch.suffix_ids)
        if (not 0 < n <= 0x7fffffff or n % 128
                or batch.words.shape != (8,n) or batch.found.shape != (1,n)
                or (not immediate and (batch.solution_hashes.shape != (4,n)
                                       or batch.suffix_ids.shape != (1,n)))
                or batch.error.shape != (2,128) or control.shape != (4,128)
                or depth.shape != (1,) or prior_error.shape != (1,128)
                or any(x.dtype != jnp.uint32 for x in (batch.words, batch.found,
                    batch.error,control,depth,prior_error,*solution_args))):
            raise ValueError('invalid solved service ABI')
        hits = jnp.sum(batch.found != 0, dtype=jnp.int32).astype(jnp.uint32)
        # A single batch fits signed32. An implicit graph can visit more
        # than 2**32 parallel goal edges while draining one rank's layer.
        low = control[0, 0] + hits
        carry = low < control[0, 0]
        high = control[0, 1] + carry.astype(jnp.uint32)
        local_error = ((batch.error[0, 0] != 0) | (prior_error[0, 0] != 0)
                       | (carry & (high == 0)))

        def records(w,d,*refs):
            if immediate:
                (out,) = refs
                hashes = w[:4,:]
                suffix_ids = jnp.zeros((128,),jnp.uint32)
            else:
                h,s,out = refs
                hashes = h[...]
                suffix_ids = s[0,:]
            rank = (jax.lax.axis_index('core').astype(jnp.uint32)
                    if local_rank is None else jnp.uint32(local_rank))
            out[:4,:] = hashes
            out[4:6,:] = w[4:6,:]
            out[6,:] = jnp.zeros((128,),jnp.uint32)
            out[7,:] = (w[7,:] & jnp.uint32(255)) | (rank<<jnp.uint32(16)) | (rank<<jnp.uint32(8))
            out[8,:] = jnp.full((128,),d[0],jnp.uint32)
            out[9,:] = suffix_ids
        tile = lambda rows: pl.BlockSpec((rows,128),lambda i:(0,i))
        def append(values):
            arena, control = values
            if reduce_first:
                # Ordered graph producers visit (parent, edge) in ascending
                # order, even across ring boundaries. For a fixed rank the
                # high edge bits follow the parent and precede the low byte.
                # All direct hits have the same depth and goal hash, so
                # the first live hit is also the minimum in donor order.
                index = jnp.argmax(batch.found[0] != 0)
                column = batch.words[:, index]
                rank = (jax.lax.axis_index('core').astype(jnp.uint32)
                        if local_rank is None else jnp.uint32(local_rank))
                route = ((rank << jnp.uint32(16)) | (rank << jnp.uint32(8))
                         | (column[7] & jnp.uint32(255)))
                record = jnp.concatenate((column[:6], jnp.stack(
                    (jnp.uint32(0), route, depth[0], jnp.uint32(0)))))
                first = control[2, 0] == 0
                arena = arena.at[:, 0].set(jnp.where(first, record, arena[:, 0]))
                stop = control[3, 0] | (first & jnp.bool_(stop_on_found)).astype(jnp.uint32)
                flags = jnp.stack((low, control[1, 0], jnp.uint32(1), stop))
                return arena, control.at[:, 0].set(flags).at[0, 1].set(high)
            rec = pl.pallas_call(records,
                out_shape=jax.ShapeDtypeStruct((10,n),jnp.uint32),
                in_specs=(tile(8),pl.BlockSpec((1,)),
                          *(() if immediate else (tile(4),tile(1)))),
                out_specs=tile(10),grid=(n//128,),interpret=interpret,
                name='beam_solved_batch_records')(batch.words,depth,*solution_args)
            # The serial collector needs only a write offset. Once full,
            # keep it at capacity even when the low count cycles through zero.
            # Capacity and batch length each fit signed32, so offset + hits
            # cannot wrap in the collector's private uint32 counter.
            capacity = jnp.uint32(arena.shape[1])
            offset = jnp.where(control[0, 1] != 0, capacity,
                               jnp.minimum(control[0, 0], capacity))
            arena, control = pallas_collect_solved(
                arena, control.at[0, 0].set(offset), rec, batch.found,
                stop_on_found=stop_on_found, interpret=interpret)
            return arena, control.at[0, :2].set(jnp.stack((low, high)))

        has_accepted_hits = (hits != 0) & ~local_error
        arena,control = jax.lax.cond(has_accepted_hits,append,lambda values: values,
                                     (arena,control))
        # Fatal implies stop and takes priority over a peer's accepted hit.
        level = jnp.where(local_error, jnp.uint32(2), (control[3, 0] != 0).astype(jnp.uint32))
        request = jnp.where(jnp.arange(128)[None] == 0, level, jnp.uint32(0))
        return arena,control,request

    def finish(decision):
        common_error = (decision == 2).astype(jnp.uint32)
        common_stop = (decision != 0).astype(jnp.uint32)
        return common_error,common_stop

    def call(arena, control, batch, depth, prior_error):
        arena,control,request = prepare(arena,control,batch,depth,prior_error)
        common_error,common_stop = finish(agree(request))
        return arena,control,common_error,common_stop

    # The ordinary candidate caller agrees this local vote together with its
    # independent admission request. Standalone callers keep the same vote.
    call.prepare = prepare
    call.finish = finish
    return call
