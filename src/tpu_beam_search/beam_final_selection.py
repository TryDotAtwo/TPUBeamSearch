"""Frozen resident prefixes to exact capped metadata, before materialization."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from .beam_final_resident import pallas_final_resident_view
from .beam_final_phase import pallas_final_phase_masks
from .beam_final_scan import pallas_final_phase_scan
from .beam_final_count_exchange import make_final_count_exchange
from .beam_final_prefix import pallas_final_prefixes
from .beam_final_cap import pallas_final_cap
from .beam_final_indices import pallas_final_indices
from .beam_final_compact import pallas_final_compact
from .beam_final_live_tiles import compact_final_live_tiles, scan_final_live_tiles
from .beam_final_locators import read_selected_provenance
from .beam_s5_request import make_s5_request_call
from .beam_stream3_capacity import MAX_LOGICAL_SHARDS


def resolve_final_selection_capacity(max_beam_count,selection_capacity=None):
    """Validate Kmax and derive its separate power-of-two output capacity."""
    if max_beam_count is None:
        if selection_capacity is not None:
            raise ValueError('selection_capacity requires max_beam_count')
        return None
    if type(max_beam_count) is not int or not 1<=max_beam_count<0x80000000:
        raise ValueError('max_beam_count must be a positive signed32-sized Python int')
    expected=max(128,1<<(max_beam_count-1).bit_length())
    if selection_capacity is None:
        return expected
    if type(selection_capacity) is not int or selection_capacity!=expected:
        raise ValueError('selection_capacity must equal max(128,next_power_of_two(max_beam_count))')
    return selection_capacity


def make_final_selection_call(mesh, *, max_beam_count=None,
                              selection_capacity=None,interpret=False):
    """All ranks use the same supplied final threshold and beam for one epoch.

    Returns packed meta/index/valid, global keep, common error, rank counts.
    Resident dirty/busy/fatal errors participate in unconditional agreement;
    any error rejects all output candidates, including healthy ranks. L>K is
    a threshold invariant failure, never permission to truncate the less phase.
    This does not derive the final threshold, flush work, compute destination
    boundaries, materialize states or publish history. A compiled Kmax bounds
    the packed output and enables direct selection from resident tiles.
    """
    selection_capacity=resolve_final_selection_capacity(
        max_beam_count,selection_capacity)
    agree = make_s5_request_call(mesh,interpret=interpret)
    exchange = make_final_count_exchange(mesh,interpret=interpret)

    def from_resident(meta,clean,threshold,beam,common_error,*,compact_ordinals=False):
        """Select from the already deduplicated and agreed final snapshot."""
        if compact_ordinals and selection_capacity is None:
            raise ValueError('compact owned ordinals require a bounded selection')
        local_capacity = selection_capacity
        if selection_capacity is None:
            masks = pallas_final_phase_masks(meta[:,6,:],clean,threshold,interpret=interpret)
            ordinal,local_counts = pallas_final_phase_scan(masks,interpret=interpret)
        else:
            if (meta.ndim != 3 or meta.shape[1] not in (2, 4, 8)
                    or not 1 <= meta.shape[0] <= 2 * MAX_LOGICAL_SHARDS
                    or not meta.shape[2] or meta.shape[2] % 128
                    or clean.shape != (1, (meta.shape[0] + 127) // 128 * 128)
                    or threshold.shape != (1,)
                    or beam.shape != (2, 128) or common_error.shape != (1, 128)
                    or any(x.dtype != jnp.uint32
                           for x in (meta, clean, threshold, beam, common_error))):
                raise ValueError('unsupported bounded resident selection ABI')
            # Resident rows already include both siblings. Less and equal
            # select disjoint slots; each slot needs at most one output row.
            full = 1 << (meta.shape[0] * meta.shape[2] - 1).bit_length()
            local_capacity = min(selection_capacity, full)
            if local_capacity >= 1 << 31:
                raise ValueError('bounded selection capacity exceeds resident selection geometry')
            inclusive = scan_final_live_tiles(meta, clean, threshold, interpret=interpret)
            local_counts = jnp.zeros((2, 128), jnp.uint32).at[:, 0].set(inclusive[:, -1])

        counts = exchange(local_counts)
        bases,totals = pallas_final_prefixes(counts,world_size=mesh.size,interpret=interpret)
        keep,cap_error = pallas_final_cap(totals,beam,
            max_keep=max_beam_count,interpret=interpret)
        if selection_capacity is not None:
            error = jnp.zeros_like(common_error).at[0, 0].set(
                ((common_error[0, 0] != 0) | (cap_error[0, 0] != 0)).astype(jnp.uint32))
            packed, error = compact_final_live_tiles(
                meta, clean, threshold, inclusive, bases, keep, error,
                rank=0 if mesh.size == 1 else None, capacity=local_capacity,
                interpret=interpret, compact_ordinals=compact_ordinals)
            return packed, keep, error, counts

        def errors(a,b,out):
            out[...] = jnp.where(jnp.arange(128)[None] == 0,
                ((a[0,0] != 0) | (b[0,0] != 0)).astype(jnp.uint32),jnp.uint32(0))
        error = pl.pallas_call(errors,
            out_shape=jax.ShapeDtypeStruct((1,128),jnp.uint32),
            interpret=interpret,name='beam_final_selection_error')(common_error,cap_error)
        indices,valid = pallas_final_indices(ordinal,bases,keep,error,
            rank=0 if mesh.size == 1 else None,interpret=interpret)
        # Explicit tiled Pallas layout conversion to the compactor ABI.
        rows_per_program = 8
        padded_shards = ((meta.shape[0] + rows_per_program - 1)
                         // rows_per_program * rows_per_program)
        padded_meta = jnp.pad(
            meta,((0,padded_shards-meta.shape[0]),(0,0),(0,0)))
        def planes(x,out):
            for row in range(rows_per_program):
                out[:,row,:] = x[row,:,:]
        shaped = pl.pallas_call(planes,
            out_shape=jax.ShapeDtypeStruct((8,padded_shards,meta.shape[2]),jnp.uint32),
            in_specs=(pl.BlockSpec((rows_per_program,8,128),
                                   lambda s,t:(s,0,t)),),
            out_specs=pl.BlockSpec((8,rows_per_program,128),
                                   lambda s,t:(0,s,t)),
            grid=(padded_shards//rows_per_program,meta.shape[2]//128),
            interpret=interpret,
            name='beam_final_compaction_layout')(padded_meta)
        shaped = shaped[:,:meta.shape[0],:]
        packed,error = pallas_final_compact(
            shaped,indices,valid,selection_capacity=selection_capacity,
            max_live_count=max_beam_count,runtime_keep=keep,
            prior_error=error,
            interpret=interpret)
        return packed,keep,error,counts

    def call(a,b,controls,threshold,beam,prior_error):
        meta,clean,local_error = pallas_final_resident_view(
            a,b,controls,prior_error,interpret=interpret)
        return from_resident(meta,clean,threshold,beam,agree(local_error))

    def from_locators(meta, clean, threshold, beam, error, a, b, controls):
        packed, keep, status, counts = from_resident(meta, clean, threshold, beam, error)
        packed, status = read_selected_provenance(packed, a, b, controls, status)
        return packed, keep, status, counts

    call.from_resident = from_resident
    call.from_locators = from_locators
    return call
