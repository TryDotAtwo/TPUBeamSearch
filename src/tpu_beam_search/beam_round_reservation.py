"""Collective multi-rank admission before any local or incoming S3 record is written."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from .beam_pressure import make_pressure_service_call
from .beam_s4_s5_service import _pack_histograms
from .beam_s5_epoch import make_s5_periodic_update_call
from .beam_s5_epoch_state import pallas_s5_local_request
from .beam_s5_request import make_s5_request_call


_MAX = 0xffffffff


def _round_capacity(controls, count, *, capacity, batch, required, interpret):
    """Lane zero holds room on every pair, malformed/fatal, and any busy writer."""
    def kernel(*refs):
        room = jnp.bool_(True)
        invalid = refs[-2][0] > jnp.uint32(batch)
        busy = jnp.bool_(False)
        for c in refs[:-2]:
            fits = jnp.bool_(False)
            for bank in (0, 1):
                clean, dirty, claimed = c[bank, 0], c[bank + 2, 0], c[bank + 4, 0] != 0
                free_after_clean = jnp.uint32(capacity) - jnp.minimum(clean, jnp.uint32(capacity))
                valid = (clean <= jnp.uint32(capacity)) & (dirty <= free_after_clean)
                invalid |= ~valid
                busy |= claimed
                if required <= capacity:  # host-wide sum, including B+R > UINT32_MAX
                    fits |= valid & ~claimed & (free_after_clean - dirty >= jnp.uint32(required))
            room &= fits
            invalid |= c[7, 0] != 0
        # Convert each predicate before stacking. Mosaic cannot bitcast the
        # resulting packed i1 vector to uint32 on physical TPU devices.
        values = jnp.stack(tuple(jnp.where(flag, jnp.uint32(1), jnp.uint32(0))
                                 for flag in (room, invalid, busy)))
        refs[-1][...] = jnp.where(jnp.arange(128)[None] == 0, values[:, None], jnp.uint32(0))
    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((3, 128), jnp.uint32),
        interpret=interpret, name='beam_pre_s3_writable_banks')(*controls, count)


def _flag(value):
    return jnp.where(jnp.arange(128)[None] == 0, value.astype(jnp.uint32), jnp.uint32(0))


def make_round_reservation_call(mesh, *, bins, period, batch, receive, interpret,
                                experimental_scatter_histogram=False):
    """Global 0/1/2 request, optional refresh, then one indivisible B+R credit.

    Inputs belong to a serialized scheduler. A busy external writer cannot be
    reclaimed by a pressure sweep. A failed final credit check retains both
    completed sweeps and their published cutoff for diagnostics.
    """
    agree = make_s5_request_call(mesh, lanes=4, interpret=interpret)
    periodic = make_s5_periodic_update_call(mesh, bins=bins, interpret=interpret)
    pressure = make_pressure_service_call(mesh, bins=bins, interpret=interpret,
                                          experimental_scatter_histogram=experimental_scatter_histogram)
    required = batch + receive

    def call(pairs, epoch, slots, beam, force, count):
        def capacity_flags(current):
            return _round_capacity(tuple(p[2] for p in current), count,
                capacity=current[0][0].shape[1], batch=batch, required=required, interpret=interpret)

        flags = capacity_flags(pairs)
        refresh = pallas_s5_local_request(epoch, force, period=period, interpret=interpret)
        request = jnp.where(flags[0, 0] == 0, jnp.uint32(2), refresh[0, 0])
        # Request stays 0/1/2. Reduce independent vetoes in spare lanes of the
        # same packet; a bad writer or counter on a peer matters to pressure too.
        updates_full = epoch[1, 0] == jnp.uint32(_MAX)
        pressure_blocked = ((flags[2, 0] != 0)
                            | (epoch[0, 0] > jnp.uint32(_MAX - 4 * len(pairs))))
        fields = jnp.stack((request, flags[1, 0], updates_full, pressure_blocked)).astype(jnp.uint32)
        common = agree(jnp.pad(fields[None], ((0,0), (0,124))))[0]
        mode = common[0]
        veto = ((common[1] != 0) | ((mode != 0) & (common[2] != 0))
                | ((mode == 2) & (common[3] != 0)))
        zero = jnp.zeros((1, 128), jnp.uint32)

        def exact_update(_):
            cleaned, next_epoch, published, error = pressure(pairs, epoch, slots, beam)
            retained = capacity_flags(cleaned)
            denied = agree(_flag((retained[0, 0] == 0) | (retained[1, 0] != 0) | (error[0, 0] != 0)))
            return cleaned, next_epoch, published, denied

        def periodic_update(_):
            ha, hb, active = _pack_histograms(pairs, interpret=interpret)
            a, b, sel, next_epoch = periodic(ha, hb, active, *slots, beam, epoch)
            return pairs, next_epoch, (a, b, sel), zero

        return jax.lax.cond((mode != 0) & ~veto,
            lambda _: jax.lax.cond(mode == 2, exact_update, periodic_update, None),
            lambda _: (pairs, epoch, slots, _flag(veto)), None)
    return call
