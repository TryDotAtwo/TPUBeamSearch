"""Whole-ring S3 must reserve A/B before admitting any local or peer rows."""
from itertools import islice

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from types import SimpleNamespace
from jax.experimental.pallas import tpu as pltpu

from beam_pressure_fixture import empty_round_inputs
from test_beam_hash import oracle as hash_distribution
from tpu_beam_search.beam_runner import StreamRoundState


@pytest.mark.parametrize('reservation_denied', [False, True])
def test_s4_during_peer_dma_preserves_active_selector_on_refusal(
        monkeypatch, reservation_denied):
    from tpu_beam_search import beam_ring_round as module

    def stack(arrays, *, interpret):
        return jnp.stack(arrays)

    def resident_pairs(state, *, interpret):
        return ((state.a[0], state.b[0], state.controls[0],
                 (state.hist_a[:1], state.hist_a[1:2]),
                 (state.hist_b[:1], state.hist_b[1:2]), state.hist_active),)

    real_pack_versions = module._pack_histogram_versions
    real_pack_ring = module._pack_ring_histograms
    interpret_params = pltpu.InterpretParams(detect_races=True)

    def pack_versions(pairs, *, interpret):
        return real_pack_versions(pairs, interpret=interpret_params)

    def pack_ring_histograms(pairs, old_a, old_b, old_epoch, new_epoch, *, interpret):
        return real_pack_ring(pairs, old_a, old_b, old_epoch, new_epoch,
                              interpret=interpret_params)

    def reserve_factory(mesh, **options):
        def reserve(pairs, epoch, slots, beam, force, count):
            denied = jnp.full((1, 128), reservation_denied, jnp.uint32)
            return pairs, epoch, slots, denied
        return reserve

    def service_factory(mesh, **options):
        def service(pairs, epoch, slots):
            changed = tuple((*pair[:5], jnp.full_like(pair[5], 99)) for pair in pairs)
            jobs = tuple(jnp.zeros((2, 128), jnp.uint32) for _ in pairs)
            return changed, epoch, jnp.zeros((1, 128), jnp.uint32), jobs
        return service

    def collect_factory(mesh, *, pre_collect_fn, **options):
        assert pre_collect_fn is not None

        def collect(a, b, controls, *args, pre_collect_value=None,
                    work_fn=None, work_value=None, **kwargs):
            a, b, controls, private = pre_collect_fn(
                a, b, controls, pre_collect_value)
            local_error = jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(1)
            output = (a, b, controls, local_error)
            if work_fn is not None:
                output += (work_fn(work_value),)
            return (*output, private)
        return collect

    monkeypatch.setattr(module, '_stack_tiles', stack)
    monkeypatch.setattr(module, '_bank_arrays', lambda pairs, *, interpret:
                        tuple(jnp.stack(tuple(pair[index] for pair in pairs))
                              for index in (0, 1, 2)))
    monkeypatch.setattr(module, '_resident_pairs', resident_pairs)
    monkeypatch.setattr(module, '_pack_histogram_versions', pack_versions)
    monkeypatch.setattr(module, '_pack_ring_histograms', pack_ring_histograms)
    monkeypatch.setattr(module, '_with_fatal', lambda control, error, *, interpret:
                        control.at[7, 0].set(error[0, 0]))
    monkeypatch.setattr(module, 'capture_service_threshold', lambda slots, *, interpret:
                        jnp.zeros((1,), jnp.uint32))
    monkeypatch.setattr(module, 'make_round_reservation_call', reserve_factory)
    monkeypatch.setattr(module, 'make_s4_service_call', service_factory)
    monkeypatch.setattr(module, 'make_s5_request_call', lambda *args, **kwargs: lambda value: value)
    monkeypatch.setattr(module, 'make_ring_stream3_collect_call', collect_factory)

    state, _, _, _, beam, force, neutral = empty_round_inputs(1, beam_size=2)
    state = jax.tree.map(lambda value: jnp.asarray(value[0]), state)
    before = np.asarray(state.hist_active).copy()
    round_ = module.make_ring_stream_round_call(SimpleNamespace(size=2),
        parent_batch=1, move_count=1, slot_count=1, padded_slot_capacity=128,
        bins=259, period=1, clean_ready_threshold=128, dirty_trigger=64,
        recv_slot_capacity=1, experimental_split_peer_transport=True,
        experimental_overlap_local_transport=True, experimental_s4_during_peer_dma=True)

    failed, error, _, pending_work = round_(state, jnp.zeros((1, 8, 128), jnp.uint32),
        jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(1),
        jnp.zeros((1, 128), jnp.uint32), jnp.asarray(beam[0]), jnp.asarray(force[0]),
        jnp.asarray(neutral[0]), work_fn=lambda value: value + 1,
        work_value=jnp.uint32(10))

    assert int(error[0, 0]) == 1
    np.testing.assert_array_equal(failed.hist_active, before)
    assert int(pending_work) == 10


def test_two_rank_ring_round_reserves_complete_packet_and_pressure_union():
    from tpu_beam_search.beam_ring_round import make_ring_stream_round_call

    devices = jax.devices('cpu')
    if len(devices) < 2:
        pytest.skip('set JAX_NUM_CPU_DEVICES=2 for the distributed Mosaic interpreter')
    mesh = jax.sharding.Mesh(np.asarray(devices[:2]), ('core',))
    part = jax.sharding.PartitionSpec('core')
    state_spec = StreamRoundState(*(part,) * len(StreamRoundState._fields))
    round_ = make_ring_stream_round_call(mesh, parent_batch=128, move_count=1,
        slot_count=2, padded_slot_capacity=128, recv_slot_capacity=256,
        bins=259, period=2, clean_ready_threshold=512, dirty_trigger=512,
        interpret=pltpu.InterpretParams(detect_races=True))

    def local(*args):
        result = round_(*jax.tree.map(lambda x: x[0], args))
        return jax.tree.map(lambda x: x[None], result)

    call = jax.jit(jax.shard_map(local, mesh=mesh,
        in_specs=(state_spec, *(part,) * 6), out_specs=(state_spec, part, part),
        check_vma=False))
    state, _, _, _, beam, force, _ = empty_round_inputs(2, beam_size=2)
    bank = np.zeros((2, 1, 8, 512), np.uint32)
    bank[:, :, 6] = 0xffffffff
    state = state._replace(a=bank.copy(), b=bank.copy())
    words = np.zeros((2, 2, 8, 128), np.uint32)
    words[:, :, 6] = 0xffffffff
    keys = list(islice((k for k in range(100, 4096)
                if hash_distribution(k, 0, 0x243f6a8885a308d3) % 2 == 1), 160))
    words[0, 0, 0] = keys[:128]
    words[0, 1, 0, :32] = keys[128:]
    words[0, :, 6] = 4
    words[0, 1, 0, 0] = words[0, 0, 0, 5]
    words[0, 1, 6, 0] = 2
    words[0, :, 7] = 17
    counts = np.zeros((2, 1, 128), np.uint32)
    counts[0, 0, :2] = [128, 23]
    errors = np.zeros_like(counts)
    neutral = np.zeros((2, 8, 256), np.uint32)
    neutral[:, 6] = 0xffffffff

    def run(current=state, slot_counts=counts, slot_errors=errors):
        return jax.device_get(call(current, words, slot_counts, slot_errors, beam, force, neutral))

    result, error, jobs = run()
    assert not error.any() and not jobs.any()
    assert result.controls[0, 0, 2, 0] == 0
    assert result.controls[1, 0, 2, 0] == 150
    assert len(np.unique(result.a[1, 0, 0, :150])) == 150
    assert result.a[1, 0, 6, :150].min() == 2

    malformed = counts.copy()
    malformed[0, 0, 1] = np.uint32(0xffffffff)
    rejected, error, jobs = run(slot_counts=malformed)
    np.testing.assert_array_equal(error[:, 0, 0], [1, 1])
    np.testing.assert_array_equal(rejected.a, state.a)
    np.testing.assert_array_equal(rejected.b, state.b)
    assert not jobs.any()

    # Each bank has only 511 free rows; a full B+R=512 reserve does not fit.
    # The same hash in both banks is one logical state. K=2 has no cutoff.
    pressure = jax.tree.map(np.copy, state)
    for bank_id, bank in enumerate((pressure.a, pressure.b)):
        bank[1, 0, 0, 0] = 3
        bank[1, 0, 6, 0] = 1 + 8 * bank_id
        pressure.controls[1, 0, bank_id, 0] = 1
    blocked, error, jobs = run(current=pressure)
    np.testing.assert_array_equal(error[:, 0, 0], [1, 1])
    np.testing.assert_array_equal(blocked.controls[1, 0, :4, 0], [1, 1, 0, 0])
    assert int(blocked.a[1, 0, 0, 0]) == 3 and int(blocked.b[1, 0, 0, 0]) == 3
    selected = int(blocked.threshold_active[1, 0, 0] & 1)
    cutoff = blocked.threshold_a if selected == 0 else blocked.threshold_b
    assert int(cutoff[1, 1, 0]) == 0  # fewer than K distinct states: unset cutoff
    assert not jobs.any()
