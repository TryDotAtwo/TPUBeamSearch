import jax
import jax.numpy as jnp
import numpy as np

from tpu_beam_search.beam_runner import StreamRoundState
from tpu_beam_search.beam_stream3_preflight import _drain_pair_buffers


def _empty_state(shards):
    histogram = jnp.zeros((2 * shards, 128), jnp.uint32)
    return StreamRoundState(
        jnp.zeros((shards, 8, 128), jnp.uint32),
        jnp.zeros((shards, 8, 128), jnp.uint32),
        jnp.zeros((shards, 8, 128), jnp.uint32),
        histogram,
        histogram,
        jnp.zeros((1, 128), jnp.uint32),
        jnp.zeros((4, 128), jnp.uint32),
        jnp.zeros((2, 128), jnp.uint32),
        jnp.zeros((2, 128), jnp.uint32),
        jnp.zeros((1, 128), jnp.uint32),
    )


def test_pressure_drain_uses_one_scan_body_for_all_shards():
    state = _empty_state(shards=2)
    threshold = jnp.asarray([0xffffffff], jnp.uint32)

    traced = jax.make_jaxpr(
        lambda streams: _drain_pair_buffers(
            streams,
            threshold,
            bins=128,
            clean_ready_threshold=1,
            dirty_trigger=1,
            mode='dirty',
            interpret=False,
        )[0]
    )(state)

    assert any(equation.primitive.name == 'scan'
               for equation in traced.jaxpr.eqns)


def test_dirty_drain_batches_both_banks_without_changing_epoch_order(monkeypatch):
    from jax.experimental.pallas import tpu as pltpu
    from tpu_beam_search import beam_stream3_preflight as preflight

    shards, capacity, bins = 5, 512, 16
    rng = np.random.default_rng(8279)
    banks = np.zeros((2, shards, 8, capacity), np.uint32)
    banks[:, :, 6, :] = 0xffffffff
    controls = np.zeros((shards, 8, 128), np.uint32)
    controls[:, :, 3] = 0xf5a5
    controls[:, 6, 0] = 1
    for shard in range(shards):
        for slot in range(2 if shard < 4 else 1):
            clean, dirty = 128, 3
            live = clean + dirty
            rows = rng.integers(0, 2**32, (8, live), np.uint32)
            rows[:4] = 0
            rows[0, :clean] = np.arange(clean) * 2 + 1
            rows[0, clean:] = [255, 1, 350]  # Two duplicates, with distinct provenance.
            rows[6] %= bins
            rows[6, clean - 1:clean + 1] = [8, 1]
            banks[slot, shard, :, :live] = rows
            controls[shard, slot, 0] = clean
            controls[shard, slot + 2, 0] = dirty
    versions = np.zeros((1, 128), np.uint32)
    versions[0, :2 * shards] = np.arange(2 * shards) % 2
    hist_a, hist_b = rng.integers(0, 2**32, (2, 2 * shards, capacity + 128), np.uint32)
    a, b, controls, hist_a, hist_b, active = map(jnp.asarray, (*banks, controls, hist_a, hist_b, versions))
    state = _empty_state(shards)._replace(a=a,b=b,controls=controls,
        hist_a=hist_a,hist_b=hist_b,hist_active=active)
    threshold = jnp.asarray([8], jnp.uint32)
    options = dict(bins=bins,clean_ready_threshold=capacity,dirty_trigger=1,mode='dirty',
                   compact_histograms=True,canonical_bank_tail=True,
                   interpret=pltpu.InterpretParams(detect_races=True))
    prepare = preflight._prepare_s4_batch_updates
    batch_slots = []

    def observe(controls, versions, epoch, group, slots, *args, **kwargs):
        jax.debug.callback(lambda slot: batch_slots.append(int(slot)), slots[0], ordered=True)
        return prepare(controls, versions, epoch, group, slots, *args, **kwargs)

    monkeypatch.setattr(preflight, '_prepare_s4_batch_updates', observe)
    run = jax.jit(lambda value: _drain_pair_buffers(value,threshold,**options))

    for completed, expected_slots in ((60, [0, 1]), (0xffffffff - 7, [])):
        batch_slots.clear()
        start = state._replace(epoch=state.epoch.at[0,0].set(completed))
        actual, error = run(start)
        expected = []
        serial_errors = []
        epoch = start.epoch
        # At most three shards force the serial path. Keep the same shard
        # order and pass the completed-job counter through both groups.
        for first, last in ((0,3),(3,5)):
            pair_slice, hist_slice = slice(first,last), slice(2 * first,2 * last)
            version = jnp.pad(active[:,hist_slice],((0,0),(0,128 - 2 * (last - first))))
            serial = start._replace(a=a[pair_slice],b=b[pair_slice],controls=controls[pair_slice],
                hist_a=hist_a[hist_slice],hist_b=hist_b[hist_slice],hist_active=version,epoch=epoch)
            drained, local_error = run(serial)
            expected.append(drained)
            serial_errors.append(local_error)
            epoch = drained.epoch
        for field in ('a','b','controls','hist_a','hist_b'):
            np.testing.assert_array_equal(getattr(actual,field),jnp.concatenate(
                [getattr(group,field) for group in expected]))
        expected_versions = jnp.concatenate((expected[0].hist_active[:,:6],
                                             expected[1].hist_active[:,:4],active[:,10:]),axis=1)
        np.testing.assert_array_equal(actual.hist_active,expected_versions)
        np.testing.assert_array_equal(actual.epoch,epoch)
        np.testing.assert_array_equal(error,jnp.maximum(*serial_errors))
        if expected_slots:
            assert int(actual.epoch[0,0]) == 69
            np.testing.assert_array_equal(actual.controls[:,6,0],[0,0,0,0,1])
        else:
            assert int(actual.epoch[0,0]) == 0xffffffff
            np.testing.assert_array_equal(actual.controls[:,7,0],[0,0,0,1,1])
            assert not int(actual.controls[3,2,0]) and int(actual.controls[3,3,0]) == 3
        jax.effects_barrier()
        assert batch_slots == expected_slots
