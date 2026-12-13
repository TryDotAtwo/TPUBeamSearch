"""The ring may reuse histogram rows only when no commit occurred."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest


def _fixture():
    width = 384
    ha = jnp.arange(4 * width, dtype=jnp.uint32).reshape(4, width)
    hb = ha + jnp.uint32(10_000)
    active = jnp.full((1, 128), 99, jnp.uint32).at[0, :4].set(
        jnp.array([0, 1, 1, 0], jnp.uint32))
    pairs = []
    for shard in range(2):
        physical = 2 * shard
        version = jnp.zeros((1, 128), jnp.uint32).at[0, :2].set(
            active[0, physical:physical + 2])
        bank = jnp.zeros((8, 128), jnp.uint32)
        pairs.append((bank, bank, bank,
                      (ha[physical:physical + 1], ha[physical + 1:physical + 2]),
                      (hb[physical:physical + 1], hb[physical + 1:physical + 2]), version))
    epoch = jnp.zeros((4, 128), jnp.uint32).at[0, 0].set(7).at[1, 0].set(9)
    return tuple(pairs), ha, hb, active, epoch


@pytest.mark.parametrize('case', ['unchanged', 'one_commit', 'pressure_two_toggles',
                                  'periodic_update', 'counter_boundary'])
def test_committed_histograms_preserve_rows_versions_and_skip_only_safe_copies(monkeypatch, case):
    import tpu_beam_search.beam_s4_s5_service as service

    pairs, old_a, old_b, old_active, old_epoch = _fixture()
    next_epoch = old_epoch
    changed_rows = case in {'one_commit', 'pressure_two_toggles', 'counter_boundary'}
    if changed_rows:
        altered = list(pairs[0])
        altered[3] = (altered[3][0].at[0, 17].set(123456), altered[3][1])
        altered[4] = (altered[4][0].at[0, 33].set(654321), altered[4][1])
        if case != 'pressure_two_toggles':
            altered[5] = altered[5].at[0, 0].set(1)
        pairs = (tuple(altered), pairs[1])
    if case == 'one_commit':
        next_epoch = next_epoch.at[0, 0].add(1)
    elif case in {'pressure_two_toggles', 'periodic_update'}:
        # A pressure sweep can toggle the same version twice, returning it to
        # its original value, and reset the job count while updating the epoch.
        next_epoch = next_epoch.at[1, 0].add(1)
    elif case == 'counter_boundary':
        old_epoch = old_epoch.at[0, 0].set(jnp.uint32(0xfffffffe))
        next_epoch = old_epoch.at[0, 0].set(jnp.uint32(0xffffffff))

    expected_a = np.concatenate([np.asarray(h) for p in pairs for h in p[3]])
    expected_b = np.concatenate([np.asarray(h) for p in pairs for h in p[4]])
    expected_active = np.zeros((1, 128), np.uint32)
    for index, pair in enumerate(pairs):
        expected_active[0, 2 * index:2 * index + 2] = np.asarray(pair[5])[0, :2]
    assert np.any(np.asarray(old_active)[0, 4:])  # inactive lanes must be normalized

    calls = []
    original = service._pack_histogram_rows

    def observed_rows(current, *, interpret):
        jax.debug.callback(lambda _: calls.append('copy'), jnp.uint32(1), ordered=True)
        return original(current, interpret=interpret)

    monkeypatch.setattr(service, '_pack_histogram_rows', observed_rows)
    run = jax.jit(lambda p, a, b, old, new: service._pack_ring_histograms(
        p, a, b, old, new, interpret=True))
    actual = jax.device_get(run(pairs, old_a, old_b, old_epoch, next_epoch))
    jax.effects_barrier()
    for got, want in zip(actual, (expected_a, expected_b, expected_active), strict=True):
        np.testing.assert_array_equal(got, want)
    assert calls == ([] if case == 'unchanged' else ['copy'])
