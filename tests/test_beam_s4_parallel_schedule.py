"""Simulate rank agreement and independent S4 completion with four ranks."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def install_model(monkeypatch):
    import tpu_beam_search.beam_s4_parallel_experimental as module

    def agree(_mesh, **_options):
        return lambda error: jax.lax.pmax(error, 'core')

    def fatal(controls, **_options):
        value = jnp.max(jnp.stack([control[7, 0] for control in controls]))
        return jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(value)

    def with_fatal(control, error, **_options):
        return control.at[7, 0].max(error[0, 0])

    def claim(control, **_options):
        enabled = ((control[2, 0] != 0) & (control[7, 0] == 0)).astype(jnp.uint32)
        return control, jnp.zeros((2, 128), jnp.uint32).at[0, 0].set(enabled)

    def pair_service(a, b, control, ha, hb, active, epoch, _threshold, **_options):
        job = claim(control)[1]
        enabled = job[0, 0]
        overflow = (enabled != 0) & (epoch[0, 0] == jnp.uint32(0xffffffff))
        enabled = jnp.where(overflow, jnp.uint32(0), enabled)
        control = control.at[7, 0].max(overflow.astype(jnp.uint32))
        control = control.at[2, 0].set(jnp.where(enabled != 0, 0, control[2, 0]))
        a = a.at[0, 0].add(enabled)
        # A marker simulates an unexpected post-commit inconsistency on one rank.
        corrupt = control[0, 1] != 0
        actual_increment = enabled + (corrupt & (enabled != 0)).astype(jnp.uint32)
        return a, b, control, ha, hb, active, epoch.at[0, 0].add(actual_increment), job.at[0, 0].set(enabled)

    def make_serial(mesh, **options):
        def serial(pairs, epoch, _slots):
            error = fatal(tuple(pair[2] for pair in pairs))
            updated, jobs = [], []
            for pair in pairs:
                pair = (*pair[:2], with_fatal(pair[2], error), *pair[3:])
                result = pair_service(*pair, epoch, None)
                updated.append(result[:6])
                epoch = result[6]
                jobs.append(result[7])
                error = fatal((result[2],))
            common = agree(mesh)(error)
            result = tuple((*p[:2], with_fatal(p[2], common), *p[3:]) for p in updated)
            return result, epoch, common, tuple(jobs)
        return serial

    for name, value in (('make_s5_request_call', agree), ('_fatal', fatal),
                        ('_with_fatal', with_fatal), ('pallas_claim_ready', claim),
                        ('pallas_service_s4_pair', pair_service), ('make_s4_service_call', make_serial),
                        ('capture_service_threshold', lambda _slots, **_kw: jnp.zeros((1,), jnp.uint32))):
        monkeypatch.setattr(module, name, value)
    return module, make_serial


def batch(case):
    ranks, shards = 4, 3
    controls = np.zeros((ranks, shards, 8, 128), np.uint32)
    controls[:, :, 2, 0] = 1
    controls[2, :, 2, 0] = 0  # empty rank still takes all agreement calls
    epoch = np.zeros((ranks, 4, 128), np.uint32)
    if case == 'fatal':
        controls[1, 1, 7, 0] = 1
    elif case == 'counter_overflow':
        epoch[1, 0, 0] = np.uint32(0xfffffffe)
    elif case == 'bad_completion':
        controls[1, 1, 0, 1] = 1
    pairs = []
    for shard in range(shards):
        a = jnp.zeros((ranks, 8, 128), jnp.uint32)
        b = jnp.zeros_like(a)
        hist = (jnp.zeros((ranks, 1, 128), jnp.uint32),) * 2
        active = jnp.zeros((ranks, 1, 128), jnp.uint32)
        pairs.append((a, b, jnp.asarray(controls[:, shard]), hist, hist, active))
    slots = (jnp.zeros((ranks, 2, 128), jnp.uint32),) * 2 + (jnp.zeros((ranks, 1, 128), jnp.uint32),)
    return tuple(pairs), jnp.asarray(epoch), slots


@pytest.mark.parametrize('case', ['ready', 'fatal', 'counter_overflow'])
def test_four_ranks_match_serial_on_normal_and_global_fallback(monkeypatch, case):
    module, make_serial = install_model(monkeypatch)
    mesh = SimpleNamespace(size=4)
    options = dict(bins=8, clean_ready_threshold=120, dirty_trigger=1)
    expected = jax.vmap(make_serial(mesh, **options), axis_name='core')(*batch(case))
    actual = jax.vmap(module.make_parallel_s4_service_call(mesh, **options), axis_name='core')(*batch(case))
    for left, right in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_array_equal(left, right)


def test_four_ranks_turn_unexpected_completion_into_common_error(monkeypatch):
    module, _ = install_model(monkeypatch)
    fn = module.make_parallel_s4_service_call(SimpleNamespace(size=4), bins=8,
                                              clean_ready_threshold=120, dirty_trigger=1)
    pairs, _epoch, error, _jobs = jax.vmap(fn, axis_name='core')(*batch('bad_completion'))
    np.testing.assert_array_equal(error[:, 0, 0], np.ones(4, np.uint32))
    for pair in pairs:
        np.testing.assert_array_equal(pair[2][:, 7, 0], np.ones(4, np.uint32))
