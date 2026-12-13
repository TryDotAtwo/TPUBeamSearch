"""The optional live loop preserves ring order without visiting padded tails."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from types import SimpleNamespace

from tpu_beam_search import beam_fixed_score_depth as depth


@pytest.mark.parametrize('live,stop', [(0, 8), (1, 8), (3, 8), (8, 8), (12, 8), (6, 2)])
def test_bounded_schedule_runs_the_same_live_order_and_preserves_stopped_state(live, stop):
    def run(bound, stop_at):
        def ring(values, index):
            trace, count = values
            active = (index < bound) & (index < stop_at)
            trace = trace.at[index].set(index + 1)
            return (trace, count + active.astype(jnp.uint32)), None

        initial = (jnp.zeros(8, jnp.uint32), jnp.uint32(0))
        return depth._run_ring_schedule(initial, ring, num_rings=8, live_rings=bound)

    trace, count = jax.jit(run)(jnp.uint32(live), jnp.uint32(stop))
    expected = np.zeros(8, np.uint32)
    visited = min(live, 8)
    n = min(visited, stop)
    expected[:visited] = np.arange(1, visited + 1, dtype=np.uint32)
    np.testing.assert_array_equal(trace, expected)
    assert int(count) == n


@pytest.mark.parametrize('live,slots', [(False, None), (True, None), (False, 2)])
def test_bounded_loop_requires_a_common_live_bound_and_a_ring(live, slots):
    with pytest.raises(ValueError, match='bounded live loop requires'):
        depth.make_fixed_score_depth_call(SimpleNamespace(size=4), state_len=120, move_count=2,
            parent_batch=1, bins=8, period=1, clean_ready_threshold=120, dirty_trigger=1,
            experimental_live_schedule=live, experimental_ring_slots=slots,
            experimental_bounded_live_loop=True)
