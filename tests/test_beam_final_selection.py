from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_beam_final_resident import resident
from tpu_beam_search.beam_final_selection import make_final_selection_call


_select = jax.jit(make_final_selection_call(SimpleNamespace(size=1),
                                            interpret=True, return_threshold=True))


@pytest.mark.parametrize('k,cutoff,expected,phase_counts', [
    (0, 0, [], [0, 0]), (1, 2, [20], [0, 1]), (2, 5, [20, 30], [1, 2]),
    (3, 5, [20, 30, 40], [1, 2]), (4, 0xffffffff, [20, 30, 40], [3, 0])])
def test_selection_uses_fresh_cutoff_and_caps_only_the_equal_phase(k,cutoff,expected,phase_counts):
    a,b,controls,prior = resident()
    b = b.at[0,6,0].set(2)
    beam = jnp.zeros((2,128),jnp.uint32).at[0,0].set(k)
    packed,keep,error,counts,threshold = _select(
        a,b,controls,jnp.array([1],jnp.uint32),beam,prior)
    n = len(expected)
    assert int(error[0,0]) == 0 and int(threshold[0]) == cutoff
    np.testing.assert_array_equal(np.asarray(packed)[4,:n],expected)
    np.testing.assert_array_equal(np.asarray(packed)[8,:n],np.arange(n))
    np.testing.assert_array_equal(np.asarray(packed)[10,:n],np.ones(n))
    assert not np.asarray(packed)[:,n:].any()
    np.testing.assert_array_equal(np.asarray(counts)[:,0],phase_counts)
    np.testing.assert_array_equal(np.asarray(keep)[:,0],[n,0])


@pytest.mark.parametrize('fault',['dirty','too_many_less'])
def test_failed_frozen_or_corrupt_score_prefixes_cannot_select(fault):
    a,b,controls,prior = resident()
    if fault == 'dirty':
        controls = controls.at[1,2,0].set(1)
    else:
        # CUDA omits out-of-range scores from the histogram. Here the
        # underfull cutoff exposes L=3>K=2, which the cap must reject.
        a = a.at[1,6,0].set(307201)
        b = b.at[1,6,0].set(307202)
    beam = jnp.zeros((2,128),jnp.uint32).at[0,0].set(2)
    packed,_,error,_,_ = _select(a,b,controls,jnp.array([0],jnp.uint32),beam,prior)
    assert int(error[0,0]) == 1
    assert not np.asarray(packed).any()


def test_eight_rank_final_selection_traces_dynamic_rank_prefix_consumption():
    a,b,controls,prior = resident()
    fn = make_final_selection_call(SimpleNamespace(size=8))
    trace = jax.make_jaxpr(fn,axis_env=[('core',8)])(
        a,b,controls,jnp.array([5],jnp.uint32),jnp.zeros((2,128),jnp.uint32),prior)
    assert tuple(x.shape for x in trace.out_avals) == ((11,1024),(2,128),(1,128),(2,128))
