from types import SimpleNamespace
import jax
import jax.numpy as jnp
import pytest
from jax.experimental.pallas import tpu as pltpu


@pytest.mark.parametrize('cpu_replay', [False, True])
def test_probe_preparation_and_epoch_have_eight_rank_local_abi(cpu_replay):
    from benchmarks.beam_response_epoch_probe import local_calls
    epoch_mode = pltpu.InterpretParams(random_seed=42) if cpu_replay else False
    prepare,epoch=local_calls(SimpleNamespace(size=8),prepare_interpret=cpu_replay,
                              epoch_interpret=epoch_mode)
    shaped=lambda shape:jax.ShapeDtypeStruct(shape,jnp.uint32)
    prep=jax.make_jaxpr(prepare)(jax.ShapeDtypeStruct((1,2048,128),jnp.uint8),
        shaped((1,4,2048)),shaped((1,2,128)),shaped((1,2,128)))
    assert [a.shape for a in prep.out_avals]==[(1,35,2048),(1,3,128),(1,1,128)]
    traced=jax.make_jaxpr(epoch,axis_env=[('core',8)])(
        *prep.out_avals,shaped((1,)))
    assert [a.shape for a in traced.out_avals]==[(1,1024,128),(1,2,128)]
    for trace, mode in ((prep, cpu_replay), (traced, epoch_mode)):
        assert {e.params['interpret'] for e in trace.jaxpr.eqns
                if e.primitive.name == 'pallas_call'} == {mode}


def test_cpu_replay_selects_archived_cases_and_rejects_unknown_names():
    from benchmarks.beam_response_epoch_cpu_replay import selected_fixtures
    assert tuple(selected_fixtures(['self', 'cycle'])) == ('self', 'cycle')
    with pytest.raises(ValueError, match='unknown'):
        selected_fixtures(['typo'])
