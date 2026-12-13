from types import SimpleNamespace
import jax
import jax.numpy as jnp
from tpu_beam_search.beam_s5_request import make_s5_request_call


def test_request_max_uses_one_signed_scalar_collective():
    traced = jax.make_jaxpr(make_s5_request_call(SimpleNamespace(size=8)),axis_env=[('core',8)])(
        jax.ShapeDtypeStruct((1,128),jnp.uint32))
    reduction, = (eqn for eqn in traced.jaxpr.eqns if eqn.primitive.name == 'pmax')
    assert reduction.invars[0].aval.dtype == jnp.int32
    assert reduction.invars[0].aval.shape == ()
