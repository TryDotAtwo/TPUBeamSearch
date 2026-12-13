import jax
import jax.numpy as jnp
from types import SimpleNamespace
from tpu_beam_search import beam_remote_exchange as module


def test_exchange_collector_connects_snapshot_abi_to_resident_shapes():
    assert hasattr(module,'make_exchange_collect_call')
    fn = module.make_exchange_collect_call(SimpleNamespace(size=8),capacity=128)
    shapes = ((3,8,512),(3,8,512),(3,8,128),(7,8,128),(7,128),(8,128))
    traced = jax.make_jaxpr(fn,axis_env=[('core',8)])(
        *(jax.ShapeDtypeStruct(s,jnp.uint32) for s in shapes))
    assert tuple(x.shape for x in traced.out_avals) == (
        (3,8,512),(3,8,512),(3,8,128),(1,128))


def test_exchange_collects_all_remote_peers_as_one_group_call():
    fn = module.make_exchange_collect_segments_call(
        SimpleNamespace(size=8),capacity=128)
    shapes = ((3,8,512),(3,8,512),(3,8,128),
              (7,8,128),(7,128),(8,128))
    traced = jax.make_jaxpr(fn,axis_env=[('core',8)])(
        *(jax.ShapeDtypeStruct(s,jnp.uint32) for s in shapes))
    assert tuple(x.shape for x in traced.out_avals) == (
        (3,8,512),(3,8,512),(3,8,128),(1,128))


def test_received_group_enforces_one_aggregate_receive_capacity():
    from tpu_beam_search.beam_collector import pallas_collect_segments
    segments = jnp.zeros((2,8,128),jnp.uint32).at[:,6,:].set(jnp.uint32(0xffffffff))
    counts = jnp.zeros((2,128),jnp.uint32).at[:,0].set(jnp.uint32(64))
    a = jnp.zeros((1,8,256),jnp.uint32)
    b = jnp.zeros_like(a)
    controls = jnp.zeros((1,8,128),jnp.uint32)
    _,_,next_controls,error = pallas_collect_segments(
        a,b,segments,counts,controls,max_total_count=127,interpret=True)
    assert int(next_controls[0,7,0]) == 1
    assert int(error[0,0]) == 1
