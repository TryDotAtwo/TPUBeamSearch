import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu


@pytest.mark.parametrize('enable_x64',[False,True])
def test_production_exchange_preserves_snapshot_and_count_abi(enable_x64):
    assert importlib.util.find_spec('tpu_beam_search.beam_remote_exchange') is not None
    from tpu_beam_search.beam_remote_exchange import make_variable_exchange_call
    call = make_variable_exchange_call(SimpleNamespace(size=8),capacity=128)
    shapes = ((7,128),(7,8,128),(7,128),(8,128))
    with jax.enable_x64(enable_x64):
        traced = jax.make_jaxpr(call,axis_env=[('core',8)])(
            *(jax.ShapeDtypeStruct(s,jnp.uint32) for s in shapes))
    assert tuple(x.shape for x in traced.out_avals) == ((9,8,128),(7,128))


def test_eight_rank_two_slot_exchange_preserves_every_archived_probe_snapshot():
    from benchmarks.beam_rdma_ring_probe import build_variable_exchange_inputs, evaluate_variable_exchange
    from tpu_beam_search.beam_remote_exchange import make_variable_exchange_call
    devices = jax.devices('cpu')
    if len(devices) < 8:
        pytest.skip('set JAX_NUM_CPU_DEVICES=8 for the distributed Mosaic interpreter')
    mesh = jax.sharding.Mesh(np.asarray(devices[:8]), ('core',))
    part = jax.sharding.PartitionSpec('core')
    exchange = make_variable_exchange_call(mesh, interpret=pltpu.InterpretParams(detect_races=True))

    def local(counts, payload, neutral):
        snapshots, received = exchange(counts[0], payload[0], counts[0], neutral[0])
        return snapshots[None], received[None]

    call = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(part,) * 3,
                                 out_specs=(part, part), check_vma=False))
    payload, counts, neutral = build_variable_exchange_inputs(8, 128)
    snapshots, received = jax.device_get(call(counts, payload, np.broadcast_to(neutral, (8, 8, 128))))
    result = evaluate_variable_exchange(snapshots[:, 2:], received[:, :, 0], payload, counts[:, :, 0])
    assert result['exact'], result
    assert not received[:, :, 1:].any()
    archive = (Path(__file__).resolve().parents[1] / 'test_results/beam_rdma_ring_v5'
               / 'beam_rdma_ring/variable_count_stream3/beam_rdma_ring_probe.json')
    recorded = json.loads(archive.read_text(encoding='utf-8'))
    for name in ('output_sha256', 'count_sha256'):
        assert result[name] == recorded[name]
