"""Check local logical parent bounds and collective rejection on four v5e."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

from tpu_beam_search.beam_final_delivery import pallas_final_delivery_plan
from tpu_beam_search.beam_final_delivery_exchange import pallas_prepare_delivery_exchange
from tpu_beam_search.beam_final_materialization_epochs import make_final_materialization_epochs
from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
from tpu_beam_search.beam_final_materialize import pallas_materialize_final


def main():
    root = Path(__file__).resolve().parents[1]
    output = Path(sys.argv[1])
    devices = jax.local_devices(backend='tpu')
    assert jax.process_count() == 1 and len(devices) == 4
    assert {d.id for d in devices} == {0, 1, 2, 3}
    assert all(d.device_kind.lower() in {'tpu v5 lite', 'tpu v5e'} for d in devices)
    mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
    part = jax.sharding.PartitionSpec('core')
    sharding = jax.sharding.NamedSharding(mesh, part)

    parents = np.zeros((4, 2, 128), np.uint8)
    for rank in range(4):
        parents[rank, 0, :120] = 10 + rank
        parents[rank, 1, :120] = 20 + rank
    generators = np.broadcast_to(np.arange(128, dtype=np.int32), (4, 1, 128)).copy()
    requests = np.zeros((4, 4, 128), np.uint32)
    requests[:, 0, 1] = 1
    requests[:, 2, 1] = 1
    request_counts = np.asarray([[2], [2], [1], [0]], np.uint32)
    parent_counts = np.asarray([[2], [1], [0], [3]], np.uint32)

    def local_component(p, g, r, n, pc):
        wire, error = pallas_materialize_final(p[0], g[0], r[0], n[0],
            jnp.array([2], jnp.uint32), state_len=120, parent_count=pc[0])
        return wire[None], error[None]
    component = jax.jit(jax.shard_map(local_component, mesh=mesh,
        in_specs=(part,) * 5, out_specs=(part,) * 2, check_vma=False))
    inputs = jax.device_put((parents, generators, requests, request_counts, parent_counts), sharding)
    wire, error = jax.device_get(jax.block_until_ready(component(*inputs)))
    np.testing.assert_array_equal(error[:, 0, 0], [0, 1, 1, 1])
    np.testing.assert_array_equal(error[:, 1, 0], [0xffffffff, 1, 0, 0])
    np.testing.assert_array_equal(wire[0, :2, :120], parents[0, :, :120])
    np.testing.assert_array_equal(wire[1:], 0)

    packed = np.zeros((4, 11, 128), np.uint32)
    for rank in range(4):
        packed[rank, 4, 0] = 1
        packed[rank, 7, 0] = rank << 16
        packed[rank, 8, 0] = rank
        packed[rank, 10, 0] = 1
    epochs = make_final_materialization_epochs(mesh, state_len=120, move_count=1,
        request_capacity=128, history_capacity=128)

    def local_epoch(p, g, data, pc):
        zero = jnp.zeros((1, 128), jnp.uint32)
        state = FinalMaterializationState(jnp.zeros((128, 128), jnp.uint8),
            jnp.zeros((1, 5, 128), jnp.uint32), zero, jnp.zeros((2, 128), jnp.uint32),
            zero, jnp.zeros((2, 128), jnp.uint32), zero)
        keep = jnp.zeros((2, 128), jnp.uint32).at[0, 0].set(4)
        plan = pallas_final_delivery_plan(data[0], keep, zero, world_size=4)
        prepared = pallas_prepare_delivery_exchange(plan, world_size=4)
        result = epochs(state, p[0], g[0], prepared, plan.target_counts[0, :4],
                        jnp.array([1], jnp.uint32), parent_count=pc[0])
        return jax.tree.map(lambda x: x[None], result)
    final_specs = FinalMaterializationState(*(part,) * len(FinalMaterializationState._fields))
    full_epoch = jax.jit(jax.shard_map(local_epoch, mesh=mesh,
        in_specs=(part,) * 4, out_specs=(final_specs, part, part), check_vma=False))
    placed = jax.device_put((parents, generators, packed), sharding)
    results = []
    for label, counts in (('valid', [2, 2, 2, 2]), ('rank2_invalid', [2, 2, 1, 2])):
        distributed = jax.device_put(np.asarray(counts, np.uint32)[:, None], sharding)
        state, response_error, history_error = jax.device_get(jax.block_until_ready(
            full_epoch(*placed, distributed)))
        common = state.error[:, 0, 0].astype(int).tolist()
        if label == 'valid':
            assert common == [0, 0, 0, 0]
            assert not np.any(response_error) and not np.any(history_error)
            for rank in range(4):
                np.testing.assert_array_equal(state.frontier[rank, 0, :120], parents[rank, 1, :120])
                np.testing.assert_array_equal(state.history[rank, 0, :, 0], [1, 0, rank << 16, 0, 1])
        else:
            assert common == [1, 1, 1, 1]
            assert not np.any(state.frontier)
        results.append({'case': label, 'parent_counts': counts, 'common_error': common})

    report = {'status': 'passed', 'component_error_counts': error[:, 0, 0].astype(int).tolist(),
        'component_first_error': error[:, 1, 0].astype(int).tolist(), 'epochs': results,
        'runtime': {'backend': 'tpu', 'jax': jax.__version__, 'jaxlib': version('jaxlib'),
            'libtpu': version('libtpu'),
            'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]},
        'source_sha256': {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest()
            for p in sorted((root / 'src').rglob('*.py')) + [Path(__file__).resolve()]},
        'scope': 'local parent DMA guard and paired final materialization epochs, not full CUDA parity'}
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
