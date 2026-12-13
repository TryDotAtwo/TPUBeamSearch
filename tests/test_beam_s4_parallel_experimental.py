"""Independent S4 pairs must retain the serialized service's observable ABI."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from test_beam_s4_service import fixture


def inputs(case):
    first, ha, hb, active, epoch = fixture(0)
    second, ha2, hb2, active2, _ = fixture(1)
    pairs = [(*first, ha, hb, active), (*second, ha2, hb2, active2)]
    if case == 'empty':
        values = list(pairs[1])
        values[2] = jnp.zeros_like(values[2])
        pairs[1] = tuple(values)
    elif case == 'fatal':
        values = list(pairs[1])
        values[2] = values[2].at[7, 0].set(1)
        pairs[1] = tuple(values)
    elif case == 'counter_overflow':
        epoch = epoch.at[0, 0].set(jnp.uint32(0xfffffffe))
    elif case == 'counter_full_empty':
        epoch = epoch.at[0, 0].set(jnp.uint32(0xffffffff))
        pairs = [tuple(jnp.zeros_like(x) if i == 2 else x for i, x in enumerate(pair))
                 for pair in pairs]
    slots = (jnp.zeros((2, 128), jnp.uint32), jnp.zeros((2, 128), jnp.uint32),
             jnp.zeros((1, 128), jnp.uint32))
    return tuple(pairs), epoch, slots


@pytest.mark.parametrize('case', ['ready', 'empty', 'fatal', 'counter_overflow', 'counter_full_empty'])
def test_independent_pairs_match_serial_service_including_fallback(case):
    from tpu_beam_search.beam_s4_parallel_experimental import make_parallel_s4_service_call
    from tpu_beam_search.beam_s4_s5_service import make_s4_service_call

    options = dict(bins=8, clean_ready_threshold=120, dirty_trigger=1, interpret=True)
    serial = make_s4_service_call(SimpleNamespace(size=1), **options)
    independent = make_parallel_s4_service_call(SimpleNamespace(size=1), **options)
    expected = jax.device_get(serial(*inputs(case)))
    actual = jax.device_get(independent(*inputs(case)))
    for index, (left, right) in enumerate(zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True)):
        np.testing.assert_array_equal(left, right, err_msg=f'{case}, leaf {index}')


def test_two_pairs_lower_for_four_abstract_v5e_chips():
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from tpu_beam_search.beam_s4_parallel_experimental import make_parallel_s4_service_call

    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    values = inputs('ready')
    specs = jax.tree.map(lambda _: part, values)
    with jax.sharding.use_abstract_mesh(mesh):
        service = make_parallel_s4_service_call(mesh, bins=8, clean_ready_threshold=120,
                                                dirty_trigger=1)
        def local(*args):
            result = service(*jax.tree.map(lambda value: value[0], args))
            return jax.tree.map(lambda value: value[None], result)
        shapes = jax.tree.map(lambda value: jax.ShapeDtypeStruct((4, *value.shape), value.dtype,
            sharding=NamedSharding(mesh, part)), values)
        output_specs = (specs[0], part, part, (part, part))
        mapped = jax.shard_map(local, mesh=mesh, in_specs=specs, out_specs=output_specs, check_vma=False)
        ir = jax.jit(mapped).trace(*shapes).lower(lowering_platforms=('tpu',)).as_text()
    assert 'beam_claim_s4_ready' in ir and 'beam_s4_records_hist_release' in ir
    assert 'beam_s5_request_exchange' in ir
