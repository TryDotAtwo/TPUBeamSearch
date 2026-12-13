"""Bounded A/B appends must preserve untouched records and atomic refusal."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.mark.parametrize('case', ['cross_tile', 'only_second_shard', 'empty', 'overflow',
                                 'cross_source_tile', 'multi_tile'])
def test_resident_scatter_matches_functional_collector(case):
    from tpu_beam_search.beam_collector import pallas_collector_scatter
    from tpu_beam_search.beam_collector_resident import pallas_collector_scatter_resident

    a = np.arange(2 * 8 * 256, dtype=np.uint32).reshape(2, 8, 256) + 100
    b = a + np.uint32(100000)
    original = (a.copy(), b.copy())
    group_width = 256 if case in ('cross_source_tile', 'multi_tile') else 128
    grouped = np.arange(8 * group_width, dtype=np.uint32).reshape(8, group_width) + 900000
    controls = np.zeros((2, 8, 128), np.uint32)
    controls[0, 2, 0] = 127  # first write straddles A's 128-element boundary
    controls[1, 1, 0] = 125
    controls[1, 4, 0] = 1  # A is busy, write only to B
    controls[1, 6, 0] = 1
    counts = np.zeros((1, 128), np.uint32)
    counts[0, :2] = [2, 4]
    if case == 'only_second_shard':
        counts[0, 0] = 0
    elif case == 'empty':
        counts[0, :2] = 0
    elif case == 'overflow':
        controls[0, 0, 0] = 256
        controls[0, 1, 0] = 256
        controls[0, 2, 0] = 0
    elif case == 'cross_source_tile':
        counts[0, :2] = [120, 16]
    elif case == 'multi_tile':
        controls[0, 2, 0] = 30
        counts[0, :2] = [200, 0]
    offsets = np.zeros((1, 128), np.uint32)
    offsets[0, 1] = counts[0, 0]
    offsets[0, 2] = counts[0, 0] + counts[0, 1]
    args = tuple(map(jnp.asarray, (a, b, grouped, controls, counts, offsets)))
    baseline = jax.jit(lambda *values: pallas_collector_scatter(*values, interpret=True))(*args)
    actual = jax.jit(lambda *values: pallas_collector_scatter_resident(*values, interpret=True))(*args)
    for expected, value in zip(baseline, actual, strict=True):
        np.testing.assert_array_equal(value, expected)
    # Functional callers retain their original inputs even when aliases are used.
    np.testing.assert_array_equal(args[0], original[0])
    np.testing.assert_array_equal(args[1], original[1])
    if case == 'overflow':
        assert int(actual[3][0, 0]) == 1
        np.testing.assert_array_equal(actual[0], original[0])
        np.testing.assert_array_equal(actual[1], original[1])


def test_resident_scatter_abstractly_lowers_for_v5e():
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from tpu_beam_search.beam_collector_resident import pallas_collector_scatter_resident

    mesh = AbstractMesh((1,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    sharding = NamedSharding(mesh, PartitionSpec())
    shapes = ((2, 8, 256), (2, 8, 256), (8, 256), (2, 8, 128), (1, 128), (1, 128))
    arguments = tuple(jax.ShapeDtypeStruct(shape, jnp.uint32, sharding=sharding) for shape in shapes)
    with jax.sharding.use_abstract_mesh(mesh):
        lowered = jax.jit(pallas_collector_scatter_resident).trace(*arguments).lower(
            lowering_platforms=('tpu',)).as_text()
    assert 'tpu_custom_call' in lowered and 'beam_collector_resident_append' in lowered
