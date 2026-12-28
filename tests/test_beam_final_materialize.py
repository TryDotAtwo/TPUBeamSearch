import numpy as np
import jax
import jax.numpy as jnp
import pytest
from jax.experimental.pallas import tpu as pltpu


@pytest.mark.parametrize('route,bound,accepted',[(1,2,True),(1,1,False),(2,2,False),(1<<24,2,False)])
def test_materialize_routed_bounds_gate_whole_wire(route,bound,accepted):
    from tpu_beam_search.beam_final_materialize import pallas_materialize_final
    parents = jnp.full((1,128),7,jnp.uint8)
    generators = jnp.arange(128,dtype=jnp.int32)[None,:]
    requests = np.zeros((4,128),np.uint32)
    requests[2,:2] = 1
    requests[3,1] = route
    wire,errors = pallas_materialize_final(parents,generators,jnp.asarray(requests),
        jnp.array([2],jnp.uint32),jnp.array([99],jnp.uint32),state_len=120,
        return_counts=jnp.array([2,bound],jnp.uint32),
        interpret=pltpu.InterpretParams(detect_races=True))
    want = np.zeros((128,128),np.uint8)
    if accepted:
        want[:2,:120] = 7
        want[:2,120] = 1
    np.testing.assert_array_equal(wire,want)
    assert int(errors[0,0]) == (0 if accepted else 1)
    assert int(errors[1,0]) == (0xffffffff if accepted else 1)


@pytest.mark.parametrize('state_len,width', [(377, 384), (508, 512)])
def test_materialize_gather_bitwidth_and_all_byte_values(state_len, width):
    import jax
    from tpu_beam_search.beam_final_materialize import pallas_materialize_final
    # Include all byte values but distinguish every source from its low byte alias.
    positions = np.arange(width, dtype=np.int32)
    labels = (positions ^ (positions >> 8)).astype(np.uint8)
    parents = np.tile(labels, (7, 1))
    generators = positions[None, :].copy()
    generators[0, :state_len] = positions[:state_len][::-1]
    requests = np.zeros((4,128),np.uint32)
    requests[0,0] = 6
    target = 0x01020304
    requests[2,0] = target
    args = tuple(map(jnp.asarray,(parents,generators,requests,
                 np.array([1],np.uint32),np.array([target + 1],np.uint32))))
    def run(*xs):
        return pallas_materialize_final(*xs,state_len=state_len,interpret=True)
    gathers = []
    def visit(obj):
        if hasattr(obj,'jaxpr'):
            visit(obj.jaxpr)
        elif hasattr(obj,'eqns'):
            for eq in obj.eqns:
                if eq.primitive.name == 'gather':
                    gathers.append(eq)
                for value in eq.params.values():
                    visit(value)
        elif isinstance(obj,(tuple,list)):
            for value in obj:
                visit(value)
    # Match the pinned TPU launcher's JAX_ENABLE_X64=False, independently of
    # other collected modules that globally enable x64 for their own oracles.
    with jax.enable_x64(False):
        visit(jax.make_jaxpr(run)(*args))
    # Never gather bytes directly from the wide parent row. The batched path
    # uses the same 128-column widened tables as local final materialization.
    assert gathers
    assert all(eq.invars[0].aval.dtype == jnp.uint32
               and eq.invars[0].aval.shape[-1] == 128 for eq in gathers)
    with jax.enable_x64(False):
        wire,errors = run(*args)
    expected = np.zeros((128, width), np.uint8)
    expected[0, :state_len] = parents[6, :state_len][::-1]
    expected[0, state_len:state_len + 4] = list(target.to_bytes(4, 'little'))
    np.testing.assert_array_equal(wire,expected)
    expected_errors = np.zeros((2,128),np.uint32)
    expected_errors[1,0] = 0xffffffff
    np.testing.assert_array_equal(errors,expected_errors)


def test_materialize_output_avoids_illegal_single_row_pipeline_block():
    """Structural regression for the V1 TPU rejection, not TPU acceptance."""
    import jax
    from tpu_beam_search.beam_final_materialize import pallas_materialize_final
    args = (jnp.zeros((2,128),jnp.uint8),
            jnp.tile(jnp.arange(128,dtype=jnp.int32),(2,1)),
            jnp.zeros((4,128),jnp.uint32),jnp.zeros((1,),jnp.uint32),
            jnp.ones((1,),jnp.uint32))
    traced = jax.make_jaxpr(lambda *xs: pallas_materialize_final(
        *xs,state_len=120,interpret=True))(*args)
    calls = [eq for eq in traced.jaxpr.eqns if eq.primitive.name == 'pallas_call']
    mapping = calls[-1].params['grid_mapping'].block_mappings[-1]
    sizes = tuple(getattr(dim,'block_size',dim) for dim in mapping.block_shape)
    whole = calls[-1].outvars[0].aval.shape
    assert sizes[-2] == whole[-2] or sizes[-2] % 8 == 0, sizes


def test_materialize_dma_record_axis_is_outside_minor_tiled_dimensions():
    """V2 regression: arbitrary parent IDs must not slice a tiled row axis."""
    import jax
    from tpu_beam_search.beam_final_materialize import pallas_materialize_final
    args = (jnp.zeros((7,128),jnp.uint8),
            jnp.tile(jnp.arange(128,dtype=jnp.int32),(24,1)),
            jnp.zeros((4,128),jnp.uint32),jnp.zeros((1,),jnp.uint32),
            jnp.ones((1,),jnp.uint32))
    traced = jax.make_jaxpr(lambda *xs: pallas_materialize_final(
        *xs,state_len=120,interpret=True))(*args)
    call = [eq for eq in traced.jaxpr.eqns if eq.primitive.name == 'pallas_call'][-1]
    assert call.invars[0].aval.shape == (7,1,128)
    assert call.outvars[0].aval.shape == (16,8,128)


def test_materialize_valid_and_reject_entire_invalid_batch():
    from tpu_beam_search.beam_final_materialize import pallas_materialize_final
    parents = np.zeros((2,128),np.uint8)
    parents[0,:3],parents[1,:3] = [0,1,2],[2,0,1]
    g = np.tile(np.arange(128,dtype=np.int32),(2,1))
    g[1,:3] = [1,2,0]
    requests = np.zeros((4,128),np.uint32)
    requests[0,:2] = [1,0]
    requests[2,:2] = [7,5]
    requests[3,0] = 1<<16
    def run(r):
        return pallas_materialize_final(*map(jnp.asarray,(parents,g,r)),
            jnp.array([2],jnp.uint32),jnp.array([8],jnp.uint32),state_len=120,
            interpret=pltpu.InterpretParams(detect_races=True))
    wire,errors = run(requests)
    assert int(errors[0,0]) == 0
    want = np.zeros((128,128),np.uint8)
    want[0,:120],want[1,:120] = parents[1,g[1]][:120],parents[0,:120]
    want[0,120],want[1,120] = 7,5
    np.testing.assert_array_equal(wire,want)
    from tpu_beam_search.beam_final_scatter import pallas_scatter_final_responses
    frontier,scatter_errors = pallas_scatter_final_responses(jnp.zeros((8,128),jnp.uint8),
        wire,jnp.array([2],jnp.uint32),state_len=120,
        interpret=pltpu.InterpretParams(detect_races=True))
    expected_frontier = np.zeros((8,128),np.uint8)
    expected_frontier[7,:120],expected_frontier[5,:120] = want[0,:120],want[1,:120]
    np.testing.assert_array_equal(frontier,expected_frontier)
    assert int(scatter_errors[0,0]) == 0
    requests[1,1] = 1 # Out-of-range high parent word: must not read it.
    wire,errors = run(requests)
    np.testing.assert_array_equal(wire,0)
    assert int(errors[0,0]) == 1
    assert int(errors[1,0]) == 1


def test_materialize_unaligned_state_len_preserves_target_byte_two():
    """Preserve the K1M target-byte witness across tiles and a partial tail."""
    from tpu_beam_search.beam_final_materialize import pallas_materialize_final
    from tpu_beam_search.beam_final_response import pallas_unpack_response

    state_len = 150
    rng = np.random.default_rng(17)
    count = 131
    targets = np.arange(count, dtype=np.uint32)
    targets[[0, 129]] = [41605, 107141]  # These differ only in target byte 2.
    parents = rng.integers(0, 256, (17, 256), dtype=np.uint8)
    generators = np.stack([rng.permutation(256) for _ in range(30)]).astype(np.int32)
    parent_ids, move_ids = np.arange(count) % len(parents), np.arange(count) % len(generators)
    requests = np.full((4, 256), 0xffffffff, np.uint32)
    requests[:, :count] = (parent_ids, np.zeros(count, np.uint32), targets, move_ids << 16)

    @jax.jit
    def run(requests):
        return pallas_materialize_final(
            jnp.asarray(parents), jnp.asarray(generators), requests,
            jnp.array([count], jnp.uint32), jnp.array([107154], jnp.uint32),
            state_len=state_len, return_counts=jnp.array([107154], jnp.uint32),
            interpret=True)

    wire, errors = run(jnp.asarray(requests))
    expected = np.zeros((256, 256), np.uint8)
    expected[:count, :state_len] = parents[parent_ids[:, None], generators[move_ids, :state_len]]
    for byte in range(4):
        expected[:count, state_len + byte] = ((targets >> (8 * byte)) & 255).astype(np.uint8)
    np.testing.assert_array_equal(wire, expected)
    _, decoded = pallas_unpack_response(wire, state_len=state_len, interpret=True)
    np.testing.assert_array_equal(np.asarray(decoded)[0, :count], targets)
    assert int(errors[0, 0]) == 0
    requests[1, count - 1] = 1
    wire, errors = run(jnp.asarray(requests))
    np.testing.assert_array_equal(wire, 0)
    assert (int(errors[0, 0]), int(errors[1, 0])) == (1, count - 1)


def test_direct_local_materialization_preserves_bytes_across_request_tiles():
    from tpu_beam_search.beam_final_materialize import pallas_materialize_local_final

    rng = np.random.default_rng(12)
    parents = rng.integers(0, 256, (7, 256), dtype=np.uint8)
    generators = np.stack([rng.permutation(256) for _ in range(30)]).astype(np.int32)
    parent_ids = np.arange(129) % len(parents)
    move_ids = np.arange(129) % len(generators)
    targets = np.arange(129)[::-1] * 2
    requests = np.zeros((4, 256), np.uint32)
    requests[0, :129] = parent_ids
    requests[2, :129] = targets
    requests[3, :129] = move_ids.astype(np.uint32) << 16
    requests[:, 129:] = 0xffffffff
    frontier = np.full((320, 160), 255, dtype=np.uint8)
    expected = frontier.copy()
    expected[targets, :150] = parents[parent_ids[:, None], generators[move_ids, :150]]
    expected[targets, 150:] = 0

    materialize = jax.jit(
        pallas_materialize_local_final, static_argnames=('state_len', 'interpret'))
    inputs = tuple(map(jnp.asarray, (parents, generators, requests)))
    count = jnp.array([129], jnp.uint32)
    no_error = jnp.zeros((1, 128), jnp.uint32)
    result = materialize(
        *inputs, count, jnp.asarray(frontier), no_error, state_len=150, interpret=True)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(materialize(
        *inputs, count, jnp.asarray(frontier), no_error.at[0, 0].set(1),
        state_len=150, interpret=True), frontier)
    np.testing.assert_array_equal(materialize(
        *inputs, count * 0, jnp.asarray(frontier), no_error, state_len=150,
        interpret=True), frontier)
