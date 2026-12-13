import numpy as np
import pytest
import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu
from test_beam_k1_neighborhood import inputs
from tpu_beam_search.beam_k1_neighborhood import prepare_k1_neighborhood
from tpu_beam_search.beam_suffix_table import prepare_k2_suffix_table


@pytest.mark.parametrize('parent_count,radius,width', [(0,2,128),(3,0,128),(3,2,128),(3,2,160)])
def test_complete_diagnostic_k2_preserves_hashes_and_first_suffix(parent_count,radius,width):
    from tpu_beam_search.beam_stream2_k2 import pallas_hash_k2_goal
    central,g,z = inputs()
    start = 127 if width == 160 else 0
    active = slice(start, start + 3)
    if width != central.size:
        tail = width - active.stop
        generators = np.tile(np.arange(width, dtype=g.dtype), (g.shape[0], 1))
        generators[:, active] = start + g[:, :3]
        g = generators
        central = np.pad(central[:3], (start, tail))
        z = np.pad(z[:, :9], ((0, 0), (3 * start, 3 * tail)))
    neighborhood = prepare_k1_neighborhood(central,g,z,state_len=active.stop,radius=1,max_entries=3,bucket_count=4)
    suffixes = prepare_k2_suffix_table(move_count=2,radius=radius)
    parents = np.tile(central,(4,1))
    parents[1,active],parents[2,active] = [0,2,1],[2,2,2]
    actual = pallas_hash_k2_goal(*map(jnp.asarray,(parents,g,central,z)),
        jnp.array([parent_count],jnp.uint32),jnp.asarray(neighborhood.table.words),
        jnp.asarray(suffixes.words),bucket_count=4,suffix_count=suffixes.count,
        interpret=pltpu.InterpretParams(detect_races=True))
    hashes = np.zeros((4,128),np.uint32)
    found_hash = hashes.copy()
    hit,valid,ids = (np.zeros((1,128),np.uint32) for _ in range(3))
    def hash_state(state):
        return np.bitwise_xor.reduce(z[:,np.arange(width)*3+state],axis=1)
    for parent in range(parent_count):
        for move in range(2):
            i = parent*2+move
            child = parents[parent,g[move]]
            hashes[:,i] = found_hash[:,i] = hash_state(child)
            valid[0,i] = 1
            for suffix in range(suffixes.count):
                projected = child.copy()
                packed = int(suffixes.words[0,suffix])
                for step in range(int(suffixes.words[2,suffix])):
                    projected = projected[g[(packed>>(5*step))&31]]
                h = hash_state(projected)
                if tuple(map(int,h)) in neighborhood.suffix_by_hash:
                    found_hash[:,i],hit[0,i],ids[0,i] = h,1,suffix
                    break
    if parent_count and radius:
        assert np.any(ids != 0)
    for got,want in zip(actual,(hashes,hit,valid,found_hash,ids),strict=True):
        np.testing.assert_array_equal(got,want)
    from tpu_beam_search.beam_solved_records import pallas_solved_records
    from tpu_beam_search.beam_solved_collect import pallas_collect_solved
    records = pallas_solved_records(actual[3],actual[4],
        jnp.array([0xffffffff,2],jnp.uint32),jnp.array([8],jnp.uint32),
        move_count=2,local_rank=3,interpret=True)
    collected,control = pallas_collect_solved(jnp.zeros((10,128),jnp.uint32),
        jnp.zeros((4,128),jnp.uint32),records,actual[1],
        stop_on_found=True,interpret=True)
    selected = np.flatnonzero(hit[0])
    expected = np.zeros((10,128),np.uint32)
    for out,index in enumerate(selected):
        parent = (2<<32)+0xffffffff+int(index)//2
        expected[:4,out] = found_hash[:,index]
        expected[4,out],expected[5,out] = parent&0xffffffff,parent>>32
        expected[7,out] = (3<<16)|(3<<8)|(int(index)%2)
        expected[8,out],expected[9,out] = 8,ids[0,index]
    np.testing.assert_array_equal(collected,expected)
    np.testing.assert_array_equal(np.asarray(control)[:,0],
        [len(selected),0,int(bool(len(selected))),int(bool(len(selected)))])


def test_cube555_radius_three_traces_one_suffix_probe_with_a_single_permutation():
    from tpu_beam_search.beam_stream2_k2 import pallas_hash_k2_goal

    suffixes = prepare_k2_suffix_table(move_count=30, radius=3)
    trace = jax.make_jaxpr(lambda parents, generators, goal, zobrist, count, table, words:
        pallas_hash_k2_goal(parents, generators, goal, zobrist, count, table, words,
            bucket_count=128, suffix_count=suffixes.count))(
        jax.ShapeDtypeStruct((192, 160), jnp.uint8),
        jax.ShapeDtypeStruct((30, 160), jnp.int32),
        jax.ShapeDtypeStruct((160,), jnp.uint8),
        jax.ShapeDtypeStruct((4, 160 * 150), jnp.uint32),
        jax.ShapeDtypeStruct((1,), jnp.uint32),
        jax.ShapeDtypeStruct((5, 512), jnp.uint32),
        jax.ShapeDtypeStruct(suffixes.words.shape, jnp.uint32),
    )

    loop, = (eq for eq in trace.jaxpr.eqns if eq.primitive.name == 'scan')
    assert loop.params['length'] == suffixes.count - 1 == 27930
    assert loop.params['unroll'] == 1
    compose, = (eq for eq in loop.params['jaxpr'].eqns
                if eq.params.get('name') == 'beam_immediate_then_suffix')
    assert compose.invars[1].aval.shape == (1, 256)
    source_tiles = [eq.invars[0].aval.shape for eq in compose.params['jaxpr'].eqns
                    if eq.primitive.name == 'gather']
    assert source_tiles == [(30, 128), (30, 128)]
