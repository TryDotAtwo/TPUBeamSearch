from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_beam_final_resident import resident


@pytest.mark.parametrize('fault',[None,'dirty','too_many_less'])
def test_final_selection_runs_real_phases_cap_and_compaction(fault):
    from tpu_beam_search.beam_final_selection import make_final_selection_call
    a,b,controls,prior = resident()
    b = b.at[0,6,0].set(2)
    if fault == 'dirty': controls = controls.at[1,2,0].set(1)
    beam = jnp.zeros((2,128),jnp.uint32).at[0,0].set(0 if fault == 'too_many_less' else 3)
    packed,keep,error,counts = make_final_selection_call(
        SimpleNamespace(size=1),interpret=True)(
            a,b,controls,jnp.array([5],jnp.uint32),beam,prior)
    assert int(error[0,0]) == int(fault is not None)
    if fault:
        assert not np.asarray(packed).any()
    else:
        # A0 hash7 is replaced by the lower-score B0 record; the next two
        # records are the distinct shard1 winners in phase/index order.
        np.testing.assert_array_equal(np.asarray(packed)[4,:3],[20,30,40])
        np.testing.assert_array_equal(np.asarray(packed)[8,:3],[0,1,2])
        np.testing.assert_array_equal(np.asarray(packed)[10,:3],[1,1,1])
        assert not np.asarray(packed)[:,3:].any()
        np.testing.assert_array_equal(np.asarray(counts)[:,0],[1,2])
        np.testing.assert_array_equal(np.asarray(keep)[:,0],[3,0])


@pytest.mark.parametrize('enable_x64', [False, True])
def test_final_selection_uses_static_kmax_capacity_and_rejects_larger_runtime_k(enable_x64):
    from tpu_beam_search.beam_final_selection import make_final_selection_call

    a,b,controls,prior = resident()
    threshold = jnp.array([5],jnp.uint32)
    beam = jnp.zeros((2,128),jnp.uint32).at[0,0].set(3)
    select = make_final_selection_call(
        SimpleNamespace(size=1),max_beam_count=3,interpret=True)

    with jax.enable_x64(enable_x64):
        packed,keep,error,_ = select(a,b,controls,threshold,beam,prior)
    assert packed.shape == (11,128)
    assert int(error[0,0]) == 0
    assert int(keep[0,0]) == 3
    assert int(np.asarray(packed)[10].sum()) == 3
    from tpu_beam_search.beam_final_delivery import pallas_final_delivery_plan
    from tpu_beam_search.beam_final_delivery_exchange import (
        pallas_prepare_delivery_exchange)
    plan=pallas_final_delivery_plan(
        packed,keep,error,world_size=1,interpret=True)
    prepared=pallas_prepare_delivery_exchange(
        plan,world_size=1,interpret=True)
    assert prepared[0].shape == (4,128)
    assert prepared[2].shape == (5,128)

    oversized = beam.at[0,0].set(4)
    with jax.enable_x64(enable_x64):
        packed,_,error,_ = select(a,b,controls,threshold,oversized,prior)
    assert int(error[0,0]) == 1
    assert not np.asarray(packed).any()


def test_final_selection_capacity_is_power_of_two_above_kmax():
    from tpu_beam_search.beam_final_selection import resolve_final_selection_capacity

    assert resolve_final_selection_capacity(1) == 128
    assert resolve_final_selection_capacity(4097) == 8192
    assert resolve_final_selection_capacity(4097,8192) == 8192
    with pytest.raises(ValueError,match='selection_capacity'):
        resolve_final_selection_capacity(4097,4097)


def test_rank_selection_buffer_caps_at_resident_shape_with_larger_global_keep(monkeypatch):
    import tpu_beam_search.beam_final_selection as selection

    # Rank zero has one less and two equal records. Remote ranks account for
    # the rest of the global beam. Its local buffer counts each physical
    # resident slot once, since the two score phases are disjoint.
    def simulated_peer_counts(mesh, *, interpret):
        def exchange(local):
            return jnp.zeros((2, 128), jnp.uint32).at[:, 0].set(local[:, 0]).at[1, 1].set(2045)
        return exchange

    monkeypatch.setattr(selection, 'make_final_count_exchange', simulated_peer_counts)
    a,b,controls,prior = resident()
    b = b.at[0,6,0].set(2)
    meta,clean,error = selection.pallas_final_resident_view(a,b,controls,prior,interpret=True)
    beam = jnp.zeros((2, 128), jnp.uint32).at[0, 0].set(2048)
    select = selection.make_final_selection_call(
        SimpleNamespace(size=2), max_beam_count=2048, interpret=True)
    # The two-rank wire is synthetic, so execute one local rank's compactor.
    monkeypatch.setattr(jax.lax, 'axis_index', lambda _: jnp.int32(0))
    packed,keep,failed,_ = select.from_resident(meta,clean,jnp.array([5],jnp.uint32),beam,error)
    assert packed.shape == (11, 512)
    assert int(keep[0,0]) == 2048
    assert int(failed[0,0]) == 0
    np.testing.assert_array_equal(packed[4,:3], [20,30,40])
    assert not np.asarray(packed[:,3:]).any()


def test_eight_rank_final_selection_traces_dynamic_rank_prefix_consumption():
    from tpu_beam_search.beam_final_selection import make_final_selection_call
    a,b,controls,prior = resident()
    fn = make_final_selection_call(SimpleNamespace(size=8))
    trace = jax.make_jaxpr(fn,axis_env=[('core',8)])(
        a,b,controls,jnp.array([5],jnp.uint32),jnp.zeros((2,128),jnp.uint32),prior)
    assert tuple(x.shape for x in trace.out_avals) == ((11,1024),(2,128),(1,128),(2,128))


@pytest.mark.parametrize('max_beam_count', [None, 1])
def test_final_selection_handles_multiple_compaction_row_and_column_blocks(max_beam_count):
    from tpu_beam_search.beam_final_selection import make_final_selection_call

    a = np.zeros((9,8,256),np.uint32)
    b = np.zeros_like(a)
    a[:,6,:] = b[:,6,:] = np.uint32(0xffffffff)
    a[8,0,128],a[8,4,128],a[8,6,128] = 7,42,5
    controls = np.zeros((9,8,128),np.uint32)
    controls[8,0,0] = 129
    prior = np.zeros((1,128),np.uint32)
    beam = jnp.zeros((2,128),jnp.uint32).at[0,0].set(1)

    packed,_,error,_ = make_final_selection_call(
        SimpleNamespace(size=1),max_beam_count=max_beam_count,interpret=True)(
            *map(jnp.asarray,(a,b,controls)),jnp.array([5],jnp.uint32),beam,
            jnp.asarray(prior))

    assert int(error[0,0]) == 0
    selected = np.flatnonzero(np.asarray(packed)[10])
    assert selected.size == 1
    np.testing.assert_array_equal(np.asarray(packed)[:8,selected[0]],a[8,:,128])


def test_live_tile_compaction_preserves_split_tiles_and_truncated_ties():
    from tpu_beam_search.beam_final_selection import make_final_selection_call

    select = make_final_selection_call(SimpleNamespace(size=1), max_beam_count=267,
                                       interpret=True).from_resident
    meta = np.arange(3 * 8 * 384, dtype=np.uint32).reshape((3, 8, 384)) + 1
    meta[:, 6, :] = 9
    meta[0, 6, 1:101] = 2
    meta[0, 6, [0, 127]] = 5
    # Shard zero's middle tile is skipped. The later tile straddles the
    # output boundary, with its last less record in source lane 127.
    meta[0, 6, 256:315] = 2
    meta[0, 6, 383] = 2
    meta[0, 6, 318:371] = 5
    meta[1, 6, 123:128] = 2
    meta[1, 6, :111] = 5
    # These scores look eligible but belong to an inactive source tail.
    meta[1, 6, 128:] = 2
    meta[2, 6, :] = 5
    clean = jnp.zeros((1, 128), jnp.uint32).at[0, :2].set(jnp.array([384, 128], jnp.uint32))
    beam = jnp.zeros((2, 128), jnp.uint32).at[0, 0].set(267)
    error = jnp.zeros((1, 128), jnp.uint32)
    packed, keep, failed, counts = select(jnp.asarray(meta), clean,
                                         jnp.array([5], jnp.uint32), beam, error)

    rows = np.concatenate((meta[0], meta[1, :, :128]), axis=1)
    less = rows[:, rows[6] < 5]
    equal = rows[:, rows[6] == 5]
    expected = np.concatenate((less, equal[:, :102]), axis=1)
    assert int(failed[0, 0]) == 0
    np.testing.assert_array_equal(counts[:, 0], [165, 166])
    np.testing.assert_array_equal(keep[:, 0], [267, 0])
    assert packed.shape == (11, 512)
    np.testing.assert_array_equal(packed[:8, :267], expected)
    np.testing.assert_array_equal(packed[8, :267], np.arange(267))
    assert not np.asarray(packed[9]).any()
    assert np.asarray(packed[10, :267]).all()
    assert not np.asarray(packed[:, 267:]).any()


def test_final_selection_reads_both_banks_after_first_count_tile():
    from tpu_beam_search.beam_final_selection import make_final_selection_call

    a = np.zeros((65, 8, 128), np.uint32)
    b = np.zeros_like(a)
    a[64, 0] = np.arange(128, dtype=np.uint32) + 1
    a[64, 4] = np.arange(128, dtype=np.uint32) + 100
    a[64, 6] = 5
    b[64, (0, 4, 6), 0] = [129, 222, 4]
    controls = np.zeros((65, 8, 128), np.uint32)
    controls[64, :2, 0] = [128, 1]
    select = make_final_selection_call(SimpleNamespace(size=1), max_beam_count=2,
                                       interpret=True)
    beam = jnp.zeros((2, 128), jnp.uint32).at[0, 0].set(2)
    prior = jnp.zeros((1, 128), jnp.uint32)
    packed, keep, error, counts = select(*map(jnp.asarray, (a, b, controls)),
                                         jnp.array([5], jnp.uint32), beam, prior)

    assert int(error[0, 0]) == 0
    np.testing.assert_array_equal(counts[:, 0], [1, 128])
    np.testing.assert_array_equal(keep[:, 0], [2, 0])
    np.testing.assert_array_equal(packed[:8, :2], np.stack((b[64, :, 0], a[64, :, 0]), axis=1))
    np.testing.assert_array_equal(packed[8:, :2], [[0, 1], [0, 0], [1, 1]])


def test_final_selection_layout_and_compaction_use_linear_scatter():
    import tpu_beam_search.beam_final_compact as compact
    from tpu_beam_search.beam_final_selection import make_final_selection_call

    a = jnp.zeros((9,8,256),jnp.uint32)
    b = jnp.zeros_like(a)
    controls = jnp.zeros((9,8,128),jnp.uint32)
    prior = jnp.zeros((1,128),jnp.uint32)
    fn = make_final_selection_call(SimpleNamespace(size=1))
    traced = jax.make_jaxpr(fn)(
        a,b,controls,jnp.array([5],jnp.uint32),
        jnp.zeros((2,128),jnp.uint32),prior)

    calls = {
        eqn.params.get('name'): eqn
        for eqn in traced.jaxpr.eqns
        if eqn.primitive.name == 'pallas_call'
    }

    def starts(eqn, grid_index):
        return tuple(
            tuple(int(np.asarray(x)) for x in mapping.compute_start_indices_interpret(
                tuple(jnp.int32(i) for i in grid_index)))
            for mapping in eqn.params['grid_mapping'].block_mappings
            if mapping is not None)

    assert starts(calls['beam_final_compaction_layout'],(1,1)) == (
        (8,0,128),(0,8,128))
    assert 'beam_final_compact_prepare' not in calls

    compact_trace = jax.make_jaxpr(compact.pallas_final_compact)(
        jnp.zeros((8,8,256),jnp.uint32),
        jnp.zeros((2,2,8,256),jnp.uint32),
        jnp.zeros((2,8,256),jnp.uint32))
    primitive_names = [equation.primitive.name
                       for equation in compact_trace.jaxpr.eqns]
    assert 'scatter' in primitive_names
    assert not any('sort' in name for name in primitive_names)
