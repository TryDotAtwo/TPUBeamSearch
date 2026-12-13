import numpy as np


def test_physical_depth_fixture_merges_duplicates_on_nonempty_producers_and_routes_remote():
    from benchmarks.beam_final_depth_execution import make_inputs,expected,WORLD,STATE_LEN
    a,b,controls,threshold,beam,prior,parents,generators,state=make_inputs()
    frontier,history=expected()
    assert a.shape==(WORLD,1,8,128) and parents.shape==(WORLD,128,256)
    assert controls.shape==(WORLD,1,8,128)
    np.testing.assert_array_equal(controls[:,0,0,0],[2,0,1,1,1,1,1,1])
    np.testing.assert_array_equal(controls[:,0,1,0],controls[:,0,0,0])
    for producer in range(WORLD):
        for slot in range(int(controls[producer,0,0,0])):
            target=int(a[producer,0,0,slot])-1
            assert int(a[producer,0,7,slot]>>16)==(target+1)%WORLD
            assert (int(history[target,0,2,0])>>8)&0xff==producer
            np.testing.assert_array_equal(a[producer,0,[0,6,7],slot],b[producer,0,[0,6,7],slot])
            assert a[producer,0,4,slot]==1 and b[producer,0,4,slot]==0
    assert all(int(frontier[rank,0,0])==int(parents[(rank+1)%WORLD,0,0])
               for rank in range(WORLD))
    assert all(not np.asarray(frontier[rank,0,STATE_LEN:]).any()
               for rank in range(WORLD))
    assert all(int(history[rank,0,2,0]>>16)==(rank+1)%WORLD
               for rank in range(WORLD))
    assert all(int(beam[rank,0,0])==WORLD and int(threshold[rank,0])==1
               for rank in range(WORLD))
    assert not np.asarray(prior).any() and not np.asarray(state.error).any()


def test_complete_final_depth_lowers_for_eight_v5e_targets():
    import jax
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from benchmarks.beam_final_depth_execution import make_inputs, make_sharded_call

    mesh = AbstractMesh((8,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    sharding = NamedSharding(mesh, PartitionSpec('core'))
    values = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=sharding),
                          make_inputs())
    with jax.sharding.use_abstract_mesh(mesh):
        ir = make_sharded_call(mesh).trace(*values).lower(lowering_platforms=('tpu',)).as_text()
    assert 'tpu_custom_call' in ir
