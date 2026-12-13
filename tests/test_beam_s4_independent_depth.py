"""Compare the complete ring depth using serial and independent S4 pairs."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from test_beam_fixed_score_depth import fixed_score_inputs
from tpu_beam_search.beam_fixed_score_depth import FixedScoreDepthAttempt, make_fixed_score_depth_call


def test_two_rank_two_pair_depth_matches_serial_with_an_empty_peer(capsys):
    devices = jax.devices('cpu')
    if len(devices) < 2:
        pytest.skip('set JAX_NUM_CPU_DEVICES=2 for distributed Mosaic interpreter')
    mesh = jax.sharding.Mesh(np.asarray(devices[:2]), ('core',))
    part = jax.sharding.PartitionSpec('core')
    values = list(fixed_score_inputs())
    streams = values[0].streams
    streams = streams._replace(
        a=jnp.repeat(streams.a, 2, axis=0), b=jnp.repeat(streams.b, 2, axis=0),
        controls=jnp.repeat(streams.controls, 2, axis=0),
        hist_a=jnp.tile(streams.hist_a, (2, 1)), hist_b=jnp.tile(streams.hist_b, (2, 1)))
    values[0] = values[0]._replace(streams=streams)
    central, generators = map(np.asarray, (values[3], values[2]))
    parent = central[generators[0]]
    values[1] = jnp.asarray(np.stack((parent, parent)))
    values[3] = jnp.full_like(values[3], 255)
    values[5] = jnp.zeros_like(values[5])
    values[8] = values[8].at[0, 0].set(4)
    values[9] = jnp.zeros_like(values[9])
    values[10] = jnp.zeros((8, 256), jnp.uint32).at[6].set(0xffffffff)
    state_specs = jax.tree.map(lambda _: part, values[0])
    final_specs = jax.tree.map(lambda _: part, values[-1])
    result_specs = FixedScoreDepthAttempt(state_specs, final_specs, *(part,) * 6)
    common = dict(parent_batch=1, bins=8, period=1, clean_ready_threshold=120,
        dirty_trigger=1, stream3_batch_candidates=4, recv_slot_capacity=4,
        experimental_ring_slots=2, interpret=pltpu.InterpretParams(detect_races=True))

    def build(independent):
        run = make_fixed_score_depth_call(mesh, state_len=120, move_count=2,
            experimental_independent_s4=independent, **common)
        def local(*args):
            result = run(*jax.tree.map(lambda x: x[0], args))
            return jax.tree.map(lambda x: x[None], result)
        return jax.jit(jax.shard_map(local, mesh=mesh,
            in_specs=tuple(jax.tree.map(lambda _: part, values)),
            out_specs=result_specs, check_vma=False))

    sharded = list(jax.tree.map(lambda x: np.broadcast_to(np.asarray(x), (2, *x.shape)).copy(), values))
    sharded[6][1, 0] = 0
    with capsys.disabled():
        print('Running serialized two-rank depth', flush=True)
    expected = jax.device_get(build(False)(*sharded))
    with capsys.disabled():
        print('Running independent-pair two-rank depth', flush=True)
    actual = jax.device_get(build(True)(*sharded))
    for index, (left, right) in enumerate(zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True)):
        np.testing.assert_array_equal(left, right, err_msg=f'leaf {index}')
    assert not actual.candidates.error.any() and not actual.final.error.any()
    assert not actual.response_error.any() and not actual.history_error.any()
    counts = actual.target_counts[0]
    assert int(counts.sum()) == 2
    winners = {bytes(row) for rank, count in enumerate(counts)
               for row in actual.final.frontier[rank, :int(count)]}
    assert winners == {bytes(parent[generator]) for generator in generators}
    assert 'RACE DETECTED' not in capsys.readouterr().out
