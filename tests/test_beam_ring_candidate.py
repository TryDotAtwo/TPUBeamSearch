"""Real S2 batches feed one complete S3 ring before S4 admission."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from beam_pressure_fixture import empty_round_inputs
from test_beam_fixed_score_depth import fixed_score_inputs
from tpu_beam_search.beam_candidate_round import CandidateRoundState


@pytest.mark.parametrize('prebuilt', [False, True])
def test_two_rank_s2_builds_whole_ring_and_keeps_solutions_after_first_hit(prebuilt):
    from tpu_beam_search.beam_ring_candidate import make_ring_candidate_round_call
    from tpu_beam_search.beam_stream2_batch import pallas_stream2_batch

    devices = jax.devices('cpu')
    if len(devices) < 2:
        pytest.skip('set JAX_NUM_CPU_DEVICES=2 for the distributed Mosaic interpreter')
    mesh = jax.sharding.Mesh(np.asarray(devices[:2]), ('core',))
    part = jax.sharding.PartitionSpec('core')
    stream_state, _, _, _, beam, force, _ = empty_round_inputs(2, beam_size=16)
    state = CandidateRoundState(stream_state, np.zeros((2, 10, 128), np.uint32),
        np.zeros((2, 4, 128), np.uint32), np.zeros((2, 1, 128), np.uint32),
        np.zeros((2, 1, 128), np.uint32))
    state_spec = jax.tree.map(lambda _: part, state)
    fixed = fixed_score_inputs()
    central, generators, zobrist = map(np.asarray, (fixed[3], fixed[2], fixed[4]))
    parent = central[generators[0]]
    parents = np.broadcast_to(parent, (2, 2, 1, 128)).copy()
    generators = np.broadcast_to(generators, (2, *generators.shape)).copy()
    central = np.broadcast_to(central, (2, 128)).copy()
    zobrist = np.broadcast_to(zobrist, (2, *zobrist.shape)).copy()
    counts = np.zeros((2, 1, 128), np.uint32)
    counts[0, 0, :2] = 1
    scores = np.zeros((2, 2, 1, 128), np.uint32)
    bases = np.zeros((2, 2, 2), np.uint32)
    bases[:, 1, 0] = 1
    depth = np.ones((2, 1), np.uint32)
    neutral = np.zeros((2, 8, 256), np.uint32)
    neutral[:, 6] = 0xffffffff
    round_ = make_ring_candidate_round_call(mesh, parent_batch=1, move_count=2,
        slot_count=2, bins=259, period=2, clean_ready_threshold=128,
        dirty_trigger=129, recv_slot_capacity=4, stop_on_found=True,
        experimental_independent_s2=prebuilt,
        interpret=pltpu.InterpretParams(detect_races=True))

    def local(*args):
        values = jax.tree.map(lambda x: x[0], args)
        if prebuilt:
            _, parents_, generators_, central_, zobrist_, counts_, scores_, bases_, *_ = values
            batches = tuple(pallas_stream2_batch(parents_[slot], generators_, central_, zobrist_,
                counts_[0, slot:slot+1], scores_[slot], bases_[slot],
                jnp.asarray([slot * 2], jnp.uint32),
                interpret=pltpu.InterpretParams(detect_races=True)) for slot in range(2))
            result = round_(*values, prebuilt_batches=batches)
        else:
            result = round_(*values)
        return jax.tree.map(lambda x: x[None], result)

    call = jax.jit(jax.shard_map(local, mesh=mesh,
        in_specs=(state_spec, *(part,) * 11), out_specs=(state_spec, part), check_vma=False))

    def run(slot_counts):
        return jax.device_get(call(state, parents, generators, central, zobrist,
            slot_counts, scores, bases, depth, beam, force, neutral))

    result, jobs = run(counts)
    np.testing.assert_array_equal(result.stop[:, 0, 0], [1, 1])
    assert not result.error.any() and not jobs.any()
    np.testing.assert_array_equal(result.solved_control[:, 0, 0], [2, 0])
    assert int(result.streams.controls[:, 0, 2, 0].sum()) == 2
    actual = []
    for rank in range(2):
        n = int(result.streams.controls[rank, 0, 2, 0])
        actual.extend(result.streams.a[rank, 0, :, :n].T)
    actual_hashes = {tuple(map(int, row[:4])) for row in actual}
    expected = set()
    for move in range(2):
        child = parent[generators[0, move]]
        h = np.bitwise_xor.reduce(zobrist[0, :, np.arange(128) * 5 + child], axis=0)
        expected.add(tuple(map(int, h)))
    assert actual_hashes == expected
    # The tied second-slot duplicates must retain the first parent index.
    assert all(int(row[4]) == 0 and int(row[5]) == 0 for row in actual)

    invalid = counts.copy()
    invalid[0, 0, 1] = 2
    rejected, _ = run(invalid)
    np.testing.assert_array_equal(rejected.error[:, 0, 0], [1, 1])
    np.testing.assert_array_equal(rejected.streams.a, state.streams.a)
    np.testing.assert_array_equal(rejected.streams.b, state.streams.b)
