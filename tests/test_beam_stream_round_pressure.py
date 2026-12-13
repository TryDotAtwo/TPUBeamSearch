"""Run the production round, including remote DMA, on two local CPU ranks."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from beam_pressure_fixture import empty_round_inputs, map_stream_round
from test_beam_hash import oracle as hash_distribution

_NATIVE = Path(__file__).parent / 'fixtures' / 'cuda_pressure' / 'one_rank.json'
# An order-preserving relabeling into the rank-1 hash domain. Parent/score/route
# stay verbatim. Hashes 1, 3 and 4 remain free for the incoming round.
_OWNER_ONE = np.array([key for key in range(16, 1024)
                       if hash_distribution(key, 0, 0x243f6a8885a308d3) % 2 == 1], np.uint32)


def _case(name):
    return next(c for c in json.loads(_NATIVE.read_text())['cases']['pressure'] if c['name'] == name)


def _rank_one_rows(rows):
    result = np.asarray(rows, np.uint32).reshape(-1, 8).copy()
    result[:, 0] = _OWNER_ONE[result[:, 0]]
    return result


def _inputs(name='crossing_admits'):
    raw = _case(name)['input']
    inputs = empty_round_inputs(2, beam_size=raw['beam'], prior=raw['prior'],
                                initialized=raw['initialized'])
    state, words, _, counts, *_ = inputs
    for idx, (bank, letter) in enumerate(((state.a, 'a'), (state.b, 'b'))):
        clean, dirty = raw['clean_' + letter], raw['dirty_' + letter]
        rows = _rank_one_rows(clean + dirty)
        bank[1, 0, :, :len(rows)] = rows.T
        state.controls[1, 0, idx, 0], state.controls[1, 0, idx + 2, 0] = len(clean), len(dirty)
    state.epoch[0, 0, 0] = 2  # rank 0 requests a periodic update
    # CUDA hashes 3 and 4 route to rank 1. Hash 1 stays local to rank 0.
    words[0, 0, :3], words[0, 6, :3] = [1, 3, 4], [1, 0, 7]
    counts[0, 0] = 3
    return inputs


@pytest.fixture(scope='module')
def run():
    devices = jax.devices('cpu')
    if len(devices) < 2:
        pytest.skip('set JAX_NUM_CPU_DEVICES=2 for the distributed Mosaic interpreter')
    mesh = jax.sharding.Mesh(np.asarray(devices[:2]), ('core',))
    call = map_stream_round(mesh, pltpu.InterpretParams(detect_races=True))
    inputs = _inputs()
    print('Lowering and compiling distributed S3 pressure round', flush=True)
    executable = call.lower(*inputs).compile()
    print('Executing pressure, admission and failure paths', flush=True)
    def execute(args):
        return jax.device_get(executable(*args))
    return execute


def test_two_rank_cuda_pressure_admits_empty_sender_and_preserves_next_round_credit(run):
    inputs = _inputs()
    state, error, jobs = run(inputs)
    assert not error.any() and not jobs.any()
    native = _case('crossing_admits')['cuda']
    np.testing.assert_array_equal(state.threshold_b[:, :, 0], [native['threshold'][:2]] * 2)
    np.testing.assert_array_equal(state.threshold_active[:, 0, 0], [native['threshold'][2]] * 2)
    for bank, letter in ((state.a, 'a'), (state.b, 'b')):
        rows = _rank_one_rows(native['post_' + letter + '_rows'])
        np.testing.assert_array_equal(bank[1, 0, :, :len(rows)].T, rows)
    np.testing.assert_array_equal(state.epoch[:, :, 0], [[0, 1, 0, 0]] * 2)
    np.testing.assert_array_equal(state.controls[:, 0, :4, 0], [[0, 0, 1, 0], [1, 2, 1, 0]])
    assert tuple(state.a[1, 0, [0, 6, 7], 1]) == (3, 0, 1 << 8)
    assert state.a[0, 0, 0, 0] == 1

    # New round at exactly the original credit, now governed by the new cutoff.
    again, error, jobs = run((state, *inputs[1:]))
    assert not error.any() and not jobs.any()
    np.testing.assert_array_equal(again.epoch, state.epoch)
    np.testing.assert_array_equal(again.controls[:, 0, :4, 0], [[0, 0, 2, 0], [1, 2, 2, 0]])


def test_exact_global_k_needs_a_different_hash_from_each_rank(run):
    both = _inputs()
    both[3][:] = 0
    both[4][:, 0, 0] = 2
    both[0].a[0, 0, [0, 6], 0] = [1, 0]
    both[0].controls[0, 0, 2, 0] = 1
    global_zero, error, _ = run(both)
    assert not error.any()
    np.testing.assert_array_equal(global_zero.threshold_b[:, :, 0], [[0, 1]] * 2)
    np.testing.assert_array_equal(global_zero.controls[:, 0, :4, 0], [[1, 0, 0, 0]] * 2)


def test_periodic_before_s3_excludes_uncommitted_dirty_zero(run):
    due = _inputs()
    due[0].controls[:] = 0
    due[0].controls[0, 0, [0, 3], 0] = [1, 1]
    due[0].a[0, 0, [0, 6], 0] = [2, 2]
    due[0].b[0, 0, [0, 6], 0] = [1, 0]
    due[0].hist_b[0, 0, 2] = 1
    due[4][:, 0, 0] = 1
    periodic, error, _ = run(due)
    assert not error.any()
    np.testing.assert_array_equal(periodic.threshold_b[:, :, 0], [[2, 1]] * 2)
    np.testing.assert_array_equal(periodic.controls[:, 0, :4, 0], [[1, 0, 1, 1], [0, 0, 1, 0]])


def test_ties_on_the_published_cutoff_reject_all_ranks_before_s3_and_on_retry(run):
    ties = _inputs('ties_cannot_reserve')
    native = _case('ties_cannot_reserve')['cuda']
    failed, error, jobs = run(ties)
    np.testing.assert_array_equal(error[:, 0, 0], [1, 1])
    assert not jobs.any()
    np.testing.assert_array_equal(failed.controls[:, 0, 7, 0], [1, 1])
    np.testing.assert_array_equal(failed.controls[:, 0, :4, 0], [[0] * 4, native['post_counts']])
    np.testing.assert_array_equal(failed.threshold_b[:, :, 0], [native['threshold'][:2]] * 2)
    for bank, letter in ((failed.a, 'a'), (failed.b, 'b')):
        rows = _rank_one_rows(native['post_' + letter + '_rows'])
        np.testing.assert_array_equal(bank[1, 0, :, :len(rows)].T, rows)
    repeat, error, jobs = run((failed, *ties[1:]))
    for old, new in zip(failed, repeat, strict=True):
        np.testing.assert_array_equal(old, new)
    np.testing.assert_array_equal(error[:, 0, 0], [1, 1])
    assert not jobs.any()


@pytest.mark.parametrize('compressible', [True, False], ids=['duplicates', 'distinct-cutoff-ties'])
def test_two_physically_full_banks(run, compressible):
    args = _inputs()
    for bank_id, bank in enumerate((args[0].a, args[0].b)):
        if compressible:
            bank[1, 0] = np.tile(bank[1, 0, :, :4], (1, 32))
        else:
            bank[1, 0, 0] = _OWNER_ONE[128*bank_id:128*(bank_id + 1)]
            bank[1, 0, 6] = 1
    args[0].controls[1, 0, 2:4, 0] = 128
    state, error, jobs = run(args)
    assert not jobs.any()
    np.testing.assert_array_equal(state.threshold_b[:, :, 0], [[1, 1]] * 2)
    if compressible:
        assert not error.any()
        np.testing.assert_array_equal(state.controls[:, 0, :4, 0], [[0, 0, 1, 0], [1, 2, 1, 0]])
    else:
        np.testing.assert_array_equal(error[:, 0, 0], [1, 1])
        np.testing.assert_array_equal(state.controls[:, 0, :4, 0], [[0, 0, 0, 0], [128, 128, 0, 0]])
        for before, after in ((args[0].a, state.a), (args[0].b, state.b)):
            np.testing.assert_array_equal(before[1], after[1])


@pytest.mark.parametrize('kind', ['count', 'busy', 'jobs', 'updates'])
def test_one_bad_rank_rejects_before_either_forced_sweep(run, kind):
    bad = _inputs()
    if kind == 'count':
        bad[3][0, 0] = 43
    elif kind == 'busy':
        bad[0].controls[0, 0, 4, 0] = 1
    else:
        bad[0].epoch[0, 0 if kind == 'jobs' else 1, 0] = 0xffffffff
    rejected, error, jobs = run(bad)
    np.testing.assert_array_equal(error[:, 0, 0], [1, 1])
    assert not jobs.any()
    expected = bad[0]._replace(controls=bad[0].controls.copy())
    expected.controls[:, 0, 7, 0] = 1
    for new, old in zip(rejected, expected, strict=True):
        np.testing.assert_array_equal(new, old)


def test_three_rank_stream_round_rejects_excess_incoming_before_local_or_remote_append():
    devices = jax.devices('cpu')
    if len(devices) < 3:
        pytest.skip('set JAX_NUM_CPU_DEVICES=3 for the three-rank Mosaic interpreter')
    mesh = jax.sharding.Mesh(np.asarray(devices[:3]), ('core',))
    call = map_stream_round(mesh, pltpu.InterpretParams(detect_races=True), batch=3, receive=3)
    args = jax.tree.map(lambda x:np.repeat(x[:1], 3, axis=0), _inputs())
    state, words, _, counts, *_ = args
    state.epoch[:] = 0
    words[:] = 0
    words[:, 6] = 0xffffffff
    by_owner = [[k for k in range(64) if hash_distribution(k, 0, 0x243f6a8885a308d3) % 3 == rank]
                for rank in range(3)]
    for sender in (0, 1):
        # First record stays local. Both others target the same empty receiver.
        words[sender, 0, :3] = [by_owner[sender][0], *by_owner[2][2*sender:2*sender+2]]
        words[sender, 6, :3] = [1, 0, 1]
    counts[:, 0] = [3, 2, 0]
    accepted, error, _ = jax.device_get(call(*args))
    assert not error.any()
    np.testing.assert_array_equal(accepted.controls[:, 0, 2, 0], [1, 1, 3])
    received = accepted.a[2, 0, 0, :3]
    np.testing.assert_array_equal(np.sort(received), np.sort(by_owner[2][:3]))

    counts[1, 0] = 3  # four arrivals, three receive slots
    rejected, error, jobs = jax.device_get(call(*args))
    np.testing.assert_array_equal(error[:, 0, 0], [1, 1, 1])
    assert not jobs.any()
    expected = state._replace(controls=state.controls.copy())
    expected.controls[:, 0, 7, 0] = 1
    for new, old in zip(rejected, expected, strict=True):
        np.testing.assert_array_equal(new, old)


def test_full_stream_round_pressure_lowers_for_eight_v5e_ranks():
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    mesh = AbstractMesh((8,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    with jax.sharding.use_abstract_mesh(mesh):
        spec = NamedSharding(mesh, PartitionSpec('core'))
        inputs = jax.tree.map(lambda x:jax.ShapeDtypeStruct((8, *x.shape[1:]), jnp.uint32,
                                                            sharding=spec), _inputs())
        ir = map_stream_round(mesh, False).trace(*inputs).lower(lowering_platforms=('tpu',)).as_text()
    assert 'tpu_custom_call' in ir
