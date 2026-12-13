"""Eight-rank overflow replay. Select a physical v5e or the Mosaic CPU interpreter explicitly."""
from importlib.metadata import version
from itertools import count, islice
import json
import os
import time

import jax
from jax.experimental.pallas import tpu as pltpu
import numpy as np
import pytest

from beam_pressure_fixture import empty_round_inputs, map_stream_round
from test_beam_hash import oracle as hash_distribution


RANKS = 8
CAPACITY = 128
SENDER = 0
RECEIVER = RANKS - 1


def owner_keys(owner, amount, upper=(0, 0, 0)):
    """Increasing low words with the requested owner under the CUDA hash oracle."""
    high = upper[1] | (upper[2] << 32)
    keys = (key for key in count(16)
            if hash_distribution(key | (upper[0] << 32), high, 0x243f6a8885a308d3) % RANKS == owner)
    return np.fromiter(islice(keys, amount), dtype=np.uint32, count=amount)


def full_banks_case(duplicates):
    inputs = empty_round_inputs(RANKS, beam_size=3)
    state, words, payload, counts, _, _, neutral = inputs
    keys = owner_keys(RECEIVER, 2 * CAPACITY)
    for i, bank in enumerate((state.a, state.b)):
        rows = bank[RECEIVER, 0]
        if duplicates:
            # Shared hash at score 0 in both banks, with distinct runners-up.
            # At K=3 the union gives 2, the physical sum 1 and max(CDF_A,CDF_B) 7.
            patterns = ([0, 1, 0, 3], [0, 2, 0, 4])
            scores = ([0, 1, 9, 7], [0, 2, 8, 8])
            rows[0] = np.tile(keys[patterns[i]], CAPACITY // 4)
            rows[6] = np.tile(scores[i], CAPACITY // 4)
        else:
            # Already ordered. A pressure sweep must retain every word of each tied row.
            rows[0] = keys[i * CAPACITY:(i + 1) * CAPACITY]
            rows[6] = 1
        rows[4] = np.arange(CAPACITY, dtype=np.uint32) + i * CAPACITY
        rows[5] = 0x82101100 + i
        rows[7] = (RECEIVER << 16) | (RECEIVER << 8) | 0x13
    state.controls[RECEIVER, 0, 2:4, 0] = CAPACITY
    state.epoch[SENDER, 0, 0] = 2  # rank 0 asks for a periodic update, rank 7 needs request 2

    # Nonzero words in each Hash128 half, both parent words and the move cross S3.
    upper = (0x11223344, 0x55667788, 0x99aabbcc)
    remote_keys = owner_keys(RECEIVER, 2, upper)
    words[SENDER, 0, :3] = [owner_keys(SENDER, 1, upper)[0], *remote_keys]
    words[SENDER, 1:4, :3] = np.asarray(upper, np.uint32)[:, None]
    words[SENDER, 4, :3] = [0x12131415, 0x42434445, 0x82838485]
    words[SENDER, 5, :3] = 0xa1b2c3d4
    words[SENDER, 6, :3] = [1, 1, 7]  # the last candidate must miss the published cutoff
    words[SENDER, 7, :3] = [0x31, 0x52, 0x73]
    payload[SENDER, 0, :3] = [0, 1, 2]
    counts[SENDER, 0] = 3

    expected_a = neutral[:, None].copy()
    expected_b = expected_a.copy()
    controls = np.zeros_like(state.controls)
    if duplicates:
        expected_a[RECEIVER, 0, :, :2] = state.a[RECEIVER, 0, :, :2]
        expected_b[RECEIVER, 0, :, :2] = state.b[RECEIVER, 0, :, :2]
        expected_a[SENDER, 0, :, 0] = words[SENDER, :, 0]
        expected_a[RECEIVER, 0, :, 2] = words[SENDER, :, 1]
        expected_a[RECEIVER, 0, 7, 2] |= RECEIVER << 8
        controls[SENDER, 0, 2, 0] = 1
        controls[RECEIVER, 0, :4, 0] = [2, 2, 1, 0]
    else:
        expected_a, expected_b = state.a.copy(), state.b.copy()
        controls[RECEIVER, 0, :2, 0] = CAPACITY
        controls[:, 0, 7, 0] = 1
    return inputs, (expected_a, expected_b, controls)


@pytest.fixture(scope='module')
def pressure_executable(record_testsuite_property):
    mode = os.environ.get('TPUBEAM_PRESSURE_BACKEND')
    if mode is None:
        pytest.skip('set TPUBEAM_PRESSURE_BACKEND=tpu or cpu-interpret for the eight-device replay')
    if mode not in ('tpu', 'cpu-interpret'):
        pytest.fail(f'unknown TPUBEAM_PRESSURE_BACKEND: {mode!r}')
    backend = 'tpu' if mode == 'tpu' else 'cpu'
    devices = jax.local_devices(backend=backend)
    kinds = {d.device_kind.lower() for d in devices}
    if jax.process_count() != 1 or len({d.id for d in devices}) != RANKS or len(devices) != RANKS:
        pytest.fail(f'expected one host with eight {backend} devices, found {devices}')
    if mode == 'tpu' and not kinds <= {'tpu v5 lite', 'tpu v5e'}:
        pytest.fail(f'expected v5e-8, found {devices}')
    mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
    interpret = False if mode == 'tpu' else pltpu.InterpretParams(detect_races=True)
    runtime = dict(mode=mode, jax=jax.__version__, jaxlib=version('jaxlib'),
                   devices=[(d.id, d.device_kind) for d in devices])
    if mode == 'tpu':
        runtime['libtpu'] = version('libtpu')
    record_testsuite_property('runtime', json.dumps(runtime))
    print(f'Compiling the pressure round: {runtime}', flush=True)
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('core'))
    example = empty_round_inputs(RANKS, beam_size=3)
    start = time.perf_counter()
    executable = map_stream_round(mesh, interpret).lower(*jax.device_put(example, sharding)).compile()
    record_testsuite_property('compile_seconds', time.perf_counter() - start)

    def run(inputs):
        return jax.device_get(executable(*jax.device_put(inputs, sharding)))

    return run


@pytest.mark.parametrize('duplicates', (True, False), ids=('duplicates-admitted', 'cutoff-ties-rejected'))
def test_full_banks_on_eight_ranks(pressure_executable, duplicates):
    inputs, (expected_a, expected_b, expected_controls) = full_banks_case(duplicates)
    state, error, jobs = pressure_executable(inputs)
    np.testing.assert_array_equal(state.a, expected_a)
    np.testing.assert_array_equal(state.b, expected_b)
    np.testing.assert_array_equal(state.controls, expected_controls)
    np.testing.assert_array_equal(error[:, 0, 0], 0 if duplicates else 1)
    np.testing.assert_array_equal(jobs, 0)
    np.testing.assert_array_equal(state.threshold_active[:, 0, 0], 1)
    np.testing.assert_array_equal(state.threshold_b[:, 0, 0], 2 if duplicates else 1)
    np.testing.assert_array_equal(state.threshold_b[:, 1, 0], 1)
    np.testing.assert_array_equal(state.epoch[:, :, 0], np.tile([0, 1, 0, 0], (RANKS, 1)))
