"""One S3 ring must deduplicate across its independently padded S2 slots."""
import jax
import jax.numpy as jnp
import numpy as np
import os
import pytest
import subprocess


def inputs():
    slots, parents, moves, width = 3, 3, 24, 128
    words = np.zeros((slots, 8, width), np.uint32)
    for slot in range(slots):
        words[slot, 0] = slot * 1000 + np.arange(width, dtype=np.uint32)
        words[slot, 4] = slot * parents + np.arange(width, dtype=np.uint32) // moves
        words[slot, 6] = 4
        words[slot, 7] = np.arange(width, dtype=np.uint32) % moves
    # Same hash in different slots: lower score wins even though it arrives later.
    words[1, :4, 0] = words[0, :4, 1]
    words[1, 6, 0] = 2
    # Same hash and score: the earlier ring payload wins.
    words[2, :4, 0] = words[0, :4, 2]
    # A rejected score and tempting values in the padded/unused tails.
    words[0, 6, 3] = 7
    words[:, 6, 72:] = 0
    counts = np.zeros((1, 128), np.uint32)
    counts[0, :slots] = [3, 2, 1]
    errors = np.zeros((1, 128), np.uint32)
    return words, counts, errors, np.array([5], np.uint32), parents, moves


def oracle(words, counts, threshold, parents, moves):
    candidates = []
    for slot in range(words.shape[0]):
        for lane in range(int(counts[0, slot]) * moves):
            row = words[slot, :, lane]
            if row[6] <= threshold:
                candidates.append((row.copy(), slot * parents * moves + lane))
    candidates.sort(key=lambda item: (tuple(map(int, item[0][[3, 2, 1, 0]])),
                                      int(item[0][6]), item[1]))
    winners, seen = [], set()
    for row, payload in candidates:
        key = tuple(map(int, row[:4]))
        if key not in seen:
            winners.append((row, payload))
            seen.add(key)
    return winners


def test_ring_deduplicates_across_slots_and_preserves_logical_payload_ids():
    from tpu_beam_search.beam_ring_accumulator import pallas_ring_stream3_dedup
    words, counts, errors, threshold, parents, moves = inputs()
    result, payload, count, error = pallas_ring_stream3_dedup(
        *(jnp.asarray(x) for x in (words, counts, errors, threshold)),
        parent_batch=parents, move_count=moves, interpret=True)
    winners = oracle(words, counts, int(threshold[0]), parents, moves)
    assert int(count[0, 0]) == len(winners)
    assert not np.asarray(error).any()
    np.testing.assert_array_equal(np.asarray(result)[:, :len(winners)].T,
                                  np.stack([row for row, _ in winners]))
    np.testing.assert_array_equal(np.asarray(payload)[0, :len(winners)],
                                  [index for _, index in winners])
    np.testing.assert_array_equal(np.asarray(result)[6, len(winners):], 0xffffffff)
    np.testing.assert_array_equal(np.asarray(result)[[0, 1, 2, 3, 4, 5, 7], len(winners):], 0)


@pytest.mark.parametrize('kind', ['bad_parent_count', 'slot_error', 'empty'])
def test_ring_rejects_all_slots_on_error_and_handles_empty(kind):
    from tpu_beam_search.beam_ring_accumulator import pallas_ring_stream3_dedup
    words, counts, errors, threshold, parents, moves = inputs()
    if kind == 'bad_parent_count':
        counts[0, 1] = np.uint32(0xffffffff)
    elif kind == 'slot_error':
        errors[0, 1] = 1
    else:
        counts[:] = 0
    result, payload, count, error = pallas_ring_stream3_dedup(
        *(jnp.asarray(x) for x in (words, counts, errors, threshold)),
        parent_batch=parents, move_count=moves, interpret=True)
    assert int(count[0, 0]) == 0
    assert int(error[0, 0]) == (kind != 'empty')
    np.testing.assert_array_equal(np.asarray(result)[6], 0xffffffff)
    np.testing.assert_array_equal(np.asarray(result)[[0, 1, 2, 3, 4, 5, 7]], 0)
    np.testing.assert_array_equal(payload, 0)


def test_ring_abstractly_lowers_for_v5e():
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from tpu_beam_search.beam_ring_accumulator import pallas_ring_stream3_dedup
    mesh = AbstractMesh((1,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    sharding = NamedSharding(mesh, PartitionSpec())
    shapes = ((3, 8, 128), (1, 128), (1, 128), (1,))
    arguments = tuple(jax.ShapeDtypeStruct(shape, jnp.uint32, sharding=sharding) for shape in shapes)
    with jax.sharding.use_abstract_mesh(mesh):
        fn = jax.jit(lambda *args: pallas_ring_stream3_dedup(*args, parent_batch=3, move_count=24))
        ir = fn.trace(*arguments).lower(lowering_platforms=('tpu',)).as_text()
    assert 'tpu_custom_call' in ir and 'beam_ring_prepare' in ir


@pytest.mark.skipif(not os.environ.get('BEAM_SOURCE_ORACLE'), reason='native CPU oracle not configured')
def test_whole_ring_matches_original_stream3_cpu_helper():
    from tpu_beam_search.beam_ring_accumulator import pallas_ring_stream3_dedup
    words, counts, errors, threshold, parents, moves = inputs()
    records = []
    for slot in range(words.shape[0]):
        for lane in range(int(counts[0, slot]) * moves):
            records.append([*map(int, words[slot, :, lane]), slot * parents * moves + lane])
    tokens = [len(records), int(threshold[0]), 0, 1, *np.asarray(records, np.uint64).ravel()]
    run = subprocess.run([os.environ['BEAM_SOURCE_ORACLE'], 'stream3'],
        input=' '.join(map(str, tokens)), text=True, capture_output=True, check=True, timeout=30)
    lines = run.stdout.splitlines()
    expected = np.array([list(map(int, row.split())) for row in lines[4:]], dtype=np.uint32).reshape(-1, 8)
    result, _, count, error = pallas_ring_stream3_dedup(
        *(jnp.asarray(x) for x in (words, counts, errors, threshold)),
        parent_batch=parents, move_count=moves, interpret=True)
    assert not np.asarray(error).any() and int(count[0, 0]) == len(expected)
    np.testing.assert_array_equal(np.asarray(result)[:, :len(expected)].T, expected)
