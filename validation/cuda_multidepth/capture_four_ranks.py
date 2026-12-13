"""Capture sequential four-rank fixed-score depths with pinned CUDA kernels.

Four source ranks and four owner partitions run serially on one physical GPU.
The host performs the global count/prefix and routes final requests. This is
not the CUDA dispatcher, NCCL, model inference or a physical TPU execution.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'validation'),
                str(ROOT / 'validation/cuda_logical_union')]
from capture import native_case
from compare_many_moves_four_ranks import owner_for
from tpu_beam_search.native_artifacts import make_zobrist_words

RUN = ROOT / 'test_results/cuda-multidepth-four-ranks-20261115'
BUILD = ROOT / '.local/cuda_multidepth_4fad51'
S2S3, UNION, FINAL = (BUILD / 's2s3_route_oracle.exe', BUILD / 'union_oracle.exe',
                       BUILD / 'final_oracle.exe')
RANKS, CAPACITY, BATCH, MOVES, BEAM, DEPTHS = 4, 64, 4, 2, 192, 3
WIDTH, CLASSES = 128, 16


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def key_of(state, table):
    addresses = np.arange(WIDTH) * CLASSES + state.astype(np.int64)
    return tuple(map(int, np.bitwise_xor.reduce(table[:, addresses], axis=1)))


def row_order(row):
    return row[6], row[4] | (row[5] << 32), row[7]


def native_hash_order(row):
    return (row[7] >> 8) & 255, row[3], row[2], row[1], row[0]


def fixture():
    rng = np.random.default_rng(2026111531)
    parents = np.zeros((RANKS, CAPACITY, WIDTH), np.uint8)
    for rank in range(RANKS):
        for parent in range(CAPACITY):
            parents[rank, parent, :16] = rng.permutation(16)
    # Duplicate and near-duplicate roots on separate source ranks/batches.
    parents[1, 0] = parents[0, 0]
    parents[2, 11] = parents[0, 17]
    parents[2, 31] = parents[1, 23]
    counts = np.asarray([64, 64, 48, 0], np.uint32)
    moves = np.broadcast_to(np.arange(WIDTH, dtype=np.uint8), (MOVES, WIDTH)).copy()
    moves[0, :16] = np.roll(np.arange(16, dtype=np.uint8), -1)
    moves[1, :16] = np.roll(np.arange(16, dtype=np.uint8), 1)
    goal = np.zeros(WIDTH, np.uint8)
    goal[:16] = np.arange(16, dtype=np.uint8)
    zobrist = make_zobrist_words(16, CLASSES, seed=2026111532)
    return parents, counts, moves, goal, zobrist


def scores_for(depth):
    result = np.zeros((RANKS, CAPACITY, MOVES), dtype='<u4')
    for rank in range(RANKS):
        for parent in range(CAPACITY):
            for move in range(MOVES):
                result[rank, parent, move] = (parent * 7 + rank * 11 + move * 3 + depth * 5) % 23
    return result


def capture_source(depth, rank, parents, counts, moves, goal, zobrist, scores):
    table = np.zeros((WIDTH, WIDTH, 4), dtype='<u4')
    table[:, :CLASSES, :] = zobrist.reshape(4, WIDTH, CLASSES).transpose(1, 2, 0)
    payload = (b'TBSDEP01' + struct.pack('<4I', CAPACITY, int(counts[rank]), BATCH, depth)
               + parents[rank].tobytes() + moves.tobytes() + goal.tobytes()
               + table.tobytes() + scores[rank].tobytes())
    input_path = RUN / f'd{depth}-rank{rank}-s2s3.bin'
    with input_path.open('xb') as stream:
        stream.write(payload)
    process = subprocess.run([str(S2S3), str(input_path), str(rank)],
                             check=True, capture_output=True, text=True)
    result = json.loads(process.stdout)
    output_path = RUN / f'd{depth}-rank{rank}-s2s3.json'
    with output_path.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    assert len(result['batches']) == CAPACITY // BATCH
    for batch in result['batches']:
        base, count = batch['base'], batch['count']
        assert count == max(0, min(BATCH, int(counts[rank]) - base))
        assert batch['solved_count'] == batch['solved_overflow'] == 0
        expected_hashes, expected = [], {}
        for offset in range(count):
            parent = base + offset
            for move in range(MOVES):
                state = parents[rank, parent, moves[move]]
                assert not np.array_equal(state, goal)
                key = key_of(state, zobrist)
                expected_hashes.append(list(key))
                score = int(scores[rank, parent, move])
                route = (rank << 16) | (owner_for(key) << 8) | move
                row = [*key, parent, 0, score, route]
                local_order = (score, offset * MOVES + move)
                if key not in expected or local_order < expected[key][0]:
                    expected[key] = (local_order, row)
        assert batch['hashes'] == expected_hashes
        observed = batch['records'] + batch['remote']
        assert len(observed) == len(expected)
        assert {tuple(row[:4]): row for row in observed} == {
            key: value[1] for key, value in expected.items()}
    return result


def capture_owner_unions(depth, sources):
    banks = [[[], []] for _ in range(RANKS)]
    for source, result in enumerate(sources):
        for batch_index, batch in enumerate(result['batches']):
            for row in batch['records'] + batch['remote']:
                owner = (row[7] >> 8) & 255
                assert owner == owner_for(tuple(row[:4]))
                banks[owner][(source + batch_index) % 2].append(row)
    all_rows, cases = [], []
    for owner, (a, b) in enumerate(banks):
        assert len(a) <= 128 and len(b) <= 128, (depth, owner, len(a), len(b))
        case = native_case(UNION, f'd{depth}-owner{owner}', BEAM, a, b)
        expected = {}
        for row in a + b:
            key = tuple(row[:4])
            if key not in expected or row_order(row) < row_order(expected[key]):
                expected[key] = row
        native = {tuple(row[:4]): row for row in case['cuda']['union']}
        assert native == expected
        all_rows.extend(native.values())
        cases.append(case)
    assert len({tuple(row[:4]) for row in all_rows}) == len(all_rows)
    assert len(all_rows) >= BEAM
    cutoff = sorted(row[6] for row in all_rows)[BEAM - 1]
    less = sorted((row for row in all_rows if row[6] < cutoff), key=native_hash_order)
    equal = sorted((row for row in all_rows if row[6] == cutoff), key=native_hash_order)
    selected = less + equal[:BEAM - len(less)]
    assert len(selected) == BEAM and 0 < BEAM - len(less) < len(equal)
    return selected, {'cutoff': cutoff, 'less': len(less), 'equal': len(equal),
                      'equal_kept': BEAM - len(less), 'owner_cases': cases}


def capture_materialization(depth, parents, moves, selected):
    frontier = np.zeros((RANKS, CAPACITY, WIDTH), np.uint8)
    history = np.zeros((RANKS, CAPACITY, 2), np.uint32)
    for source in range(RANKS):
        items = [(index, row) for index, row in enumerate(selected) if row[7] >> 16 == source]
        requests = bytearray()
        for index, row in items:
            target, slot = divmod(index, BEAM // RANKS)
            requests.extend(struct.pack('<QIHBx', row[4] | row[5] << 32, slot, target, row[7] & 255))
        input_path = RUN / f'd{depth}-rank{source}-final.bin'
        output_path = RUN / f'd{depth}-rank{source}-responses.bin'
        with input_path.open('xb') as stream:
            stream.write(b'TFIN0001' + struct.pack('<6I', CAPACITY, len(items), MOVES, 120, WIDTH,
                                                   BEAM // RANKS)
                         + parents[source].tobytes() + requests + moves.tobytes())
        subprocess.run([str(FINAL), str(input_path), str(output_path)],
                       capture_output=True, text=True, check=True)
        raw = np.frombuffer(output_path.read_bytes(), np.uint8).reshape(-1, WIDTH)
        assert len(raw) == len(items)
        for (index, row), response in zip(items, raw, strict=True):
            target, slot = divmod(index, BEAM // RANKS)
            expected = parents[source, row[4], moves[row[7] & 255]]
            np.testing.assert_array_equal(response[:120], expected[:120])
            assert int.from_bytes(response[120:124], 'little') == slot
            frontier[target, slot, :120] = response[:120]
            history[target, slot] = [row[4], row[7]]
    return frontier, history


def main():
    RUN.mkdir(parents=True, exist_ok=False)
    parents, counts, moves, goal, zobrist = fixture()
    roots = parents.copy()
    saved = {'moves': moves, 'goal': goal, 'zobrist': zobrist}
    summaries, histories = [], []
    for depth in range(1, DEPTHS + 1):
        scores = scores_for(depth)
        saved[f'd{depth}_parents'] = parents.copy()
        saved[f'd{depth}_counts'] = counts.copy()
        saved[f'd{depth}_scores'] = scores.copy()
        sources = [capture_source(depth, rank, parents, counts, moves, goal, zobrist, scores)
                   for rank in range(RANKS)]
        selected, details = capture_owner_unions(depth, sources)
        frontier, history = capture_materialization(depth, parents, moves, selected)
        saved[f'd{depth}_frontier'] = frontier.copy()
        saved[f'd{depth}_history'] = history.copy()
        histories.append(history)
        summaries.append({'depth': depth, 'counts': counts.tolist(), 'selected': selected, **details})
        print(f"depth {depth}: counts {counts.tolist()}, cutoff {details['cutoff']}, "
              f"less {details['less']}, equal {details['equal']}, kept {details['equal_kept']}",
              flush=True)
        parents, counts = frontier, np.full(RANKS, BEAM // RANKS, np.uint32)

    for rank in range(RANKS):
        for index in range(BEAM // RANKS):
            cursor_rank, cursor_index, reverse_moves = rank, index, []
            for history in reversed(histories):
                parent, route = map(int, history[cursor_rank, cursor_index])
                reverse_moves.append(route & 255)
                cursor_rank, cursor_index = route >> 16, parent
            state = roots[cursor_rank, cursor_index]
            for move in reversed(reverse_moves):
                state = state[moves[move]]
            np.testing.assert_array_equal(state, parents[rank, index])
    np.savez_compressed(RUN / 'fixture.npz', **saved)
    (RUN / 'depths.json').write_text(json.dumps(summaries, indent=2) + '\n', encoding='utf-8')
    files = sorted(p for p in RUN.iterdir() if p.is_file())
    source_paths = [Path(__file__), S2S3, UNION, FINAL,
                    ROOT / 'validation/cuda_multidepth/s2s3_route_oracle.cu',
                    ROOT / 'validation/cuda_logical_union/oracle.cu',
                    ROOT / 'validation/cuda_final_oracle.cu']
    source_paths += [ROOT / '.local/multigpu-4fad51-source/cuda' / (name + '.cu')
                     for name in ('stream2', 'stream3', 'stream4', 'threshold', 'final_materialize')]
    receipt = {'status': 'passed', 'scope': __doc__,
               'cuda_commit': '4fad51d7a9dfccb5938ca1a1249f3d6e2b95f494',
               'capacity_per_rank': CAPACITY, 'parent_batch': BATCH,
               'beam': BEAM, 'depths': DEPTHS,
               'files_sha256': {p.name: digest(p) for p in files},
               'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in source_paths}}
    with (RUN / 'cuda-capture.json').open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, indent=2)
        stream.write('\n')
    print('CUDA and independent host replay verified at all three depths', flush=True)


if __name__ == '__main__':
    main()
