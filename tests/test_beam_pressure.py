"""Collectively selected request 2 cleans both banks around exact publication."""
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest


MAX = 0xffffffff


def _pair(a_rows, b_rows, clean=(0, 0), *, capacity=128, bins=16):
    banks = []
    control = np.zeros((8, 128), np.uint32)
    for bank, rows in enumerate((a_rows, b_rows)):
        records = np.full((8, capacity), 91 + bank, np.uint32)
        records[6] = 0  # live-looking tail deliberately excluded by counts
        if rows:
            records[:, :len(rows)] = np.asarray(rows, np.uint32).T
        banks.append(records)
        control[bank, 0] = clean[bank]
        control[bank + 2, 0] = len(rows) - clean[bank]
    control[6, 0] = 1
    versions = np.zeros((1, 128), np.uint32)
    versions[0, :2] = [0, 1]
    hist = tuple(np.full((1, (bins + 127) // 128 * 128), 99, np.uint32) for _ in range(2))
    return (*banks, control, hist, hist, versions)


def _inputs(pairs, beam, prior):
    slots = np.full((2, 128), 37, np.uint32)
    old = slots.copy()
    old[:, 0] = prior
    active = np.zeros((1, 128), np.uint32)
    active[0, 0] = 1
    epoch = np.zeros((4, 128), np.uint32)
    epoch[:, 0] = [19, 6, 2, 2]
    k = np.zeros((2, 128), np.uint32)
    k[:, 0] = beam & MAX, beam >> 32
    return pairs, epoch, (slots, old, active), k


def _meta(key, score, parent=0):
    return [key, 0, 0, 0, parent, 0, score, 0]


@pytest.fixture(scope='module', params=[False, True], ids=['sorted', 'scatter'])
def pressure(request):
    from tpu_beam_search.beam_pressure import make_pressure_service_call
    return jax.jit(make_pressure_service_call(SimpleNamespace(size=1), bins=16, interpret=True,
                                              experimental_scatter_histogram=request.param))


@pytest.mark.parametrize('beam,prior,expected', [
    (3, (MAX, 0), (2, 1)),  # conservative max(CDF_A,CDF_B) reaches 3 at 7
    (4, (MAX, 0), (7, 1)),  # a physical sum double-counts hash 1 at score 4
    (8, (MAX, 0), (MAX, 0)),
    (3, (1, 1), (1, 1)),  # first flush must apply the initialized earlier cutoff
])
def test_both_pressure_flushes_publish_separate_banks_and_histogram_versions(
        pressure, beam, prior, expected):
    a = [_meta(3, 7), _meta(2, 3), _meta(2, 1, 9), _meta(1, 4), _meta(6, MAX), _meta(7, 19)]
    b = [_meta(5, 7), _meta(4, 2), _meta(1, 0)]
    pairs = (_pair(a, b, clean=(1, 2)), _pair([], []))
    updated, epoch, slots, error = jax.device_get(pressure(*_inputs(pairs, beam, prior)))
    assert not error.any()
    np.testing.assert_array_equal(epoch[:, 0], [0, 7, 0, 0])
    np.testing.assert_array_equal(slots[0][:, 0], expected)
    np.testing.assert_array_equal(slots[1][:, 0], prior)
    assert int(slots[2][0, 0]) == 0
    for i, pair in enumerate(updated):
        pa, pb, control, ha, hb, active = pair
        np.testing.assert_array_equal(control[2:, 0], [0, 0, 0, 0, 1, 0])
        np.testing.assert_array_equal(active, pairs[i][-1])
        for bank, winners in enumerate(([_meta(1, 4), _meta(2, 1, 9), _meta(3, 7), _meta(7, 19)],
                                       [_meta(1, 0), _meta(4, 2), _meta(5, 7)])):
            before = [r for r in winners if r[6] <= prior[0]] if i == 0 else []
            after = [r for r in before if r[6] <= expected[0]]
            assert control[bank, 0] == len(after)
            np.testing.assert_array_equal((pa, pb)[bank][:, :len(after)].T,
                                          np.asarray(after, np.uint32).reshape(-1, 8))
            for version, rows in ((1 - bank, before), (bank, after)):
                histogram = np.zeros(128, np.uint32)
                for row in rows:
                    if row[6] < 16:
                        histogram[row[6]] += 1
                np.testing.assert_array_equal((ha, hb)[version][bank][0], histogram)


def test_sorted_bank_search_matches_native_cuda_pressure_histograms():
    from tpu_beam_search.beam_pressure import _union_scores
    fixture = Path(__file__).with_name('fixtures') / 'cuda_logical_union' / 'one_rank.json'
    cases = json.loads(fixture.read_text(encoding='utf-8'))
    bins = cases['score_bin_count']

    @jax.jit
    def scores(a, b, control):
        return jnp.concatenate((_union_scores(a, b, control, bank=0, interpret=True),
                                _union_scores(b, a, control, bank=1, interpret=True))).reshape(-1)

    for case in cases['cases']:
        native = case['cuda']
        clean = (len(native['a']), len(native['b']))
        a, b, controls, *_ = _pair(native['a'], native['b'], clean,
                                    capacity=cases['capacity_per_physical_bank'])
        values = np.asarray(scores(a, b, controls))
        keys, counts = np.unique(values[values < bins], return_counts=True)
        assert list(map(list, zip(keys, counts))) == native['pressure_hist'], case['name']


def test_pressure_hash_search_crosses_physical_tiles_and_uses_all_four_words():
    from tpu_beam_search.beam_pressure import _union_scores
    # Four consecutive keys differ only in the least-significant word. The
    # most-significant word crosses the signed boundary in the middle.
    def row(i, bank):
        return [i % 4, ((i // 4) % 16) * 0x10000000, i // 64, 0x7fffffff + i // 256,
                0, 0, (i * 7 + 13 * bank) % 251, 0]
    inputs = [[row(i, 0) for i in range(389)], [row(i, 1) for i in range(133, 493)]]
    counts = tuple(map(len, inputs))
    a, b, control, *_ = _pair(*inputs, counts, capacity=512)
    def compare(a, b, control):
        return (_union_scores(a, b, control, bank=0, interpret=True),
                _union_scores(b, a, control, bank=1, interpret=True))
    got = jax.device_get(jax.jit(compare)(a, b, control))
    expected = np.full((2, 512), MAX, np.uint32)
    for i in range(493):
        if i < 389:
            expected[0, i] = min(row(i, 0)[6], row(i, 1)[6]) if i >= 133 else row(i, 0)[6]
        else:
            expected[1, i - 133] = row(i, 1)[6]
    np.testing.assert_array_equal(np.concatenate(got), expected)


_PRESSURE_CAPTURE = json.loads((Path(__file__).with_name('fixtures') / 'cuda_pressure' /
                                'one_rank.json').read_text(encoding='utf-8'))


@pytest.fixture(scope='module', params=[False, True], ids=['sorted', 'scatter'])
def native_replay(request):
    from tpu_beam_search.beam_pressure import (
        _make_physical_flush, _union_scores, make_pressure_service_call)
    bins = _PRESSURE_CAPTURE['score_bin_count']
    flush = _make_physical_flush(bins=bins, interpret=True, experimental_scatter_histogram=request.param)
    call = make_pressure_service_call(SimpleNamespace(size=1), bins=bins, interpret=True,
                                      experimental_scatter_histogram=request.param)

    @jax.jit
    def replay(pairs, epoch, slots, beam):
        before, jobs = flush(pairs, epoch, slots)
        a, b, control, *_ = before[0]
        scores = jnp.concatenate((_union_scores(a, b, control, bank=0, interpret=True),
                                  _union_scores(b, a, control, bank=1, interpret=True)))
        return before[0], jobs, scores, call(pairs, epoch, slots, beam)
    return replay


@pytest.mark.parametrize('case', [
    case for case in _PRESSURE_CAPTURE['cases']['pressure'] if case['input']['agreed'] == 2
], ids=lambda case: case['name'])
def test_pressure_sweeps_match_native_cuda_records_counts_slots_and_histograms(case, native_replay):
    given, native = case['input'], case['cuda']
    bins = _PRESSURE_CAPTURE['score_bin_count']
    rows = [given['clean_' + bank] + given['dirty_' + bank] for bank in ('a', 'b')]
    clean = tuple(len(given['clean_' + bank]) for bank in ('a', 'b'))
    pair = _pair(*rows, clean, capacity=_PRESSURE_CAPTURE['capacity_per_physical_bank'], bins=bins)
    pair[-1][0, :2] = [1, 0]
    args = _inputs((pair,), given['beam'], (given['prior'], given['initialized']))
    _, epoch, (_, current, index), beam = args
    epoch[0, 0] = given['jobs']
    index[0, 0] = 0
    inactive = np.zeros_like(current)
    inactive[0, 0] = MAX
    before, jobs, scores, (after, next_epoch, slots, error) = jax.device_get(
        native_replay((pair,), epoch, (current, inactive, index), beam))
    width = (bins + 127) // 128 * 128

    def expected_histogram(stage, bank):
        result = np.zeros(width, np.uint32)
        for key, mass in native[stage + '_' + bank + '_hist']:
            result[key] = mass
        return result

    for stage, state in (('pre', before), ('post', after[0])):
        a, b, ctrl, ha, hb, versions = state
        np.testing.assert_array_equal(ctrl[:4, 0], native[stage + '_counts'])
        np.testing.assert_array_equal(ctrl[4:, 0], [0, 0, 1, 0])
        np.testing.assert_array_equal(versions[0, :2], native[stage + '_active'])
        for i, bank in enumerate(('a', 'b')):
            n = int(ctrl[i, 0] + ctrl[i + 2, 0])
            np.testing.assert_array_equal((a, b)[i][:, :n].T,
                np.asarray(native[stage + '_' + bank + '_rows'], np.uint32).reshape(-1, 8))
            active = int(versions[0, i])
            np.testing.assert_array_equal((ha, hb)[active][i][0], expected_histogram(stage, bank))
            if stage == 'post':
                np.testing.assert_array_equal((ha, hb)[1 - active][i][0], expected_histogram('pre', bank))
    keys, counts = np.unique(scores[scores < bins], return_counts=True)
    assert list(map(list, zip(keys, counts))) == native['published_input_hist']
    published = int(slots[2][0, 0])
    np.testing.assert_array_equal([*slots[published][:, 0], published], native['threshold'])
    np.testing.assert_array_equal(slots[0], current)
    np.testing.assert_array_equal(jobs[:, 0], [given['jobs'] + 2, 6, 2, 2])
    np.testing.assert_array_equal(next_epoch[:, 0], [0, 7, 0, 0])
    assert not error.any()


def test_full_pressure_service_lowers_for_eight_v5e_ranks_and_production_bins():
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from tpu_beam_search.beam_pressure import make_pressure_service_call
    bins = 307201
    mesh = AbstractMesh((8,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    local_shapes = _inputs((_pair([], [], capacity=16384, bins=bins),), 1, (MAX, 0))
    specs = jax.tree.map(lambda _: part, local_shapes)
    with jax.sharding.use_abstract_mesh(mesh):
        pressure = make_pressure_service_call(mesh, bins=bins)
        def local(*inputs):
            values = pressure(*jax.tree.map(lambda v: v[0], inputs))
            return jax.tree.map(lambda v: v[None], values)
        call = jax.shard_map(local, mesh=mesh, in_specs=specs, out_specs=specs[:3] + (part,),
                             check_vma=False)
        inputs = jax.tree.map(lambda v: jax.ShapeDtypeStruct((8, *v.shape), v.dtype,
                            sharding=NamedSharding(mesh, part)), local_shapes)
        ir = jax.jit(call).trace(*inputs).lower(lowering_platforms=('tpu',)).as_text()
    assert 'tpu_custom_call' in ir
