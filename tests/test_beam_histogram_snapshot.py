import importlib.util
import jax
import numpy as np
import jax.numpy as jnp
import pytest


def test_committed_histogram_snapshot_selects_active_and_preserves_uint64_carry():
    assert importlib.util.find_spec('tpu_beam_search.beam_histogram_snapshot') is not None
    from tpu_beam_search.beam_histogram_snapshot import pallas_sum_committed_histograms
    a,b = np.zeros((8,256),np.uint32),np.zeros((8,256),np.uint32)
    active = np.zeros((1,128),np.uint32)
    active[0,:8] = [0,1,0,1,0,1,0,1]
    for rank in range(8):
        chosen,other = (a,b) if rank%2 == 0 else (b,a)
        chosen[rank,0] = 0xffffffff
        chosen[rank,128] = rank+1
        other[rank] = 12345
    result = pallas_sum_committed_histograms(*map(jnp.asarray,(a,b,active)),interpret=True)
    expected = np.zeros((2,256),np.uint32)
    expected[:,0] = (0xfffffff8,7)
    expected[0,128] = 36
    np.testing.assert_array_equal(result,expected)


def test_periodic_histogram_uses_max_cdf_for_overlapping_ab_banks():
    from tpu_beam_search.beam_histogram_snapshot import pallas_conservative_union_histogram
    a,b = np.zeros((4,256),np.uint32),np.zeros((4,256),np.uint32)
    active = np.zeros((1,128),np.uint32)
    active[0,:4] = [0,1,1,0]
    # Shard 0: A and B overlap by hash, so max-CDF is 5 at score 2
    # and 7 at score 4, rather than summing the banks to 13.
    a[0,2],a[0,4] = 3,4
    b[1,2],b[1,4] = 5,1
    # Shard 1 exercises the opposite active-version selection.
    b[2,1],b[2,3] = 2,3
    a[3,1],a[3,3] = 4,1
    actual = pallas_conservative_union_histogram(
        *map(jnp.asarray,(a,b,active)),interpret=True)
    expected = np.zeros((2,256),np.uint32)
    expected[0,1],expected[0,2],expected[0,3],expected[0,4] = 4,5,1,2
    np.testing.assert_array_equal(actual,expected)


def test_periodic_union_histogram_matches_cpu_oracle_for_many_shards():
    from tpu_beam_search import beam_histogram_snapshot as histogram_snapshot

    for shards in (5, 127):
        width = 256
        a = np.zeros((2 * shards, width), np.uint32)
        b = np.zeros_like(a)
        active = np.zeros((1, 256 if shards > 64 else 128), np.uint32)
        for shard in range(shards):
            a[2 * shard, [1, 128]] = [shard % 5 + 1, shard % 2]
            b[2 * shard, [1, 128]] = [shard % 3 + 2, (shard + 1) % 3]
            a[2 * shard + 1, [2, 255]] = [shard % 4 + 1, shard % 3]
            b[2 * shard + 1, [2, 255]] = [shard % 6 + 1, (shard + 2) % 4]
            active[0, 2 * shard] = shard % 2
            active[0, 2 * shard + 1] = (shard + 1) % 2

        expected = np.zeros((2, width), np.uint32)
        for shard in range(shards):
            bank_a = b if active[0, 2 * shard] else a
            bank_b = b if active[0, 2 * shard + 1] else a
            cdf_a = np.cumsum(bank_a[2 * shard], dtype=np.uint32)
            cdf_b = np.cumsum(bank_b[2 * shard + 1], dtype=np.uint32)
            cdf = np.maximum(cdf_a, cdf_b)
            expected[0] += cdf - np.concatenate((np.zeros((1,), np.uint32), cdf[:-1]))

        actual = histogram_snapshot.pallas_conservative_union_histogram(
            jnp.asarray(a), jnp.asarray(b), jnp.asarray(active), interpret=True)
        np.testing.assert_array_equal(actual, expected)


def test_compact_periodic_snapshot_uses_active_order_statistics_and_masks_stale_keys():
    from tpu_beam_search.beam_histogram_snapshot import conservative_score_prefix_histogram

    a = np.zeros((254, 256), np.uint32)
    b = np.zeros_like(a)
    active = np.zeros((1, 256), np.uint32)
    active[0, [1, 252]] = 1
    a[0, :3], a[0, 128] = [1, 1, 10], 3
    b[1, :4], b[1, 128] = [2, 2, 2, 2], 4
    b[252, :2], b[252, 128] = [7, 18], 2
    b[0, 128], a[1, 128], a[252, 128], b[253, 128] = [50, 60, 70, 80]
    expected = np.zeros((2, 128), np.uint32)
    expected[0, [1, 2, 7, 18]] = [2, 2, 1, 1]
    actual = conservative_score_prefix_histogram(*map(jnp.asarray, (a, b, active)), bins=32)
    np.testing.assert_array_equal(actual, expected)


def test_compact_periodic_threshold_agrees_on_four_cpu_ranks():
    from jax.sharding import Mesh, PartitionSpec as P
    from tpu_beam_search.beam_histogram_snapshot import compact_periodic_threshold

    devices = jax.devices('cpu')[:4]
    if len(devices) != 4:
        pytest.skip('requires four CPU devices to exercise the threshold collective')
    mesh = Mesh(np.asarray(devices), ('core',))
    bins, capacity = 131, 256
    a = np.zeros((4, 4, capacity + 128), np.uint32)
    b = np.zeros_like(a)
    active = np.zeros((4, 1, 128), np.uint32)
    active[:, 0, :4] = [[0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0]]
    rows = (
        ([1, 1, 129, bins], [2, 2, 2, 2], [5, 128, bins, 0xffffffff], []),
        ([], [], [], []),
        ([2, 8, 130], [1, 130], [], []),
        ([], [], [129] * 128 + [130] * 128, [4]),
    )
    for rank, prefix_rows in enumerate(rows):
        for row, keys in enumerate(prefix_rows):
            chosen, stale = (b, a) if active[rank, 0, row] else (a, b)
            chosen[rank, row, :len(keys)] = keys
            chosen[rank, row, capacity] = len(keys)
            stale[rank, row, capacity] = capacity

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=(P('core'), P('core'), P('core'), P(), P()),
                   out_specs=P('core'), check_vma=False)
    def run(a, b, active, beam, prior):
        return compact_periodic_threshold(
            a[0], b[0], active[0], beam, prior, bins=bins, axis_name='core')[None]

    # Global CDF at scores 1, 2, 4, 5, 8, 128, 129 and 130 is
    # 3, 5, 6, 7, 8, 9, 136 and 265 after taking max(A, B) within each shard.
    for beam_words, prior_words, expected_words in (
        ((0, 0), (20, 0), (0, 1)),
        ((4, 0), (20, 0), (2, 1)),
        ((5, 0), (20, 0), (2, 1)),
        ((136, 0), (20, 0), (129, 1)),
        ((137, 0), (20, 0), (130, 1)),
        ((265, 0), (20, 0), (130, 1)),
        ((266, 0), (20, 0), (0xffffffff, 0)),
        ((266, 0), (7, 1), (7, 1)),
        ((136, 0), (8, 1), (8, 1)),
        ((0xffffffff, 0), (20, 0), (0xffffffff, 0)),
        ((0, 1), (20, 0), (0xffffffff, 0)),
    ):
        beam = np.full((2, 128), 0xffffffff, np.uint32)
        prior = beam.copy()
        beam[:, 0], prior[:, 0] = beam_words, prior_words
        expected = np.zeros((4, 2, 128), np.uint32)
        expected[:, :, 0] = expected_words
        np.testing.assert_array_equal(run(a, b, active, beam, prior), expected)


def test_compact_periodic_snapshot_bounds_work_from_active_counts(monkeypatch):
    from tpu_beam_search import beam_histogram_snapshot as snapshot

    capacity, bins, width = 65536, 31, 128
    active = np.zeros((1, 128), np.uint32)
    active[0, :4] = [0, 1, 1, 0]
    selected_branches = []
    switch = jax.lax.switch

    def record_switch(index, branches, *operands):
        jax.debug.callback(lambda value: selected_branches.append(int(value)), index)
        return switch(index, branches, *operands)

    monkeypatch.setattr(snapshot.lax, 'switch', record_switch)
    compute = jax.jit(lambda a, b, use: snapshot.conservative_score_prefix_histogram(
        a, b, use, bins=bins))
    counts_and_branches = ((0, 0), (128, 1), (129, 2), (1024, 2), (1025, 3),
                           (8192, 3), (8193, 4), (16384, 4), (16385, 5),
                           (capacity, 5), (capacity + 1, 5))
    scores = np.arange(capacity, dtype=np.uint32) // 3001 + 1
    for count, _ in counts_and_branches:
        a = np.zeros((4, capacity + 128), np.uint32)
        b = np.zeros_like(a)
        row_counts = (count, max(count - 17, 0), count // 2, count // 3)
        oracle = []
        for row, (chosen, stale) in enumerate(((a, b), (b, a), (b, a), (a, b))):
            live = min(row_counts[row], capacity)
            # Repeat tied scores and give one row out-of-bin values.
            keys = scores[:live] + np.uint32(row if row != 2 else bins)
            chosen[row, :live] = keys
            chosen[row, capacity] = row_counts[row]
            stale[row, capacity] = np.uint32(0xffffffff)
            cells = np.bincount(keys[keys < bins], minlength=width)
            oracle.append(np.cumsum(cells))
        cdf = np.maximum(oracle[0], oracle[1]) + np.maximum(oracle[2], oracle[3])
        expected = np.zeros((2, width), np.uint32)
        expected[0] = np.diff(cdf, prepend=0)
        actual = compute(a, b, active)
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == jnp.uint32

    jax.effects_barrier()
    assert selected_branches == [branch for _, branch in counts_and_branches]


def test_periodic_union_histogram_sums_shards_with_uint64_carry():
    from tpu_beam_search.beam_histogram_snapshot import pallas_conservative_union_histogram

    a = np.zeros((8, 128), np.uint32)
    b = np.zeros_like(a)
    active = np.zeros((1, 128), np.uint32)
    for shard in range(4):
        a[2 * shard, 1] = np.uint32(0xffffffff)
        a[2 * shard + 1, 1] = np.uint32(0xffffffff)

    actual = pallas_conservative_union_histogram(
        jnp.asarray(a), jnp.asarray(b), jnp.asarray(active), interpret=True)

    expected = np.zeros((2, 128), np.uint32)
    expected[0, 1] = np.uint32(0xfffffffc)
    expected[1, 1] = np.uint32(3)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('shards', [1, 127])
def test_exact_pressure_histogram_deduplicates_hashes_across_ab_banks(shards):
    from tpu_beam_search.beam_histogram_snapshot import pallas_exact_bank_union_histogram
    from tpu_beam_search.beam_types import pack_candidates
    bank_a = pack_candidates([1,2,3],[10,11,12],[5,2,8],[0,1,2],capacity=128)
    bank_b = pack_candidates([1,3,4],[20,21,22],[3,7,1],[0,1,2],capacity=128)
    a = jnp.zeros((shards, 8, 128), jnp.uint32).at[-1].set(bank_a)
    b = jnp.zeros_like(a).at[-1].set(bank_b)
    controls = np.zeros((shards,8,128),np.uint32)
    controls[-1,0,0],controls[-1,1,0] = 3,3

    actual,error = pallas_exact_bank_union_histogram(
        a,b,jnp.asarray(controls),bins=10,interpret=True)

    expected = np.zeros((2,128),np.uint32)
    expected[0,[1,2,3,7]] = 1
    np.testing.assert_array_equal(actual,expected)
    assert int(error[0,0]) == 0


@pytest.mark.parametrize('strict_sorted', [False, True])
def test_exact_pressure_histogram_counts_duplicate_across_merge_tiles_once(monkeypatch, strict_sorted):
    from tpu_beam_search import beam_ab_union
    from tpu_beam_search.beam_histogram_snapshot import pallas_exact_bank_union_histogram

    a = np.zeros((1, 8, 128), np.uint32)
    b = np.zeros_like(a)
    a[0, 0] = np.arange(128, dtype=np.uint32)
    a[0, 6] = 9
    a[0, 4:6, 127] = [3, 1]
    a[0, 7, 127] = 2
    b[0, 0, :2] = [127, 256]
    b[0, :4, 2] = 0xffffffff
    b[0, 4:6, 0] = [0xffffffff, 9]
    b[0, 7, 0] = 0x010003
    b[0, 6, :3] = [2, 9, 0]
    controls = np.zeros((1, 8, 128), np.uint32)
    controls[0, :2, 0] = [128, 3]
    expected = np.zeros((2, 128), np.uint32)
    expected[0, [0, 2, 9]] = [1, 1, 128]

    # A and B's copies of hash 127 are the last and first records of
    # adjacent tiles. The final live hash uses all UINT32_MAX words.
    if strict_sorted:
        def repair_sort_is_not_traced(*args, **kwargs):
            raise AssertionError('strict sorted histogram traced the general repair sort')
        monkeypatch.setattr(beam_ab_union, 'pallas_external_stream4_dedup', repair_sort_is_not_traced)
    compute = jax.jit(lambda a, b, control: pallas_exact_bank_union_histogram(
        a, b, control, bins=10, interpret=True, strict_sorted=strict_sorted))
    unordered = b.copy()
    unordered[0, :, :2] = unordered[0, :, :2][:, ::-1]
    duplicate = b.copy()
    duplicate[0, :4, 1] = duplicate[0, :4, 0]
    for bank, invalid in ((b, False), (unordered, True), (duplicate, True)):
        histogram, error = compute(a, bank, controls)
        if strict_sorted and invalid:
            assert not np.asarray(histogram).any()
            assert int(error[0, 0]) == 1
        elif bank is duplicate:
            # Removing hash256's score9 leaves its duplicate's better score2.
            duplicate_expected = expected.copy()
            duplicate_expected[0, 9] -= 1
            np.testing.assert_array_equal(histogram, duplicate_expected)
            assert not np.asarray(error).any()
        else:
            np.testing.assert_array_equal(histogram, expected)
            assert not np.asarray(error).any()


def test_exact_pressure_histogram_rejects_clean_count_over_bank_capacity():
    from tpu_beam_search.beam_histogram_snapshot import pallas_exact_bank_union_histogram
    banks = np.zeros((2,8,128),np.uint32)
    controls = np.zeros((2,8,128),np.uint32)
    controls[:,0,0] = [1,129]
    histogram,error = pallas_exact_bank_union_histogram(
        jnp.asarray(banks),jnp.asarray(banks),jnp.asarray(controls),
        bins=8,interpret=True)
    assert not np.asarray(histogram).any()
    assert int(error[0,0]) == 1


@pytest.mark.parametrize('capacity', (65536, 131072))
def test_exact_pressure_histogram_merges_more_than_one_wide_bank(capacity):
    from tpu_beam_search.beam_histogram_snapshot import pallas_exact_bank_union_histogram

    a = np.zeros((1, 8, capacity), np.uint32)
    b = np.zeros_like(a)
    a[0, 0] = np.arange(capacity, dtype=np.uint32)
    a[0, 6] = 11
    b[0, 0, :2] = [capacity - 1, capacity]
    b[0, 6, :2] = [3, 7]
    controls = np.zeros((1, 8, 128), np.uint32)
    controls[0, :2, 0] = [capacity, 2]

    histogram, error = pallas_exact_bank_union_histogram(
        *map(jnp.asarray, (a, b, controls)), bins=16, interpret=True)
    expected = np.zeros((2, 128), np.uint32)
    expected[0, [3, 7, 11]] = [1, 1, capacity - 1]
    np.testing.assert_array_equal(histogram, expected)
    assert not np.asarray(error).any()


def test_exact_pressure_histogram_across_live_spans_and_score_limits():
    from tpu_beam_search.beam_histogram_snapshot import pallas_exact_bank_union_histogram

    capacity = 256
    a = np.zeros((3,8,capacity),np.uint32)
    b = np.zeros_like(a)
    controls = np.zeros((3,8,128),np.uint32)
    controls[:,:2,0] = [[128,0],[0,129],[capacity,4]]
    a[0,0,:128],a[0,6,:128] = np.arange(128),7
    b[1,0,:129],b[1,6,:128] = np.arange(129),8
    b[1,6,128] = 2
    a[2,0],a[2,6] = np.arange(capacity),6
    b[2,0,:4] = [0,1,256,257]
    b[2,6,:4] = [2,8,7,0xffffffff]

    histogram,error = pallas_exact_bank_union_histogram(
        *map(jnp.asarray,(a,b,controls)),bins=8,interpret=True)
    expected = np.zeros((2,128),np.uint32)
    expected[0,[2,6,7]] = [2,255,129]
    np.testing.assert_array_equal(histogram,expected)
    assert not np.asarray(error).any()


def test_exact_histogram_capacity8192_avoids_wide_gathers():
    from tpu_beam_search.beam_histogram_snapshot import pallas_exact_bank_union_histogram
    shape = jax.ShapeDtypeStruct((1,8,8192),jnp.uint32)
    controls = jax.ShapeDtypeStruct((1,8,128),jnp.uint32)
    traced = jax.make_jaxpr(lambda a,b,c: pallas_exact_bank_union_histogram(
        a,b,c,bins=16384,interpret=True))(shape,shape,controls)
    gathers = []
    # Mosaic cannot lower a wide in-kernel gather. The bank merge performs
    # its hash lookups on XLA arrays outside Pallas kernel bodies.
    def visit(obj, in_pallas=False):
        if hasattr(obj,'jaxpr'):
            visit(obj.jaxpr, in_pallas)
        elif hasattr(obj,'eqns'):
            for eq in obj.eqns:
                if in_pallas and eq.primitive.name == 'gather':
                    gathers.append(eq)
                for value in eq.params.values():
                    visit(value, in_pallas or eq.primitive.name == 'pallas_call')
        elif isinstance(obj,dict):
            for value in obj.values():
                visit(value, in_pallas)
        elif isinstance(obj,(tuple,list)):
            for value in obj:
                visit(value, in_pallas)
    visit(traced)
    assert gathers
    assert all(eq.invars[0].aval.shape[1] <= 128 for eq in gathers)


def test_conservative_histogram_full_width_jaxpr_has_no_empty_vector_slices():
    from tpu_beam_search.beam_histogram_snapshot import pallas_conservative_union_histogram
    width = 16384
    with jax.enable_x64(False):
        traced = jax.make_jaxpr(lambda a,b,active:
            pallas_conservative_union_histogram(a,b,active,interpret=True))(
                jnp.zeros((2,width),jnp.uint32),
                jnp.zeros((2,width),jnp.uint32),
                jnp.zeros((1,128),jnp.uint32))
    empty = []
    unsigned_max = []
    def visit(obj):
        if hasattr(obj,'jaxpr'):
            visit(obj.jaxpr)
        elif hasattr(obj,'eqns'):
            for eq in obj.eqns:
                if (eq.primitive.name == 'max' and eq.invars
                        and eq.invars[0].aval.dtype == np.dtype('uint32')):
                    unsigned_max.append(eq.primitive.name)
                for value in eq.outvars:
                    if 0 in getattr(value.aval,'shape',()):
                        empty.append((eq.primitive.name,value.aval.shape))
                for value in eq.params.values():
                    visit(value)
        elif isinstance(obj,(tuple,list)):
            for value in obj:
                visit(value)
    visit(traced)
    assert not empty, empty
    assert not unsigned_max, unsigned_max

    a = np.zeros((2,width),np.uint32)
    b = np.zeros((2,width),np.uint32)
    active = np.zeros((1,128),np.uint32)
    # Exercise carry across 128-bin tiles and the final tile.
    a[0,[2,127,128,4095,8191,16383]] = [3,1,2,1,2,4]
    a[1,[2,128,4095,8192,16383]] = [5,1,3,1,2]
    actual = pallas_conservative_union_histogram(
        *map(jnp.asarray,(a,b,active)),interpret=True)
    expected = np.zeros((2,width),np.uint32)
    expected[0,[2,128,4095,8192,16383]] = [5,1,3,1,3]
    np.testing.assert_array_equal(actual,expected)


def test_rank_union_stages_only_complete_prefixes_and_rejects_unsorted(monkeypatch):
    from tpu_beam_search import beam_histogram_snapshot as h

    monkeypatch.delenv('TPUBS_EXPERIMENTAL_R8_UNION', raising=False)
    seen = []
    scatter = h._scatter_union_scores

    def observe(indices, width):
        jax.debug.callback(lambda n: seen.append(int(n)), indices.size)
        return scatter(indices, width)

    monkeypatch.setattr(h, '_scatter_union_scores', observe)
    a = np.zeros((2, 8, 256), np.uint32)
    b = np.zeros_like(a)
    a[0, 0, :128] = np.arange(128)
    a[0, 6, :128] = 257
    b[0, 0, :129] = np.arange(127, 256)
    b[0, 6, :129] = 512
    b[0, 6, 0] = 1
    a[1, 0, :2], a[1, 6, :2] = [256, 257], [257, 513]
    c = np.zeros((2, 8, 128), np.uint32)
    c[:, 0, 0] = [128, 2]
    run = jax.jit(lambda x, y, z: h.pallas_exact_bank_union_histogram(
        x, y, z, bins=513, strict_sorted=True, interpret=True))
    # Hash 127 straddles a tile. With 257 raw inputs the distinct count is
    # still 256, but the short merge must already have fallen back.
    for n, expected in ((128, [512]), (129, [])):
        seen.clear()
        c[0, 1, 0] = n
        hist, err = run(a, b, c)
        want = np.zeros((2, 640), np.uint32)
        want[0, [1, 257, 512]] = [1, 128, n - 1]
        np.testing.assert_array_equal(hist, want)
        assert not np.asarray(err).any()
        jax.effects_barrier()
        assert seen == expected

    c[0, 1, 0] = 128
    a[1, 0, :2] = [257, 256]
    hist, err = run(a, b, c)
    assert int(err[0, 0]) == 1 and not np.asarray(hist).any()


def test_distributed_pressure_cutoff_uses_winners_and_mesh_wide_fallback(monkeypatch):
    from jax.sharding import Mesh, PartitionSpec as P
    from tpu_beam_search import beam_histogram_snapshot as h

    devices = jax.devices('cpu')[:4]
    if len(devices) < 4:
        pytest.skip('requires four CPU devices for pressure collectives')
    mesh = Mesh(np.asarray(devices), ('core',))
    monkeypatch.delenv('TPUBS_EXPERIMENTAL_R8_UNION', raising=False)
    direct = h.distributed_exact_score_threshold
    observed = []

    def observe(indices, beam, prior, **kwargs):
        jax.debug.callback(lambda n: observed.append(int(n)), indices.size)
        return direct(indices, beam, prior, **kwargs)

    monkeypatch.setattr(h, 'distributed_exact_score_threshold', observe)

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=(P('core'), P('core'), P('core'), P(), P()),
                   out_specs=(P('core'), P('core')), check_vma=False)
    def run(a, b, controls, beam, prior):
        selected, error = h.distributed_bank_union_threshold(
            a[0], b[0], controls[0], beam, prior, bins=513, ranks=4, interpret=True,
            agree=lambda flag: jax.lax.pmax(flag, 'core'))
        return selected[None], error[None]

    a = np.zeros((4, 2, 8, 256), np.uint32)
    b = np.zeros_like(a)
    controls = np.zeros((4, 2, 8, 128), np.uint32)
    # A and B meet at hash 127. Its better score replaces 257 with 1.
    # A second rank contributes a zero. Another has only an out-of-domain
    # score, and the last rank is empty. All four must participate.
    a[0, 0, 0, :128] = np.arange(128)
    a[0, 0, 6, :128] = 257
    b[0, 0, 0, :129] = np.arange(127, 256)
    b[0, 0, 6, :129] = 512
    b[0, 0, 6, 0] = 1
    controls[0, 0, :2, 0] = [128, 128]
    a[1, 1, 0, 0] = 290
    b[2, 0, 0, 0], b[2, 0, 6, 0] = 310, 513
    controls[1, 1, 0, 0] = controls[2, 0, 1, 0] = 1
    beam = np.zeros((2, 128), np.uint32)
    prior = np.zeros_like(beam)

    def check(k, want, *, indexed=True, failed=False):
        beam[:, 0] = (k & 0xffffffff, k >> 32)
        observed.clear()
        out, status = run(a, b, controls, beam, prior)
        expected = np.zeros_like(beam)
        expected[:, 0] = want
        np.testing.assert_array_equal(out, np.broadcast_to(expected, (4, 2, 128)))
        np.testing.assert_array_equal(status[:, 0, 0], [int(failed)] * 4)
        jax.effects_barrier()
        assert bool(observed) == indexed

    # Sorted scores are 0, 1, then 127 x 257 and 127 x 512.
    for k, value in ((0, 0), (1, 0), (2, 1), (129, 257), (130, 512), (256, 512)):
        check(k, (value, 1))
    check(257, (0xffffffff, 0))
    check(1 << 32, (0xffffffff, 0))
    prior[:, 0] = (17, 1)
    check(130, (17, 1))
    check(257, (17, 1))

    # A single extra row on one rank must choose the dense path everywhere.
    controls[0, 0, 1, 0] = 129
    prior[:, 0] = (0, 0)
    check(257, (512, 1), indexed=False)
    controls[0, 0, 1, 0] = 128
    a[0, 0, 0, 1] = 0
    prior[:, 0] = (17, 1)
    check(1, (17, 1), indexed=False, failed=True)
