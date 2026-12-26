from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_beam_s4_service import fixture


def test_pressure_sort_keeps_the_best_origin_across_the_clean_boundary():
    from tpu_beam_search.beam_s4_commit import make_s4_record_preparer

    # The input needs more than a 32K sort, the dirty suffix fits 32K.
    # The last dirty row collides with the last clean row at the same score.
    clean = dirty = 16385
    width = 65536
    total = clean + dirty
    rows = np.zeros((8, width), np.uint32)
    rows[3, :clean] = np.arange(1, clean + 1)
    rows[3, clean:total] = np.arange(total - 1, clean - 1, -1)
    rows[4, :total] = 99
    rows[6, :total] = 7
    rows[4, total - 1] = 5
    rows[7, total - 1] = 0x3021d
    rows[6, clean] = 8  # cutoff is inclusive at seven
    # Zero padding would win if any row escaped the dirty count.
    prepare = make_s4_record_preparer(
        bins=9, compact_histograms=True, interpret=False, ordinal_domain=(4, 30, 1 << 22))
    records, histogram, count = map(np.asarray, prepare(
        jnp.asarray(rows), jnp.uint32([total]), jnp.uint32(clean),
        jnp.uint32([7]), dirty_width=32768))
    expected = np.concatenate((rows[:, :clean-1], rows[:, total-1:clean:-1]), axis=1)
    assert int(count[0, 0]) == expected.shape[1] == total - 2
    np.testing.assert_array_equal(records[:, :total-2], expected)
    np.testing.assert_array_equal(histogram[0, :total-2], 7)
    assert histogram[0, total-2] == 0xffffffff and histogram[0, width] == total - 2


def inputs():
    abc,ha,hb,active,epoch = fixture()
    pair = (*abc,ha,hb,active)
    slots = (jnp.zeros((2,128),jnp.uint32),jnp.zeros((2,128),jnp.uint32),
             jnp.zeros((1,128),jnp.uint32))
    beam = jnp.zeros((2,128),jnp.uint32).at[0,0].set(1)
    return (pair,),jnp.zeros_like(epoch),slots,beam,jnp.zeros((1,),jnp.uint32)


@pytest.mark.parametrize('compact_histograms', [False, True])
def test_service_commits_before_s5_threshold_publication(compact_histograms):
    from tpu_beam_search.beam_s4_s5_service import make_s4_s5_service_call
    pairs, start, slots, beam, force = inputs()
    if compact_histograms:
        a, b, control, _, _, active = pairs[0]
        empty_score_row = jnp.zeros((1, 256), jnp.uint32)
        versions = (empty_score_row, empty_score_row)
        pairs = ((a, b, control, versions, versions, active),)
    fn = make_s4_s5_service_call(SimpleNamespace(size=1),bins=8,period=1,
                                clean_ready_threshold=120,dirty_trigger=1,
                                compact_histograms=compact_histograms,interpret=True)
    pairs,epoch,slots,error,jobs = fn(pairs, start, slots, beam, force)
    assert int(pairs[0][2][0,0]) == 2
    assert int(pairs[0][5][0,0]) == 1
    assert int(slots[2][0,0]) == 1
    np.testing.assert_array_equal(slots[1][:,0],[1,1])
    np.testing.assert_array_equal(epoch[:,0],[0,1,0,0])
    assert not np.asarray(error).any()
    assert int(jobs[0][0,0]) == 1
    if compact_histograms:
        np.testing.assert_array_equal(pairs[0][4][0][0, :2], [1, 2])
        assert int(pairs[0][4][0][0, 128]) == 2
        assert int(pairs[0][3][0][0, 128]) == 0


def test_late_pair_fatal_blocks_all_local_admission_and_threshold_publication():
    from tpu_beam_search.beam_s4_s5_service import make_s4_s5_service_call
    pairs,epoch,slots,beam,force = inputs()
    broken = list(pairs[0])
    broken[2] = broken[2].at[7,0].set(1)
    fn = make_s4_s5_service_call(SimpleNamespace(size=1),bins=8,period=1,
                                clean_ready_threshold=120,dirty_trigger=1,interpret=True)
    result = fn((pairs[0],tuple(broken)),epoch,slots,beam,force)
    assert int(result[3][0,0]) == 1
    for old,new,job in zip((pairs[0],tuple(broken)),result[0],result[4],strict=True):
        for index in (0,1,3,4,5):
            for got,want in zip(jax.tree.leaves(new[index]),jax.tree.leaves(old[index]),strict=True):
                np.testing.assert_array_equal(got,want)
        assert int(new[2][7,0]) == 1
        assert not np.asarray(job).any()
    for got,want in zip(jax.tree.leaves(result[1:3]),jax.tree.leaves((epoch,slots)),strict=True):
        np.testing.assert_array_equal(got,want)


def test_eight_rank_service_traces_expected_abi():
    from tpu_beam_search.beam_s4_s5_service import make_s4_s5_service_call
    fn = make_s4_s5_service_call(SimpleNamespace(size=8),bins=8,period=1,
                                clean_ready_threshold=120,dirty_trigger=1)
    shapes = jax.tree.map(lambda x:jax.ShapeDtypeStruct(x.shape,x.dtype),inputs())
    traced = jax.make_jaxpr(fn,axis_env=[('core',8)])(*shapes)
    assert len(traced.out_avals) == 14


def test_resident_service_updates_only_the_claimed_sibling_before_counter_limit():
    from tpu_beam_search.beam_s4_s5_service import make_s4_s5_service_call
    pairs, epoch, slots, beam, force = inputs()
    a_pair = pairs[0]
    b_arrays, b_hist_a, b_hist_b, b_active, _ = fixture(1)
    b_pair = (*b_arrays, b_hist_a, b_hist_b, b_active)
    empty = (*a_pair[:2], jnp.zeros_like(a_pair[2]), *a_pair[3:])
    blocked = (*a_pair[:2], a_pair[2].at[1, 0].set(126), *a_pair[3:])
    a, b, controls, ha, hb, _ = zip(empty, blocked, b_pair, a_pair, strict=True)
    original_a, original_b = jnp.stack(a), jnp.stack(b)
    hist_a = jnp.concatenate([row for pair in ha for row in pair], axis=0)
    hist_b = jnp.concatenate([row for pair in hb for row in pair], axis=0)
    versions = jnp.zeros((1, 128), jnp.uint32)
    epoch = epoch.at[0, 0].set(0xfffffffe)
    fn = make_s4_s5_service_call(SimpleNamespace(size=1), bins=8, period=1,
                                clean_ready_threshold=127, dirty_trigger=1,
                                receive_reserve=4, interpret=True)

    resident = (original_a, original_b, jnp.stack(controls), hist_a, hist_b, versions, epoch)
    denied = fn.resident(*resident, slots, beam, force, admitted=jnp.bool_(False))
    for actual, expected in zip(denied[:7], resident, strict=True):
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(denied[7], slots, strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert not np.asarray(denied[8]).any()
    assert not np.asarray(denied[9]).any()

    a, b, control, ha, hb, versions, next_epoch, next_slots, error, jobs = fn.resident(
        *resident, slots, beam, force, admitted=jnp.bool_(True))

    np.testing.assert_array_equal(a, original_a)
    idle_shards = [0, 1, 3]
    np.testing.assert_array_equal(np.asarray(b)[idle_shards], np.asarray(original_b)[idle_shards])
    np.testing.assert_array_equal(np.asarray(b)[2, [0, 4, 6], :2], [[7, 9], [3, 5], [1, 2]])
    np.testing.assert_array_equal(ha, hist_a)
    unaffected_rows = [0, 1, 2, 3, 4, 6, 7]
    np.testing.assert_array_equal(np.asarray(hb)[unaffected_rows], np.asarray(hist_b)[unaffected_rows])
    np.testing.assert_array_equal(hb[5, :4], [0, 1, 1, 0])
    np.testing.assert_array_equal(versions[0, :8], [0, 0, 0, 0, 0, 1, 0, 0])
    np.testing.assert_array_equal(np.asarray(control)[idle_shards, :7],
                                  np.asarray(jnp.stack(controls))[idle_shards, :7])
    np.testing.assert_array_equal(control[:, 7, 0], [1, 1, 1, 1])
    np.testing.assert_array_equal(jobs[:, :, 0], [[0, 0], [0, 0], [1, 1], [0, 0]])
    np.testing.assert_array_equal(next_epoch[:, 0], [0xffffffff, 0, 0, 0])
    for got, want in zip(next_slots, slots, strict=True):
        np.testing.assert_array_equal(got, want)
    assert int(error[0, 0]) == 1


@pytest.mark.parametrize('canonical_bank_tail,compact_histograms,crosses_tile', [
    (False, False, False), (True, True, False), (True, True, True),
])
def test_resident_writeback_matches_all_single_pair_record_and_histogram_bytes(
        canonical_bank_tail, compact_histograms, crosses_tile):
    from jax.experimental.pallas import tpu as pltpu
    from tpu_beam_search.beam_s4_service import pallas_service_s4_pair
    from tpu_beam_search.beam_s4_s5_service import make_s4_s5_service_call

    pairs, epoch, slots, beam, force = inputs()
    a, b, controls, _, _, versions = pairs[0]
    a = jnp.pad(a, ((0, 0), (0, 384))).at[6, 128:].set(jnp.uint32(0xffffffff))
    a = a.at[1:4, :3].set(jnp.arange(111, 120, dtype=jnp.uint32).reshape(3, 3))
    a = a.at[5, :3].set(jnp.array([129, 130, 131], dtype=jnp.uint32))
    a = a.at[7, :3].set(jnp.array([132, 133, 134], dtype=jnp.uint32))
    if not canonical_bank_tail:
        a = a.at[:, 128:].set(jnp.uint32(0x12345678))
    b = jnp.pad(b, ((0, 0), (0, 384)), constant_values=0x10203040)
    width = 640 if compact_histograms else 128
    ha = tuple(jnp.arange(width, dtype=jnp.uint32)[None] + i * width for i in (1, 2))
    hb = tuple(jnp.arange(width, dtype=jnp.uint32)[None] + i * width for i in (3, 4))
    versions = versions.at[0, 0].set(1)
    if crosses_tile:
        clean, dirty = 125, 12
        count = clean + dirty
        hashes = np.concatenate((np.arange(clean), np.arange(120, 120 + dirty)))
        b = jnp.zeros_like(b).at[6, :].set(jnp.uint32(0xffffffff))
        b = b.at[0, :count].set(jnp.asarray(hashes, jnp.uint32))
        b = b.at[4, :count].set(jnp.arange(count, dtype=jnp.uint32) + 257)
        b = b.at[6, :count].set(2).at[6, count - 1].set(9)
        controls = controls.at[:, 0].set(jnp.array([0, clean, 0, dirty, 0, 0, 1, 0], jnp.uint32))
    interpret = pltpu.InterpretParams(detect_races=True)
    config = dict(bins=8, clean_ready_threshold=120, dirty_trigger=1,
                  canonical_bank_tail=canonical_bank_tail, compact_histograms=compact_histograms,
                  interpret=interpret)
    fn = make_s4_s5_service_call(SimpleNamespace(size=1), period=1,
                                defer_threshold_to_admission=True, **config)
    expected = pallas_service_s4_pair(a, b, controls, ha, hb, versions, epoch,
        jnp.array([0xffffffff], jnp.uint32), **config)
    actual, next_epoch, next_slots, error, jobs = fn(
        ((a, b, controls, ha, hb, versions),), epoch, slots, beam, force)
    for got, want in zip(jax.tree.leaves((*actual[0], next_epoch, jobs[0])),
                         jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(got, want)
    for got, want in zip(next_slots, slots, strict=True):
        np.testing.assert_array_equal(got, want)
    assert not np.asarray(error).any()
    if crosses_tile:
        assert int(actual[0][2][1, 0]) == 132
        assert int(actual[0][4][1][0, 512]) == 131
        np.testing.assert_array_equal(actual[0][1][6, 132:], np.uint32(0xffffffff))


def test_no_local_job_still_runs_forced_s5_epoch():
    from tpu_beam_search.beam_s4_s5_service import make_s4_s5_service_call
    pairs,epoch,slots,beam,force = inputs()
    pair = list(pairs[0])
    pair[2] = jnp.zeros_like(pair[2]).at[0,0].set(2)
    pair[3] = (pair[3][0].at[0,3].set(2),pair[3][1])
    fn = make_s4_s5_service_call(SimpleNamespace(size=1),bins=8,period=1,
                                clean_ready_threshold=120,dirty_trigger=1,interpret=True)
    result = fn((tuple(pair),),epoch,slots,beam,jnp.ones_like(force))
    assert not np.asarray(result[4][0]).any()
    assert int(result[2][2][0,0]) == 1
    np.testing.assert_array_equal(result[2][1][:,0],[3,1])
    np.testing.assert_array_equal(result[1][:,0],[0,1,0,0])


@pytest.mark.parametrize('fresh', [False, True], ids=['merge', 'fresh'])
def test_s4_dirty_merge_group_matches_serial_bytes_period_and_counter_limit(monkeypatch, fresh):
    from jax.experimental.pallas import tpu as pltpu
    from tpu_beam_search import beam_s4_s5_service as service
    from tpu_beam_search.beam_s5_epoch import make_s5_epoch_call

    mesh = SimpleNamespace(size=1)
    shards, capacity, bins, period = 6, 512, 16, 64
    width = capacity + 128
    rng = np.random.default_rng(6259)
    banks = np.zeros((2, shards, 8, capacity), np.uint32)
    banks[:, :, 6, :] = 0xffffffff
    controls = np.zeros((shards, 8, 128), np.uint32)
    controls[:, :, 3] = 0x7983
    versions = np.zeros((1, 128), np.uint32)
    ready = [0, 2, 3, 4, 5]
    for ordinal, shard in enumerate(ready):
        slot = ordinal % 2
        clean, dirty = (0, 111 + ordinal) if fresh else (125 + ordinal, 9 + ordinal)
        records = rng.integers(0, 2**32, (8, clean + dirty), np.uint32)
        records[:4] = 0
        records[0, :clean] = np.arange(clean) * 2 + 1
        records[0, clean:] = np.arange(dirty) % (dirty // 2) + clean // 2
        records[6] %= bins
        if ordinal == 1:
            records[6] = 15  # The batch must still publish its zero count tile.
        banks[slot, shard, :, :clean + dirty] = records
        controls[shard, slot, 0] = clean
        controls[shard, slot + 2, 0] = dirty
        controls[shard, 6, 0] = slot
        versions[0, 2 * shard + slot] = ordinal % 2
    ha, hb = rng.integers(0, 2**32, (2, 2 * shards, width), np.uint32)
    # Counts in inactive rows are canaries. Active, untouched rows are empty.
    for row in range(2 * shards):
        (hb if versions[0, row] else ha)[row, capacity] = 0
    a, b, controls, ha, hb, versions = map(jnp.asarray, (*banks, controls, ha, hb, versions))
    _, epoch, slots, beam, force = inputs()
    slots = (slots[0].at[:, 0].set(jnp.array([8, 1], jnp.uint32)), *slots[1:])
    interpret = pltpu.InterpretParams(detect_races=True)
    config = dict(bins=bins, period=period, clean_ready_threshold=capacity, dirty_trigger=1,
                  canonical_bank_tail=True, compact_histograms=True, interpret=interpret)
    batch_sizes = []
    operation = 'pallas_external_stream4_dedup_batch' if fresh else 'merge_sorted_dirty_batch'
    prepare = getattr(service, operation)

    def observe_batch(words, *args, **kwargs):
        jax.debug.callback(lambda size: batch_sizes.append(int(size)), words.shape[0])
        return prepare(words, *args, **kwargs)

    monkeypatch.setattr(service, operation, observe_batch)
    run = jax.jit(service.make_s4_s5_service_call(mesh, **config).resident)
    serial = jax.jit(service.make_s4_s5_service_call(mesh, defer_threshold_to_admission=True,
                                                   **config).resident)
    publish = make_s5_epoch_call(mesh, bins=bins, period=period, compact_histograms=True,
                                interpret=interpret)

    pair = [] if fresh else [2]
    for completed, ready_mask, commits, fatal, batches in (
            (60, jnp.ones(shards, bool), 5, False, [4]),
            (62, jnp.arange(shards) >= 4, 2, False, pair),
            (0xfffffffd, jnp.ones(shards, bool), 2, True, pair),
            (0xfffffffe, jnp.ones(shards, bool), 1, True, []),
            (0xfffffffb, jnp.ones(shards, bool), 4, True, [4])):
        batch_sizes.clear()
        start = epoch.at[0, 0].set(jnp.uint32(completed))
        current = controls.at[:, 2:4, 0].set(
            jnp.where(ready_mask[:, None], controls[:, 2:4, 0], 0))
        actual = run(a, b, current, ha, hb, versions, start, slots, beam, force)
        expected = []
        # At most three local pairs use the ordinary serial loop. Defer S5
        # until both subsets finish, as in one real multi-rank ring.
        for start_shard in (0, 3):
            end_shard = start_shard + 3
            bank = slice(start_shard, end_shard)
            rows = slice(2 * start_shard, 2 * end_shard)
            active = jnp.pad(versions[:, rows], ((0, 0), (0, 122)))
            done = serial(a[bank], b[bank], current[bank], ha[rows], hb[rows],
                          active, start, slots, beam, force)
            expected.append(done)
            start = done[6]
        for i in (0, 1, 2, 3, 4, 9):
            combined = jnp.concatenate(tuple(result[i] for result in expected), axis=0)
            if i == 2:
                combined = combined.at[:, 7, 0].set(int(fatal))
            np.testing.assert_array_equal(actual[i], combined)
        active = jnp.concatenate(tuple(result[5][:, :6] for result in expected), axis=1)
        active = jnp.pad(active, ((0, 0), (0, 116)))
        np.testing.assert_array_equal(actual[5], active)
        assert bool(actual[8][0, 0]) == fatal
        assert int(actual[9][:, 0, 0].sum()) == commits
        want_slots = slots
        if not fatal:
            combined_ha = jnp.concatenate(tuple(result[3] for result in expected), axis=0)
            combined_hb = jnp.concatenate(tuple(result[4] for result in expected), axis=0)
            *want_slots, start = publish(combined_ha, combined_hb, active, *slots, beam, start, force)
            assert int(want_slots[2][0, 0]) == 1
        np.testing.assert_array_equal(actual[6], start)
        for got, want in zip(actual[7], want_slots, strict=True):
            np.testing.assert_array_equal(got, want)
        jax.effects_barrier()
        assert batch_sizes == batches


@pytest.mark.parametrize("width,ranks,moves,parents,bins", [
    (16384, 4, 30, 262144, 307201),
    (32768, 8, 32, 131072, 307201),
    (16384, 3, 55, 65537, 4096),
    (131072, 4, 30, 2097153, 307201),
])
def test_s4_ordinal_domain_preserves_full_winners_and_detects_hidden_collision(
        width, ranks, moves, parents, bins):
    from tpu_beam_search.beam_s4_merge import (
        _sort_s4_ordinals, plan_s4_ordinals, sort_s4_batch,
    )

    layout = plan_s4_ordinals(width, bins=bins, ranks=ranks, moves=moves, parents=parents)
    assert layout is not None
    # Both multiplied rank fields, the last move, the high parent fragment,
    # and maximal live hash must survive packing. The tail is poison.
    hi = (1 << 32) - 1
    route = ((ranks - 1) << 16) | ((ranks - 1) << 8) | (moves - 1)
    words = np.full((8, width), hi, dtype=np.uint32)
    words[:, :6] = np.array([
        [hi, hi, hi, hi, parents-1, 0, bins-1, route],
        [42, 13, 55, 22, parents-1, 0, 7, 0],
        [42, 13, 55, 22, parents-2, 0, 7, route],
        [42, 13, 55, 22, parents-2, 0, 7, 1 << 16],
        [11,  0,  0,  1,  0, 0, 3, 1],
        [42, 13, 55, 22, parents-2, 0, 7, 1 << 8],
    ], dtype=np.uint32).T

    @jax.jit
    def evaluate(data, n):
        _, failed = _sort_s4_ordinals(data, jnp.arange(width) < n, layout)
        out, count = sort_s4_batch(data[None], jnp.uint32([2]), (n - 2)[None],
                                   jnp.uint32([bins - 1]), ordinal_layout=layout)
        return out[0, :, :4], count[0, 0, 0], failed

    out, count, failed = evaluate(words, jnp.uint32(6))
    assert not failed and int(count) == 3
    np.testing.assert_array_equal(out[:, :3], words[:, [4, 5, 0]])
    # Different low hash, same prefix. A cheaper key would move hash 43
    # ahead of 42. The certifying comparison must trigger full-key sorting.
    words[:, 6] = [43, 13, 55, 22, 0, 0, 0, 0]
    out, count, failed = evaluate(words, jnp.uint32(7))
    assert failed and int(count) == 4
    np.testing.assert_array_equal(out, words[:, [4, 5, 6, 0]])
    # A live parent outside the narrow representation still participates.
    words[5, 5] = 1
    out, count, failed = evaluate(words, jnp.uint32(6))
    assert failed and int(count) == 3
    np.testing.assert_array_equal(out[:, :3], words[:, [4, 3, 0]])
    # The same physical tail must be harmless when masked.
    words[5, 5] = 0
    words[5, 6] = 1
    assert not evaluate(words, jnp.uint32(6))[2]
    bits = layout.parent_bits + 2 * layout.rank_bits + layout.move_bits + layout.lane_bits
    if bits + layout.score_bits > 64:
        # The low score fragment of this candidate is cheaper, the full
        # key is worse. Its smaller parent must not override the score.
        split = 64 - bits
        words[:, 6] = [42, 13, 55, 22, 0, 0, (1 << split) + 1, 0]
        out, count, failed = evaluate(words, jnp.uint32(7))
        assert not failed and int(count) == 3
        np.testing.assert_array_equal(out[:, :3], words[:, [4, 5, 0]])
        # A live all-ones middle fragment still needs inversion checking.
        words[:, 1] = [hi, hi, hi, hi, 0, 0, 1, 0]
        words[:, 0] = [hi-1, hi, hi, hi, (1 << layout.parent_bits)-1, 0, (1 << split)-1, 0]
        out, count, failed = evaluate(words, jnp.uint32(2))
        assert failed and int(count) == 2
        np.testing.assert_array_equal(out[:, :2], words[:, :2])

    assert plan_s4_ordinals(width, bins=1 << 30, ranks=128, moves=256,
                            parents=1 << 30) is None
