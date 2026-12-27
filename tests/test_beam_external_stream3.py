import os
import subprocess
import jax
import numpy as np
import jax.numpy as jnp
import pytest
from tpu_beam_search import beam_external_sort as module

from test_beam_hash import oracle


@pytest.mark.parametrize(("empty", "shard_count", "capacity", "quotas"), [
    pytest.param(False, None, 512, (1, 0, 129, 130), id="owner-only"),
    pytest.param(True, None, 512, (1, 0, 129, 130), id="empty"),
    pytest.param(False, 8, 512, (1, 0, 129, 130), id="owner-and-shard"),
    pytest.param(False, 64, 16384, (1, 0, 1025, 1130), id="directory-narrow-span"),
    pytest.param(False, 64, 16384, (128, 0, 4100, 4097), id="directory-full-span"),
])
def test_composed_external_stream3_shared_packed_winners_and_peer_alignment(
        empty, shard_count, capacity, quotas):
    rank, world = 2, 4
    maximum = np.uint32(0xffffffff)
    rng = np.random.default_rng(1051)

    def distributed_hash(words, salt):
        low = int(words[0]) | (int(words[1]) << 32)
        high = int(words[2]) | (int(words[3]) << 32)
        return oracle(low, high, salt)

    def owner(words):
        return distributed_hash(words, 0x243f6a8885a308d3) % world

    # Force the local group and one remote group across a 128-column
    # boundary, with an empty peer between remote owners in absolute order.
    hashes = [[], [], [], [(maximum,) * 4]]
    for key in rng.integers(0, 1 << 32, (max(2048, 2 * capacity), 4), dtype=np.uint32):
        dest = owner(key)
        if len(hashes[dest]) < quotas[dest]:
            hashes[dest].append(key)
    assert tuple(map(len, hashes)) == quotas
    records = np.empty((sum(quotas), 8), np.uint32)
    records[:, :4] = [key for bucket in hashes for key in bucket]
    records[:, 4:] = rng.integers(0, 1 << 32, records[:, 4:].shape, dtype=np.uint32)
    payload = np.arange(100, 100 + len(records), dtype=np.uint32)
    sentinel_record = sum(quotas[:3])
    records[sentinel_record, 6] = payload[sentinel_record] = maximum

    # The local duplicate wins on payload despite its larger parent. The
    # all-ones hash pair has equal scores and payloads, so input ordinal wins.
    local_record = quotas[0]
    low_payload, equal_sentinel = records[[local_record, sentinel_record]].copy()
    low_payload[4:6] = [maximum, maximum]
    equal_sentinel[4:6] = [0x87654321, 0xfedcba98]
    masked = low_payload.copy()
    masked[6] = 0
    records = np.vstack((records, low_payload, equal_sentinel, masked))
    payload = np.concatenate((payload, np.array([1, maximum, 0], np.uint32)))

    words = rng.integers(0, 1 << 32, (8, capacity), dtype=np.uint32)
    payload_tile = np.zeros((1, capacity), np.uint32)
    valid = np.zeros((1, capacity), np.uint32)
    if capacity == 16384:
        # A lower payload and a full uint32 tie each cross the two halves.
        fixed_records = [local_record, sentinel_record, len(records) - 3, len(records) - 2]
        fixed_lanes = [127, 8188, 8192, 16381]
        lanes = np.empty(len(records), np.int32)
        lanes[fixed_records] = fixed_lanes
        other_records = np.setdiff1d(np.arange(len(records)), fixed_records)
        available = np.setdiff1d(np.arange(capacity - 1), fixed_lanes)
        lanes[other_records] = rng.choice(available, len(other_records), replace=False)
    else:
        lanes = rng.choice(capacity - 1, len(records), replace=False)
    words[:, lanes] = records.T
    payload_tile[0, lanes] = payload
    valid[0, lanes[:-1]] = 1
    # This copy would beat both live sentinel records if logical count were
    # ignored. Its mask is independently live.
    words[:, -1] = records[sentinel_record]
    words[6, -1] = 0
    valid[0, -1] = 1
    if empty:
        valid[:, :-1] = 0

    ordered = sorted(np.flatnonzero(valid[0, :-1]), key=lambda lane: (
        tuple(int(word) for word in words[:4, lane][::-1]),
        int(words[6, lane]), int(payload_tile[0, lane]), lane))
    winners = {}
    for lane in ordered:
        winners.setdefault(tuple(words[:4, lane]), lane)
    buckets = [[] for _ in range(world)]
    for key, lane in winners.items():
        dest = owner(key)
        record = words[:, lane].copy()
        record[7] = (rank << 16) | (dest << 8) | (int(record[7]) & 255)
        buckets[dest].append(record)
    assert tuple(map(len, buckets)) == ((0,) * world if empty else quotas)

    options = {}
    shard_counts = None
    if shard_count is not None:
        options['shard_count'] = shard_count

        def shard(record):
            return distributed_hash(record, 0x13198a2e03707344) % shard_count

        # The original stream is Hash128 ordered. This fixture must actually
        # require a reorder within both large owners to detect owner-only split.
        for dest in (rank, 3):
            original = [shard(record) for record in buckets[dest]]
            assert sorted(original) != original
        shard_counts = np.zeros((world, shard_count), np.uint32)
        for dest, bucket in enumerate(buckets):
            for record in bucket:
                shard_counts[dest, shard(record)] += 1
            bucket.sort(key=shard)

    local, wire, local_count, counts, controls = module.pallas_external_stream3(
        jnp.asarray(words), jnp.asarray(payload_tile), jnp.array([capacity - 1], jnp.uint32),
        jnp.array([maximum], jnp.uint32), local_rank=rank, world_size=world,
        valid_mask=jnp.asarray(valid), packed_peer_payload=True,
        pack_local_with_peers=True, interpret=True, **options)

    expected_count = np.zeros((1, 128), np.uint32)
    expected_count[0, 0] = len(buckets[rank])
    expected_counts = np.zeros((world - 1, 128), np.uint32)
    expected_controls = expected_counts.copy()
    expected_wire = np.zeros((8, capacity + 3 * 128), np.uint32)
    expected_wire[6] = maximum
    start = 0
    peer_starts = {}
    for dest in (rank, 0, 1, 3):
        peer_starts[dest] = start
        count = len(buckets[dest])
        if count:
            expected_wire[:, start:start + count] = np.stack(buckets[dest], axis=1)
        start += ((count + 127) // 128) * 128
    for index, dest in enumerate((3, 0, 1)):
        expected_counts[index, 0] = len(buckets[dest])
        expected_controls[index, :2] = [len(buckets[dest]), peer_starts[dest]]
    np.testing.assert_array_equal(local, expected_wire[:, :capacity])
    if shard_counts is not None:
        expected_count[0, 1:shard_count + 1] = shard_counts[rank]
        expected_counts[:, 1:shard_count + 1] = shard_counts[[3, 0, 1]]
    np.testing.assert_array_equal(local_count, expected_count)
    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_array_equal(controls, expected_controls)
    np.testing.assert_array_equal(wire, expected_wire)


def test_shared_split_local_count_is_one_tile_at_directory_overflow():
    # The scalar extent table overflows, but the wire control still fits.
    from tpu_beam_search.beam_stream3_capacity import uses_extent_table, uses_shard_directory
    assert uses_shard_directory(5, 128) and not uses_extent_table(5, 128)
    words = jax.ShapeDtypeStruct((8, 128), jnp.uint32)
    for shards in (None, 5):
        outputs = jax.eval_shape(lambda w: module.pallas_external_stream3(
            w, jnp.arange(128, dtype=jnp.uint32)[None],
            jnp.uint32([128]), jnp.uint32([0xffffffff]), local_rank=127,
            world_size=128, packed_peer_payload=True, pack_local_with_peers=True,
            shard_count=shards, interpret=True), words)
        assert outputs[2].shape == (1, 128)
        assert outputs[3].shape == outputs[4].shape == (127, 128)


def test_directory_ordinal_key_matches_payload_order_and_falls_back(monkeypatch):
    capacity, pitch, bins = 16384, 13440, 307201
    maximum = np.iinfo(np.uint32).max
    rng = np.random.default_rng(814)
    words = rng.integers(0, 1 << 32, (8, capacity), dtype=np.uint32)
    words[4] = np.arange(capacity, dtype=np.uint32)
    words[6] %= bins
    words[:4, [127, pitch - 2]] = maximum
    words[6, [127, pitch - 2, pitch - 1]] = bins - 1
    words[:4, [126, 8192]] = 0
    words[6, [126, 8192]] = [159783, 159784]
    mask = np.zeros((1, capacity), np.uint32)
    mask[:, :9000] = 1
    mask[:, [0, 200]] = 0
    mask[:, pitch - 2:pitch] = 1
    words[6, 200] = maximum
    ordinal = np.arange(capacity, dtype=np.uint32)[None]
    payload = (np.uint32(maximum - (pitch - 1)) + ordinal).astype(np.uint32)
    payload[0, 200] = 1  # An inactive lane does not disqualify the packed key.
    assert int(payload[0, pitch - 1]) == maximum
    count = jnp.array([capacity], jnp.uint32)
    threshold = jnp.array([maximum], jnp.uint32)

    def sender(records, ids, valid, *, bounds=None, prefix_min_width=None):
        return module.pack_stream3_shard_directory(
            records, ids, count, threshold, local_rank=2, world_size=4, shard_count=64,
            valid_mask=valid, ordinal_key_bounds=bounds,
            hash_prefix_min_width=prefix_min_width)

    generic = jax.jit(sender)
    expected = generic(words, payload, mask)
    observed_planes = []
    choose = module._select_hash_winners

    def observe(keys, live, key_planes, *args, **kwargs):
        jax.debug.callback(lambda n: observed_planes.append(int(n)), len(key_planes))
        return choose(keys, live, key_planes, *args, **kwargs)

    monkeypatch.setattr(module, '_select_hash_winners', observe)
    run = jax.jit(lambda w, p, m: sender(w, p, m, bounds=(bins, pitch)))
    checked_prefix = jax.jit(lambda w, m: sender(
        w, None, m, bounds=(bins, pitch), prefix_min_width=8192))
    implicit_wide = jax.jit(lambda w, m: sender(w, None, m, bounds=(bins, capacity)))
    # The implicit sender retains the full hash, score and ordinal for its exact retry.
    for compute, args, planes in ((run, (words, None, mask), 7),
                                  (checked_prefix, (words, mask), 6),
                                  (implicit_wide, (words, mask), 7)):
        for got, want in zip(compute(*args), expected, strict=True):
            np.testing.assert_array_equal(got, want)
        jax.effects_barrier()
        assert observed_planes == [planes]
        observed_planes.clear()

    adversarial = payload.copy()
    adversarial[0, pitch - 2] = 14000
    wrapped = np.uint32(maximum - 1000) + ordinal
    high_score = words.copy()
    high_score[6, 126] = bins
    out_of_pitch = mask.copy()
    out_of_pitch[0, pitch] = 1
    no_wrap = np.uint32(50000) + ordinal
    for w, p, m, planes, tied_winner, unsigned_winner in (
            (words, payload, mask, 6, 127, 126),
            (words, adversarial, mask, 8, pitch - 2, 126),
            (words, wrapped, mask, 8, pitch - 2, 126),
            (high_score, payload, mask, 8, 127, 8192),
            (words, no_wrap, out_of_pitch, 8, 127, 126)):
        actual = run(w, p, m)
        reference = expected if planes == 6 else generic(w, p, m)
        for got, want in zip(actual, reference, strict=True):
            np.testing.assert_array_equal(got, want)
        jax.effects_barrier()
        assert observed_planes == [planes]
        observed_planes.clear()
        wire = np.asarray(actual[0])
        np.testing.assert_array_equal(wire[4, np.all(wire[:4] == maximum, axis=0)], [tied_winner])
        np.testing.assert_array_equal(
            wire[4, np.all(wire[:4] == 0, axis=0) & (wire[6] != maximum)], [unsigned_winner])
        assert np.any(wire[4] == pitch - 1)


@pytest.mark.parametrize("variant", ["rank11", "projected"])
def test_r8_rank11_directory_preserves_wire_and_falls_back_before_dedup(monkeypatch, variant):
    # Fill all 14 lane bits. The largest exact BF16 code that still
    # fits the 11-bit rank can collide with the *low* padding sentinel.
    top_score = int(np.uint32(0x4a7f0000).view(np.float32))
    capacity = pitch = 1 << 14
    bins = top_score + 1
    maximum = 0xffffffff
    # Both route to owner 7, shard 15. For rank 2 this makes the packed
    # high comparison word all ones, even for a live record.
    for h0 in (21, 25):
        lo, hi = h0 | (maximum << 32), (1 << 64) - 1
        assert oracle(lo, hi, 0x243f6a8885a308d3) % 8 == 7
        assert oracle(lo, hi, 0x13198a2e03707344) % 16 == 15
    bits = np.arange(0x7f80, dtype=np.uint32)
    q = (bits << 16).view(np.float32)
    domain = np.unique(np.rint(np.minimum(q, np.float32(300)) * 1024).astype(np.uint32))
    assert domain.size == 1559
    words = np.zeros((8, capacity), np.uint32)
    words[3] = words[4] = np.arange(capacity, dtype=np.uint32)
    words[5] = 0x89abcdef
    words[6] = np.resize(domain, capacity)
    words[7] = words[4] % 30
    for lane in (5, 127, pitch - 1):
        words[:4, lane] = (21, maximum, maximum, maximum)
        words[6, lane] = 307200
    words[:4, 3] = (25, maximum, maximum, maximum)
    words[6, 3] = 1
    words[:4, 98] = words[:4, 8]
    words[6, [8, 98]] = (258, 256)
    words[6, 200] = maximum
    words[6, pitch:] = maximum

    def sender(w, valid, limit, *, bounds=None):
        return module.pack_stream3_shard_directory(
            w, None, jnp.array([capacity], jnp.uint32), limit,
            local_rank=2, world_size=8, shard_count=16, valid_mask=valid,
            ordinal_key_bounds=bounds)

    monkeypatch.delenv('TPUBS_EXPERIMENTAL_S3_RANK11', raising=False)
    mask = np.zeros((1, capacity), np.uint32)
    limit = jnp.array([maximum], jnp.uint32)
    baseline = jax.jit(sender).lower(words, mask, limit).compile()
    # Distinguish a real short sort from an implementation always taking
    # the exact branch. The callbacks observe the executed XLA branches.
    seen = []
    verifier = f'_{variant}_stream3_order'
    for name in (verifier, '_native_sort_keys'):
        def observe(*args, fn=getattr(module, name), tag=name, **kwargs):
            jax.debug.callback(lambda: seen.append(tag), ordered=True)
            return fn(*args, **kwargs)
        monkeypatch.setattr(module, name, observe)
    if variant == 'rank11':
        monkeypatch.setenv('TPUBS_EXPERIMENTAL_S3_RANK11', '1')
    # The switch is read when tracing. A fresh function avoids reusing
    # the already traced baseline in this process.
    candidate = jax.jit(lambda w, m, upper: sender(w, m, upper, bounds=(bins, pitch)))

    def check(records, maximum_score=maximum, *, fallback=False, empty=False):
        upper = jnp.array([maximum_score], jnp.uint32)
        actual = candidate(records, mask, upper)
        for got, want in zip(actual, baseline(records, mask, upper), strict=True):
            np.testing.assert_array_equal(got, want)
        jax.effects_barrier()
        expected = [] if empty else [verifier]
        if fallback:
            expected.append('_native_sort_keys')
        assert seen == expected
        seen.clear()
        return np.asarray(actual[0])

    check(words, empty=True)
    for n in (2000, 4096, pitch):
        mask[0, :n] = 1
        mask[0, [3, 200]] = 0
        mask[0, pitch - 1] = 1
        wire = check(words)
        np.testing.assert_array_equal(wire[4, wire[3] == maximum], [5])
        np.testing.assert_array_equal(wire[4, wire[3] == 8], [98])

    words[6, pitch - 1] = top_score
    check(words, fallback=variant == 'rank11')  # the full integer comparator keeps all scores
    if variant == 'projected':
        # Low sorted word becomes all ones without the row being padding.
        words[6, pitch - 1] = (1 << 18) - 1
        wire = check(words)
        np.testing.assert_array_equal(wire[4, wire[3] == maximum], [pitch - 1])
        words[6, pitch - 1] = bins  # never allow overflow into the hash prefix
        check(words, fallback=True)
    words[6, pitch - 1] = 307200
    mask[0, 3] = 1
    wire = check(words, fallback=True)
    np.testing.assert_array_equal(wire[4, wire[3] == maximum], [5, 3])
    mask[0, 3] = 0
    words[6, 8] = 257  # Unchecked rank would tie 256 and incorrectly prefer lane 8.
    wire = check(words, fallback=variant == 'rank11')
    np.testing.assert_array_equal(wire[4, wire[3] == 8], [98])
    check(words, 256)  # The threshold removed the incompatible score.


@pytest.mark.parametrize('word, value, collision_live', [
    pytest.param(0, 6, False, id='masked-prefix-alias'),
    pytest.param(0, 6, True, id='live-prefix-alias-low-word'),
    pytest.param(1, 19, True, id='live-prefix-alias-high-word'),
])
def test_directory_verified_hash_prefix_matches_exact_wire(word, value, collision_live):
    capacity, rank, world, shards = 256, 2, 4, 8
    maximum = np.iinfo(np.uint32).max
    low_hash = (2, 4, 0x87654321, 0xcfedcba9)
    high_hash = low_hash[:word] + (value,) + low_hash[word + 1:]
    local_hash = (0x9abcdef0, 0x12345678, 0xeeff0011, 0xaabbccdd)
    max_hash = (maximum,) * 4

    def route(words):
        low = int(words[0]) | (int(words[1]) << 32)
        high = int(words[2]) | (int(words[3]) << 32)
        return (oracle(low, high, 0x243f6a8885a308d3) % world,
                oracle(low, high, 0x13198a2e03707344) % shards)

    assert route(low_hash) == route(high_hash) == (1, 3)
    assert route(local_hash) == (rank, 7)
    assert route(max_hash) == (3, 5)

    words = np.zeros((8, capacity), np.uint32)
    mask = np.zeros((1, capacity), np.uint32)
    for lane, hash_words, key in ((3, high_hash, 2), (5, local_hash, 1),
                                   (9, low_hash, 4), (65, low_hash, 4),
                                   (81, low_hash, 5), (47, max_hash, 6),
                                   (120, max_hash, 6)):
        words[:, lane] = (*hash_words, lane + 1000, 0x89abcdef, key, lane & 31)
        mask[0, lane] = 1
    mask[0, 3] = collision_live

    # The greater full hash must survive after the smaller one, even
    # though the former has the lower score.
    wire = np.zeros((8, capacity + 128 * (world - 1)), np.uint32)
    wire[6] = maximum
    for target, start, winners in ((rank, 0, [5]), (1, 128, [9, 3] if collision_live else [9]),
                                    (3, 256, [47])):
        group = words[:, winners].copy()
        group[7] |= (rank << 16) | (target << 8)
        wire[:, start:start + len(winners)] = group
    local = np.zeros((1, 128), np.uint32)
    peers = np.zeros((world - 1, 128), np.uint32)
    controls = peers.copy()
    local[0, (0, 8)] = 1
    peers[0, (0, 6)] = 1
    peers[2, (0, 4)] = 1 + collision_live
    controls[:, :2] = [(1, 256), (0, 128), (1 + collision_live, 128)]

    sender = jax.jit(lambda w, m, prefix_min_width: module.pack_stream3_shard_directory(
        w, None, jnp.array([capacity], jnp.uint32), jnp.array([6], jnp.uint32),
        local_rank=rank, world_size=world, shard_count=shards, valid_mask=m,
        ordinal_key_bounds=(7, capacity), hash_prefix_min_width=prefix_min_width),
        static_argnums=(2,))
    reference = sender(words, mask, None)
    for got, original, expected in zip(
            sender(words, mask, 128), reference, (wire, local, peers, controls), strict=True):
        np.testing.assert_array_equal(got, original)
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize('world,capacity,shards,pitch', [
    pytest.param(4, 16384, 64, None, id='4'),
    pytest.param(8, 16384, 64, None, id='8'),
    pytest.param(8, 8192, 16, 7680, id='implicit-256'),
    pytest.param(8, 16384, 16, 13440, id='implicit-448'),
    pytest.param(3, 4096, 7, 3072, id='implicit-prime-routing'),
])
def test_directory_wire_fills_aligned_span_of_narrow_sort(world, capacity, shards, pitch):
    span, rank = capacity // 8, 2
    quotas = (1,) * (world - 1) + (span - world + 1,)
    rng = np.random.default_rng(963)
    lanes = rng.choice(pitch or capacity, span, replace=False)
    records = rng.integers(0, 2**32, (8, capacity), dtype=np.uint32)
    records[6] %= 128

    def hash_column(words, salt):
        lo = int(words[0]) | (int(words[1]) << 32)
        hi = int(words[2]) | (int(words[3]) << 32)
        return oracle(lo, hi, salt)

    owner_hashes = [[] for _ in range(world)]
    for value in range(2 * world * span):
        words = (value, 23, 59, 127)
        owner = hash_column(words, 0x243f6a8885a308d3) % world
        if len(owner_hashes[owner]) < quotas[owner]:
            owner_hashes[owner].append(words)
    assert tuple(map(len, owner_hashes)) == quotas

    expected = np.zeros((8, capacity + 128 * (world - 1)), np.uint32)
    expected[6] = np.iinfo(np.uint32).max
    directory = np.zeros((world, 128), np.uint32)
    starts = np.zeros((world,), np.uint32)
    start = base = 0
    owner_order = [rank] + [owner for owner in range(world) if owner != rank]
    for owner in owner_order:
        hashes = owner_hashes[owner]
        count = len(hashes)
        owner_lanes = lanes[base:base + count]
        records[:4, owner_lanes] = np.asarray(hashes, np.uint32).T
        by_shard = [hash_column(words, 0x13198a2e03707344) % shards for words in hashes]
        order = sorted(range(count), key=lambda i: (by_shard[i], hashes[i][::-1]))
        chunk = records[:, owner_lanes[order]].copy()
        chunk[7] = (rank << 16) | (owner << 8) | (chunk[7] & 255)
        expected[:, start:start + count] = chunk
        directory[owner, 0] = count
        directory[owner, 1:shards + 1] = np.bincount(by_shard, minlength=shards)
        starts[owner] = start
        start += ((count + 127) // 128) * 128
        base += count
    assert start == span + 128 * (world - 1)

    mask = np.zeros((1, capacity), np.uint32)
    mask[0, lanes] = 1
    payload = None if pitch else jnp.arange(capacity, dtype=jnp.uint32)[None] + 8192
    peers = [(rank + offset) % world for offset in range(1, world)]
    send = np.zeros((world - 1, 128), np.uint32)
    send[:, 0], send[:, 1] = directory[peers, 0], starts[peers]
    for bounds in (None, (128, pitch or capacity)):
        actual = module.pack_stream3_shard_directory(
            jnp.asarray(records), payload, jnp.array([capacity], jnp.uint32),
            jnp.array([127], jnp.uint32), local_rank=rank, world_size=world,
            shard_count=shards, valid_mask=jnp.asarray(mask), ordinal_key_bounds=bounds)
        for got, want in zip(actual, (expected, directory[rank:rank + 1],
                                      directory[peers], send), strict=True):
            np.testing.assert_array_equal(got, want)


@pytest.mark.skipif(not os.environ.get('BEAM_SOURCE_ORACLE'), reason='original C++ oracle not configured')
def test_composed_external_stream3_matches_original_cpp_winners_and_routing():
    assert hasattr(module, 'pallas_external_stream3')
    n, rank, world, threshold = 256, 3, 8, 5
    rng = np.random.default_rng(6581)
    words = np.zeros((8,n), np.uint32)
    words[0] = rng.integers(0,70,n,dtype=np.uint32)
    words[3] = np.uint32(0x80000000)
    words[4] = np.arange(n,dtype=np.uint32)
    words[5] = np.uint32(0x10000)
    words[6] = rng.integers(0,8,n,dtype=np.uint32)
    words[7] = np.arange(n,dtype=np.uint32) % 24
    payload = np.arange(n-1,-1,-1,dtype=np.uint32)[None]
    tokens = [n,threshold,rank,world,*np.concatenate((words,payload)).T.ravel()]
    raw = subprocess.run([os.environ['BEAM_SOURCE_ORACLE'],'stream3'],
        input=' '.join(map(str,tokens)),text=True,capture_output=True,check=True,timeout=30)
    lines = raw.stdout.splitlines()
    local_n, remote_n = map(int,lines[1].split())
    expected = np.array([list(map(int,row.split())) for row in lines[4:]],np.uint32).reshape(-1,8)
    lo, ro, lc, counts, offsets = module.pallas_external_stream3(
        jnp.asarray(words),jnp.asarray(payload),jnp.array([n],jnp.uint32),
        jnp.array([threshold],jnp.uint32),local_rank=rank,world_size=world,interpret=True)
    assert int(lc[0,0]) == local_n
    np.testing.assert_array_equal(counts[0,:world],list(map(int,lines[2].split())))
    np.testing.assert_array_equal(offsets[0,:world+1],list(map(int,lines[3].split())))
    np.testing.assert_array_equal(lo[:,:local_n].T,expected[:local_n])
    np.testing.assert_array_equal(ro[:,:remote_n].T,expected[local_n:])
    for result, valid in ((lo,local_n),(ro,remote_n)):
        neutral = np.zeros((8,n-valid),np.uint32)
        neutral[6] = np.uint32(0xffffffff)
        np.testing.assert_array_equal(result[:,valid:],neutral)
