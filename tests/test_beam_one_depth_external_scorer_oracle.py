def test_cpu_publication_oracle_preserves_cuda_hash_order():
    from benchmarks import beam_candidate_donor_default_physical_gate as donor
    from benchmarks.beam_one_depth_external_scorer_physical_gate import (
        _cpu_selected_by_destination,
    )

    problem = donor._build_problem()
    selected = _cpu_selected_by_destination(problem, threshold=34)
    first = selected["by_destination"][0][:4]

    # CUDA Stream4 keeps Hash128 order in each survivor shard; final less/equal
    # scans preserve that traversal when assigning balanced destination slots.
    observed = [
        (record[4] | (record[5] << 32), record[7])
        for record, _ in first
    ]
    assert observed == [(19, 0x12), (31, 0x0E), (14, 0x16), (15, 0x08)]


def test_generic_cpu_selector_derives_threshold_and_keeps_only_needed_ties():
    from benchmarks import beam_candidate_donor_default_physical_gate as donor
    from benchmarks.beam_one_depth_external_scorer_physical_gate import (
        _cpu_select_unique_final_records,
    )

    def hash_for_owner(owner, start):
        for low in range(start, start + 256):
            words = (low, 0, 0, 0)
            if donor._owner(words) == owner:
                return words
        raise AssertionError(f"could not find a hash owned by rank {owner}")

    def record(owner, seed, score, parent, move=0):
        return hash_for_owner(owner, seed) + (
            parent, 0, score, (owner << 8) | move)

    repeated = hash_for_owner(0, 1)
    candidates = [[], [], [], []]
    candidates[0].extend([
        repeated + (90, 0, 1, 0),  # loses to the lower-score duplicate
        repeated + (91, 0, 0, 1),
        record(0, 4000, 3, 5),
    ])
    candidates[1].extend([
        record(1, 1000, 2, 2),
        record(1, 5000, 4, 6),
    ])
    candidates[2].append(record(2, 2000, 3, 3))
    candidates[3].append(record(3, 3000, 3, 4))

    selected = _cpu_select_unique_final_records(
        candidates, expected_total=4)

    assert selected["expected_threshold"] == 3
    assert selected["pre_cap_unique_records"] == 6
    assert selected["selected_below_threshold"] == 2
    assert selected["selected_at_threshold"] == 2
    assert sum(map(len, selected["by_destination"])) == 4
    selected_records = [
        record for rows in selected["by_destination"] for record, _ in rows
    ]
    assert len({record[:4] for record in selected_records}) == 4


def test_cpu_stream3_oracle_uses_score_then_original_payload_for_hash_winner():
    import numpy as np
    from benchmarks import beam_candidate_donor_default_physical_gate as donor
    from benchmarks import beam_candidate_outer_ring_physical_gate as outer

    target = np.zeros((donor.STATE_WIDTH,), dtype=np.uint8)
    target[0], target[1] = 0, 2
    frontier = np.zeros((donor.RANKS, donor.FRONTIER_CAPACITY,
                         donor.STATE_WIDTH), dtype=np.uint8)
    frontier[0, 0] = target
    swap_first_two = np.arange(donor.STATE_WIDTH, dtype=np.int32)
    swap_first_two[[0, 1]] = swap_first_two[[1, 0]]
    frontier[0, 1] = target[swap_first_two]

    generators = np.broadcast_to(
        np.arange(donor.STATE_WIDTH, dtype=np.int32),
        (donor.MOVE_COUNT, donor.STATE_WIDTH),
    ).copy()
    generators[1] = swap_first_two
    problem = donor.Problem(
        frontier=frontier,
        generators=generators,
        central=np.zeros((donor.STATE_WIDTH,), dtype=np.uint8),
        zobrist=np.random.default_rng(7).integers(
            0, 1 << 32,
            (4, donor.STATE_WIDTH * 3),
            dtype=np.uint32,
        ),
        scores=np.zeros((donor.MOVE_COUNT,), dtype=np.float32),
        rank_counts=(2, 0, 0, 0),
    )
    wanted_hash = tuple(map(int, donor._hash_state(target, problem.zobrist)))

    for oracle in (donor._cpu_ring_unique_records,
                   outer._cpu_ring_unique_records):
        winners = oracle(problem, 0, 0, threshold=6)
        winner = next(record for record in winners if record[0] == wanted_hash)
        # Parent 1 reaches the same child with score 2, after parent 0's
        # score-6 candidate in original payload order. CUDA Stream3 sorts
        # equal hashes by (score_key, payload_id), so the lower score wins.
        assert winner[1:] == (1, 2, 1, 31)
