"""Independent full-coordinate checks of the compressed action and hash."""
import jax.numpy as jnp
import numpy as np
import pytest

from tpu_beam_search.beam_coordinate_projection import build_projection


def test_projection_preserves_weighted_scores_moves_and_every_seeded_hash_word():
    # A repeated-label cycle, two copies with a different byte alphabet
    # and one unrelated transposition. The copies also have a different
    # coordinate order. Neither a name nor the local label counts suffice.
    n = 513
    goal = np.full(n, 255, np.uint8)
    primary, image, copy = [0, 1, 2], [5, 3, 4], [6, 7, 8]
    goal[primary] = [1, 2, 1]
    goal[image] = goal[copy] = [199, 37, 199]
    goal[9:13] = [3, 4, 7, 7]
    moves = np.tile(np.arange(n, dtype=np.int32), (2, 1))
    for orbit in (primary, image, copy):
        moves[0, orbit] = np.roll(orbit, -1)
        moves[1, orbit] = np.roll(orbit, 1)
    moves[0, 9:13] = [10, 9, 12, 11]  # Includes a moving monochromatic orbit.

    original, named = goal.copy(), moves.copy()
    projection = build_projection(moves, goal)
    np.testing.assert_array_equal(projection.goal, [1, 2, 1, 3, 4])
    np.testing.assert_array_equal(projection.multiplicities, [3, 3, 3, 1, 1])
    assert projection.generators.dtype == np.int32 and projection.multiplicities.dtype == np.uint32
    assert build_projection(projection.generators, projection.goal) is None
    assert moves.flags.writeable and goal.flags.writeable
    np.testing.assert_array_equal(moves, named)
    np.testing.assert_array_equal(goal, original)

    states = np.stack((goal, goal[moves[0]], goal[moves[1]], goal[moves[0]][moves[1]]))
    compact = np.stack([projection.encode(row) for row in states])
    np.testing.assert_array_equal(projection.decode(jnp.asarray(compact)), states)
    for move, projected in zip(moves, projection.generators, strict=True):
        np.testing.assert_array_equal(projection.decode(compact[:, projected]), states[:, move])
    distances = np.count_nonzero(states != goal, axis=1)
    np.testing.assert_array_equal(distances, [0, 8, 6, 2])
    np.testing.assert_array_equal((compact != projection.goal) @ projection.multiplicities, distances)

    seed = 13
    width = ((n + 4 + 15) // 16) * 16
    table = np.random.default_rng(seed).integers(
        0, 1 << 32, size=(4, width, int(goal.max()) + 1), dtype=np.uint32)
    folded = projection.hash_rows(seed, 16)
    assert folded.shape == (4, 16, 5) and folded.dtype == np.uint32 and not folded[:, 5:].any()
    np.testing.assert_array_equal(
        np.bitwise_xor.reduce(folded[:, np.arange(5), compact], axis=-1),
        np.bitwise_xor.reduce(table[:, np.arange(n), states], axis=-1))

    # Every original orbit still has its multiset and both copies agree.
    # Only the correspondence with the primary cycle has been broken.
    illegal = goal.copy()
    illegal[image] = illegal[copy] = np.roll(goal[image], 1)
    with pytest.raises(ValueError, match="aligned"):
        projection.encode(illegal)


def test_constant_projection_still_checks_each_byte_and_keeps_the_actions():
    goal = np.array([12, 12, 254], np.uint8)
    moves = np.array([[1, 0, 2], [0, 1, 2]], np.int32)
    projection = build_projection(moves, goal)
    assert projection.generators.tolist() == [[0], [0]]
    np.testing.assert_array_equal(projection.decode(projection.encode(goal)), goal)
    with pytest.raises(ValueError):
        projection.encode(goal[[0, 2, 1]])


def test_hamming_recovers_when_the_row_fits_but_the_frontiers_do_not(tmp_path, monkeypatch):
    import jax
    from jax.sharding import Mesh
    from tpu_beam_search import prepare_graph_search
    from tpu_beam_search.beam_permutation_search import estimate_permutation_capacity
    from tpu_beam_search.beam_search_geometry import GeometryCapacityError

    # A cycle and transposition generate S20 on each synchronised copy.
    # There are binom(20, 10) = 184756 reachable labelings, more than K.
    copies, width = 24, 20
    goal = np.zeros(508, np.uint8)
    blocks = np.arange(copies * width).reshape(copies, width)
    goal[blocks[:, width // 2:]] = 1
    moves = np.tile(np.arange(goal.size, dtype=np.int32), (2, 1))
    moves[0, blocks] = np.roll(blocks, 1, axis=1)
    moves[1, blocks[:, :2]] = blocks[:, 1::-1]
    # One real CPU interpreter rank keeps the same local row budget
    # without asking it to simulate a physical ICI network.
    mesh = Mesh(np.asarray(jax.devices("cpu")[:1]), ("core",))
    beam = 1 << 14
    # Even the two uncompressed arenas alone exceed this budget by one.
    budget = 2 * (beam // mesh.size) * (goal.size + 4) - 1
    options = dict(mesh=mesh, max_steps=width, hbm_budget_bytes=budget, interpret=True,
                   parents_per_slot=128, shard_count=1, rings_per_consume=2, final_chunk_width=128,
                   sparse_s2=False, packed_frontier_moves=False)
    with pytest.raises(GeometryCapacityError):
        prepare_graph_search(moves, goal, lambda x, _: x[:, :2], (), beam_width=beam, **options)
    estimate = estimate_permutation_capacity(moves, goal, **options)
    assert estimate.geometry.beam_width >= beam
    assert estimate.geometry.projected_coordinates == width
    session = prepare_graph_search(moves, goal, beam_width=beam, **options)
    assert session.geometry.beam_width == beam
    assert session.geometry.estimated_device_peak_bytes_per_rank <= budget
    assert session.geometry.projected_coordinates == width
    assert session.coordinate_projection.multiplicities.tolist() == [copies] * width
    root = goal[moves[0]]
    encoded = session.coordinate_projection.encode(root)
    np.testing.assert_array_equal(session.coordinate_projection.decode(encoded), root)

    # Both layouts now fit. Bind only the chosen execution, preserving
    # the logical ring and tie traversal even when measured prices reverse
    # the preference based on bytes. Timing rows here are test fixtures.
    from tpu_beam_search import beam_permutation_search as api
    from tpu_beam_search.beam_delivery_evidence import DeliveryEvidence
    bound = []
    def build(*_, **kw):
        bound.append(kw["state_len"])
        return kw
    monkeypatch.setattr(api, "make_sharded_search_calls", build)
    monkeypatch.setattr(api, "prepare_sharded_search_session", lambda calls, **kw: calls)
    roomy = dict(options, hbm_budget_bytes=None, final_chunk_width=None)
    tasks = [("root", root)]
    def prepare(mode="auto", seconds=None, *, directory=tmp_path, links="ordered", **pins):
        cache = DeliveryEvidence(directory, "same-permutations", tasks=tasks)
        result = prepare_graph_search(moves, goal, beam_width=beam, coordinate_layout=mode,
                                      _delivery_evidence=cache, **(roomy | pins))
        plan = result.geometry
        if seconds is not None:
            s = dict(history_mode="ram", status="depth_limit", counts=[beam], paths=[],
                     verification=dict(layers=[links]))
            d = [dict(allocator=dict(peak_bytes_in_use=plan.estimated_device_peak_bytes_per_rank))]
            assert cache.observe(plan, tasks, [s], seconds, d, {})
        return plan, cache

    first, _ = prepare()
    assert first.projected_coordinates == width and bound == [width]
    reference, _ = prepare("full", 2.)
    candidate, _ = prepare("projected", 3.)
    chosen, cache = prepare()
    assert chosen.projected_coordinates is None and bound[-1] == goal.size
    assert cache.decision["coordinates"]["comparable"] == 1
    assert reference.parents_per_slot == candidate.parents_per_slot == chosen.parents_per_slot
    assert reference.shard_count == candidate.shard_count == chosen.shard_count
    # Reprice the same checked start. (3 + 0.5)/2 now beats 2.
    prepare("projected", .5)
    chosen, cache = prepare()
    assert chosen.projected_coordinates == width and bound[-1] == width
    assert cache.decision["coordinates"]["method"] == "paired_ready_requests"

    # The candidate was only observed as a complete schedule. No
    # measurement exists for the projected row at the full row's window.
    # A faster observation with a different ordered link cannot win.
    pair = dict(directory=tmp_path / "joint", solution_mode="first")
    base, _ = prepare("full", 10., **pair, rings_per_consume=None)
    assert base.rings_per_consume > 3
    prepare("projected", 1., **pair, rings_per_consume=3, links="changed")
    prepare("projected", 4., **pair, rings_per_consume=2)
    selected, history = prepare(**pair, rings_per_consume=None)
    assert (selected.projected_coordinates, selected.rings_per_consume) == (width, 2)
    assert history.decision["coordinates"]["estimates"]["no_hits"]["expected_gain_seconds"] == 6.
    assert selected.parents_per_slot == base.parents_per_slot
    assert selected.shard_count == base.shard_count
    assert prepare(**pair, rings_per_consume=base.rings_per_consume)[0].projected_coordinates is None

    # A fresh install can fail before it has a single timing. A transport
    # pin does not pin coordinates. The failure is scoped to the earlier
    # allowance and cannot be used as a speed estimate.
    limit = max(p.estimated_device_peak_bytes_per_rank for p in (reference, candidate))
    fresh = dict(directory=tmp_path / "first-allocation", hbm_budget_bytes=limit,
                 final_chunk_width=reference.final_chunk_width)
    initial, empty = prepare(**fresh)
    assert initial.projected_coordinates == width
    empty.device_oom(initial, tasks)
    retry, cache = prepare(**fresh)
    assert retry.projected_coordinates is None and retry.final_chunk_width == reference.final_chunk_width
    assert cache.decision["coordinates"]["method"] == "projected_hbm_failure"
    assert prepare(**(fresh | dict(hbm_budget_bytes=limit + 1)))[0].projected_coordinates == width


def test_first_full_oom_does_not_disqualify_verified_equal_pitch_projection(tmp_path, monkeypatch):
    import jax
    from tpu_beam_search import beam_permutation_search as api
    from tpu_beam_search.beam_delivery_evidence import DeliveryEvidence

    # A fixed last coordinate disappears. Both physical rows still need
    # one 16-byte group, so the structural tie belongs to the full row.
    mesh = jax.sharding.Mesh(np.asarray(jax.devices("cpu")[:1]), ("core",))
    moves = [[1, 0, 2, 3], [0, 2, 1, 3]]
    tasks = [("root", [2, 1, 0, 3])]
    monkeypatch.setattr(api, "make_sharded_search_calls", lambda *a, **kw: kw)
    monkeypatch.setattr(api, "prepare_sharded_search_session", lambda calls, **kw: calls)

    def prepare(mode="auto", budget=None):
        prices = DeliveryEvidence(tmp_path, "equal-pitch", tasks=tasks)
        session = api.prepare_graph_search(
            moves, [0, 1, 2, 3], mesh=mesh, interpret=True, beam_width=2, max_steps=2,
            solution_mode="first", coordinate_layout=mode, hbm_budget_bytes=budget,
            reuse_frontier=False, sparse_s2=False, _delivery_evidence=prices)
        return session.geometry, prices

    wide, _ = prepare()
    small, checked = prepare("projected")
    assert wide.projected_coordinates is None and small.projected_coordinates == 3
    assert small.frontier_storage_bytes_per_row == wide.frontier_storage_bytes_per_row
    budget = max(p.estimated_device_peak_bytes_per_rank for p in (wide, small))
    result = dict(status="depth_limit", history_mode="ram", counts=[2], paths=[],
                  verification={"layers": ["ordered"]})
    assert checked.observe(small, tasks, [result], 1.,
                           [{"allocator": {"peak_bytes_in_use": budget + 1}}], {})
    failed, cache = prepare(budget=budget + 1)
    assert failed.projected_coordinates is None
    cache.device_oom(failed, tasks)
    recovered, info = prepare(budget=budget + 1)
    assert recovered.projected_coordinates == 3
    assert info.decision["coordinates"]["method"] == "full_hbm_failure"
    # One byte less rules out the measured projection. Additional
    # headroom removes the veto on the original executable.
    blocked, info = prepare(budget=budget)
    assert blocked.projected_coordinates is None
    assert info.decision["coordinates"]["method"] == "projected_hbm_headroom"
    assert prepare(budget=budget + 2)[0].projected_coordinates is None
    result["verification"]["layers"] = ["changed"]
    assert checked.observe(small, tasks, [result], .5,
                           [{"allocator": {"peak_bytes_in_use": budget}}], {})
    blocked, info = prepare(budget=budget + 1)
    assert blocked.projected_coordinates is None
    assert info.decision["coordinates"]["method"] == "conflicting_projected_history"


def test_public_search_uses_original_distance_and_replays_across_the_row_limit():
    import jax
    from jax.sharding import Mesh
    from tpu_beam_search.beam_permutation_search import prepare_graph_search

    # Each action swaps one pair in the quotient. On the original graph
    # they repair 6 and 520 positions, respectively. Beam one must keep
    # the second action and report the exact original intermediate state.
    goal = np.array([0, 1] * 260 + [2, 3] * 3 + [4, 5, 6], dtype=np.uint8)
    moves = np.tile(np.arange(goal.size, dtype=np.int32), (2, 1))
    moves[0, 520:526] ^= 1
    moves[1, :520] ^= 1
    start = goal[moves[0]][moves[1]]
    mesh = Mesh(np.asarray(jax.devices("cpu")[:1]), ("core",))
    options = dict(mesh=mesh, beam_width=1, max_steps=2, solution_mode="first", interpret=True)
    with pytest.raises(ValueError, match="custom scoring"):
        prepare_graph_search(moves, goal, lambda x, w: x, (), **options)
    session = prepare_graph_search(moves, goal, **options)
    assert session.coordinate_projection.goal.size == 4
    broken = start.copy()
    broken[:2] = goal[:2]
    with pytest.raises(ValueError):
        session.search(broken)
    result, solutions = session.search(start)
    assert result.status == "stop" and result.published.counts == (1,)
    assert session.verify_frontier(start, result.published)["checked_links"] == 1
    np.testing.assert_array_equal(result.published.read_rank(0, [0])[0], start[moves[1]])
    assert solutions[0].replay.reached_goal and tuple(solutions[0].path.moves) == (1, 0)
    np.testing.assert_array_equal(solutions[0].replay.final_state, goal)
