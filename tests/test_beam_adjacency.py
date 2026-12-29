"""Exercise ordinary search from directed graph input to checked history."""
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tpu_beam_search import AdjacencyGraph, cli, prepare_graph_search
from tpu_beam_search.beam_adjacency import successor_codes


def test_ordered_csr_edges_use_global_cutoff_and_replay_through_a_sink(tmp_path, monkeypatch):
    # More than one byte per vertex. First layer keeps 1 and 259.
    # Vertex 1 has no exits. The two outgoing edges to 4 must resolve
    # to ordinal zero on row 259. Only 4 reaches 6 on the third move.
    rows = [[] for _ in range(260)]
    rows[0], rows[259], rows[4] = [1, 259, 1, 3, 200, 198], [4, 5, 4], [6]
    scores = [2**40] * len(rows)
    scores[259], scores[1] = -1, 0
    source = tmp_path / "directed.json"
    source.write_text(json.dumps(dict(start=0, goal=6, adjacency=rows, scores=scores)))
    args = cli._parser().parse_args(["solve", str(source), "--beam", "2", "--max-steps", "3",
                                    "--cpu", "--verify-frontier", "--rings-per-consume", "2",
                                    "--cache-dir", str(tmp_path)])
    monkeypatch.setattr(cli.jax.config, "update", lambda *args: None)
    report = cli._run(args, cli.Events())
    assert report["graph"]["layout"] == "csr" and report["score_classes"] == 3
    assert report["geometry"]["rings_per_consume"] == 2
    search, = report["searches"]
    assert search["status"] == "stop" and search["depth"] == 2
    assert search["paths"] == [[1, 0, 0]]
    assert search["vertices"] == [[0, 259, 4, 6]]
    assert search["verification"]["checked_links"] == 4
    assert search["verification"]["final_rows"] == 2
    assert search["verification"]["distinct_vertices"] == 2
    assert search["verification"]["vertex_range"] == [4, 5]


def test_dense_boundary_and_checked_birth_request():
    # The last legal action uses all bits of the route byte. Dense and
    # CSR data produce the same per-source order without a fake self-loop.
    graph = AdjacencyGraph(indptr=[0, 2, 4, 5], targets=[1, 2, 1, 2, 0])
    assert graph.structure.layout == "dense"
    table = jax.device_put(graph.transition_table())
    rows = jnp.pad(jnp.asarray([graph.encode(i) for i in range(3)]), ((0, 0), (0, 12)))
    assert successor_codes(rows, table).tolist() == [[2, 3], [2, 3], [1, 0]]
    from tpu_beam_search.beam_final_materialization_round import GraphFinal, _materialize_graph_rows
    req = jnp.zeros((4, 4), jnp.uint32).at[0].set(jnp.array([2, 0, 1, 2], jnp.uint32))
    req = req.at[3, 1:].set(1 << 16)
    phase = GraphFinal(table, jnp.array([3], jnp.uint32))
    children, bad = _materialize_graph_rows(phase, rows, req, 0, 3)
    assert not bad and children[:3, 0].tolist() == [1, 3, 3]
    assert _materialize_graph_rows(phase, rows, req, 0, 4)[1]
    assert _materialize_graph_rows(phase._replace(previous_counts=jnp.array([2])), rows, req, 0, 1)[1]
    with pytest.raises(ValueError, match="absent edge"):
        graph.vertex_path(2, [1])
    with pytest.raises(ValueError, match="destination"):
        AdjacencyGraph([[1], [-1]])
    assert AdjacencyGraph([[0] * 256]).vertex_path(0, [255]) == [0, 0]


def test_compact_narrow_csr_replays_parallel_arcs_after_sink_rows():
    rows = [[] for _ in range(70)]
    rows[0] = list(range(1, 66))
    rows[65], rows[66], rows[67] = [66, 66, 67], [68, 69], [66, 66]
    graph = AdjacencyGraph(rows)
    degree = graph.structure
    assert degree.layout == "csr" and not degree.extended_edges
    assert [degree.max_edges(p) for p in (0, 1, 2, 3, 65)] == [0, 65, 68, 70, 72]
    assert [degree.parents_fitting(e) for e in (64, 65, 69, 71, 72)] == [0, 1, 2, 3, 70]
    mesh = jax.sharding.Mesh(np.asarray(jax.devices("cpu")[:1]), ("core",))
    session = prepare_graph_search(graph, 69, mesh=mesh, beam_width=65, max_steps=3,
                                   shard_count=1, interpret=True)
    plan = session.geometry
    # A 65x65 rectangle can have at most 72 edges from distinct parents.
    assert plan.logical_parents_per_slot and plan.work.live_edges_upper_bound == 72
    assert 72 <= plan.work.score_slots < 65 * 65
    result, solutions = session.search(0)
    assert result.status == "stop" and result.published.depth == 2
    solution, = solutions
    assert solution.path.moves == (64, 0, 1) and solution.replay.reached_goal
    assert graph.vertex_path(0, solution.path.moves) == [0, 65, 66, 69]
    assert session.verify_frontier(0, result.published)["checked_links"] == 67

    wide = AdjacencyGraph([[1] * 300, [2] * 100, [3] * 100, [0] * 100, []])
    assert wide.structure.producer_rows(2) == 2  # 400 edges. A padded 2x300 requires three groups.


def test_regular_wide_edges_cross_rows_and_preserve_nonzero_parent():
    from tpu_beam_search.beam_adjacency import EDGE_GROUP_BITS
    from tpu_beam_search.beam_edge_stream import _edges
    from tpu_beam_search.beam_final_materialization_round import GraphFinal, _materialize_graph_rows

    graph = AdjacencyGraph([[1] * 256 + [2], [2] * 256 + [0], [0] * 256 + [1]])
    table = jax.device_put(graph.transition_table())
    assert table.offsets is None and table.extended_edges
    parents = jnp.pad(jnp.asarray([graph.encode(i) for i in [2, 0]]), ((0, 0), (0, 12)))
    counts = jnp.array([0, 2], jnp.uint32)
    codes, indices, ordinal, live = _edges(
        jnp.stack([parents, parents]), counts, table, 1, jnp.uint32(255), 260)
    assert codes[jnp.asarray([0, 1, 2, 258, 259])].tolist() == [1, 2, 2, 3, 0]
    assert indices[1:3].tolist() == [0, 1] and ordinal[1:3].tolist() == [256, 0]
    assert int(live.sum()) == 259
    req = jnp.zeros((4, 1), jnp.uint32).at[0, 0].set((1 << EDGE_GROUP_BITS) | 1)
    req = req.at[1, 0].set(1)
    children, bad = _materialize_graph_rows(GraphFinal(table, counts), parents, req, 1, 1)
    assert not bad and children[0, 0] == 3
    assert _materialize_graph_rows(GraphFinal(table, counts), parents, req.at[0, 0].set(1), 1, 1)[1]


def test_extended_csr_ordinals_survive_published_history_and_solved_hit(tmp_path):
    # The middle pair of parallel edges spans two groups. The earlier
    # ordinal 255 must win even though the next route's low byte is zero.
    graph = AdjacencyGraph([[4] * 256 + [1], [4] * 255 + [2, 2], [4] * 256 + [3], [], []],
                           scores=[0, 0, 0, 0, 1])
    mesh = jax.sharding.Mesh(np.asarray(jax.devices("cpu")[:1]), ("core",))
    session = prepare_graph_search(graph, 3, mesh=mesh, beam_width=1, max_steps=3,
                                   parents_per_slot=1, shard_count=1, interpret=True)
    result, solutions = session.search(0, history_directory=tmp_path)
    assert result.status == "stop" and result.published.depth == 2
    solution, = solutions
    assert solution.path.moves == (256, 255, 256) and solution.replay.reached_goal
    assert solution.path.prefix.parent_indices == (0, 0, 0)
    assert graph.vertex_path(0, solution.path.moves) == [0, 1, 2, 3]
    assert session.verify_frontier(0, result.published)["vertex_range"] == [2, 2]


def test_routed_capacity_covers_every_target_when_ties_make_the_cut_ineffective():
    from tpu_beam_search.beam_hash import hash128_owner, hash128_shard

    # Targets include a second ID byte, repeats and unreachable vertices.
    graph = AdjacencyGraph([list(range(513)) + [511] * 19] + [[]] * 514)
    table = np.random.default_rng(42).integers(0, 1 << 32, (4, 16, 256), dtype=np.uint32)
    for i in range(4):
        table[0, i] = np.arange(256, dtype=np.uint32) << (8 * i)
    words = np.bitwise_xor.reduce(
        np.stack([table[:, i, :][:, ((np.arange(1, 514) >> (8 * i)) & 255)]
                  for i in range(4)]), axis=0)
    routed = graph.routed_target_bounds(table, 3, (1, 2, 3, 6, 8))
    owners = np.asarray(hash128_owner(jnp.asarray(words), 3))
    for shards, bound in routed.items():
        bucket = np.asarray(hash128_shard(jnp.asarray(words), shards))
        assert bound == np.bincount(owners * shards + bucket).max()

    # With one rank, one shard, the old 128 balanced rows + a 256-edge
    # producer would choose B=512. All 513 targets can tie in this shard.
    mesh = jax.sharding.Mesh(np.asarray(jax.devices("cpu")[:1]), ("core",))
    plan = prepare_graph_search(graph, 514, mesh=mesh, beam_width=1, max_steps=1,
                                parents_per_slot=1, shard_count=1, interpret=True).geometry
    assert plan.reserve_certified and plan.clean_bucket_bound == plan.resident_reserve == 513
    assert plan.max_live_candidates == 256 and plan.bank_capacity == 1024


def test_implicit_tied_layer_admits_uniform_reserve_or_keeps_dynamic_fallback():
    from tpu_beam_search import ImplicitGraph

    # From 0 the first 32 children are 1..32. Their children are the
    # 1024 distinct IDs 33..1056. The goal is absent and every priority
    # is zero, so even an exact request 2 cannot discard any of them.
    def transition(xp, vertex, move):
        return (vertex * xp.uint32(32) + move + xp.uint32(1)) % xp.uint32(1057)

    graph = ImplicitGraph(1058, 32, transition)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices("cpu")[:1]), ("core",))
    options = dict(mesh=mesh, beam_width=32, max_steps=2, parents_per_slot=1,
                   rings_per_consume=1, interpret=True)
    plan = prepare_graph_search(graph, 1057, **options).geometry
    assert plan.reserve_certified and plan.clean_bucket_bound == plan.resident_reserve == 1024
    assert plan.max_live_candidates == 32 and plan.bank_capacity == 2048

    # With the same shard count and one byte below that plan's peak,
    # allow the ordinary checked request-2 path without certifying it.
    limited = prepare_graph_search(
        graph, 1057, **options, shard_count=plan.shard_count,
        hbm_budget_bytes=plan.estimated_device_peak_bytes_per_rank - 1).geometry
    assert limited.beam_width == 32 and limited.clean_bucket_bound == 1024
    assert not limited.reserve_certified and limited.bank_capacity < plan.bank_capacity


def test_execution_window_changes_only_after_matching_ordered_first_hit(tmp_path):
    from tpu_beam_search.beam_delivery_evidence import DeliveryEvidence

    # Two parallel goal edges at the first lane of rings 2 and 4. The
    # single-rank consumer must stop inside the window, including after a
    # paid window change, without draining the second goal edge.
    graph = AdjacencyGraph([[1] * 256 + [2] + [1] * 511 + [2], [], []])
    mesh = jax.sharding.Mesh(np.asarray(jax.devices("cpu")[:1]), ("core",))
    tasks = [("start", 0)]

    def prepare(window=None):
        evidence = DeliveryEvidence(tmp_path, "ordered-csr", tasks=tasks)
        session = prepare_graph_search(
            graph, 2, mesh=mesh, beam_width=1, max_steps=1, parents_per_slot=1,
            shard_count=1, interpret=True, rings_per_consume=window, _delivery_evidence=evidence)
        return session, evidence

    def record(session, cache, search, seconds):
        # Control elapsed time only. All outcomes and counters come from the
        # public search, except for the deliberately corrupted observation.
        assert cache.observe(session.geometry, tasks, [search], seconds,
                             [{"allocator": {"peak_bytes_in_use": 1}}], {})

    def search(window, seconds):
        session, evidence = prepare(window)
        rows = []
        result, solutions = session.search(0, on_depth=rows.append)
        assert result.status == "stop" and result.published.depth == 0
        assert result.solved.attempted_by_rank == (1,)
        assert [r["consumed_rings"] for r in rows] == [2]
        solution, = solutions
        assert solution.path.moves == (256,) and solution.replay.reached_goal
        row = dict(status=result.status, history_mode="ram", counts=result.published.counts,
                   paths=[solution.path.moves], layers=rows, attempted_by_rank=result.solved.attempted_by_rank,
                   verification=session.verify_frontier(0, result.published))
        record(session, evidence, row, seconds)
        return session, row

    reference, row = search(None, 3.)
    assert reference.geometry.rings_per_consume == 4
    search(3, 2.)
    record(*prepare(2), dict(row, attempted_by_rank=(2,)), 1.)
    record(*prepare(1), row, 0.5)
    selected, cache = prepare()
    assert selected.geometry.rings_per_consume == cache.decision["rings_per_consume"] == 3
    assert selected._session.calls.frontier_calls.consumer_block.width == 3
    assert prepare(4)[0].geometry.rings_per_consume == 4


def test_first_graph_hit_keeps_the_earliest_ordinal_and_counts_every_attempt():
    # A single physical ring spans edge groups. Goal arcs all have the
    # same priority and solution hash. Ordinal 256 is the actual winner.
    graph = AdjacencyGraph([[2] * 256 + [1] * 1025, [], []])
    mesh = jax.sharding.Mesh(np.asarray(jax.devices("cpu")[:1]), ("core",))
    options = dict(mesh=mesh, beam_width=1, max_steps=1, parents_per_slot=8,
                   shard_count=1, interpret=True)
    automatic = prepare_graph_search(graph, 1, **options)
    done, solutions = automatic.search(0)
    assert done.status == "stop" and done.solved.attempted_by_rank == (1025,)
    assert done.solved.overflow_by_rank == (False,)
    solution, = solutions
    assert solution.path.moves == (256,) and solution.replay.reached_goal

    bounded = prepare_graph_search(graph, 1, **options, solution_mode="first", solved_capacity=1024)
    failed, solutions = bounded.search(0)
    assert failed.status == "solved_overflow" and failed.solved.attempted_by_rank == (1025,)
    assert failed.solved.overflow_by_rank == (True,) and not solutions


def test_extended_link_checks_origin_before_following_the_parent():
    from tpu_beam_search.beam_adjacency import EDGE_GROUP_BITS
    from tpu_beam_search.beam_history import HistoryEntry, reconstruct_history

    def previous(rank, layer, index):
        assert (rank, layer, index) == (1, 0, 7)
        return HistoryEntry(0, 255)

    def resolve(word):
        return reconstruct_history(HistoryEntry(word, 1 << 16), depth=2, world_size=2,
                                   move_count=257, read_entry=previous)

    packed = (7 << 32) | (1 << EDGE_GROUP_BITS) | 1
    path = resolve(packed)
    assert path.parent_indices == (0, 7) and path.moves == (255, 256)
    with pytest.raises(ValueError, match="source"):
        resolve(packed ^ (1 << EDGE_GROUP_BITS))
    with pytest.raises(ValueError, match="move_count"):
        resolve(packed + 1)


def test_graph_final_memory_and_csr_limit_match_forward_and_inverse_planning():
    from tpu_beam_search.beam_search_geometry import (
        GeometryCapacityError, plan_permutation_search_geometry as plan,
    )

    # Fix the same slot, bank and 16-byte rows. Only permutations expand
    # the full parent arena. No device execution or allocator peak is assumed.
    options = dict(rank_count=2, move_count=256, state_width=16,
                   parents_per_slot=1, shard_count=1, rings_per_consume=1)
    dense = AdjacencyGraph([[0] * 256]).structure
    csr = AdjacencyGraph([list(range(513))] + [[]] * 512).structure
    compact = plan(beam_width=512, structure=dense, **options)
    generic = plan(beam_width=512, **options)
    rows = 256
    # Two frontiers, five history fields and two marks per row. The
    # resident banks and both histogram versions have width 1024.
    resident = 2 * (8 * 1024 + 2 * (1024 + 128)) * 4
    fixed = resident + rows * (2 * 16 + (5 + 2) * 4)
    assert compact.known_device_bytes_per_rank == fixed
    assert generic.known_device_bytes_per_rank == fixed + rows * 128

    # Two CSR directory words per row cost exactly as much as 128 more
    # dense input rows. Losing the directory on refusal would suggest 768.
    budget = dict(compact.device_memory_phases)['candidate_windows'] + rows * 2 * 4
    options['hbm_budget_bytes'] = budget
    exact = plan(beam_width=512, structure=csr, **options)
    assert exact.known_device_bytes_per_rank == fixed
    assert exact.estimated_device_peak_bytes_per_rank == budget
    assert plan(beam_width='max', structure=csr, **options).beam_width == 512
    with pytest.raises(GeometryCapacityError, match='largest named-array estimate beam_width=512 '):
        plan(beam_width=513, structure=csr, **options)
