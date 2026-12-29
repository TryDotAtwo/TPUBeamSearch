"""Exercise the normal graph producer, publication and host path replay."""
import jax
import jax.numpy as jnp
import numpy as np

from tpu_beam_search import ImplicitGraph, prepare_graph_search
from tpu_beam_search.beam_adjacency import successor_codes
from tpu_beam_search.beam_stream2_batch import pallas_stream2_batch


def test_implicit_evidence_binds_operations_captures_and_snapshot_without_evaluation():
    def graph(step, values, priority=None):
        def rule(xp, vertex, move, offsets):
            return (vertex + offsets[move] + xp.uint32(step)) % xp.uint32(7)
        return ImplicitGraph(7, 2, rule, priority=priority, priority_limit=1,
                             parameters=(values,))

    values = np.array([1, 2], np.uint32)
    first = graph(1, values)
    key = first.identity()
    assert key and graph(1, values.copy()).identity() == key
    assert graph(2, values).identity() != key
    assert graph(1, values, lambda xp, v, a: v % xp.uint32(2)).identity() != key
    values[1] = 3
    assert first.identity() == key and graph(1, values).identity() != key

    def unused(xp, vertex, move):
        raise AssertionError

    # A mutable capture cannot authorize a cached schedule, even if it
    # currently holds the same scalar as a closed rule.
    captured = [1]
    other = ImplicitGraph(7, 2, lambda xp, v, m: v + captured[0])
    assert other.identity() is None
    assert ImplicitGraph(7, 2, unused).identity() is None  # external builtin


def test_implicit_search_keeps_high_ids_and_original_parallel_move():
    n = 2**32 - 2
    start, preferred, goal = n - 2, n - 1, 1

    def transition(xp, vertex, move, choices):
        root = vertex == xp.uint32(start)
        dest = xp.where(root, choices[move], xp.uint32(goal))
        # A masked goal before two parallel winning moves must not stop S2.
        active = xp.where(root, move != 1, (vertex == choices[2]) & (move == 3))
        return dest, active

    def priority(xp, vertex, choices):
        # Vertex zero is a safe placeholder for absent arcs and padding.
        # Its out-of-domain key must not fail a live parent with a hole.
        return xp.where(vertex == 0, xp.uint32(2), (vertex != choices[2]).astype(xp.uint32))

    choices = np.array([n - 3, goal, preferred, preferred], np.uint32)
    graph = ImplicitGraph(n, 4, transition, parameters=(choices,),
                          priority=priority, priority_limit=1)
    table = jax.device_put(graph.transition_table())
    assert graph.structure.edge_count is None and graph.structure.max_edges(2) == 8
    assert sum(x.nbytes for x in jax.tree.leaves(table)) == choices.nbytes + 4 * 4
    row = jnp.asarray(graph.encode(start))[None, :]
    assert successor_codes(row, table).tolist() == [[n - 2, 0, n, n]]

    mesh = jax.sharding.Mesh(np.asarray(jax.devices("cpu")[:1]), ("core",))
    session = prepare_graph_search(graph, goal, mesh=mesh, beam_width=1,
                                   max_steps=2, shard_count=1, interpret=True)
    result, solutions = session.search(start)
    assert result.status == "stop" and result.published.depth == 1
    solution, = solutions
    assert solution.path.moves == (2, 3) and solution.replay.reached_goal
    assert graph.vertex_path(start, solution.path.moves) == [start, preferred, goal]
    assert session.verify_frontier(start, result.published)["vertex_range"] == [preferred, preferred]


def test_implicit_wide_moves_cross_windows_and_replay_high_vertices():
    n = 2**32 - 2
    start, middle, goal = n - 3, n - 1, n - 2

    def transition(xp, vertex, move):
        root = vertex == xp.uint32(start)
        # The first two rings have no edges. The next ring contains a
        # single winner, followed by a hole. The goal also needs a high bit.
        active = ((root & (move == 512)) |
                  ((vertex == xp.uint32(middle)) & (move == 257)))
        dest = xp.where(root, xp.uint32(middle), xp.uint32(goal))
        return xp.where(active, dest, xp.uint32(0xffffffff)), active

    graph = ImplicitGraph(n, 514, transition)
    table = jax.device_put(graph.transition_table())
    assert table.row_stride == 514 and table.move_count == 256
    assert table.ordinals is None and not jax.tree.leaves(table)
    codes, ok = table._lookup(jnp.full((3,), jnp.uint32(start + 1), jnp.uint32),
                              jnp.array([511, 512, 513], jnp.uint32))
    assert codes.tolist() == [0, n, 0] and ok.all()

    mesh = jax.sharding.Mesh(np.asarray(jax.devices("cpu")[:1]), ("core",))
    session = prepare_graph_search(graph, goal, mesh=mesh, beam_width=1, max_steps=2,
                                   parents_per_slot=1, rings_per_consume=2,
                                   shard_count=1, interpret=True)
    assert session.geometry_timing_target is not None
    layers = []
    result, solutions = session.search(start, on_depth=layers.append)
    assert layers[0]["consumed_rings"] == 3
    assert result.status == "stop" and result.published.depth == 1
    solution, = solutions
    assert solution.path.moves == (512, 257) and solution.replay.reached_goal
    assert graph.vertex_path(start, solution.path.moves) == [start, middle, goal]
    verified = session.verify_frontier(start, result.published)
    assert verified["vertex_range"] == [middle, middle] and verified["checked_links"] == 1


def test_wide_regular_window_does_not_wrap_at_a_word_of_slots_or_rings():
    from tpu_beam_search.beam_edge_stream import _edges
    from tpu_beam_search.beam_frontier_scheduler import _ring_origin

    # One route tile at a time, even though the callback's degree uses
    # every allowed group bit. Materialize only the parents, never the edges.
    stride = (1 << 31) - 1
    lanes = 256
    graph = ImplicitGraph(513, stride, lambda xp, v, m: v)
    table = jax.device_put(graph.transition_table())
    rows = jnp.asarray(np.stack([graph.encode(i) for i in range(513)]))[None]
    counts = jnp.asarray([513], jnp.uint32)
    for index in ((1 << 32) // lanes - 1, 1 << 32):
        parent, move = _ring_origin(index, table, lanes)
        codes, parents, moves, live = _edges(
            rows, counts, table, 0, jnp.uint32(move), lanes, parent_base=jnp.uint32(parent))
        expected = [divmod(index * lanes + i, stride) for i in range(lanes)]
        assert live.all() and list(zip(parents.tolist(), moves.tolist())) == expected
        assert codes.tolist() == [p + 1 for p, _ in expected]


def test_implicit_invalid_live_edges_close_both_s2_outputs():
    def transition(xp, vertex, move):
        # One masked invalid destination, one live invalid destination,
        # one invalid priority, and a legal goal in the same parent row.
        return xp.where(move < 2, xp.uint32(4), move), move != 0

    graph = ImplicitGraph(4, 4, transition,
                          priority=lambda xp, v: xp.where(v == 2, -1, 0))
    table = jax.device_put(graph.transition_table())
    rows = jnp.asarray(graph.encode(0))[None, :]
    codes = successor_codes(rows, table)
    assert codes.tolist() == [[0, 0xffffffff, 3, 4]]
    batch = pallas_stream2_batch(
        rows, table, jnp.asarray(graph.encode(3)), jnp.zeros((4, 4 * 256), jnp.uint32),
        jnp.array([1], jnp.uint32), codes, jnp.zeros((2,), jnp.uint32),
        jnp.zeros((1,), jnp.uint32), score_bins=1, interpret=True)
    assert batch.error[:, 0].tolist() == [2, 1]
    assert batch.count.tolist() == [0] and not batch.found.any()
    from tpu_beam_search.beam_candidate_ring import assemble_candidate_ring
    control = jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(1)
    ring = assemble_candidate_ring((batch,), control, slot_candidate_capacity=4,
                                   move_count=4, candidate_capacity=128, interpret=True)
    assert ring.error[:, 0].tolist() == [2, 1]
    assert not ring.valid_mask.any() and not ring.batch.found.any() and not ring.live_count.any()
