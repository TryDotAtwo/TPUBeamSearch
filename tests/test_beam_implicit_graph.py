"""Exercise the normal graph producer, publication and host path replay."""
import jax
import jax.numpy as jnp
import numpy as np

from tpu_beam_search import ImplicitGraph, prepare_graph_search
from tpu_beam_search.beam_adjacency import successor_codes
from tpu_beam_search.beam_stream2_batch import pallas_stream2_batch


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
