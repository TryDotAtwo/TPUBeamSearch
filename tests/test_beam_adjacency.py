"""Exercise ordinary search from directed graph input to checked history."""
import json

import jax
import jax.numpy as jnp
import pytest

from tpu_beam_search import AdjacencyGraph, cli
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
                                    "--cpu", "--verify-frontier", "--cache-dir", str(tmp_path)])
    monkeypatch.setattr(cli.jax.config, "update", lambda *args: None)
    report = cli._run(args, cli.Events())
    assert report["graph"]["layout"] == "csr" and report["score_classes"] == 3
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
    with pytest.raises(ValueError, match="route byte"):
        AdjacencyGraph([[0] * 257])
    assert AdjacencyGraph([[0] * 256]).vertex_path(0, [255]) == [0, 0]
