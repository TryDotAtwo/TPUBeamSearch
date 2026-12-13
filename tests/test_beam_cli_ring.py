"""CLI must pass the experimental geometry through without truncating it."""

from types import SimpleNamespace

import numpy as np
import pytest


def test_cli_forwards_and_reports_ring_geometry(monkeypatch, tmp_path):
    import tpu_beam_search.cli as cli
    from tpu_beam_search.stream1_architecture import Stream1Architecture

    arch = Stream1Architecture(STATE_LEN=2, STATE_STORAGE_LEN=128, NUM_CLASSES=2,
        HIDDEN1=4, HIDDEN2=4, RESIDUAL_COUNT=0, MOVE_COUNT=2)
    weights = SimpleNamespace(output=SimpleNamespace(weight=np.zeros((4, 2))))
    provenance = dict(graph_hash=None, normalization='folded_batch_norm', source_dtype='fp32', files={})
    central = np.zeros((128,), np.uint8)
    central[1] = 1
    generators = np.tile(np.arange(128, dtype=np.int32), (2, 1))
    generators[1, :2] = [1, 0]
    puzzle = SimpleNamespace(central=central, generators=generators, names=('a', 'b'),
                             state_len=2, graph_hash='graph', sha256='fixture')
    monkeypatch.setattr(cli, '_load_export', lambda *a, **kw: (arch, weights, provenance))
    monkeypatch.setattr(cli, 'load_puzzle_graph', lambda *a, **kw: puzzle)
    monkeypatch.setattr(cli, 'make_native_zobrist_words', lambda *a, **kw: np.zeros((4, 256), np.uint32))
    # This sandbox forbids the atomic rename in its external pytest temp dir;
    # this fixture only checks CLI geometry and the report contents.
    monkeypatch.setattr(cli.Path, 'replace', lambda self, target: target)
    seen = {}
    def search(**options):
        seen.update(options)
        return SimpleNamespace(status='exhausted', depth=1, counts=(0, 0, 0, 0), solution=None, solutions=(),
                               collection_status=None, reflection_runs=(),
                               solved_overflow_ranks=(), solved_attempted_counts=())
    monkeypatch.setattr(cli, 'search_model_frontiers', search)

    report = cli.main(['--weights', 'unused', '--puzzle-info', 'unused', '--scramble=',
        '--beam', '4', '--parent-batch', '1', '--inference-batch', '3',
        '--experimental-ring-slots', '2', '--experimental-live-schedule',
        '--experimental-bounded-live-loop',
        '--experimental-tiled-transport', '--experimental-async-history',
        '--experimental-pipeline-tiles', '--experimental-overlap-local-transport',
        '--experimental-split-peer-transport', '--experimental-s4-during-peer-dma',
        '--experimental-independent-s2', '--experimental-independent-s4', '--experimental-scatter-histogram',
        '--output', str(tmp_path / 'run.json')])
    assert seen['experimental_ring_slots'] == 2
    assert seen['experimental_live_schedule'] is True
    assert seen['experimental_bounded_live_loop'] is True
    assert seen['experimental_tiled_transport'] is True
    assert seen['experimental_async_history'] is True
    assert seen['experimental_pipeline_tiles'] is True
    assert seen['experimental_overlap_local_transport'] is True
    assert seen['experimental_split_peer_transport'] is True
    assert seen['experimental_s4_during_peer_dma'] is True
    assert seen['experimental_independent_s2'] is True
    assert seen['experimental_independent_s4'] is True
    assert seen['experimental_prefetch_score_groups'] is False
    assert seen['experimental_scatter_histogram'] is True
    assert seen['inference_batch'] == 3
    assert seen['solved_capacity'] == 1024
    assert report['solved_capacity_per_rank'] == 1024
    assert report['solved_overflow_ranks'] == []
    assert report['solved_attempted_counts'] == []
    assert report['experimental_ring_slots'] == 2
    assert report['experimental_live_schedule'] is True
    assert report['experimental_bounded_live_loop'] is True
    assert report['experimental_tiled_transport'] is True
    assert report['experimental_async_history'] is True
    assert report['experimental_pipeline_tiles'] is True
    assert report['experimental_overlap_local_transport'] is True
    assert report['experimental_split_peer_transport'] is True
    assert report['experimental_s4_during_peer_dma'] is True
    assert report['experimental_independent_s2'] is True
    assert report['experimental_independent_s4'] is True
    assert report['experimental_prefetch_score_groups'] is False
    assert report['experimental_scatter_histogram'] is True
    report = cli.main(['--weights', 'unused', '--puzzle-info', 'unused', '--scramble=',
        '--beam', '4', '--parent-batch', '1', '--inference-batch', '4',
        '--experimental-ring-slots', '2', '--experimental-prefetch-score-groups',
        '--output', str(tmp_path / 'prefetched.json')])
    assert seen['experimental_prefetch_score_groups'] is True
    assert report['experimental_prefetch_score_groups'] is True
    assert seen['experimental_bounded_live_loop'] is False
    assert report['experimental_bounded_live_loop'] is False
    assert seen['experimental_scatter_histogram'] is False
    assert report['experimental_scatter_histogram'] is False
    report = cli.main(['--weights', 'unused', '--puzzle-info', 'unused', '--scramble=',
        '--beam', '4', '--parent-batch', '1', '--inference-batch', '4',
        '--experimental-ring-slots', '2', '--experimental-tiled-transport',
        '--experimental-split-peer-transport', '--output', str(tmp_path / 'split.json')])
    assert seen['experimental_split_peer_transport'] is True
    assert report['experimental_split_peer_transport'] is True
    report = cli.main(['--weights', 'unused', '--puzzle-info', 'unused', '--scramble=',
        '--beam', '4', '--parent-batch', '1', '--inference-batch', '4',
        '--experimental-ring-slots', '2', '--experimental-tiled-transport',
        '--experimental-split-peer-transport', '--experimental-prefetch-score-groups',
        '--experimental-split-peer-score-overlap', '--output', str(tmp_path / 'split-score.json')])
    assert seen['experimental_split_peer_score_overlap'] is True
    assert report['experimental_split_peer_score_overlap'] is True
    report = cli.main(['--weights', 'unused', '--puzzle-info', 'unused', '--scramble=',
        '--beam', '4', '--parent-batch', '1', '--inference-batch', '4',
        '--experimental-ring-slots', '2', '--experimental-tiled-transport',
        '--experimental-split-peer-transport', '--experimental-prefetch-score-groups',
        '--experimental-split-peer-score-overlap', '--experimental-independent-s2',
        '--experimental-split-peer-s2-overlap', '--experimental-s2-ready-rings', '3',
        '--output', str(tmp_path / 'split-s2.json')])
    assert seen['experimental_split_peer_s2_overlap'] is True
    assert report['experimental_split_peer_s2_overlap'] is True
    assert seen['experimental_s2_ready_rings'] == 3
    assert report['experimental_s2_ready_rings'] == 3
    report = cli.main(['--weights', 'unused', '--puzzle-info', 'unused', '--scramble=',
        '--parent-batch', '1', '--inference-batch', '4', '--solution-mode', 'collect',
        '--experimental-ring-slots', '2', '--experimental-tiled-transport',
        '--experimental-split-peer-transport', '--experimental-prefetch-score-groups',
        '--experimental-split-peer-score-overlap', '--experimental-independent-s2',
        '--experimental-split-peer-s2-overlap', '--output', str(tmp_path / 'collect-s2.json')])
    assert seen['solution_mode'] == 'collect'
    assert seen['experimental_split_peer_s2_overlap'] is True
    assert report['experimental_split_peer_s2_overlap'] is True
    seen.clear()
    with pytest.raises(ValueError, match='bounded search geometry'):
        cli.main(['--weights', 'unused', '--puzzle-info', 'unused', '--scramble=',
            '--beam', '64', '--parent-batch', '16', '--bank-capacity', '128',
            '--experimental-ring-slots', '2', '--output', str(tmp_path / 'bad.json')])
    assert not seen
    with pytest.raises(ValueError, match='requires an S3 ring'):
        cli.main(['--weights', 'unused', '--puzzle-info', 'unused', '--scramble=',
            '--experimental-tiled-transport', '--output', str(tmp_path / 'bad.json')])
    with pytest.raises(ValueError, match='bounded live loop requires live schedule and an S3 ring'):
        cli.main(['--weights', 'unused', '--puzzle-info', 'unused', '--scramble=',
            '--experimental-bounded-live-loop', '--output', str(tmp_path / 'bad.json')])
    with pytest.raises(ValueError, match='bounded live loop requires live schedule and an S3 ring'):
        cli.main(['--weights', 'unused', '--puzzle-info', 'unused', '--scramble=',
            '--experimental-bounded-live-loop', '--experimental-ring-slots', '2',
            '--output', str(tmp_path / 'bad.json')])
    with pytest.raises(ValueError, match='requires tiled transport'):
        cli.main(['--weights', 'unused', '--puzzle-info', 'unused', '--scramble=',
            '--experimental-pipeline-tiles', '--output', str(tmp_path / 'bad.json')])
    with pytest.raises(ValueError, match='requires tiled transport'):
        cli.main(['--weights', 'unused', '--puzzle-info', 'unused', '--scramble=',
            '--experimental-overlap-local-transport', '--output', str(tmp_path / 'bad.json')])
    with pytest.raises(ValueError, match='requires tiled transport'):
        cli.main(['--weights', 'unused', '--puzzle-info', 'unused', '--scramble=',
            '--experimental-split-peer-transport', '--output', str(tmp_path / 'bad.json')])
    report = cli.main(['--weights', 'unused', '--puzzle-info', 'unused', '--scramble=',
        '--experimental-ring-slots', '2', '--experimental-tiled-transport',
        '--experimental-split-peer-transport', '--experimental-overlap-local-transport',
        '--output', str(tmp_path / 'split-local.json')])
    assert seen['experimental_split_peer_transport'] is True
    assert seen['experimental_overlap_local_transport'] is True
    assert report['experimental_split_peer_transport'] is True
    assert report['experimental_overlap_local_transport'] is True
    with pytest.raises(ValueError, match='requires split transport and aligned score prefetch'):
        cli.main(['--weights', 'unused', '--puzzle-info', 'unused', '--scramble=',
            '--experimental-split-peer-score-overlap', '--output', str(tmp_path / 'bad.json')])
    with pytest.raises(ValueError, match='S2/peer overlap requires'):
        cli.main(['--weights', 'unused', '--puzzle-info', 'unused', '--scramble=',
            '--experimental-split-peer-s2-overlap', '--output', str(tmp_path / 'bad.json')])
    with pytest.raises(ValueError, match='requires an S3 ring'):
        cli.main(['--weights', 'unused', '--puzzle-info', 'unused', '--scramble=',
            '--experimental-independent-s2', '--output', str(tmp_path / 'bad.json')])
    with pytest.raises(ValueError, match='independent S4 requires an S3 ring'):
        cli.main(['--weights', 'unused', '--puzzle-info', 'unused', '--scramble=',
            '--experimental-independent-s4', '--output', str(tmp_path / 'bad.json')])
