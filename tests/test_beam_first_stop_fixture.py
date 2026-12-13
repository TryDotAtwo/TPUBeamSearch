"""Independent host checks for the prepared large four-device first-stop gate."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'validation'))
from tpu_v5e4_first_stop import fixture


@pytest.mark.parametrize('scenario', ['asymmetric', 'flood'])
def test_large_first_stop_fixture_has_the_intended_immediate_hits(scenario):
    _, parents, generators, goal, _ = fixture(4096, scenario)
    hits = []
    for rank in range(4):
        for move, generator in enumerate(generators):
            found = np.flatnonzero(np.all(parents[rank][:, generator] == goal, axis=1))
            hits.extend((rank, int(parent), move) for parent in found)
    if scenario == 'asymmetric':
        assert hits == [(3, 32, 0)]
    else:
        assert len(hits) == 4 * 4096
        assert {move for _, _, move in hits} == {0}


def test_prepared_first_stop_binds_native_zobrist_and_automatic_geometry(tmp_path, monkeypatch):
    from tpu_beam_search.native_artifacts import make_native_zobrist_words
    from tpu_v5e4_first_stop import main

    report_path = tmp_path / 'first-stop.json'
    monkeypatch.setattr(sys, 'argv', ['fixture', '--scenario', 'asymmetric',
        '--parents-per-rank', '4096', '--auto-geometry', '--prepare-only', '--output', str(report_path)])
    main()
    report = json.loads(report_path.read_text(encoding='utf-8'))
    expected = make_native_zobrist_words(16, 16, seed=20261130)
    assert report['status'] == 'prepared' and report['geometry_mode'] == 'auto'
    assert report['zobrist_scheme'] == 'native'
    assert report['zobrist_sha256'] == hashlib.sha256(expected.tobytes()).hexdigest()
    assert report['bank_capacity'] > 4 * report['parent_batch'] * 2
