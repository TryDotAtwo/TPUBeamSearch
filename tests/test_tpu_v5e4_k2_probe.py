import json
import subprocess

import numpy as np
import pytest


@pytest.mark.parametrize('mode', ['projection', 'compose', 'merge',
                                 'k2_loop_tiled_r3', 'k1_k2_loop_tiled_r3'])
def test_isolated_k2_probe_matches_independent_expected(mode):
    from validation.tpu_v5e4_k2_probe import fixture, run_mode
    inputs, expected = fixture(mode)
    actual = run_mode(mode, inputs, interpret=True)
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(got, want)


def test_bundle_continues_after_native_abort_and_preserves_partial_result(tmp_path):
    from validation.tpu_v5e4_k2_bundle import run_bundle
    calls = []

    def fake_run(cmd, **kwargs):
        mode = cmd[cmd.index('--mode') + 1]
        folder = tmp_path / mode
        calls.append(mode)
        if mode == 'compose':
            (folder / 'probe.json').write_text(json.dumps({'mode': mode, 'exact': True}), encoding='utf-8')
            return subprocess.CompletedProcess(cmd, 0)
        return subprocess.CompletedProcess(cmd, -6)

    report = run_bundle(tmp_path, modes=('projection', 'compose'), runner=fake_run)
    assert calls == ['projection', 'compose']
    assert not report['all_exact']
    assert report['cases'][0]['returncode'] == -6
    assert report['cases'][1]['exact']
    assert json.loads((tmp_path / 'isolation_bundle.json').read_text()) == report
