import json
import sys

import pytest


def test_suite_keeps_results_after_failure_and_enforces_timeout(tmp_path, monkeypatch):
    import validation.tpu_v5e4_first_stop_suite as suite

    (tmp_path / 'src').mkdir()
    scripts = tmp_path / 'validation'
    scripts.mkdir()
    for name in ('tpu_v5e4_first_stop.py', 'tpu_v5e4_solved_capacity.py',
                 'tpu_v5e4_first_stop_suite.py'):
        (scripts / name).write_text('# fixture\n', encoding='utf-8')
    (scripts / 'ok.py').write_text(
        "import json, pathlib, sys\n"
        "pathlib.Path(sys.argv[sys.argv.index('--output')+1]).write_text(json.dumps({'status':'passed'}))\n",
        encoding='utf-8')
    (scripts / 'bad.py').write_text('raise SystemExit(2)\n', encoding='utf-8')
    (scripts / 'slow.py').write_text('import time\ntime.sleep(5)\n', encoding='utf-8')
    monkeypatch.setattr(suite, 'ROOT', tmp_path)
    monkeypatch.setattr(suite, '__file__', str(scripts / 'tpu_v5e4_first_stop_suite.py'))
    monkeypatch.setattr(suite, 'CASES', {'ok': ('ok.py',), 'bad': ('bad.py',), 'slow': ('slow.py',)})
    result_dir = tmp_path / 'results'
    monkeypatch.setattr(sys, 'argv', ['suite', '--output', str(result_dir), '--case-timeout', '1'])
    with pytest.raises(SystemExit) as exc:
        suite.main()
    assert exc.value.code == 1
    summary = json.loads((result_dir / 'first-stop-suite.json').read_text(encoding='utf-8'))
    assert summary['status'] == 'finished' and summary['all_passed'] is False
    assert [(case['name'], case['status']) for case in summary['cases']] == [
        ('ok', 'passed'), ('bad', 'failed'), ('slow', 'timeout')]
