"""Verify the additional four-chip pressure test against its frozen sources."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABEL = 'b7e6c421'
RESULTS = ROOT / f'test_results/v5e4-architecture-{LABEL}'
package = json.loads((ROOT / f'test_results/v5e4-architecture-package-{LABEL}.json').read_text())
result = json.loads((RESULTS / 'pressure-fixed.json').read_text())
wrapper_exit = int((RESULTS / 'pressure-fixed.exit').read_text().strip())
wrapper_stage = (RESULTS / 'pressure-fixed-stage').read_text().strip()
assert result['status'] == 'passed'
assert (result['ranks'], result['parent_capacity_per_rank'], result['candidate_batch'],
        result['bank_capacity'], result['beam_width']) == (4, 65536, 32, 2048, 1024)
assert result['saturated_scores'] and result['tied_winner_scores']
for name, digest in package['files'].items():
    assert result['source_sha256'][name] == digest, name
for name in ('validation/tpu_v5e4_fixed_depth.py', 'tests/test_beam_hash.py'):
    assert result['source_sha256'][name] == sha256((ROOT / name).read_bytes()).hexdigest(), name
devices = result['runtime']['devices']
assert result['runtime']['backend'] == 'tpu' and len(devices) == 4
assert len({d['id'] for d in devices}) == 4
assert all(d['kind'].lower() in ('tpu v5 lite', 'tpu v5e') for d in devices)
events = {event['case']: event for event in result['events']}
assert set(events) == {'all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow'}
assert min(events['all_ranks']['pressure_updates_per_rank']) >= 1
assert min(events['one_empty_rank']['pressure_updates_per_rank']) >= 1
clean_exit = wrapper_exit == 0 and wrapper_stage == 'complete'
receipt = {'status': 'verified_clean' if clean_exit else 'cases_reported_passed_wrapper_not_clean',
           'wrapper_exit': wrapper_exit, 'wrapper_stage': wrapper_stage,
           'ranks': 4, 'parents_per_rank': 65536,
           'possible_candidates': 4 * 65536 * 2,
           'case_names': list(events),
           'pressure_updates_per_rank': events['all_ranks']['pressure_updates_per_rank'],
           'scope': 'saved fixed-score two-depth and pressure report; an unclean wrapper is not a clean process pass; '
                    'not full trained inference or CUDA dispatcher parity',
           'result_sha256': sha256((RESULTS / 'pressure-fixed.json').read_bytes()).hexdigest(),
           'package_sha256': package['archive_sha256']}
(RESULTS / 'pressure-fixed-verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
