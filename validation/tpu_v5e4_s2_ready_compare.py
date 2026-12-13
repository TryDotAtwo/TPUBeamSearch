"""Compare four-chip fixed-score pressure runs with one and three ready S2 rings."""
import json
from pathlib import Path
import sys


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    if len(sys.argv) != 3:
        raise SystemExit('usage: tpu_v5e4_s2_ready_compare.py RESULTS_DIR OUTPUT_JSON')
    results, output = Path(sys.argv[1]), Path(sys.argv[2])
    if output.exists():
        raise FileExistsError(output)
    before = load(results / 'pressure-s2ready-1.json')
    after = load(results / 'pressure-s2ready-3.json')
    reports = (before, after)
    for expected_ready, report in zip((1, 3), reports, strict=True):
        assert report['status'] == 'passed'
        assert report['s2_ready_rings'] == expected_ready
        assert report['split_peer_s2_overlap'] is True
        assert (report['ranks'], report['parent_capacity_per_rank'],
                report['candidate_batch'], report['bank_capacity'], report['beam_width']) == (
                    4, 65536, 32, 2048, 1024)
        assert report['saturated_scores'] and report['tied_winner_scores']
        assert report['runtime']['backend'] == 'tpu'
        devices = report['runtime']['devices']
        assert len(devices) == 4 and len({device['id'] for device in devices}) == 4
        assert all(device['kind'].lower() in {'tpu v5 lite', 'tpu v5e'} for device in devices)
        assert [event['case'] for event in report['events']] == [
            'all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow']
        assert min(report['events'][0]['pressure_updates_per_rank']) >= 1
        assert min(report['events'][2]['pressure_updates_per_rank']) >= 1
    for key in ('source_sha256', 'wrapper_sha256', 'initial_input_sha256',
                'prepared_tie_boundary', 'prepared_cutoff'):
        assert before[key] == after[key], key
    for left, right in zip(before['events'], after['events'], strict=True):
        assert {key: value for key, value in left.items() if key != 'seconds'} == {
            key: value for key, value in right.items() if key != 'seconds'}
    receipt = {
        'status': 'passed',
        'physical_chips': 4,
        'parent_capacity_per_rank': 65536,
        'possible_candidates': 4 * 65536 * 2,
        'beam_width': 1024,
        'bank_capacity': 2048,
        'ready_ring_counts': [1, 3],
        'same_source_inputs_and_non_timing_events': True,
        'overflow_case': 'parent_count_overflow',
        'seconds_by_case': {
            str(count): {event['case']: event['seconds'] for event in report['events']}
            for count, report in zip((1, 3), reports, strict=True)},
        'compile_seconds': {str(count): report['compile_seconds']
                            for count, report in zip((1, 3), reports, strict=True)},
        'scope': 'large four-chip fixed-score S2/S3/S4 pressure path; not trained inference, full search, or proof of overlap',
    }
    output.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == '__main__':
    main()
