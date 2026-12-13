"""Verify downloaded four-v5e tied-cutoff reports against their source bundle."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = {'tied-halfmillion': 65536, 'tied-32768': 4096}
EVENTS = ['all_ranks', 'next_depth', 'one_empty_rank', 'parent_count_overflow']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('use a new verification receipt')
    package = json.loads(args.package.read_text(encoding='utf-8'))
    manifest = json.loads((args.results / 'download-manifest.json').read_text(encoding='utf-8'))
    if package.get('status') != 'verified':
        raise AssertionError('unverified source package')

    def verified_bytes(name):
        data = (args.results / name).read_bytes()
        entry = manifest['objects'][name]
        if len(data) != entry['bytes'] or sha256(data).hexdigest() != entry['sha256']:
            raise AssertionError('download checksum mismatch: ' + name)
        return data

    source_check = verified_bytes('source-check.log').decode('utf-8').splitlines()
    if len(source_check) != len(package['sources']) or any(not x.endswith(': OK') for x in source_check):
        raise AssertionError('VM source check was incomplete or failed')
    outcomes = {}
    for name, parents in CASES.items():
        if verified_bytes(name + '.exit').strip() != b'0':
            raise AssertionError('nonzero test exit: ' + name)
        report = json.loads(verified_bytes(name + '.json'))
        if (report.get('status') != 'passed' or report.get('ranks') != 4
                or report.get('parent_capacity_per_rank') != parents
                or report.get('candidate_batch') != 32 or report.get('bank_capacity') != 2048
                or report.get('beam_width') != 1024 or not report.get('tied_winner_scores')):
            raise AssertionError('unexpected test configuration or status: ' + name)
        runtime = report['runtime']
        devices = runtime['devices']
        if (runtime['backend'] != 'tpu' or len(devices) != 4
                or len({device['id'] for device in devices}) != 4
                or any(device['kind'].lower() not in ('tpu v5 lite', 'tpu v5e') for device in devices)):
            raise AssertionError('missing distinct physical TPU devices: ' + name)
        for path, digest in report['source_sha256'].items():
            if package['sources'].get(path) != digest:
                raise AssertionError('report source differs from package: ' + path)
        if [event['case'] for event in report['events']] != EVENTS:
            raise AssertionError('missing test scenarios: ' + name)
        for event in report['events'][:3]:
            tie = event['tie_boundary']
            if (event['winners'] != 1024 or event['target_counts'] != [256] * 4
                    or event['expected_cutoff'] != tie['cutoff']
                    or tie['less_total'] + tie['equal_kept'] != 1024
                    or not 0 < tie['equal_kept'] < tie['equal_total']):
                raise AssertionError('tie boundary or target counts invalid: ' + name)
        if min(report['events'][0]['pressure_updates_per_rank']) < 1:
            raise AssertionError('pressure did not occur on every rank: ' + name)
        outcomes[name] = {'parents_per_rank': parents, 'candidate_slots': 8 * parents,
                          'initial_input_sha256': report['initial_input_sha256'],
                          'all_ranks_tie_boundary': report['events'][0]['tie_boundary'],
                          'pressure_updates': report['events'][0]['pressure_updates_per_rank']}
    result = {'status': 'verified', 'scope': 'source-bound four-v5e fixture reports, not whole-program parity',
              'bundle_sha256': package['archive_sha256'], 'results': outcomes}
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
