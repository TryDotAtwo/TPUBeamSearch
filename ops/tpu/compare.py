"""Compare public paired input snapshots without cloud credentials or model downloads."""
import gzip
import json
from pathlib import Path
import re
from urllib.parse import quote
from urllib.request import urlopen

DATASET = 'datasets/TryDotAtwo/TPUBeamSearch-results'


def read(url):
    with urlopen(url, timeout=40) as stream:
        return json.load(stream)


def fetch(ref):
    rev, path = ref.split(':', 1)
    if not re.fullmatch('[0-9a-f]{40}', rev) or '..' in path or path.startswith('/'):
        raise ValueError('Use a dataset revision followed by a relative path')
    if path.endswith('/'):
        url = f'https://huggingface.co/api/{DATASET}/tree/{rev}/{quote(path.rstrip("/"))}?recursive=true'
        files = [item for item in read(url) if item['type'] == 'file']
        print("Directory", path, len(files), "files in response")
        for i, entry in enumerate(files):
            if i < 5 or any(s in entry['path'].lower() for s in ('paired', 'participant', 'index')):
                print('File', entry['size'], json.dumps(entry['path']))
        return None
    if path.endswith('.jsonl.gz'):
        url = f'https://huggingface.co/{DATASET}/resolve/{rev}/{quote(path)}'
        with urlopen(url, timeout=40) as stream, gzip.GzipFile(fileobj=stream) as archive:
            return [json.loads(row) for row in archive if row.strip()]
    if not path.endswith('.json'):
        raise ValueError('Expected a public JSON measurement')
    return read(f'https://huggingface.co/{DATASET}/resolve/{rev}/{quote(path)}')


def inputs(report):
    if not report:
        return {}
    result = {}
    for layer in report.get('layers', []):
        captured = layer.get('paired_input')
        if not captured:
            continue
        depth = captured['input_depth'] + 1
        if depth in result or depth != layer['attempted_depth']:
            raise ValueError('Invalid depth sequence')
        result[depth] = {name: captured[name] for name in (
            'counts', 'shape', 'logical_frontier_sha256', 'frontier_sha256')}
    print("Source", report.get('source'), "variant", report.get('variant'),
          "sample depths", report.get('warm_full_layer_sample_depths'))
    for d, fields in result.items():
        print('Input before depth', d, sum(fields['counts']), fields['logical_frontier_sha256'])
    if not result:
        print('No paired inputs found. Keys', sorted(report))
    return result


def main(request):
    archive = fetch(request['reference'])
    if 'other_reports' in request:
        fetch(request['other_reports'])
    current = inputs(fetch(request['measurement']))
    if isinstance(archive, list):
        # Discovery can locate old schemas where filenames or whole records
        # were redacted. It cannot certify a pair from a time alone.
        print('Archive records', len(archive), 'example fields', list(archive[0]) if archive else [])
        if not current:
            raise ValueError('Measurement has no captured inputs')
        for key in ('logical_frontier_sha256', 'frontier_sha256'):
            hashes = [current[d][key] for d in request['depths']]
            print('Archive reports containing all requested', key,
                  sum(all(token in json.dumps(record) for token in hashes) for record in archive))
            print('Archive individual matches', [sum(h in json.dumps(r) for r in archive) for h in hashes])
        if 'row' not in request:
            for index, record in enumerate(archive):
                data = json.dumps(record)
                if any(hint in data for hint in request.get('find', [])):
                    values = record.get('metrics', {})
                    print('Archive match', index, record.get('report'), 'fields',
                          [name for name in values if 'frontier' in name or 'sha' in name or 'input' in name])
                    for layer in values.get('layers', []):
                        if 'paired_input' in layer:
                            print('Archive layer', index, layer.get('attempted_depth'), layer['paired_input'])
            print('Discovery only. Supply a specific archive row to verify a pair.')
            return
        archive = archive[request['row']]['metrics']
    reference = inputs(archive)
    if not reference or not current:
        print('Discovery only. Input match has not been established.')
        return
    for depth in request['depths']:
        if depth not in reference or reference[depth] != current.get(depth):
            raise ValueError(f'Frontier mismatch or missing input before depth {depth}')
    print('Matched counts, shapes, logical and padded bytes at', request['depths'])


if __name__ == '__main__':
    main(json.loads(Path(__file__).with_name('request.json').read_text()))
