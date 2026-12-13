"""Compare split-peer local admission with the previous serialized boundary.

The wrapped fixtures perform their own full frontier/history replay or their
own independent pressure oracle. This wrapper only selects the experimental
boundary and records its identity; it does not alter the frozen fixtures.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


def annotate(path, enabled, mode):
    report = json.loads(path.read_text(encoding='utf-8'))
    report['split_local_overlap'] = enabled
    report['split_local_mode'] = mode
    report['split_local_wrapper_sha256'] = sha256(Path(__file__).read_bytes()).hexdigest()
    temp = path.with_name(path.name + '.local-wrapper-tmp')
    temp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def main():
    mode = sys.argv.pop(1)
    enabled = os.environ['TPU_TEST_SPLIT_LOCAL'] == '1'
    if mode == 'collect':
        from validation import tpu_v5e4_collect_s2 as suite
        original = suite.search_model_frontiers

        def search(*args, **options):
            options['experimental_overlap_local_transport'] = enabled
            return original(*args, **options)

        suite.search_model_frontiers = search
        output = Path(sys.argv[sys.argv.index('--output') + 1])
        suite.main()
    elif mode in ('pressure', 'denied'):
        from validation import tpu_v5e4_s2_prefetch_pressure as pressure
        original = pressure.make_fixed_score_depth_call

        def factory(mesh, **options):
            options['experimental_overlap_local_transport'] = enabled
            if mode == 'denied':
                options['stop_on_found'] = False
                options['experimental_depth_stop'] = False
            return original(mesh, **options)

        pressure.make_fixed_score_depth_call = factory
        if mode == 'pressure':
            output = Path(sys.argv[sys.argv.index('--output') + 1])
            pressure.baseline.main()
        else:
            from validation.tpu_v5e4_s2_denied_probe import main as denied
            output = Path(sys.argv[1])
            denied()
    else:
        raise ValueError(f'unknown fixture: {mode}')
    annotate(output, enabled, mode)


if __name__ == '__main__':
    main()
