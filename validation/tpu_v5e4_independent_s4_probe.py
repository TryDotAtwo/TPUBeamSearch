"""Run existing large four-v5e fixtures with the integrated S4 flag off/on.

The fixtures retain their own independent frontier/history or pressure checks;
this wrapper changes only the selected experimental S4 implementation and
keeps the combined local/peer boundary enabled in both runs.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


def main():
    mode = sys.argv.pop(1)
    enabled = os.environ['TPU_TEST_INDEPENDENT_S4'] == '1'
    if mode == 'collect':
        from validation import tpu_v5e4_collect_s2 as suite
        original = suite.search_model_frontiers
        def search(*args, **options):
            options['experimental_overlap_local_transport'] = True
            options['experimental_independent_s4'] = enabled
            return original(*args, **options)
        suite.search_model_frontiers = search
        output = Path(sys.argv[sys.argv.index('--output') + 1])
        suite.main()
    elif mode == 'benchmark':
        from validation import tpu_v5e4_s2_prefetch_benchmark as suite
        original = suite.make_model_score_depth_call
        def factory(mesh, *args, **options):
            options['experimental_overlap_local_transport'] = True
            options['experimental_independent_s4'] = enabled
            return original(mesh, *args, **options)
        suite.make_model_score_depth_call = factory
        output = Path(sys.argv[1])
        suite.main()
    elif mode in ('pressure', 'denied'):
        from validation import tpu_v5e4_s2_prefetch_pressure as suite
        original = suite.make_fixed_score_depth_call
        def factory(mesh, **options):
            options['experimental_overlap_local_transport'] = True
            options['experimental_independent_s4'] = enabled
            if mode == 'denied':
                options['stop_on_found'] = False
                options['experimental_depth_stop'] = False
            return original(mesh, **options)
        suite.make_fixed_score_depth_call = factory
        if mode == 'pressure':
            output = Path(sys.argv[sys.argv.index('--output') + 1])
            suite.baseline.main()
        else:
            from validation.tpu_v5e4_s2_denied_probe import main as denied
            output = Path(sys.argv[1])
            denied()
    else:
        raise ValueError(f'unknown fixture: {mode}')
    report = json.loads(output.read_text(encoding='utf-8'))
    report['independent_s4'] = enabled
    report['independent_s4_mode'] = mode
    report['independent_s4_wrapper_sha256'] = sha256(Path(__file__).read_bytes()).hexdigest()
    temp = output.with_name(output.name + '.independent-s4-tmp')
    temp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    temp.replace(output)


if __name__ == '__main__':
    main()
