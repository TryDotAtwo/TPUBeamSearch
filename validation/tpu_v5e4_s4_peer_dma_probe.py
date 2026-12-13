"""Run large four-v5e fixtures with S4-during-peer-DMA disabled/enabled."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


def main():
    mode = sys.argv.pop(1)
    enabled = os.environ['TPU_TEST_S4_PEER_DMA'] == '1'
    if mode == 'collect':
        from validation import tpu_v5e4_collect_s2 as suite
        original = suite.search_model_frontiers
        def search(*args, **options):
            options['experimental_split_peer_transport'] = True
            options['experimental_overlap_local_transport'] = True
            options['experimental_s4_during_peer_dma'] = enabled
            return original(*args, **options)
        suite.search_model_frontiers = search
        output = Path(sys.argv[sys.argv.index('--output') + 1])
        suite.main()
    elif mode == 'benchmark':
        from validation import tpu_v5e4_s2_prefetch_benchmark as suite
        original = suite.make_model_score_depth_call
        def factory(mesh, *args, **options):
            options['experimental_split_peer_transport'] = True
            options['experimental_overlap_local_transport'] = True
            options['experimental_s4_during_peer_dma'] = enabled
            return original(mesh, *args, **options)
        suite.make_model_score_depth_call = factory
        output = Path(sys.argv[1])
        suite.main()
    elif mode in ('pressure', 'denied'):
        from validation import tpu_v5e4_s2_prefetch_pressure as suite
        original = suite.make_fixed_score_depth_call
        def factory(mesh, **options):
            options['experimental_split_peer_transport'] = True
            options['experimental_overlap_local_transport'] = True
            options['experimental_s4_during_peer_dma'] = enabled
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
    report['s4_during_peer_dma'] = enabled
    report['s4_peer_dma_mode'] = mode
    report['s4_peer_dma_wrapper_sha256'] = sha256(Path(__file__).read_bytes()).hexdigest()
    temporary = output.with_name(output.name + '.s4-peer-dma-tmp')
    temporary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    temporary.replace(output)


if __name__ == '__main__':
    main()
