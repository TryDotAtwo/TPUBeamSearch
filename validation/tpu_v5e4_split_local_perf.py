"""Run source-pinned trained-depth measurements with the split-local option."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


mode = sys.argv.pop(1)
enabled = os.environ['TPU_TEST_SPLIT_LOCAL'] == '1'
if mode == 'benchmark':
    from validation import tpu_v5e4_s2_prefetch_benchmark as suite
elif mode == 'trace':
    from validation import tpu_v5e4_s2_prefetch_trace as suite
else:
    raise ValueError(f'unknown performance fixture: {mode}')
original = suite.make_model_score_depth_call


def factory(mesh, *args, **options):
    options['experimental_overlap_local_transport'] = enabled
    return original(mesh, *args, **options)


suite.make_model_score_depth_call = factory
suite.main()
output = Path(sys.argv[1])
report = json.loads(output.read_text(encoding='utf-8'))
report['split_local_overlap'] = enabled
report['split_local_perf_mode'] = mode
report['split_local_perf_wrapper_sha256'] = sha256(Path(__file__).read_bytes()).hexdigest()
temp = output.with_name(output.name + '.wrapper-tmp')
temp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
temp.replace(output)
