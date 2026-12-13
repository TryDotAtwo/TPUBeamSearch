"""Run the large tied-pressure refusal fixture in collect mode."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from validation import tpu_v5e4_s2_prefetch_pressure as pressure
from validation.tpu_v5e4_s2_denied_probe import main


original = pressure.make_fixed_score_depth_call


def collect_factory(mesh, **options):
    options['stop_on_found'] = False
    options['experimental_depth_stop'] = False
    return original(mesh, **options)


pressure.make_fixed_score_depth_call = collect_factory

if __name__ == '__main__':
    main()
    output = Path(sys.argv[1])
    report = json.loads(output.read_text(encoding='utf-8'))
    report['solution_mode'] = 'collect'
    report['collect_wrapper_sha256'] = sha256(Path(__file__).read_bytes()).hexdigest()
    temp = output.with_suffix('.wrapper-tmp')
    temp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    temp.replace(output)
