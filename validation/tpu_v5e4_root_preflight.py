"""Check large TPU fixture roots on the host; this does not run a search."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'validation'))

from tpu_beam_search.beam_search_api import validate_search_inputs
from tpu_v5e4_collect_search import fixture as collect_fixture
from tpu_v5e4_model_depth import ARCH as MODEL_ARCH, make_fixture as model_fixture
from tpu_v5e4_native_layernorm import fixture as layernorm_fixture
from tpu_v5e4_scalar_search import fixture as scalar_fixture
from tpu_v5e4_search_api import make_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('use a fresh output path')

    cases = []
    def check(name, arch, parents, counts, generators, goal, *, beam, bank, children=None, table=None):
        if table is None:
            table = np.zeros((4, arch.STATE_STORAGE_LEN * arch.NUM_CLASSES), np.uint32)
        started = time.perf_counter()
        validate_search_inputs(parents, counts, generators, goal, table, arch,
            parent_batch=16, bank_capacity=bank, beam_width=beam, max_depth=2)
        cases.append({'case': name, 'active_roots': int(counts.sum()),
            'candidate_slots': int(counts.sum()) * arch.MOVE_COUNT,
            'unique_first_children': None if children is None else len(children),
            'parents_sha256': sha256(parents.tobytes()).hexdigest(),
            'goal_sha256': sha256(goal.tobytes()).hexdigest(),
            'validation_seconds': time.perf_counter() - started})

    arch, parents, generators, goal, _, children, _ = scalar_fixture(4080, 16320)
    check('scalar', arch, parents, np.full(4, 4080, np.uint32), generators, goal,
          beam=16320, bank=16384, children=children)
    arch, parents, generators, goal, _, children = collect_fixture(1024, 2048)
    check('collect', arch, parents, np.full(4, 1024, np.uint32), generators, goal,
          beam=8192, bank=8192, children=children)
    arch, parents, counts, generators, goal, _, children = layernorm_fixture(1024)
    check('layernorm', arch, parents, counts, generators, goal,
          beam=8192, bank=4096, children=children)
    values = model_fixture()
    for case in ('one_parent_three_empty_ranks', 'full_frontier'):
        parents, counts, generators, _, goal = make_case(values, case)
        check(case, MODEL_ARCH, parents, counts, generators, goal,
              beam=80, bank=128, table=values[4][0])

    tracked = ['src/tpu_beam_search/beam_search_api.py',
        'validation/tpu_v5e4_root_preflight.py', 'validation/tpu_v5e4_wide_search.py',
        'validation/tpu_v5e4_scalar_search.py', 'validation/tpu_v5e4_collect_search.py',
        'validation/tpu_v5e4_native_layernorm.py', 'validation/tpu_v5e4_search_api.py',
        'validation/tpu_v5e4_model_depth.py', 'validation/tpu_v5e4_fixed_depth.py']
    report = {'status': 'passed_host_input_validation',
        'scope': 'CPU fixture preparation and input validation only; no TPU or beam execution',
        'source_sha256': {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in tracked},
        'cases': cases}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': report['status'], 'cases': cases}))


if __name__ == '__main__':
    main()
