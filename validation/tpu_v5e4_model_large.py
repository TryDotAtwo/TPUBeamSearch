"""Large production-model depth through the existing independent oracle."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'validation'))
import tpu_v5e4_model_depth as model


PARENTS = 4096
original_check = model.check_with_ties


def large_fixture():
    values = list(model.fixture.make_inputs(parent_capacity=PARENTS, parent_batch=16,
                    bank_capacity=128, beam_width=80, saturated_scores=True))
    parents = values[1].copy()
    for rank in range(4):
        codes = (4 * np.arange(PARENTS) + rank) & 255
        for bit in range(8):
            parents[rank, :, bit] = (codes >> bit) & 1
    parents[1, 0] = parents[0, 0]
    values[1] = parents
    values[3] = np.broadcast_to(parents[0, 0], (4, 128)).copy()
    values[5] = model.independent_scores(parents)
    return tuple(values)


def check_with_pressure(attempt, values):
    result = original_check(attempt, values)
    updates = np.asarray(attempt.candidates.streams.epoch[:, 1, 0]).astype(int).tolist()
    result['pressure_updates_per_rank'] = updates
    if int(values[7][0, 0]) == 1 and np.all(values[6][:, 0] == PARENTS):
        assert min(updates) > 0, f'pressure request did not run on every rank: {updates}'
    return result


model.make_fixture = large_fixture
model.check_with_ties = check_with_pressure

try:
    model.main()
finally:
    # The wrapped validator assumes 64 parents in its human-readable event;
    # correct that field and bind the wrapper that changed the input fixture.
    output = Path(sys.argv[sys.argv.index('--output') + 1])
    if output.exists():
        report = json.loads(output.read_text(encoding='utf-8'))
        for event in report.get('events', []):
            if event.get('case') == 'production_model_scores':
                event['parents_per_rank'] = PARENTS
        report['generated_candidate_slots_first_depth'] = 4 * PARENTS * 2
        report['source_sha256'][str(Path(__file__).resolve().relative_to(ROOT))] = sha256(
            Path(__file__).read_bytes()).hexdigest()
        output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
