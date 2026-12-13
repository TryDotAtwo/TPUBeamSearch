"""Exercise real bounded reflection on four simulated CPU devices, not a TPU.

This diagnostic compiles an in-memory copy of the search function with only its
TPU device gate replaced by a CPU gate. It enables the distributed Mosaic
interpreter, interpreted publication and a small histogram appropriate to the
all-zero fixture scores. Production source and its physical-device gate are not
changed.
"""
import argparse
from hashlib import sha256
import inspect
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import jax
from jax.experimental.pallas import tpu as pltpu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'validation'))
import tpu_v5e4_reflection_search as fixture
import tpu_beam_search.beam_search_api as api
from tpu_beam_search.native_artifacts import make_zobrist_words


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('use a fresh result path')
    devices = tuple(jax.local_devices(backend='cpu'))
    if len(devices) != 4 or len(set(devices)) != 4:
        raise RuntimeError('start with XLA_FLAGS=--xla_force_host_platform_device_count=4')
    source = inspect.getsource(api.search_model_frontiers)
    guard = """    if (jax.process_count() != 1 or len(devices) != WORLD_SIZE or len(set(devices)) != WORLD_SIZE
            or any(d.platform != 'tpu' or d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'}
                   for d in devices)):
        raise ValueError('bounded search requires four distinct local TPU v5e devices')
"""
    replacement = """    if (jax.process_count() != 1 or len(devices) != WORLD_SIZE or len(set(devices)) != WORLD_SIZE
            or any(d.platform != 'cpu' for d in devices)):
        raise ValueError('simulation requires four distinct local CPU devices')
"""
    if source.count(guard) != 1:
        raise RuntimeError('production device gate changed; inspect this diagnostic')
    modified = source.replace(guard, replacement)
    exec(compile(modified, '<bounded-search-cpu-gate-only>', 'exec'), api.__dict__)
    real_depth = api.make_model_score_depth_call
    def interpreted_depth(*values, **options):
        options.update(interpret=pltpu.InterpretParams(detect_races=True),
                       score_scale=1, score_max_q=7)
        return real_depth(*values, **options)
    api.make_model_score_depth_call = interpreted_depth
    real_publication = api.commit_final_epoch_states
    def interpreted_publication(*values, **options):
        return real_publication(*values, **dict(options, interpret=True))
    api.commit_final_epoch_states = interpreted_publication
    api.BeamConfig = SimpleNamespace(SCORE_MAX_Q=7, SCORE_SCALE=1)
    arch, parents, counts, generators, goal, weights = fixture.fixture()
    started = time.perf_counter()
    print('Compiling and executing four-device CPU simulation', flush=True)
    result = api.search_model_frontiers(parents=parents, counts=counts, generators=generators,
        central=goal, zobrist=make_zobrist_words(16, 16, seed=20261119),
        weights=weights, architecture=arch, beam_width=64, max_depth=2,
        parent_batch=16, bank_capacity=256, devices=devices, reflect_mode='after_original',
        pallas_options=dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128, bn_hidden=256,
                            bk_residual=128, bn_residual=256, bk_output=128, bn_output=256))
    report = dict(fixture.verify_search_result(result, parents, generators, goal),
        status='passed', scope='four simulated CPU devices, interpreted Pallas; not TPU',
        source_sha256=sha256(source.encode()).hexdigest(),
        modified_in_memory_sha256=sha256(modified.encode()).hexdigest(),
        fixture_sha256=sha256(Path(fixture.__file__).read_bytes()).hexdigest(),
        validator_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        changes=['CPU device gate in memory', 'distributed Mosaic interpreter with race detection',
                 'interpreted publication', 'score scale 1 and maximum 7'],
        devices=[{'id': d.id, 'kind': d.device_kind} for d in devices],
        seconds_with_compile=time.perf_counter() - started)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
