"""Compare warm fixed-score depths, including output checks, on four v5e."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import statistics
import time
import traceback

import jax
import numpy as np

from validation import tpu_v5e4_fixed_depth as baseline
from tpu_beam_search.beam_candidate_round import CandidateRoundState
from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
from tpu_beam_search.beam_fixed_score_depth import FixedScoreDepthAttempt, make_fixed_score_depth_call
from tpu_beam_search.beam_runner import StreamRoundState


def ring_call(mesh, parent_batch, bank_capacity, *, independent):
    part = jax.sharding.PartitionSpec('core')
    streams = StreamRoundState(*(part,) * len(StreamRoundState._fields))
    candidates = CandidateRoundState(streams, *(part,) * 4)
    final = FinalMaterializationState(*(part,) * len(FinalMaterializationState._fields))
    results = FixedScoreDepthAttempt(candidates, final, *(part,) * 6)
    call = make_fixed_score_depth_call(mesh, state_len=baseline.STATE_LEN,
        move_count=baseline.MOVES, parent_batch=parent_batch, bins=baseline.BINS,
        period=2**31, clean_ready_threshold=bank_capacity, dirty_trigger=bank_capacity + 1,
        stream3_batch_candidates=parent_batch * baseline.MOVES * 4,
        recv_slot_capacity=3 * parent_batch * baseline.MOVES * 4,
        experimental_ring_slots=4, experimental_tiled_transport=True,
        experimental_pipeline_tiles=False,
        experimental_independent_s2=independent,
        experimental_live_schedule=True, experimental_depth_stop=True)

    def local(*args):
        result = call(*jax.tree.map(lambda value: value[0], args))
        return jax.tree.map(lambda value: value[None], result)

    return jax.jit(jax.shard_map(local, mesh=mesh,
        in_specs=(candidates, *(part,) * 10, final), out_specs=results, check_vma=False))


def main():
    root = Path(__file__).resolve().parents[1]
    output = Path('/opt/tpu-beam-run/results/independent-r1-benchmark.json')
    if output.exists():
        raise FileExistsError('use a fresh output path')
    report = {'status': 'initializing', 'scope': 'synthetic fixed-score S2-to-final depth; no model or CUDA',
              'parent_capacity_per_rank': 65536, 'moves': 2, 'candidate_slots': 524288,
              'parent_batch': 16, 'bank_capacity': 2048, 'beam_width': 1024, 'runs': {}}

    def save():
        tmp = output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        tmp.replace(output)

    save()
    try:
        devices = jax.local_devices(backend='tpu')
        if (len(devices) != 4 or len(set(devices)) != 4 or jax.process_count() != 1
                or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError('expected four local v5e chips')
        report['runtime'] = {'jax': jax.__version__, 'jaxlib': version('jaxlib'), 'libtpu': version('libtpu'),
                             'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]}
        tracked = sorted((root / 'src').rglob('*.py')) + [Path(__file__).resolve(),
                   root / 'validation/tpu_v5e4_fixed_depth.py', root / 'tests/test_beam_hash.py']
        report['source_sha256'] = {str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest()
                                   for path in tracked}
        report['status'] = 'preparing-inputs'
        save()
        args = baseline.make_inputs(parent_capacity=65536, parent_batch=16, bank_capacity=2048,
                                    beam_width=1024, saturated_scores=True, tied_winner_scores=True)
        ring_args = list(args)
        ring_args[10] = np.zeros((4, 8, 512), np.uint32)
        ring_args[10][:, 6] = np.uint32(0xffffffff)
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('core'))
        for label, inputs, factory in (
                ('serial', tuple(ring_args), lambda: ring_call(mesh, 16, 2048, independent=False)),
                ('independent', tuple(ring_args), lambda: ring_call(mesh, 16, 2048, independent=True))):
            report['status'] = 'compiling-' + label
            save()
            placed = jax.device_put(inputs, sharding)
            start = time.perf_counter()
            executable = factory().lower(*placed).compile()
            compile_seconds = time.perf_counter() - start
            result = jax.block_until_ready(executable(*placed))  # warm-up
            times = []
            for _ in range(3):
                start = time.perf_counter()
                result = jax.block_until_ready(executable(*placed))
                times.append(time.perf_counter() - start)
            checked = baseline.check_success(jax.device_get(result), inputs, 16, allow_ties=True)
            try:
                memory = executable.memory_analysis()
                mem = None if memory is None else {
                    key: int(getattr(memory, key)) for key in (
                        'argument_size_in_bytes', 'output_size_in_bytes', 'alias_size_in_bytes',
                        'temp_size_in_bytes') if getattr(memory, key, None) is not None}
            except Exception as error:
                mem = {'unavailable': type(error).__name__}
            median = statistics.median(times)
            report['runs'][label] = {'compile_seconds': compile_seconds, 'warmup_runs': 1,
                'timed_seconds': times, 'median_seconds': median,
                'candidate_slots_per_second': report['candidate_slots'] / median,
                'independent_oracle': checked, 'compiler_memory_analysis': mem}
            save()
        assert report['runs']['serial']['independent_oracle'] == (
            report['runs']['independent']['independent_oracle'])
        report['status'] = 'passed'
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        save()
        print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
