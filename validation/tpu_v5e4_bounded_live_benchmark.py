"""Fingerprint every result array of one scatter-histogram trained depth."""
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import statistics
import tarfile
import sys
import time
import traceback

import jax
import numpy as np

from tpu_beam_search.beam_candidate_round import CandidateRoundState
from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
from tpu_beam_search.beam_fixed_score_depth import FixedScoreDepthAttempt
from tpu_beam_search.beam_model_depth import make_model_score_depth_call
from tpu_beam_search.beam_runner import StreamRoundState
from tpu_beam_search.beam_search_api import _empty_depth_inputs
from tpu_beam_search.cli import _load_export
from tpu_beam_search.config import BeamConfig
from tpu_beam_search.native_artifacts import load_puzzle_graph, make_zobrist_words


def main():
    root = Path(__file__).resolve().parents[1]
    run_root = Path('/opt/tpu-beam-run')
    output = Path(sys.argv[1])
    if output.exists():
        raise FileExistsError(output)
    overlap = False
    bounded = os.environ.get('TPU_TEST_BOUNDED_LIVE') == '1'
    report = {'status': 'initializing', 'split_peer_score_overlap': overlap, 'bounded_live_loop': bounded,
              'scope': 'one warmed trained-model depth, four v5e chips; '
              'fingerprints all returned arrays, not CUDA or complete search', 'runs': {}}
    def save():
        temp = output.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        temp.replace(output)
    try:
        devices = jax.local_devices(backend='tpu')
        if (jax.process_count() != 1 or len(devices) != 4 or len(set(devices)) != 4
                or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError('expected four local v5e chips')
        model_dir = run_root / 'model/weights'
        graph_path = run_root / 'model/puzzle_info.json'
        architecture, weights, provenance = _load_export(model_dir, preserve_fp16=True)
        puzzle = load_puzzle_graph(graph_path, classes=architecture.NUM_CLASSES,
                                   storage_len=architecture.STATE_STORAGE_LEN)
        if architecture.MOVE_COUNT != 24:
            raise ValueError('expected the 24-move trained Megaminx model')
        capacity = 4096
        parent_batch, slots, inference_batch = 4, 4, 128
        rng = np.random.default_rng(2026111601)
        parents = np.broadcast_to(puzzle.central, (4, capacity, puzzle.central.shape[0])).copy()
        for _ in range(28):
            moves = rng.integers(0, architecture.MOVE_COUNT, (4, capacity))
            parents = np.take_along_axis(parents, puzzle.generators[moves], axis=2)
        counts = np.asarray([128, 256, 16, 0], np.uint32)
        zobrist = make_zobrist_words(puzzle.state_len, architecture.NUM_CLASSES,
                                     architecture.STATE_STORAGE_LEN, seed=20261115)
        bins = int(BeamConfig.SCORE_MAX_Q) * BeamConfig.SCORE_SCALE + 1
        values = _empty_depth_inputs(parents, counts, puzzle.generators, puzzle.central, zobrist,
            bank_capacity=8192, beam_width=1024, depth=1, bins=bins, resident_shards=2,
            solved_capacity=1024, neutral_capacity=512)
        replicated_weights = jax.tree.map(lambda x: np.broadcast_to(np.asarray(jax.device_get(x)),
                                          (4, *x.shape)).copy(), weights)
        args = (*values[:5], replicated_weights, *values[5:])
        report.update(candidate_slots=int(4 * capacity * architecture.MOVE_COUNT),
            live_candidate_slots=int(counts.sum() * architecture.MOVE_COUNT),
            parent_counts=counts.tolist(),
            parent_capacity_per_rank=capacity, parent_batch=parent_batch, inference_batch=inference_batch,
            rings_per_score_group=inference_batch // (parent_batch * slots),
            seed=2026111601, scramble_steps=28, graph_sha256=sha256(graph_path.read_bytes()).hexdigest(),
            weights_sha256=provenance['files'], input_parents_sha256=sha256(parents.tobytes()).hexdigest(),
            source_sha256={str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest()
                           for p in sorted((root / 'src').rglob('*.py')) + [Path(__file__).resolve()]},
            runtime={'backend': 'tpu', 'jax': jax.__version__, 'jaxlib': version('jaxlib'),
                     'libtpu': version('libtpu'),
                     'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]})
        save()
        mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
        part = jax.sharding.PartitionSpec('core')
        sharding = jax.sharding.NamedSharding(mesh, part)
        stream_specs = StreamRoundState(*(part,) * len(StreamRoundState._fields))
        candidate_specs = CandidateRoundState(stream_specs, *(part,) * 4)
        final_specs = FinalMaterializationState(*(part,) * len(FinalMaterializationState._fields))
        result_specs = FixedScoreDepthAttempt(candidate_specs, final_specs, *(part,) * 6)
        weight_specs = jax.tree.map(lambda _: part, replicated_weights)
        placed = jax.device_put(args, sharding)

        def factory(scatter):
            depth = make_model_score_depth_call(mesh, architecture, parent_batch=parent_batch, bins=bins,
                period=2**31, clean_ready_threshold=8192, dirty_trigger=8193,
                stream3_batch_candidates=parent_batch * architecture.MOVE_COUNT * slots,
                recv_slot_capacity=3 * parent_batch * architecture.MOVE_COUNT * slots,
                inference_batch=inference_batch, stop_on_found=True, scoring_precision='fp16_precise',
                experimental_depth_stop=True, experimental_ring_slots=slots,
                experimental_live_schedule=True, experimental_bounded_live_loop=bounded,
                experimental_tiled_transport=True,
                experimental_pipeline_tiles=True, experimental_independent_s2=True,
                experimental_split_peer_transport=True, experimental_split_peer_score_overlap=overlap,
                experimental_prefetch_score_groups=True, experimental_scatter_histogram=scatter)
            def local(*values):
                result = depth(*jax.tree.map(lambda x: x[0], values))
                return jax.tree.map(lambda x: x[None], result)
            return jax.jit(jax.shard_map(local, mesh=mesh,
                in_specs=(candidate_specs, part, part, part, part, weight_specs,
                          part, part, part, part, part, final_specs),
                out_specs=result_specs, check_vma=False))

        for label, enabled in [('scatter', True)]:
            report['status'] = 'compiling-' + label
            save()
            started = time.perf_counter()
            executable = factory(enabled).lower(*placed).compile()
            compile_seconds = time.perf_counter() - started
            result = jax.block_until_ready(executable(*placed))
            times = []
            for _ in range(3):
                started = time.perf_counter()
                result = jax.block_until_ready(executable(*placed))
                times.append(time.perf_counter() - started)
            host = jax.device_get(result)
            for value in (host.candidates.error, host.candidates.stop, host.final.error,
                          host.response_error, host.history_error):
                np.testing.assert_array_equal(value, 0)
            targets = np.asarray(host.target_counts)
            np.testing.assert_array_equal(targets, np.broadcast_to(targets[0], targets.shape))
            assert int(targets[0].sum()) == 1024
            for dest, count in enumerate(targets[0]):
                for target in range(int(count)):
                    lo, hi, route, written, valid = map(int, host.final.history[dest, target // 128, :, target % 128])
                    source, move = route >> 16, route & 255
                    assert hi == 0 and source < 4 and move < architecture.MOVE_COUNT and lo < counts[source]
                    assert written == target and valid == 1
                    np.testing.assert_array_equal(host.final.frontier[dest, target],
                                                  parents[source, lo, puzzle.generators[move]])
            fingerprint = [{'shape': list(np.asarray(value).shape),
                            'dtype': str(np.asarray(value).dtype),
                            'sha256': sha256(np.ascontiguousarray(value).tobytes()).hexdigest()}
                           for value in jax.tree.leaves(host)]
            memory = executable.memory_analysis()
            memory = None if memory is None else {key: int(getattr(memory, key)) for key in (
                'argument_size_in_bytes', 'output_size_in_bytes', 'alias_size_in_bytes',
                'temp_size_in_bytes') if getattr(memory, key, None) is not None}
            report['runs'][label] = {'compile_seconds': compile_seconds, 'warmup_runs': 1,
                'timed_seconds': times, 'median_seconds': statistics.median(times),
                'parent_history_replay_winners': int(targets[0].sum()),
                'target_counts': targets[0].astype(int).tolist(), 'compiler_memory_analysis': memory,
                'all_array_fingerprints': fingerprint}
            save()
            if os.environ.get('TPU_TEST_CAPTURE_TRACE') == '1':
                profile = run_root / ('score-peer-safe-profile-' + output.stem)
                options = jax.profiler.ProfileOptions()
                options.python_tracer_level = 0
                options.advanced_configuration = {'tpu_trace_mode': 'TRACE_COMPUTE_AND_SYNC',
                    'tpu_num_chips_to_profile_per_task': 4}
                with jax.profiler.trace(profile, profiler_options=options):
                    jax.block_until_ready(executable(*placed))
                archive_path = run_root / 'results' / ('score-peer-safe-profile-' + output.stem + '.tar.gz')
                with tarfile.open(archive_path, 'x:gz') as archive:
                    for item in sorted(profile.rglob('*')):
                        if item.is_file():
                            archive.add(item, arcname=item.relative_to(profile).as_posix())
                report['runs'][label]['profile'] = {'sha256': sha256(archive_path.read_bytes()).hexdigest(),
                    'bytes': archive_path.stat().st_size}
                save()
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
