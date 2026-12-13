"""Run the bounded four-v5e search from native MultiGPU exported artifacts."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .beam_search_api import (DEFAULT_SOLVED_CAPACITY, _forward_depth_budget,
                              _resolve_search_geometry, search_model_frontiers)
from .cube555_artifacts import load_portable_cube555
from .cube555_ensemble import Cube555EnsembleWeights
from .cube555_mlp import Cube555MLPWeights
from .cube555_transformer import Cube555TransformerWeights
from .cube555_transformer_artifacts import load_portable_cube555_transformer
from .native_artifacts import (_unique_dict, load_native_export, load_puzzle_graph,
                               make_native_zobrist_words, make_zobrist_words)
from .tpu_layout import BEAM_MAX_BATCH_CANDIDATES


def _load_export(path, *, preserve_fp16=False):
    manifest = json.loads((path/'manifest.json').read_bytes(), object_pairs_hook=_unique_dict)
    if isinstance(manifest, dict) and manifest.get('family') == 'tpu_cube555_resmlp':
        if preserve_fp16:
            raise ValueError('FP16-preserving scoring supports native folded-BN MLPs only')
        return load_portable_cube555(path)
    if isinstance(manifest, dict) and manifest.get('family') == 'tpu_cube555_transformer':
        if preserve_fp16:
            raise ValueError('FP16-preserving scoring supports native folded-BN MLPs only')
        return load_portable_cube555_transformer(path)
    if isinstance(manifest, dict) and manifest.get('family') in ('cube555_mlp', 'cube555_transformer'):
        raise ValueError('convert the native Cube555 bundle before loading it in the TPU CLI')
    return load_native_export(path, preserve_fp16=preserve_fp16)


def _initial_state(puzzle, classes, *, scramble, start_json):
    if start_json is not None:
        values = json.loads(start_json.read_text(encoding='utf-8'))
        if (not isinstance(values, list) or len(values) != puzzle.state_len
                or any(type(x) is not int or not 0 <= x < classes for x in values)):
            raise ValueError('start JSON must be a logical state with valid class values')
        initial = np.zeros_like(puzzle.central)
        initial[:puzzle.state_len] = values
        return initial, None
    initial = puzzle.central.copy()
    names = [] if not scramble else scramble.split(',')
    by_name = {name: idx for idx, name in enumerate(puzzle.names)}
    for name in names:
        if name not in by_name:
            raise ValueError(f'unknown scramble move: {name!r}')
        initial = initial[puzzle.generators[by_name[name]]]
    return initial, names


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True,
                        help='native MLP export or converted portable Cube555 model directory')
    parser.add_argument('--ensemble-member', type=Path, action='append', default=[],
                        help='additional converted Cube555 model; repeat in the declared order')
    parser.add_argument('--ensemble-coefficients', type=float, nargs='+', default=None,
                        help='explicit unnormalized FP32 coefficients for --weights followed by each member')
    parser.add_argument('--puzzle-info', type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--scramble', help='comma-separated ordered move names; use --scramble= for the goal')
    source.add_argument('--start-json', type=Path, help='JSON array containing the logical initial state')
    parser.add_argument('--beam', type=int, default=80)
    parser.add_argument('--max-depth', type=int, default=20,
                        help='maximum full solution length, including K1/K2 moves')
    parser.add_argument('--parent-batch', type=int, default=None,
                        help='parents per transport round; chosen automatically when omitted')
    parser.add_argument('--inference-batch', type=int, default=None,
                        help='bound model inference to this many parents; must be a multiple of parent batch')
    parser.add_argument('--experimental-ring-slots', type=int, default=None,
                        help='group this many S2 slots into one experimental S3 ring')
    parser.add_argument('--experimental-live-schedule', action='store_true',
                        help='stop scheduling after the rank-wide maximum live count')
    parser.add_argument('--experimental-bounded-live-loop', action='store_true',
                        help='skip unused ring iterations; requires live scheduling and an S3 ring')
    parser.add_argument('--experimental-tiled-transport', action='store_true',
                        help='send only occupied 128-record tiles; requires an experimental ring')
    parser.add_argument('--experimental-async-history', action='store_true',
                        help='stage selected history while the next private depth runs')
    parser.add_argument('--experimental-pipeline-tiles', action='store_true',
                        help='start multiple S5 tile transfers before waiting for completion')
    parser.add_argument('--experimental-overlap-local-transport', action='store_true',
                        help='experimental local S3 append while peer tile transfers are in flight')
    parser.add_argument('--experimental-split-peer-transport', action='store_true',
                        help='experimental asynchronous peer-DMA boundary for an S3 ring')
    parser.add_argument('--experimental-s4-during-peer-dma', action='store_true',
                        help='service already-ready S4 pairs between peer DMA start and local S3 admission')
    parser.add_argument('--experimental-split-peer-score-overlap', action='store_true',
                        help='schedule the next score group between peer start and wait')
    parser.add_argument('--experimental-split-peer-s2-overlap', action='store_true',
                        help='prepare a bounded private S2-ready ring queue between peer start and wait')
    parser.add_argument('--experimental-s2-ready-rings', type=int, default=1,
                        help='S2-ready queue capacity (1-4; not the CUDA outer ring_count)')
    parser.add_argument('--experimental-independent-s2', action='store_true',
                        help='allow private S2 slots to be scheduled independently')
    parser.add_argument('--experimental-independent-s4', action='store_true',
                        help='allow distinct S4 pairs to be scheduled independently')
    parser.add_argument('--experimental-prefetch-score-groups', action='store_true',
                        help='prefetch aligned model groups for the next ring')
    parser.add_argument('--experimental-scatter-histogram', action='store_true',
                        help='use experimental JAX scatter for S4 histograms')
    parser.add_argument('--scoring-precision', choices=('bf16', 'fp16_precise'), default='bf16',
                        help='experimental FP16-preserving scoring for native multi-output folded-BN models')
    parser.add_argument('--bank-capacity', type=int, default=None,
                        help='records per bank; chosen automatically when omitted')
    parser.add_argument('--resident-shards', type=int, default=1,
                        help='experimental hash partitions per rank; two have run on physical v5e')
    parser.add_argument('--solved-capacity', type=int, default=DEFAULT_SOLVED_CAPACITY,
                        help='solved records per rank and depth, a multiple of 128 up to 4096 (default: 1024)')
    parser.add_argument('--k1-radius', type=int, default=0)
    parser.add_argument('--k2-radius', type=int, default=0)
    parser.add_argument('--k1-buckets', type=int, default=1024)
    parser.add_argument('--k1-max-entries', type=int, default=2048)
    parser.add_argument('--k2-max-count', type=int, default=128)
    parser.add_argument('--k2-scan', choices=('unrolled', 'loop_tiled'), default='loop_tiled',
                        help='loop_tiled keeps the compiled graph bounded as suffix count grows')
    parser.add_argument('--reflect-mode', choices=('off', 'after_original', 'only'), default='off')
    parser.add_argument('--reflection-source', default=None,
                        help='comma-separated move names of a verified solution; empty is allowed')
    parser.add_argument('--solution-mode', choices=('first', 'collect'), default='first')
    parser.add_argument('--collect-extra-depths', type=int, default=1)
    parser.add_argument('--max-collected-solutions', type=int, default=2000)
    parser.add_argument('--zobrist-scheme', choices=('native', 'numpy'), default='native',
                        help='native matches the CUDA generator; numpy reproduces older TPU runs')
    parser.add_argument('--seed', type=int, default=0xc0dec0de)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)

    if (args.experimental_bounded_live_loop and
            (not args.experimental_live_schedule or args.experimental_ring_slots is None)):
        raise ValueError('bounded live loop requires live schedule and an S3 ring')
    if args.experimental_tiled_transport and args.experimental_ring_slots is None:
        raise ValueError('experimental tiled transport requires an S3 ring')
    if args.experimental_pipeline_tiles and not args.experimental_tiled_transport:
        raise ValueError('experimental pipeline requires tiled transport')
    if args.experimental_overlap_local_transport and not args.experimental_tiled_transport:
        raise ValueError('experimental local transport overlap requires tiled transport')
    if (args.experimental_split_peer_transport and
            not args.experimental_tiled_transport):
        raise ValueError('split peer transport requires tiled transport')
    if (args.experimental_s4_during_peer_dma and
            (args.experimental_ring_slots is None or not args.experimental_split_peer_transport
             or not args.experimental_overlap_local_transport)):
        raise ValueError('S4 during peer DMA requires split-peer and local-overlap ring transport')
    if (args.experimental_split_peer_score_overlap and
            (not args.experimental_split_peer_transport or not args.experimental_prefetch_score_groups)):
        raise ValueError('score/peer overlap requires split transport and aligned score prefetch')
    if (args.experimental_split_peer_s2_overlap and
            (not args.experimental_split_peer_score_overlap or not args.experimental_independent_s2)):
        raise ValueError('S2/peer overlap requires independent S2 and score overlap')
    if (not 1 <= args.experimental_s2_ready_rings <= 4
            or (args.experimental_s2_ready_rings > 1
                and not args.experimental_split_peer_s2_overlap)):
        raise ValueError('multiple S2 ready rings require split-peer S2 overlap and a count in [1,4]')
    if args.experimental_independent_s2 and args.experimental_ring_slots is None:
        raise ValueError('experimental independent S2 requires an S3 ring')
    if args.experimental_independent_s4 and args.experimental_ring_slots is None:
        raise ValueError('experimental independent S4 requires an S3 ring')
    if args.experimental_prefetch_score_groups and (
            args.experimental_ring_slots is None or args.inference_batch is None):
        raise ValueError('score prefetch requires aligned model groups and an S3 ring')
    if args.scoring_precision == 'fp16_precise' and args.ensemble_member:
        raise ValueError('FP16-preserving scoring does not support ensembles')
    architecture, weights, provenance = _load_export(
        args.weights, preserve_fp16=args.scoring_precision == 'fp16_precise')
    ensemble_members = None
    if args.ensemble_member:
        loaded = [(architecture, weights, provenance), *(_load_export(path) for path in args.ensemble_member)]
        if any(not isinstance(item[1], (Cube555MLPWeights, Cube555TransformerWeights)) for item in loaded):
            raise ValueError('CLI ensemble supports converted Cube555 ResMLP and Transformer members')
        if args.ensemble_coefficients is None or len(args.ensemble_coefficients) != len(loaded):
            raise ValueError('ensemble coefficients must be explicit for every member')
        if any(item[2]['graph_hash'] != provenance['graph_hash'] for item in loaded[1:]):
            raise ValueError('Cube555 ensemble members have different graph hashes')
        if any(item[2]['move_names'] != provenance['move_names'] for item in loaded[1:]):
            raise ValueError('Cube555 ensemble members have different move names')
        weights = Cube555EnsembleWeights(tuple(item[1] for item in loaded), tuple(args.ensemble_coefficients))
        ensemble_members = [{'family': info['family'], 'coefficient': weights.coefficients[index],
            'weights_sha256': info['files'], 'source_model_sha256': info['source_files'],
            'source_checkpoint_sha256': info['source_checkpoint_sha256']}
            for index, (_, _, info) in enumerate(loaded)]
        provenance = {'source_dtype': 'fp16', 'normalization': 'cube555_ensemble',
            'family': 'cube555_ensemble', 'graph_hash': provenance['graph_hash'],
            'move_names': provenance['move_names'],
            'files': {f'member-{i}/{name}': value for i, (_, _, info) in enumerate(loaded)
                      for name, value in info['files'].items()}}
    elif args.ensemble_coefficients is not None:
        raise ValueError('ensemble coefficients require additional ensemble members')
    puzzle = load_puzzle_graph(args.puzzle_info, classes=architecture.NUM_CLASSES,
                               storage_len=architecture.STATE_STORAGE_LEN)
    if provenance['graph_hash'] is not None and provenance['graph_hash'] != puzzle.graph_hash:
        raise ValueError('native model graph_hash does not match the ordered puzzle graph and center')
    if 'move_names' in provenance and provenance['move_names'] != list(puzzle.names):
        raise ValueError('Cube555 model move names do not match the ordered puzzle move names')
    if architecture.MOVE_COUNT == 1:
        # The native scalar model has one output but scores every puzzle move.
        architecture = replace(architecture, MOVE_COUNT=len(puzzle.names))
    if architecture.STATE_LEN != puzzle.state_len or architecture.MOVE_COUNT != len(puzzle.names):
        raise ValueError('model and puzzle state lengths or move counts do not match')
    initial, scramble = _initial_state(puzzle, architecture.NUM_CLASSES,
                                       scramble=args.scramble, start_json=args.start_json)
    reflection_source = None
    if args.reflection_source is not None:
        names = [] if not args.reflection_source else args.reflection_source.split(',')
        by_name = {name: index for index, name in enumerate(puzzle.names)}
        if any(name not in by_name for name in names):
            raise ValueError('reflection source contains an unknown move name')
        reflection_source = tuple(by_name[name] for name in names)
    if (not 1 <= args.beam <= 0xffffffff or not 1 <= args.resident_shards <= 64
            or (args.parent_batch is not None and args.parent_batch <= 0)):
        raise ValueError('beam, parent batch or bank capacity exceeds the bounded search geometry')
    per_rank = (args.beam + 3) // 4
    alignment = 128 if args.parent_batch is None else args.parent_batch
    capacity = ((per_rank + alignment - 1) // alignment) * alignment
    parent_batch, bank_capacity = _resolve_search_geometry(
        capacity, architecture.MOVE_COUNT, args.beam, args.resident_shards,
        args.parent_batch, args.bank_capacity, args.inference_batch, args.experimental_ring_slots)
    if (args.experimental_prefetch_score_groups
            and args.inference_batch % (parent_batch * args.experimental_ring_slots)):
        raise ValueError('score prefetch requires model groups aligned with complete rings')
    logical_batch = (parent_batch * architecture.MOVE_COUNT * args.experimental_ring_slots
                     if args.experimental_ring_slots is not None
                     else min(128, parent_batch * architecture.MOVE_COUNT))
    padded_slot = (parent_batch * architecture.MOVE_COUNT + 127) // 128 * 128
    if (args.beam > 8 * bank_capacity * args.resident_shards
            or parent_batch * architecture.MOVE_COUNT > BEAM_MAX_BATCH_CANDIDATES
            or 4 * logical_batch > bank_capacity
            or (args.experimental_ring_slots is not None
                and args.experimental_ring_slots * padded_slot > 4096)):
        raise ValueError('beam, parent batch or bank capacity exceeds the bounded search geometry')
    parents = np.zeros((4, capacity, architecture.STATE_STORAGE_LEN), np.uint8)
    parents[0, 0] = initial
    counts = np.array([1, 0, 0, 0], np.uint32)
    make_zobrist = make_native_zobrist_words if args.zobrist_scheme == 'native' else make_zobrist_words
    zobrist = make_zobrist(puzzle.state_len, architecture.NUM_CLASSES,
                           architecture.STATE_STORAGE_LEN, seed=args.seed)
    # 256-wide BF16 bias tiles satisfy Mosaic's physical v5e alignment.
    tiles = None if args.scoring_precision == 'fp16_precise' or isinstance(weights, (Cube555MLPWeights, Cube555TransformerWeights, Cube555EnsembleWeights)) else dict(
        bm=128, bk_input=128, bn_input=256, bk_hidden=128, bn_hidden=256,
        bk_residual=128, bn_residual=256, bk_output=128, bn_output=256)
    result = search_model_frontiers(parents=parents, counts=counts, generators=puzzle.generators,
        central=puzzle.central, zobrist=zobrist, weights=weights, architecture=architecture,
        beam_width=args.beam, max_depth=args.max_depth, parent_batch=parent_batch,
        bank_capacity=bank_capacity, resident_shards=args.resident_shards, pallas_options=tiles,
        k1_radius=args.k1_radius, k2_radius=args.k2_radius,
        k1_bucket_count=args.k1_buckets, k1_max_entries=args.k1_max_entries,
        k2_max_count=args.k2_max_count, solution_mode=args.solution_mode,
        collect_extra_depths=args.collect_extra_depths,
        max_collected_solutions=args.max_collected_solutions, inference_batch=args.inference_batch,
        k2_scan=args.k2_scan, reflect_mode=args.reflect_mode, reflection_source=reflection_source,
        solved_capacity=args.solved_capacity, scoring_precision=args.scoring_precision,
        experimental_ring_slots=args.experimental_ring_slots,
        experimental_live_schedule=args.experimental_live_schedule,
        experimental_bounded_live_loop=args.experimental_bounded_live_loop,
        experimental_tiled_transport=args.experimental_tiled_transport,
        experimental_async_history=args.experimental_async_history,
        experimental_pipeline_tiles=args.experimental_pipeline_tiles,
        experimental_overlap_local_transport=args.experimental_overlap_local_transport,
        experimental_split_peer_transport=args.experimental_split_peer_transport,
        experimental_s4_during_peer_dma=args.experimental_s4_during_peer_dma,
        experimental_split_peer_score_overlap=args.experimental_split_peer_score_overlap,
        experimental_split_peer_s2_overlap=args.experimental_split_peer_s2_overlap,
        experimental_s2_ready_rings=args.experimental_s2_ready_rings,
        experimental_independent_s2=args.experimental_independent_s2,
        experimental_independent_s4=args.experimental_independent_s4,
        experimental_prefetch_score_groups=args.experimental_prefetch_score_groups,
        experimental_scatter_histogram=args.experimental_scatter_histogram)

    indices = list(result.solution.moves) if result.solution else None
    replay_verified = False
    if result.solution is not None:
        state = parents[result.solution.origin_rank, result.solution.origin_parent].copy()
        for move in indices:
            state = state[puzzle.generators[move]]
        if not np.array_equal(state, puzzle.central):
            raise RuntimeError('returned solution did not replay to the goal')
        replay_verified = True
    collected = None
    if args.solution_mode == 'collect':
        collected = []
        for solution in result.solutions:
            state = parents[solution.origin_rank, solution.origin_parent].copy()
            for move in solution.moves:
                state = state[puzzle.generators[move]]
            if not np.array_equal(state, puzzle.central):
                raise RuntimeError('collected solution did not replay to the goal')
            row = {'indices': list(solution.moves),
                   'moves': [puzzle.names[move] for move in solution.moves],
                   'origin_rank': solution.origin_rank, 'origin_parent': solution.origin_parent}
            if args.reflect_mode != 'off':
                row.update(final_orientation=solution.final_orientation,
                    searched_indices=(list(solution.searched_moves)
                                      if solution.searched_moves is not None else None),
                    reflection_source_indices=(list(solution.reflection_source)
                        if solution.reflection_source is not None else None))
            collected.append(row)
    forward_limit, effective_k1, effective_k2 = _forward_depth_budget(
        args.max_depth, args.k1_radius, args.k2_radius)
    report = {
        'status': result.status, 'depth': result.depth, 'final_counts': list(result.counts),
        'solution_indices': indices,
        'solution_moves': [puzzle.names[index] for index in indices] if indices is not None else None,
        'replay_verified': replay_verified, 'graph_sha256': puzzle.sha256,
        'graph_contract_hash': puzzle.graph_hash, 'model_graph_hash': provenance['graph_hash'],
        'model_family': provenance.get('family', 'native_mlp'),
        'ensemble_members': ensemble_members,
        'source_checkpoint_sha256': provenance.get('source_checkpoint_sha256'),
        'source_model_sha256': provenance.get('source_files'),
        'model_normalization': provenance['normalization'],
        'solution_mode': args.solution_mode, 'collection_status': result.collection_status,
        'reflect_mode': args.reflect_mode,
        'solution_orientation': result.solution.final_orientation if result.solution else None,
        'searched_solution_indices': (list(result.solution.searched_moves)
            if result.solution and result.solution.searched_moves is not None else None),
        'reflection_source_indices': (list(result.solution.reflection_source)
            if result.solution and result.solution.reflection_source is not None else None),
        'reflection_runs': [{'orientation': run.orientation, 'status': run.status,
            'depth': run.depth, 'counts': list(run.counts), 'solution_count': run.solution_count,
            'collection_status': run.collection_status,
            'solved_overflow_ranks': list(run.solved_overflow_ranks),
            'solved_attempted_counts': list(run.solved_attempted_counts)} for run in result.reflection_runs],
        'collected_solutions': collected,
        'collect_extra_depths': args.collect_extra_depths,
        'max_collected_solutions': args.max_collected_solutions,
        'initial_state_sha256': sha256(initial.tobytes()).hexdigest(),
        'weights_conversion': ('fp16_to_float32_preserving_values' if args.scoring_precision == 'fp16_precise'
                               else 'fp16_to_bfloat16' if provenance['source_dtype'] == 'fp16' else 'none'),
        'scoring_precision': args.scoring_precision,
        'weights_source_dtype': provenance['source_dtype'], 'weights_sha256': provenance['files'],
        'model_output_dim': int(weights.output.weight.shape[1]),
        'scoring_mode': 'per_child_scalar' if weights.output.weight.shape[1] == 1 else 'per_parent_move',
        'scramble': scramble, 'zobrist_seed': args.seed, 'zobrist_scheme': args.zobrist_scheme,
        'beam_width': args.beam, 'max_depth': args.max_depth,
        'forward_depth_limit': forward_limit,
        'parent_batch': parent_batch, 'parent_capacity_per_rank': capacity,
        'inference_batch': args.inference_batch,
        'experimental_ring_slots': args.experimental_ring_slots,
        'experimental_live_schedule': args.experimental_live_schedule,
        'experimental_bounded_live_loop': args.experimental_bounded_live_loop,
        'experimental_tiled_transport': args.experimental_tiled_transport,
        'experimental_async_history': args.experimental_async_history,
        'experimental_pipeline_tiles': args.experimental_pipeline_tiles,
        'experimental_overlap_local_transport': args.experimental_overlap_local_transport,
        'experimental_split_peer_transport': args.experimental_split_peer_transport,
        'experimental_s4_during_peer_dma': args.experimental_s4_during_peer_dma,
        'experimental_split_peer_score_overlap': args.experimental_split_peer_score_overlap,
        'experimental_split_peer_s2_overlap': args.experimental_split_peer_s2_overlap,
        'experimental_s2_ready_rings': args.experimental_s2_ready_rings,
        'experimental_independent_s2': args.experimental_independent_s2,
        'experimental_independent_s4': args.experimental_independent_s4,
        'experimental_prefetch_score_groups': args.experimental_prefetch_score_groups,
        'experimental_scatter_histogram': args.experimental_scatter_histogram,
        'bank_capacity': bank_capacity, 'resident_shards_per_rank': args.resident_shards,
        'solved_capacity_per_rank': args.solved_capacity,
        'solved_overflow_ranks': list(result.solved_overflow_ranks),
        'solved_attempted_counts': list(result.solved_attempted_counts),
        'touch': {'k1_radius': args.k1_radius, 'k2_radius': args.k2_radius,
                  'k1_bucket_count': args.k1_buckets, 'k1_max_entries': args.k1_max_entries,
                  'k2_max_count': args.k2_max_count, 'k2_scan': args.k2_scan},
        'effective_touch': {'k1_radius': effective_k1, 'k2_radius': effective_k2},
    }
    text = json.dumps(report, indent=2, ensure_ascii=False) + '\n'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + '.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(args.output)
    print(text, end='')
    return report


if __name__ == '__main__':
    main()
