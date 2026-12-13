"""Run the native TorchTPU Cube555 port and time complete, host-history-ready depths."""

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import statistics
import time

import numpy as np
import torch
import torch.distributed as dist

from benchmarks.beam_cube555_model_search_physical_gate import (
    TORCH_TPU_DEPTH_SCOPE, _read_padded_cube555_frontier, load_competition_task,
    make_zobrist_table, sha256_file, summarize_paired_final_movement,
)
from benchmarks.layernorm_quality import load_puzzle
from tpu_beam_search.beam_s4_ready import clean_ready_threshold
from tpu_beam_search.torch_beam import TorchBeamConfig, TorchBeamSearch
from tpu_beam_search.torch_cube555 import load_cube555_scorer
from tpu_beam_search.torch_transport import TorchCollectives


def _host_ready(result, device):
    if device.type == 'tpu':
        torch.accelerator.synchronize()
    if result.history_parent is None:
        return None
    return result.history_parent.cpu().numpy(), result.history_route.cpu().numpy()


def _verify_paired_links(comm, puzzle, parent_rows, published, history, counts):
    # At most two accepted links per destination, checked after timed calls.
    parents, routes = history
    n = counts[comm.rank]
    ordinals = sorted({0, n - 1}) if n else []
    observed = published.frontier[ordinals].cpu().numpy()
    per_rank = parent_rows.shape[0] // comm.world_size
    for row, index in zip(observed, ordinals, strict=True):
        route = int(routes[index])
        parent = parent_rows[(route >> 16) * per_rank + int(parents[index])]
        if (not np.array_equal(row[:150], parent[puzzle.moves[route & 255]])
                or row[150:].any()):
            raise ValueError('published history failed byte replay')
    count = torch.tensor(len(ordinals), dtype=torch.int32, device=comm.device)
    return int(comm.all_reduce_sum(count).item())


def _audit_paired_movement(comm, routes, counts, reported_moved):
    ranks = comm.world_size
    births = routes[:counts[comm.rank]].astype(np.uint32) >> 16
    # Reserve an error bucket so every rank reaches the same gather even
    # when one rank has an illegal birth in its published history.
    local = np.bincount(np.minimum(births, ranks), minlength=ranks + 1)
    destinations = comm.all_gather(torch.tensor(local, dtype=torch.int32, device=comm.device))
    destinations = destinations.cpu().numpy().astype(np.int64)
    if destinations[:, ranks].any() or destinations.sum(axis=1).tolist() != list(counts):
        raise RuntimeError('published history does not cover the balanced frontier')
    movement = summarize_paired_final_movement(destinations[:, :ranks].T, birth_placement=True)
    disagreement = torch.tensor(movement['moved_children'] != reported_moved,
                                dtype=torch.int32, device=comm.device)
    if int(comm.all_reduce_max(disagreement).item()):
        raise RuntimeError('published history disagrees with the reported balance movement')
    return movement


def _paired_run(args, comm, session, puzzle):
    if args.beam % comm.world_size:
        raise ValueError('paired input carries the same parent count on every rank')
    parent_rows = _read_padded_cube555_frontier(args.frontier, args.beam, require_live_parents=True)
    count = args.beam // comm.world_size
    local = parent_rows.reshape(comm.world_size, count, 160)[comm.rank]
    device_rows = torch.from_numpy(local).to(comm.device)
    if comm.device.type == 'tpu':
        torch.accelerator.synchronize()
    elapsed = []
    for _ in range(args.repeats + 2):
        start = time.perf_counter()
        result = session.run_depth(device_rows, count, stop_on_goal=False)
        history = _host_ready(result, comm.device)
        local_elapsed = time.perf_counter() - start
        wall = float(comm.all_reduce_max(torch.tensor(local_elapsed, device=comm.device)).item())
        if result.status != 'published':
            raise RuntimeError(f'depth failed after {result.rings} rings')
        counts = comm.all_gather(result.count).cpu().tolist()
        if counts != [count] * comm.world_size:
            raise RuntimeError(f'paired depth {len(elapsed) + 1} did not publish balanced K: {counts}')
        elapsed.append(wall)
        if comm.rank == 0:
            print(f'depth {len(elapsed)} ready in {wall:.6f}s, {result.rings} rings, '
                  f'{result.pressure_requests} pressure requests', flush=True)
    moved = int(result.moved.item())
    movement = _audit_paired_movement(comm, history[1], counts, moved)
    links = _verify_paired_links(comm, puzzle, parent_rows, result, history, counts)
    return {
        'status': 'published',
        'scope': TORCH_TPU_DEPTH_SCOPE,
        'input_sha256': hashlib.sha256(parent_rows).hexdigest(),
        'input_parents': args.beam,
        'output_counts': counts,
        'cold_compile_and_first_depth_seconds': elapsed[0],
        'warmup_depth_seconds': elapsed[1],
        'warm_depth_seconds': elapsed[2:],
        'warm_median_seconds': statistics.median(elapsed[2:]),
        'cutoff': int(result.cutoff.item()),
        'pressure_requests': result.pressure_requests,
        'rings': result.rings,
        'remote_full_states': moved,
        'logical_child_movement': movement,
        'history_links_replayed': links,
    }


def _fixed_key_run(args, comm, session, puzzle):
    from benchmarks.beam_cube555_multi_ring_fixed_key_physical_gate import make_ring_score_table

    with np.load(args.fixed_key_frontier, allow_pickle=False) as archive:
        counts = tuple(map(int, archive['frontier_counts']))
        states = archive['frontier_states']
        ranks = archive['frontier_rank_ids']
    world, rank = comm.world_size, comm.rank
    width = int(puzzle.solved.size)
    if (len(counts) != world or not all(n >= 0 for n in counts) or not any(counts)
            or states.shape != (sum(counts), width) or states.dtype != np.uint8
            or not np.array_equal(ranks, np.repeat(np.arange(world), counts))):
        raise ValueError('input archive must contain rank-ordered live state bytes')
    config = session.config
    parents = config.parents_per_ring
    rings = (max(counts) + parents - 1) // parents
    moves = len(puzzle.move_names)
    keys = make_ring_score_table(rank_count=world, parents_per_ring=parents,
                                 move_count=moves, ring_epochs=rings, bins=config.score_bins)
    offsets = np.cumsum((0, *counts))
    local = np.zeros((max(1, counts[rank]), ((width + 31) // 32) * 32), dtype=np.uint8)
    local[:counts[rank], :width] = states[offsets[rank]:offsets[rank + 1]]

    # The reference archive predates birth placement: concatenating its
    # ranks recovers the exact donor less/equal, owner, shard and hash order.
    with np.load(args.expected_publication, allow_pickle=False) as archive:
        children = archive['frontier_states']
        parent = archive['history_parent_indices']
        route = archive['history_route_packed']
    k = config.beam_width
    if (children.shape != (k, width) or children.dtype != np.uint8
            or parent.shape != (k,) or parent.dtype != np.uint64
            or route.shape != (k,) or route.dtype != np.uint32):
        raise ValueError('expected archive must contain exactly K selected records in donor order')
    birth = (route >> 16).astype(np.intp)
    move = (route & 255).astype(np.intp)
    if (np.any(birth >= world) or np.any(move >= moves)
            or np.any(parent >= np.asarray(counts, dtype=np.uint64)[birth])):
        raise ValueError('expected publication has an invalid birth parent or move')
    parent = parent.astype(np.intp)
    expected_cutoff = int(keys[parent // parents, birth * parents + parent % parents, move].max())
    edges = (np.arange(world + 1, dtype=np.int64) * k + world - 1) // world
    quota = np.diff(edges)
    by_birth = [np.flatnonzero(birth == source) for source in range(world)]
    room = quota - np.minimum(quota, np.bincount(birth, minlength=world))
    target = birth.copy()
    moved = int(room.sum())
    for source, positions in enumerate(by_birth):
        remaining = positions[quota[source]:]
        for dest in range(world):
            amount = min(len(remaining), room[dest])
            target[remaining[:amount]] = dest
            remaining = remaining[amount:]
            room[dest] -= amount
    expected = np.flatnonzero(target == rank)

    rank_keys = keys[:, rank * parents:(rank + 1) * parents].astype(np.int32)
    result = session.run_depth(torch.from_numpy(local).to(comm.device), counts[rank],
                               fixed_keys=torch.from_numpy(rank_keys).to(comm.device),
                               stop_on_goal=False)
    if result.status != 'published':
        raise RuntimeError(f'fixed-key depth failed after {result.rings} rings')
    history_parent, history_route = _host_ready(result, comm.device)
    n = int(result.count.item())
    observed = result.frontier[:n].cpu().numpy()
    matches = (n == len(expected) and int(result.cutoff.item()) == expected_cutoff
               and int(result.moved.item()) == moved
               and np.array_equal(observed[:, :width], children[expected])
               and not observed[:, width:].any()
               and np.array_equal(history_parent[:n], parent[expected])
               and np.array_equal(history_route[:n], route[expected]))
    if int(comm.all_reduce_max(torch.tensor(not matches, dtype=torch.int32, device=comm.device)).item()):
        raise RuntimeError(f'fixed-key selection or publication differs (rank {rank}, match={matches})')
    return {
        'status': 'published',
        'scope': 'exact ordered fixed-key publication with birth placement',
        'input_sha256': sha256_file(args.fixed_key_frontier),
        'reference_sha256': sha256_file(args.expected_publication),
        'score_table_sha256': hashlib.sha256(keys).hexdigest(),
        'output_counts': quota.tolist(),
        'cutoff': expected_cutoff,
        'rings': result.rings,
        'pressure_requests': result.pressure_requests,
        'remote_full_states': moved,
        'exact_frontier_and_history': True,
    }


def _solve(args, comm, session, puzzle):
    task = load_competition_task(
        args.dataset / 'competition' / 'test.csv', puzzle,
        initial_state_id=args.row, solution_depth=0)
    initial = torch.from_numpy(np.pad(task.initial_state, (0, 10))) if comm.rank == 0 else None
    result = session.search(initial, max_steps=args.depth)
    if result.status == 'fatal':
        raise RuntimeError(f'search or replay failed after {len(result.published_counts)} published depths')
    if result.moves is not None:
        return {'status': 'solved', 'row': args.row, 'depth': len(result.moves),
                'moves': [puzzle.move_names[move] for move in result.moves],
                'replay_valid': True, 'published_counts': result.published_counts}
    return {'status': result.status, 'row': args.row, 'depth': len(result.published_counts),
            'published_counts': result.published_counts}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--frontier', type=Path)
    source.add_argument('--row', type=int)
    source.add_argument('--fixed-key-frontier', type=Path, help='archived rank-ordered frontier NPZ')
    parser.add_argument('--expected-publication', type=Path,
                        help='fixed-key oracle NPZ in donor selection order before birth placement')
    parser.add_argument('--device', choices=('tpu', 'cpu'), default='tpu')
    parser.add_argument('--depth', type=int, default=4)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--beam', type=int, default=1048576)
    parser.add_argument('--parents-per-ring', type=int, default=448)
    parser.add_argument('--shards', type=int, default=64)
    parser.add_argument('--bank', type=int, default=65536)
    parser.add_argument('--receive', type=int)
    parser.add_argument('--dirty-trigger', type=int, default=4096)
    parser.add_argument('--clean-ready', type=int,
                        help='S4 clean-bank occupancy watermark (default: derived from the ring and banks)')
    parser.add_argument('--threshold-period', type=int,
                        help='S4 jobs per S5 update (default: 64 on one rank, 2 x shards across ranks)')
    parser.add_argument('--final-chunk', type=int, default=4096)
    parser.add_argument('--sparse-s2', action='store_true',
                        help='use exact per-move hash and goal deltas in the ATen producer')
    parser.add_argument('--seed', type=int, default=0x555E4)
    args = parser.parse_args(argv)
    if min(args.repeats, args.parents_per_ring, args.shards, args.bank) < 1 or args.depth < 0:
        parser.error('--repeats, --parents-per-ring, --shards and --bank must be positive; '
                     '--depth must be nonnegative')
    if (args.fixed_key_frontier is None) != (args.expected_publication is None):
        parser.error('--fixed-key-frontier and --expected-publication must be used together')
    if args.fixed_key_frontier is None and args.checkpoint is None:
        parser.error('--checkpoint is required for trained model runs')

    if args.device == 'tpu':
        import torch_tpu  # noqa: F401 -- register native backend and collectives
    rank, world = int(os.getenv('RANK', '0')), int(os.getenv('WORLD_SIZE', '1'))
    device = torch.device(args.device)
    if world > 1:
        dist.init_process_group('tpu_dist' if args.device == 'tpu' else 'gloo')
    try:
        comm = TorchCollectives(rank, world, device)
        puzzle = load_puzzle(args.dataset / 'model' / 'puzzle_info.json')
        table = make_zobrist_table(state_width=160, class_count=150,
                                   active_positions=150, seed=args.seed)
        words = table.reshape(4, 160, 150).transpose(1, 2, 0)[:150].copy().view(np.int32)
        candidate_count = args.parents_per_ring * len(puzzle.move_names)
        receive = args.receive
        if receive is None:
            receive = (world - 1) * candidate_count
        ready = args.clean_ready
        if ready is None:
            ready = clean_ready_threshold(capacity=args.bank, logical_shards=args.shards,
                                          stream3_batch=candidate_count)
        period = args.threshold_period
        if period is None:
            period = 2 * args.shards if world > 1 else 64
        config = TorchBeamConfig(
            args.beam, args.parents_per_ring, args.shards, args.bank, receive,
            args.dirty_trigger, ready, period, args.final_chunk,
            sparse_s2=args.sparse_s2)
        scorer = (load_cube555_scorer(args.checkpoint, device)
                  if args.fixed_key_frontier is None else None)
        session = TorchBeamSearch(
            config, comm, scorer, torch.from_numpy(puzzle.moves).to(device),
            torch.from_numpy(puzzle.solved).to(device), torch.from_numpy(words).to(device))
        if args.fixed_key_frontier is not None:
            report = _fixed_key_run(args, comm, session, puzzle)
        elif args.frontier is not None:
            report = _paired_run(args, comm, session, puzzle)
        else:
            report = _solve(args, comm, session, puzzle)
        if rank == 0:
            report.update(device=args.device, ranks=world, torch=torch.__version__,
                          native_runtime=metadata.version('torch_tpu') if args.device == 'tpu' else None,
                          config=vars(config), zobrist_seed=args.seed,
                          precision='bf16' if scorer is not None else 'fixed_int32',
                          checkpoint_sha256=sha256_file(args.checkpoint) if scorer is not None else None,
                          puzzle_sha256=puzzle.sha256)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
            print(json.dumps(report))
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
