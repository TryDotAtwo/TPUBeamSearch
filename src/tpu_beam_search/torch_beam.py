"""Rank-local MultiGPUBeamSearch stages written with native Torch operators.

The host schedules rings and S4 jobs using small control results. Frontier,
scores, resident A/B and history stay on the rank's device between depths.
"""

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import torch
from torch.nn import functional as F

from .torch_candidates import (
    candidate_ring, owner_for, prepare_sparse_hash, unique_rows, unsigned_key,
)
from .torch_final import finalize_depth
from .torch_resident import (
    Resident, append, clean_bank, empty_resident, exact_histogram, logical_union,
    lower_cutoff, periodic_prefix, plan_append, plan_distributed_append, ready_banks, reserve,
)
from .torch_transport import pack_by_destination


@dataclass(frozen=True)
class TorchBeamConfig:
    beam_width: int
    parents_per_ring: int
    shards: int
    bank_capacity: int
    receive_capacity: int
    dirty_trigger: int
    clean_ready: int
    threshold_period: int
    final_chunk: int
    score_bins: int = 307201
    score_scale: int = 1024
    score_max_q: float = 300.0
    sparse_s2: bool = False


class TorchDepth(NamedTuple):
    frontier: torch.Tensor
    count: torch.Tensor
    history_parent: torch.Tensor | None
    history_route: torch.Tensor | None
    solution: torch.Tensor | None
    cutoff: torch.Tensor
    moved: torch.Tensor
    rings: int
    pressure_requests: int
    status: str


class TorchSearchResult(NamedTuple):
    status: str
    moves: tuple[int, ...] | None
    published_counts: tuple[tuple[int, ...], ...]


class TorchSolved(NamedTuple):
    """Rank-local immediate-goal metadata and count for one depth.

    The first min(attempted, capacity) rows are live. Ring order and
    parent/move order within each ring determine what fits in the arena.
    """

    records: torch.Tensor
    attempted: torch.Tensor

    @property
    def overflow(self):
        return self.attempted > self.records.shape[0]


def _append_direct_hits(arena, attempted, rows, found, rank):
    positions = attempted + found.cumsum(0, dtype=torch.int64) - 1
    live = found & (positions < arena.shape[0] - 1)
    route = rows[:, 7] | (rank << 8)
    records = torch.cat((rows[:, :6], torch.zeros_like(route[:, None]), route[:, None]), dim=1)
    append(arena, records, live, positions, True)
    attempted.add_(found.sum(dtype=torch.int64))


class TorchBeamSearch:
    """Prepared single-host immediate-child beam session with exact selection.

    States are uint8 in the frontier's native storage width. The move table,
    goal, and Zobrist table cover only the logical state positions. This entry
    uses the direct goal test (K1=K2=0). Model scores are lower-is-better Q.
    """

    def __init__(self, config, collectives, scorer, moves, goal, zobrist):
        world = collectives.world_size
        if world not in (1, 2, 4):
            raise ValueError('Torch beam supports 1, 2 or 4 ranks on one host')
        self.config = config
        self.collectives = collectives
        self.scorer = scorer
        self.moves = moves
        self.goal = goal
        self.device = collectives.device
        if moves.ndim != 2 or goal.ndim != 1 or moves.shape[1] != goal.numel():
            raise ValueError('moves and goal must describe the same logical state')
        if not 1 <= moves.shape[0] <= 256 or moves.dtype not in (torch.int32, torch.int64):
            raise ValueError('expected 1..256 integer permutations')
        if (goal.dtype != torch.uint8 or zobrist.dtype != torch.int32 or zobrist.ndim != 3
                or zobrist.shape[0] != goal.numel() or not 1 <= zobrist.shape[1] <= 256
                or zobrist.shape[-1] != 4):
            raise ValueError('expected uint8 goal and int32 [position,class,4] hash table')
        self.zobrist = F.pad(zobrist, (0, 0, 0, 256 - zobrist.shape[1]))
        self.sparse_hash = (prepare_sparse_hash(moves, goal, self.zobrist)
                            if config.sparse_s2 else None)
        self.local_bound = config.parents_per_ring * moves.shape[0]
        self.required = self.local_bound + config.receive_capacity
        if not 0 < self.required <= config.bank_capacity:
            raise ValueError('a bank must hold the complete local+incoming reserve')
        if (min(config.beam_width, config.parents_per_ring, config.dirty_trigger,
                config.threshold_period, config.final_chunk, config.score_bins,
                config.score_scale, config.shards) <= 0 or config.receive_capacity < 0
                or not 0 <= config.clean_ready <= config.bank_capacity
                or config.shards & (config.shards - 1)
                or not 0 <= config.score_max_q * config.score_scale < config.score_bins
                or config.final_chunk >= (1 << 31) // world
                or max(config.beam_width, config.score_bins,
                       2 * world * config.shards * config.bank_capacity) >= 0x7FFFFFFF):
            raise ValueError('invalid Torch beam plan')
        self.rank = torch.tensor(collectives.rank, dtype=torch.int32, device=self.device)
        self._produce = self._compile(self._model_ring)
        self._produce_fixed = self._compile(self._fixed_ring)
        self._split = self._compile(self._split_ring)
        if world == 1:
            self._plan = self._compile(partial(plan_append, capacity=config.bank_capacity))
        else:
            self._plan = self._compile(partial(
                plan_distributed_append, capacity=config.bank_capacity,
                dirty_trigger=config.dirty_trigger, clean_ready=config.clean_ready,
                receive_reserve=config.receive_capacity))
        self._append = self._compile(append)
        self._append_hits = self._compile(_append_direct_hits)
        self._clean = self._compile(partial(clean_bank, bins=config.score_bins))
        self._exact = self._compile(partial(
            exact_histogram, capacity=config.bank_capacity, bins=config.score_bins))
        self._periodic = self._compile(periodic_prefix)
        self._union = self._compile(partial(logical_union, capacity=config.bank_capacity))
        self._cutoff = self._compile(partial(lower_cutoff, beam=config.beam_width))
        self._ready = self._compile(partial(
            ready_banks, capacity=config.bank_capacity, dirty_trigger=config.dirty_trigger,
            clean_ready=config.clean_ready, receive_reserve=config.receive_capacity))

    def _compile(self, fn):
        if self.device.type == 'tpu':
            return torch.compile(fn, backend='tpu', fullgraph=True, dynamic=False)
        return fn

    def _prepare_candidates(self, parents, count, base, values, fixed_keys):
        config = self.config
        return candidate_ring(
            parents, count, base, self.rank, self.moves, self.goal, self.zobrist, values,
            bins=config.score_bins, score_scale=config.score_scale,
            score_max_q=config.score_max_q, fixed_keys=fixed_keys, sparse=self.sparse_hash)

    def _gather_ring(self, frontier, count, base):
        offsets = torch.arange(self.config.parents_per_ring, device=frontier.device)
        lanes = base + offsets
        # Keeping the view inside the compiled call gives Dynamo one stable
        # tensor layout even when every ring has a different device base.
        parents = frontier.index_select(0, lanes.clamp(max=frontier.shape[0] - 1))
        live = (offsets < count) & (lanes < frontier.shape[0])
        return torch.where(live[:, None], parents, 0)

    def _model_ring(self, frontier, count, base):
        parents = self._gather_ring(frontier, count, base)
        return self._prepare_candidates(parents, count, base, self.scorer(parents), False)

    def _fixed_ring(self, frontier, count, base, values):
        parents = self._gather_ring(frontier, count, base)
        return self._prepare_candidates(parents, count, base, values, True)

    def _split_ring(self, rows, live, cutoff):
        rows, live = unique_rows(rows, live & (rows[:, 6] <= cutoff), source_ring=True)
        destination = owner_for(rows, self.collectives.world_size)
        rows = torch.cat((rows[:, :7], (rows[:, 7] | (destination << 8))[:, None]), dim=1)
        is_local = destination == self.rank
        packed, counts = pack_by_destination(
            rows, live & ~is_local, destination,
            world_size=self.collectives.world_size, send_pitch=self.local_bound)
        return rows, live & is_local, packed, counts

    def _clean_jobs(self, state, cutoff, jobs):
        capacity = self.config.bank_capacity
        banks = state.words[:-1].reshape(2, self.config.shards, capacity, 8)
        for bank, shard in jobs:
            rows, count, histogram = self._clean(banks[bank, shard].clone(),
                                                 state.used[bank, shard].clone(), cutoff)
            banks[bank, shard].copy_(rows)
            state.committed_histograms[bank, shard].copy_(histogram)
            state.used[bank, shard].copy_(count)
            state.clean[bank, shard].copy_(count)
        return len(jobs)

    def _periodic_cutoff(self, state, cutoff):
        return self._cutoff(self.collectives.all_reduce_sum(self._periodic(state)), cutoff)

    def _request(self, state, cutoff, completed_jobs, failed):
        config = self.config
        writing, fits = reserve(state.used, state.writing,
                                capacity=config.bank_capacity, required=self.required)
        due = int(completed_jobs >= config.threshold_period)
        local = torch.where(failed, 3, torch.where(fits, due, 2)).to(torch.int32)
        request = int(self.collectives.all_reduce_max(local).item())
        if request == 3:
            return state, cutoff, completed_jobs, request, False
        if request == 1:
            cutoff = self._periodic_cutoff(state, cutoff)
        elif request == 2:
            # Exact Hash128 A+B counts include uncommitted entries. Filtering
            # at the old cutoff gives the same logical population as a
            # preceding dirty drain. Leave the two physical banks separate.
            cumulative = self.collectives.all_reduce_sum(
                self._exact(state, cutoff)).cumsum(0, dtype=torch.int32)
            cutoff = self._cutoff(cumulative, cutoff)
            occupied = [
                (bank, shard) for bank, row in enumerate(state.used.cpu().tolist())
                for shard, used in enumerate(row) if used
            ]
            self._clean_jobs(state, cutoff, occupied)
            writing, fits = reserve(state.used, state.writing,
                                    capacity=config.bank_capacity, required=self.required)
            if int(self.collectives.all_reduce_max((~fits).to(torch.int32)).item()):
                return state, cutoff, 0, request, False
        # In the distributed donor, admission proves a whole-round credit
        # exists. Each collector still starts with the current write side.
        if self.collectives.world_size == 1:
            state = state._replace(writing=writing)
        return state, cutoff, (0 if request else completed_jobs), request, True

    def _consume(self, state, batch, cutoff, *, has_source_ring):
        rows, local, outgoing, counts = self._split(batch.rows, batch.live, cutoff)
        incoming, received, wire_error = self.collectives.exchange(
            outgoing, counts, self.config.receive_capacity)
        incoming_live = torch.arange(incoming.shape[0], device=self.device) < received.sum()
        if self.collectives.world_size == 1:
            records, live, slots, next_used, reserve_error = self._plan(
                rows, local, incoming, incoming_live, state.used, state.writing)
            next_write, claimed = state.writing, None
        else:
            records, live, slots, next_used, next_write, claimed, reserve_error = self._plan(
                rows, local, incoming, incoming_live, state.used, state.clean,
                state.writing, has_source_ring)
        status = self.collectives.all_reduce_max(
            torch.where(wire_error | reserve_error, 2, batch.found.any().to(torch.int32)))
        accepted = status != 2
        self._append(state.words, records, live, slots, accepted)
        state = state._replace(used=torch.where(accepted, next_used, state.used),
                               writing=torch.where(accepted, next_write, state.writing))
        return state, int(status.item()), claimed

    def _hit(self, batch):
        # Local rows are parent/move ordered and every direct hit has the
        # same hash and suffix. Across ranks the donor compares parent first.
        row = torch.arange(batch.live.numel(), dtype=torch.int32, device=self.device)
        first = torch.where(batch.found, row, row.numel()).amin()
        word = batch.rows[first.clamp(max=row.numel() - 1).long()]
        # Direct solved records use the local rank in both route rank bytes.
        route = word[7:8] | (self.rank << 8)
        hits = self.collectives.all_gather(
            torch.cat(((first < row.numel()).to(torch.int32).reshape(1), word[4:6], route)))
        eligible = hits[:, 0] != 0
        for column in (2, 1, 3):  # unsigned parent high, parent low, packed route
            key = unsigned_key(hits[:, column])
            minimum = torch.where(eligible, key, torch.iinfo(key.dtype).max).amin()
            eligible = eligible & (key == minimum)
        rank = eligible.to(torch.int32).argmax()
        return hits[rank, 1:]

    @torch.inference_mode()
    def search(self, initial_state: torch.Tensor | None, *, max_steps: int) -> TorchSearchResult:
        """Search from one root, keeping committed history pages on their ranks.

        All ranks call this method with the same nonnegative move budget.
        Only rank zero supplies a uint8 vector, optionally padded on the right.
        An empty move tuple is a solution at depth zero.
        """
        comm = self.collectives
        root = comm.rank == 0
        width = self.goal.numel()
        valid_root = (isinstance(initial_state, torch.Tensor) and initial_state.ndim == 1
                      and initial_state.dtype == torch.uint8 and initial_state.numel() >= width)
        bad_start = not valid_root if root else initial_state is not None
        limit = torch.iinfo(torch.int32).max
        budget = max_steps if type(max_steps) is int and 0 <= max_steps < limit else limit
        storage = initial_state.numel() if root and valid_root else 0
        bad_start = bad_start or storage >= limit
        geometry = self.rank.new_tensor((int(bad_start), budget, -budget,
                                         0 if bad_start else storage))
        invalid, max_budget, neg_min_budget, storage = comm.all_reduce_max(geometry).cpu().tolist()
        if invalid or max_budget == limit or max_budget != -neg_min_budget:
            raise ValueError('search requires one valid rank-zero state and a common nonnegative max_steps')

        start = initial_state.to(self.device) if root else None
        at_goal = ((start[:width] == self.goal).all().to(torch.int32) if root
                   else self.rank.new_zeros(()))
        if int(comm.all_reduce_max(at_goal).item()):
            return TorchSearchResult('solved', (), ())
        if not budget:
            return TorchSearchResult('depth_limit', None, ())

        frontier = start[None] if root else self.rank.new_zeros((1, storage), dtype=torch.uint8)
        count = int(root)
        history, counts = [], []
        for _ in range(budget):
            result = self.run_depth(frontier, count)
            if result.status == 'fatal':
                return TorchSearchResult('fatal', None, tuple(counts))
            if result.status == 'solved':
                moves = self._reconstruct(result.solution, history, counts)
                if moves is None:
                    return TorchSearchResult('fatal', None, tuple(counts))
                invalid_replay = False
                if root:
                    state = initial_state[:width].cpu()
                    generators = self.moves.cpu().long()
                    for move in moves:
                        state = state[generators[move]]
                    invalid_replay = not torch.equal(state, self.goal.cpu())
                if int(comm.all_reduce_max(self.rank.new_tensor(int(invalid_replay))).item()):
                    return TorchSearchResult('fatal', None, tuple(counts))
                return TorchSearchResult('solved', moves, tuple(counts))
            frontier, count = result.frontier, result.count
            counts.append(tuple(comm.all_gather(count).cpu().tolist()))
            history.append((result.history_parent, result.history_route))
            if not any(counts[-1]):
                break
        return TorchSearchResult('depth_limit', None, tuple(counts))

    def _reconstruct(self, hit, history, counts):
        comm = self.collectives
        parent, high, route = hit.cpu().tolist()
        if high:
            return None
        moves = []
        for depth in range(len(history), -1, -1):
            birth, owner, move = route >> 16, (route >> 8) & 255, route & 255
            if not (0 <= birth < comm.world_size and owner < comm.world_size
                    and move < self.moves.shape[0]):
                return None
            moves.append(move)
            if not depth:
                return tuple(reversed(moves)) if (birth, parent) == (0, 0) else None
            if not 0 <= parent < counts[depth - 1][birth]:
                return None
            parents, routes = history[depth - 1]
            pair = self.rank.new_zeros(2)
            if comm.rank == birth:
                index = parents[parent]
                in_range = (index >= 0) & (index < torch.iinfo(torch.int32).max)
                pair = torch.stack((torch.where(in_range, index, -1).to(torch.int32), routes[parent]))
            parent, route = comm.all_reduce_sum(pair).cpu().tolist()

    def run_depth(self, frontier, count, *, fixed_keys=None, stop_on_goal=True):
        """Advance one rank-local depth, preserving the input on fatal or stop.

        Fixed keys, when supplied, have shape [depth-local ring, parents, moves].
        Their integer values share S2 validation and the ordinary S3–S5 path.
        All ranks must agree on the score mode, stop mode and state width.
        """
        return self._run_depth(frontier, count, fixed_keys, stop_on_goal, None)

    def run_collecting_depth(self, frontier, count, *, solved_capacity, fixed_keys=None):
        """Publish a depth while recording accepted direct hits on this rank."""
        if type(solved_capacity) is not int or solved_capacity < 0:
            raise ValueError('solved_capacity must be a nonnegative integer')
        arena = self.rank.new_zeros((solved_capacity + 1, 8))
        attempted = arena.new_zeros((), dtype=torch.int64)
        depth = self._run_depth(frontier, count, fixed_keys, False, (arena, attempted))
        return depth, TorchSolved(arena[:-1], attempted)

    @torch.inference_mode()
    def _run_depth(self, frontier, count, fixed_keys, stop_on_goal, solved):
        config = self.config
        bad_frontier = (frontier.ndim != 2 or not frontier.shape[0]
                        or frontier.shape[1] < self.goal.numel() or frontier.dtype != torch.uint8)
        if bad_frontier and self.collectives.world_size == 1:
            raise ValueError('frontier must have nonempty uint8 state storage')
        count = torch.as_tensor(count, dtype=torch.int64, device=self.device).reshape(())
        sentinel = torch.iinfo(torch.int32).max
        capacity = 0 if bad_frontier else min(frontier.shape[0], sentinel - 1)
        invalid = bad_frontier | (count < 0) | (count > capacity)
        bound = torch.where(invalid, sentinel, count).to(torch.int32)
        mode = (4 * int(solved is not None) + 2 * int(fixed_keys is not None)
                + int(bool(stop_on_goal)))
        width = 0 if bad_frontier else frontier.shape[1]
        # Both extrema use the existing MAX collective. Agree before any
        # rank branches to fixed-key validation or can enter a hit gather.
        agreement = self.rank.new_tensor((
            mode, width, *self.moves.shape, config.parents_per_ring, config.shards,
            config.bank_capacity, config.receive_capacity, config.beam_width,
            config.score_bins, config.final_chunk,
        ))
        maximum = self.collectives.all_reduce_max(torch.cat((bound[None], agreement, -agreement)))
        max_count, *limits = maximum.cpu().tolist()
        fields = agreement.numel()
        agrees = all(high == -neg_low for high, neg_low in zip(limits[:fields], limits[fields:]))
        cutoff = torch.full((), config.score_bins - 1, dtype=torch.int32, device=self.device)
        zero = torch.zeros_like(cutoff)

        def stopped(status, consumed, pressures, solution=None):
            return TorchDepth(frontier, count, None, None, solution, cutoff, zero,
                              consumed, pressures, status)

        if max_count == sentinel or not agrees:
            return stopped('fatal', 0, 0)
        count = count.to(torch.int32)
        ring_size = config.parents_per_ring
        rings = (max_count + ring_size - 1) // ring_size
        if fixed_keys is not None:
            bad_keys = (fixed_keys.shape != (rings, ring_size, self.moves.shape[0])
                        or fixed_keys.dtype != torch.int32)
            geometry_error = torch.tensor(int(bad_keys), dtype=torch.int32, device=self.device)
            if int(self.collectives.all_reduce_max(geometry_error).item()):
                return stopped('fatal', 0, 0)

        state = empty_resident(config.shards, config.bank_capacity, config.score_bins, self.device)
        completed_jobs = pressures = 0
        solution = None
        for ring in range(rings):
            start = ring * ring_size
            n = (count - start).clamp(0, ring_size)
            base = torch.tensor(start, dtype=torch.int64, device=self.device)
            if fixed_keys is None:
                batch = self._produce(frontier, n, base)
            else:
                batch = self._produce_fixed(frontier, n, base, fixed_keys[ring].clone())
            state, cutoff, completed_jobs, request, admitted = self._request(
                state, cutoff, completed_jobs, batch.error)
            pressures += int(request == 2)
            if not admitted:
                return stopped('fatal', ring, pressures)
            state, status, ready = self._consume(state, batch, cutoff, has_source_ring=n != 0)
            if status == 2:
                return stopped('fatal', ring, pressures)
            if solved is not None and status == 1:
                self._append_hits(*solved, batch.rows, batch.found, self.rank)
            if stop_on_goal and status == 1 and solution is None:
                solution = self._hit(batch)
                if self.collectives.world_size == 1:
                    return stopped('solved', ring + 1, pressures, solution)

            if ready is None:
                ready, next_write = self._ready(state.used, state.clean, state.writing)
                state = state._replace(writing=next_write)
            jobs = [(bank, shard) for shard, bank in enumerate(ready.cpu().tolist()) if bank >= 0]
            completed_jobs += self._clean_jobs(state, cutoff, jobs)

        # The distributed dispatcher drains the depth before deciding stop.
        # Since ring bases increase, a later direct hit cannot beat this one.
        if solution is not None:
            return stopped('solved', rings, pressures, solution)

        if rings and self.collectives.world_size > 1:
            # Every rank must join the boundary request, including those
            # without local work. There is no next ring to reserve here.
            pending = self.rank.new_tensor(int(completed_jobs != 0))
            if int(self.collectives.all_reduce_max(pending).item()):
                cutoff = self._periodic_cutoff(state, cutoff)

        rows, live = self._union(state, cutoff)
        result = finalize_depth(rows, live, config.beam_width, frontier, count, self.moves,
                                self.collectives, chunk_size=config.final_chunk,
                                score_bins=config.score_bins)
        if bool(result.error.item()):
            return stopped('fatal', rings, pressures)
        return TorchDepth(result.frontier, result.count, result.history_parent,
                          result.history_route, None, result.cutoff, result.moved,
                          rings, pressures, 'published')
