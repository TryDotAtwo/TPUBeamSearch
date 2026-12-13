from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier, local

import pytest

torch = pytest.importorskip("torch")

from tpu_beam_search.torch_beam import TorchBeamConfig, TorchBeamSearch
from tpu_beam_search.torch_transport import TorchCollectives


class _LocalRanks:
    """Simulate the process-group primitives, keeping the production transport."""

    def __init__(self, monkeypatch, world_size):
        self.world_size = world_size
        self._barrier = Barrier(world_size, timeout=20)
        self._local = local()
        self._inputs = [None] * world_size
        self.dist = torch.distributed
        monkeypatch.setattr(self.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(self.dist, "get_world_size", lambda: world_size)
        monkeypatch.setattr(self.dist, "get_rank", lambda: self._local.rank)
        monkeypatch.setattr(self.dist, "all_reduce", self._all_reduce)
        monkeypatch.setattr(self.dist, "all_gather_into_tensor", self._all_gather)
        monkeypatch.setattr(self.dist, "all_to_all_single", self._all_to_all)

    def _call(self, operation, value, result):
        rank = self._local.rank
        self._inputs[rank] = (operation, value.clone())
        self._barrier.wait()
        assert all(name == operation for name, _ in self._inputs)
        result.copy_(self._combine(operation, rank))
        self._barrier.wait()

    def _combine(self, operation, rank):
        tensors = [tensor for _, tensor in self._inputs]
        if operation == "max":
            return torch.stack(tensors).amax(0)
        if operation == "sum":
            return torch.stack(tensors).sum(0, dtype=tensors[0].dtype)
        if operation == "gather":
            return torch.cat(tensors)
        assert operation == "exchange"
        return torch.cat([tensor.chunk(self.world_size)[rank] for tensor in tensors])

    def _all_reduce(self, value, op):
        assert op in (self.dist.ReduceOp.MAX, self.dist.ReduceOp.SUM)
        self._call("max" if op == self.dist.ReduceOp.MAX else "sum", value, value)

    def _all_gather(self, result, value):
        self._call("gather", value, result)

    def _all_to_all(self, result, value):
        self._call("exchange", value, result)

    def run(self, function):
        def worker(rank):
            self._local.rank = rank
            try:
                return function(rank)
            except BaseException:
                self._barrier.abort()
                raise

        with ThreadPoolExecutor(max_workers=self.world_size) as workers:
            futures = [workers.submit(worker, rank) for rank in range(self.world_size)]
            return [future.result(timeout=30) for future in futures]


def test_torch_depth_matches_donor_ties_and_retries_after_late_receive_overflow(monkeypatch):
    from benchmarks.beam_cube555_torchtpu import _audit_paired_movement

    world, bins = 2, 12
    config = TorchBeamConfig(
        beam_width=3, parents_per_ring=1, shards=2, bank_capacity=8,
        receive_capacity=1, dirty_trigger=1, clean_ready=8, threshold_period=100,
        final_chunk=1, score_bins=bins, score_scale=1, score_max_q=bins - 1,
    )
    moves = torch.tensor([[0, 1, 2], [1, 0, 2]], dtype=torch.int32)
    goal = torch.tensor([255, 254, 253], dtype=torch.uint8)
    frontiers = (
        torch.tensor([[1, 2, 101, 91, 92], [3, 4, 103, 91, 92], [2, 1, 101, 91, 92]],
                     dtype=torch.uint8),
        torch.tensor([[2, 1, 101, 91, 92], [5, 6, 205, 91, 92], [10, 11, 209, 91, 92]],
                     dtype=torch.uint8),
    )
    counts = (3, 2)
    keys = (
        torch.tensor([[[8, 6]], [[5, 5]], [[3, 5]]], dtype=torch.int32),
        # Rank one has no live parent in the third ring.
        torch.tensor([[[4, 8]], [[1, 5]], [[-1, bins]]], dtype=torch.int32),
    )
    # Independent donor Hash128 distribution for these low words:
    # owner 0 shard 0: 5, 7; owner 0 shard 1: 1;
    # owner 1 shard 0: 4, 8, 10, 14, 18, 29; owner 1 shard 1: 3.
    zobrist = torch.zeros((3, 256, 4), dtype=torch.int32)
    zobrist[0, 1:9, 0] = torch.tensor([7, 3, 1, 4, 8, 5, 10, 14], dtype=torch.int32)
    zobrist[0, 10:12, 0] = torch.tensor([18, 29], dtype=torch.int32)
    overflowing = frontiers[0].clone()
    overflowing[2, :3] = torch.tensor([7, 8, 222], dtype=torch.uint8)
    # Two incoming rows overflow rank one's cap of one in the third
    # ring. Its two separate local children must roll back as well.
    overflow_keys = keys[1].clone()
    overflow_keys[2, 0] = torch.tensor([1, 2], dtype=torch.int32)

    def run_rank(rank):
        transport = TorchCollectives(rank, world, torch.device("cpu"))
        exchange = transport.exchange
        response_sends = []

        def observe_exchange(packed, counts, receive_capacity):
            if receive_capacity == world * config.final_chunk:
                response_sends.append(int(counts.sum()))
            return exchange(packed, counts, receive_capacity)

        transport.exchange = observe_exchange
        search = TorchBeamSearch(config, transport, None, moves, goal, zobrist)
        baseline = search.run_depth(frontiers[rank], counts[rank], fixed_keys=keys[rank])
        assert baseline.status == "published" and baseline.rings == 3
        # Stripe 0 sends one child from rank 1 to rank 0. Stripe 1 only
        # publishes at birth, so neither rank enters a response exchange.
        assert response_sends == [rank]
        routes = baseline.history_route.cpu().numpy()
        assert _audit_paired_movement(transport, routes, (2, 1), int(baseline.moved)) == {
            "birth_to_target": [[1, 0], [1, 1]],
            "moved_children": 1,
            "minimum_required_moves": 1,
        }
        with pytest.raises(RuntimeError, match="disagrees with the reported balance movement"):
            _audit_paired_movement(transport, routes, (2, 1), reported_moved=rank)
        swapped = routes.copy()
        swapped[0] ^= 1 << 16
        with pytest.raises(AssertionError, match="moved 3 children for surplus 1"):
            _audit_paired_movement(transport, swapped, (2, 1), reported_moved=1)
        previous = [part.clone() for part in (baseline.frontier, baseline.history_parent,
                                               baseline.history_route)]
        append = search._append
        rejected = []

        def check_append(words, records, live, slots, accepted):
            if bool(accepted):
                return append(words, records, live, slots, accepted)
            before = words.clone()
            assert before.any()
            append(words, records, live, slots, accepted)
            torch.testing.assert_close(words, before)
            rejected.append(int(live.sum()))

        search._append = check_append
        incoming = overflowing if rank == 0 else frontiers[rank]
        old_frontier = incoming.clone()
        rejected_keys = keys[0] if rank == 0 else overflow_keys
        failed = search.run_depth(incoming, 3, fixed_keys=rejected_keys)
        assert failed.status == "fatal" and failed.rings == 2
        assert failed.count.item() == 3
        assert failed.history_parent is None and failed.history_route is None
        assert failed.solution is None and rejected == [2 * rank]
        torch.testing.assert_close(failed.frontier, old_frontier)
        torch.testing.assert_close(incoming, old_frontier)
        retry = search.run_depth(frontiers[rank], counts[rank], fixed_keys=keys[rank])
        assert retry.status == "published" and retry.rings == 3
        for original, snapshot, retried in zip(
            (baseline.frontier, baseline.history_parent, baseline.history_route),
            previous,
            (retry.frontier, retry.history_parent, retry.history_route),
            strict=True,
        ):
            torch.testing.assert_close(original, snapshot)
            torch.testing.assert_close(retried, snapshot)
        return retry

    actual = _LocalRanks(monkeypatch, world).run(run_rank)
    # Score 3 wins over score 4 for the same hash across ranks and
    # rings. At cutoff 5, hash 5 precedes hash 7 in owner 0 shard 0
    # and precedes the later shard/owner. Birth 1 keeps its score-1
    # record and balances the tied child to destination 0.
    expected = (
        ([[2, 1, 101, 0, 0], [6, 5, 205, 0, 0]], [2, 1], [0x000100, 0x010001]),
        ([[5, 6, 205, 0, 0]], [1], [0x010100]),
    )
    for result, (children, parents, routes) in zip(actual, expected, strict=True):
        assert result.cutoff.item() == 5 and result.moved.item() == 1
        assert result.count.item() == len(children)
        assert result.frontier[:len(children)].tolist() == children
        assert result.history_parent[:len(children)].tolist() == parents
        assert result.history_route[:len(children)].tolist() == routes
        for child, parent, route in zip(children, parents, routes, strict=True):
            replay = frontiers[route >> 16][parent][moves[route & 255]]
            assert replay.tolist() == child[:moves.shape[1]]


def test_torch_local_claim_preserves_credit_for_remote_append_and_next_ring(monkeypatch):
    # One owner shard, local and receive bounds of three, bank capacity seven.
    # Each full source ring has one duplicate. After ring 0, both owners have
    # A=2/B=0, so only B meets the six-row bound. Ring 1 adds one local row
    # to A, claims A at three, then receives one row into B. B can still
    # admit ring 2. Pinning both writes to B gives 2/2 and forces a failed
    # request 2 because there are fewer than ten distinct keys to prune.
    frontiers = ([1, 2, 2, 5, 8, 8, 12], [3, 4, 4, 6, 7, 7, 9])
    moves = torch.tensor([[0]], dtype=torch.int32)
    goal = torch.tensor([255], dtype=torch.uint8)
    zobrist = torch.zeros((1, 256, 4), dtype=torch.int32)
    zobrist[0, 1:13, 0] = torch.arange(1, 13, dtype=torch.int32)
    config = TorchBeamConfig(
        beam_width=10, parents_per_ring=3, shards=1, bank_capacity=7,
        receive_capacity=3, dirty_trigger=3, clean_ready=3, threshold_period=100,
        final_chunk=2, score_bins=16, score_scale=1, score_max_q=15,
    )

    def run_rank(rank):
        comm = TorchCollectives(rank, 2, torch.device("cpu"))
        search = TorchBeamSearch(config, comm, None, moves, goal, zobrist)
        base = 5 * rank
        keys = torch.tensor([
            [[base + 1], [base + 2], [14]],
            [[base + 3], [base + 4], [14]],
            [[base + 5], [15], [15]],
        ], dtype=torch.int32)
        parents = torch.tensor(frontiers[rank], dtype=torch.uint8)[:, None]
        return search.run_depth(parents, len(parents), fixed_keys=keys, stop_on_goal=False)

    actual = _LocalRanks(monkeypatch, 2).run(run_rank)
    expected = (
        ([1, 2, 5, 12, 8], [0, 1, 3, 6, 4], [0, 0, 0, 0, 0x000100]),
        ([7, 3, 4, 6, 9], [4, 0, 1, 3, 6], [0x010000, 0x010100, 0x010100, 0x010100, 0x010100]),
    )
    for result, (children, parents, routes) in zip(actual, expected, strict=True):
        assert (result.status, result.rings, result.pressure_requests) == ("published", 3, 0)
        assert int(result.cutoff) == 10 and int(result.moved) == 0 and int(result.count) == 5
        assert result.frontier[:5, 0].tolist() == children
        assert result.history_parent[:5].tolist() == parents
        assert result.history_route[:5].tolist() == routes


def test_torch_distributed_stop_uses_parent_before_rank_and_drains_depth(monkeypatch):
    world, bins = 2, 12
    config = TorchBeamConfig(
        beam_width=3, parents_per_ring=2, shards=1, bank_capacity=32,
        receive_capacity=4, dirty_trigger=8, clean_ready=32, threshold_period=100,
        final_chunk=1, score_bins=bins, score_scale=1, score_max_q=bins - 1,
    )
    moves = torch.tensor([[1, 0, 2], [0, 2, 1]], dtype=torch.int32)
    goal = torch.tensor([0, 1, 2], dtype=torch.uint8)
    frontiers = torch.tensor([
        [[2, 1, 0], [1, 0, 2], [0, 2, 1]],
        [[0, 2, 1], [2, 1, 0], [2, 1, 0]],
    ], dtype=torch.uint8)
    zobrist = torch.randint(-(1 << 31), 1 << 31, (3, 3, 4), dtype=torch.int32,
                            generator=torch.Generator().manual_seed(713))
    goal_hash = zobrist[0, 0] ^ zobrist[1, 1] ^ zobrist[2, 2]
    accepted_hits = (
        ([1, 0, 0, 0], [2, 0, 0, 1]),
        ([0, 0, 0, 0x010101],),
    )

    def run_rank(rank):
        search = TorchBeamSearch(config, TorchCollectives(rank, world, torch.device('cpu')),
                                 None, moves, goal, zobrist)
        keys = torch.ones((2, 2, 2), dtype=torch.int32)
        result = search.run_depth(frontiers[rank], 3, fixed_keys=keys)
        assert result.status == 'solved' and result.rings == 2
        assert result.solution.tolist() == [0, 0, 0x010101]
        lo, _, route = result.solution.tolist()
        torch.testing.assert_close(frontiers[route >> 16, lo, moves[route & 255]], goal)

        expected = [goal_hash.tolist() + hit for hit in accepted_hits[rank]]
        baseline = search.run_depth(frontiers[rank], 3, fixed_keys=keys, stop_on_goal=False)
        published, solved = search.run_collecting_depth(
            frontiers[rank], 3, fixed_keys=keys, solved_capacity=2)
        assert published.status == 'published' and published.rings == 2
        for field in ('frontier', 'count', 'history_parent', 'history_route', 'cutoff'):
            torch.testing.assert_close(getattr(published, field), getattr(baseline, field))
        assert solved.attempted.item() == len(expected) and not solved.overflow.item()
        assert solved.records.tolist() == expected + [[0] * 8] * (2 - len(expected))

        _, bounded = search.run_collecting_depth(
            frontiers[rank], 3, fixed_keys=keys, solved_capacity=1)
        assert bounded.attempted.item() == len(expected) and bounded.overflow.item() == (rank == 0)
        assert bounded.records.tolist() == expected[:1]

        # Rank 0 still has a valid hit in the second ring, but the peer's
        # invalid live key makes the entire ring ineligible for collection.
        peer_keys = keys.clone()
        if rank == 1:
            peer_keys[1, 0, 0] = bins
        failed, prior = search.run_collecting_depth(
            frontiers[rank], 3, fixed_keys=peer_keys, solved_capacity=2)
        assert failed.status == 'fatal' and failed.rings == 1
        assert failed.history_parent is None and failed.history_route is None
        torch.testing.assert_close(failed.frontier, frontiers[rank])
        assert prior.attempted.item() == 1 and not prior.overflow.item()
        assert prior.records.tolist() == expected[:1] + [[0] * 8]

        if rank == 0:
            keys[1, 0, 0] = bins
        rejected = search.run_depth(frontiers[rank], 3, fixed_keys=keys)
        assert rejected.status == 'fatal' and rejected.rings == 1
        assert rejected.solution is None and rejected.history_parent is None
        assert rejected.history_route is None
        torch.testing.assert_close(rejected.frontier, frontiers[rank])

    _LocalRanks(monkeypatch, world).run(run_rank)


def test_torch_search_replays_a_parent_published_on_another_rank(monkeypatch):
    world = 2
    moves = torch.tensor([[0, 2, 1], [1, 0, 2]], dtype=torch.int32)
    goal = torch.tensor([0, 1, 2], dtype=torch.uint8)
    initial = torch.tensor([1, 2, 0, 255], dtype=torch.uint8)
    zobrist = torch.randint(-(1 << 31), 1 << 31, (3, 3, 4), dtype=torch.int32,
                            generator=torch.Generator().manual_seed(441))
    config = TorchBeamConfig(
        beam_width=2, parents_per_ring=1, shards=1, bank_capacity=12,
        receive_capacity=2, dirty_trigger=8, clean_ready=12, threshold_period=16,
        final_chunk=1, score_bins=4, score_scale=1, score_max_q=3,
    )

    def run_rank(rank):
        scored = []

        def scorer(parents):
            scored.append(parents.tolist())
            return torch.tensor([[2., 1.]])

        search = TorchBeamSearch(config, TorchCollectives(rank, world, torch.device('cpu')),
                                 scorer, moves, goal, zobrist)
        start = initial if rank == 0 else None
        assert search.search(goal if rank == 0 else None, max_steps=0) == ('solved', (), ())
        assert search.search(start, max_steps=0) == ('depth_limit', None, ())
        with pytest.raises(ValueError, match='common nonnegative max_steps'):
            search.search(start, max_steps=rank)
        assert not scored
        assert search.search(start, max_steps=2) == ('solved', (0, 1), ((1, 1),))
        assert scored[-1] == ([[1, 0, 2, 0]] if rank == 1 else [[2, 1, 0, 0]])
        assert search.search(start, max_steps=1) == ('depth_limit', None, ((1, 1),))

    _LocalRanks(monkeypatch, world).run(run_rank)


def test_torch_depth_preflight_rejects_rank_input_mismatch_before_scoring(monkeypatch):
    world = 2
    config = TorchBeamConfig(
        beam_width=2, parents_per_ring=1, shards=1, bank_capacity=4,
        receive_capacity=1, dirty_trigger=4, clean_ready=4, threshold_period=4,
        final_chunk=1, score_bins=4, score_scale=1, score_max_q=3,
    )
    moves = torch.zeros((1, 1), dtype=torch.int32)
    goal = torch.zeros(1, dtype=torch.uint8)
    zobrist = torch.zeros((1, 3, 4), dtype=torch.int32)
    zobrist[0, 1:, 0] = torch.tensor([5, 9], dtype=torch.int32)
    keys = torch.ones((1, 1, 1), dtype=torch.int32)

    def run_rank(rank):
        scored = []

        def scorer(parents):
            scored.append(True)
            return torch.ones((parents.shape[0], 1), device=parents.device)

        comm = TorchCollectives(rank, world, torch.device('cpu'))
        search = TorchBeamSearch(config, comm, scorer, moves, goal, zobrist)
        frontier = torch.tensor([[rank + 1]], dtype=torch.uint8)
        for local, count, fixed_keys, stop in (
            (frontier, 1, keys if rank == 0 else None, True),
            (frontier, 1, None, rank == 0),
            (frontier.flatten() if rank == 0 else frontier, 1, None, True),
            (frontier.repeat(1, 2) if rank == 0 else frontier, 1, None, True),
            (frontier, (1 << 32) + 1 if rank == 0 else 1, None, True),
            (frontier, 1, keys[0] if rank == 0 else keys, True),
        ):
            result = search.run_depth(local, count, fixed_keys=fixed_keys, stop_on_goal=stop)
            assert result.status == 'fatal' and result.rings == 0
            assert result.frontier is local and result.count.item() == count
            assert result.history_parent is result.history_route is result.solution is None
        for geometry in ({'parents_per_ring': rank + 1}, {'final_chunk': rank + 1}):
            conflict = replace(config, **geometry)
            mismatched = TorchBeamSearch(conflict, comm, scorer, moves, goal, zobrist)
            result = mismatched.run_depth(frontier, 1)
            assert result.status == 'fatal' and result.rings == 0
        assert not scored
        published = search.run_depth(frontier, 1)
        assert published.status == 'published' and published.count.item() == 1
        assert published.rings == len(scored) == 1

    _LocalRanks(monkeypatch, world).run(run_rank)


@pytest.mark.parametrize('sparse', (False, True))
def test_torch_empty_peer_joins_final_threshold_with_nonzero_padding(monkeypatch, sparse):
    world = 2
    config = TorchBeamConfig(
        beam_width=1, parents_per_ring=2, shards=1, bank_capacity=8,
        receive_capacity=4, dirty_trigger=1, clean_ready=8, threshold_period=64,
        final_chunk=1, score_bins=12, score_scale=1, score_max_q=11, sparse_s2=sparse,
    )
    moves = torch.tensor([[0, 1, 2], [1, 0, 2]], dtype=torch.int32)
    goal = torch.tensor([1, 0, 2], dtype=torch.uint8)
    zobrist = torch.zeros((3, 3, 4), dtype=torch.int32)
    # Keys 5 and 7 both hash to owner zero, so rank one has no S4 job.
    zobrist[0, :2, 0] = torch.tensor([5, 7], dtype=torch.int32)
    frontier = torch.tensor([[0, 1, 2], [255, 255, 255]], dtype=torch.uint8)

    def run_rank(rank):
        def scorer(parents):
            assert parents.tolist() == ([[0, 1, 2], [0, 0, 0]] if rank == 0 else [[0, 0, 0]] * 2)
            return torch.tensor([[7., 1.], [float('nan'), float('nan')]])

        engine = TorchBeamSearch(config, TorchCollectives(rank, world, torch.device('cpu')),
                                 scorer, moves, goal, zobrist)
        periodic = engine._periodic
        commits = []

        def observe(state):
            commits.append(int(state.clean.sum()))
            return periodic(state)

        engine._periodic = observe
        local = frontier if rank == 0 else torch.full_like(frontier, 255)
        result = engine.run_depth(local, int(rank == 0), stop_on_goal=False)
        assert result.status == 'published' and result.pressure_requests == 0
        assert commits == [2 if rank == 0 else 0]
        assert result.count.item() == int(rank == 0) and result.cutoff.item() == 1
        if rank == 0:
            torch.testing.assert_close(result.frontier[0], goal)
            assert result.history_parent[0].item() == 0 and result.history_route[0].item() == 1

    _LocalRanks(monkeypatch, world).run(run_rank)
