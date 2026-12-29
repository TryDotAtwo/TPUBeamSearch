import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tpu_beam_search import (
    BeamSearchResult, ReplayedSolution, plan_permutation_search_geometry, prepare_permutation_search,
)


def _check_admission(plan, moves):
    assert plan.frontier_capacity % 128 == 0
    assert plan.frontier_capacity * plan.rank_count >= plan.beam_width
    assert plan.max_live_candidates == plan.parents_per_slot * moves
    assert plan.candidate_capacity == max(128, 1 << (plan.max_live_candidates - 1).bit_length())
    assert plan.max_live_candidates <= plan.candidate_capacity <= 16384
    assert plan.receive_capacity == (plan.rank_count - 1) * plan.max_live_candidates
    assert plan.resident_reserve == -(-plan.frontier_capacity // plan.shard_count)
    assert plan.resident_reserve + plan.max_live_candidates + plan.receive_capacity <= plan.bank_capacity
    assert 2 * plan.rank_count * plan.shard_count * plan.bank_capacity < 1 << 31
    if plan.device_memory_budget_bytes is not None:
        assert plan.estimated_device_peak_bytes_per_rank <= plan.device_memory_budget_bytes


def test_cube555_geometry_adapts_ring_to_rank_count_and_resident_reserve():
    # Retain historic manual shapes. They are examples of legal layouts,
    # not an oracle for automatic selection on a different target.
    for ranks, beam, parents in ((4, 1 << 20, 448), (8, 1 << 23, 192),
                                 (8, (1 << 23) + 1, 192), (8, 1 << 24, 128)):
        plan = plan_permutation_search_geometry(
            rank_count=ranks, beam_width=beam, move_count=30, state_width=160,
            shard_count=64, parents_per_slot=parents, rings_per_consume=16,
            final_chunk_width=4096)
        _check_admission(plan, 30)
        assert (plan.parents_per_slot, plan.rings_per_consume, plan.final_chunk_width) == (parents, 16, 4096)
        assert plan.bank_capacity == 65536
    # Three moves align to 128 parents. A 257-parent input needs a third
    # ring at P128. Two rings fit in one window when P256 is pinned.
    for p, windows in ((128, 3), (256, 2)):
        small = plan_permutation_search_geometry(
            rank_count=3, beam_width=771, move_count=3, state_width=32, parents_per_slot=p)
        _check_admission(small, 3)
        assert small.rings_per_consume == windows
        assert small.final_chunk_width == 128


def test_paged_geometry_trades_a_directory_tile_for_reserve_within_budget():
    options = dict(rank_count=8, move_count=30, state_width=160, reuse_frontier=True)

    def plan(beam=1 << 20, **kwargs):
        return plan_permutation_search_geometry(beam_width=beam, **options, **kwargs)

    with pytest.raises(ValueError, match="rings_per_consume"):
        plan(rings_per_consume=32)
    wide = plan(shard_count=16, parents_per_slot=512)
    narrow = plan(shard_count=32, parents_per_slot=256)
    assert wide.bank_capacity == 131072 and narrow.bank_capacity == 65536
    for item in (wide, narrow):
        _check_admission(item, 30)
        assert item.bank_capacity == item.resident_reserve + item.max_live_candidates + item.receive_capacity
    assert wide.frontier_capacity == 16 * wide.rings_per_consume * wide.parents_per_slot
    assert wide.known_device_bytes_per_rank <= narrow.known_device_bytes_per_rank
    assert plan(shard_count=16, parents_per_slot=448).receive_capacity == 94080
    # A pin equal to a resolved size cannot switch the shard ranking.
    for k in (wide.beam_width - wide.rings_per_consume * wide.parents_per_slot * 8,
              wide.beam_width - 1, wide.beam_width, wide.beam_width + 1, 1_000_000):
        automatic = plan(k)
        _check_admission(automatic, 30)
        assert automatic == plan(k, final_chunk_width=automatic.final_chunk_width,
                                 rings_per_consume=automatic.rings_per_consume)
    smaller = plan(1_000_000, shard_count=31, parents_per_slot=256)
    budget = smaller.estimated_device_peak_bytes_per_rank
    assert plan(1_000_000, hbm_budget_bytes=budget).estimated_device_peak_bytes_per_rank <= budget
    # S=16 needs both banks and the carrier independently of W. Shrinking
    # W cannot rescue a layout whose final routing alone exceeds the cap.
    with pytest.raises(ValueError, match="final_route"):
        plan(1_000_000, hbm_budget_bytes=budget, parents_per_slot=512, shard_count=16)
    rows = (125_000 + 127) // 128 * 128
    budget = rows * 100 + rows // 128 * 4 + 2 * 16 * 131072 * 32 + (1 << 20) * 44
    fixed = dict(hbm_budget_bytes=budget, parents_per_slot=512, shard_count=16)
    resized = plan(1_000_000, **fixed)
    _check_admission(resized, 30)
    assert resized.estimated_device_peak_bytes_per_rank <= budget
    assert resized.rings_per_consume < wide.rings_per_consume
    with pytest.raises(ValueError, match="cannot fit"):
        plan(1_000_000, rings_per_consume=wide.rings_per_consume, **fixed)

    # A three-peer transfer with 16,384 rows per peer needs 49,152 wire
    # rows and 65,536 compacted rows. Reduce only C if the wave will not fit.
    odd = dict(rank_count=3, beam_width=3 * 3 * 16384, move_count=2, state_width=160,
               parents_per_slot=64, shard_count=1, reuse_frontier=True)
    full = plan_permutation_search_geometry(**odd)
    phases = dict(full.device_memory_phases)
    assert full.final_chunk_width == 16384
    assert phases['final_balance'] - phases['final_stage'] == 128 * (49152 + 65536)
    assert full.deferred_response_rows == 0
    limit = phases['final_balance'] - 1
    reduced = plan_permutation_search_geometry(**odd, hbm_budget_bytes=limit)
    assert reduced.final_chunk_width == 8192
    assert reduced.beam_width == full.beam_width and reduced.bank_capacity == full.bank_capacity
    with pytest.raises(ValueError, match='final_balance'):
        plan_permutation_search_geometry(**odd, hbm_budget_bytes=limit, final_chunk_width=16384)
    estimate = plan_permutation_search_geometry(
        **(odd | dict(beam_width='max')), hbm_budget_bytes=limit)
    assert estimate.beam_width >= full.beam_width
    assert estimate.estimated_device_peak_bytes_per_rank <= limit


def test_structural_parent_breakpoints_preserve_exhaustive_choice(monkeypatch):
    from tpu_beam_search import beam_search_geometry as geometry
    from tpu_beam_search.beam_graph_structure import analyse_permutations

    # The two moves x -> 2x + bit act on each of three odd, coprime
    # cycles. The offset of a length-10 word is its binary value modulo
    # each size. 9*11*13 > 2**10, so all 1024 words are distinct before
    # the first cut at depth 10. Depth 11 consumes a full input.
    cycles = (9, 11, 13)
    moves = np.concatenate([
        sum(cycles[:i]) + (2 * np.arange(n) + np.arange(2)[:, None]) % n
        for i, n in enumerate(cycles)], axis=1).astype(np.int32)
    goal = np.arange(sum(cycles), dtype=np.uint8)
    structure = analyse_permutations(moves, goal, state_width=48)
    args = dict(rank_count=1, beam_width=768, move_count=len(moves), state_width=48,
                score_bins=len(goal) + 1, forward_depth=11, structure=structure)
    # At P=562 and 563, bank=pitch=2048 and two rings are needed.
    # Ready reserve rises from 1405 to 1408, so clean+dirty drops from
    # 1027 to 1024. The budget allows only one ring per window here.
    single = plan_permutation_search_geometry(**args, parents_per_slot=563, shard_count=1,
                                              rings_per_consume=1)
    # Include both physical hash shapes throughout the pruning proof.
    # Bind the smaller executable at the actual limiting phase. Dense
    # S2 groups two moves in a 128-column tile, packing four indices in
    # each u32. That operand is dead before the selection pass.
    dense_bytes = 4 * 48 * (int(goal.max()) + 1) * 4
    args["_hash_tables"] = ((False, dense_bytes), (True, structure.delta_bytes))
    sources = 4 * (48 // 4) * 128
    dense_peak = dense_bytes + max(
        size + (sources if phase == "candidate_windows" else 0)
        for phase, size in single.device_memory_phases)
    delta_peak = structure.delta_bytes + single.estimated_device_peak_bytes_per_rank
    args["hbm_budget_bytes"] = min(dense_peak, delta_peak)
    pinned = dict(args, parents_per_slot=563, shard_count=1, rings_per_consume=1)
    assert plan_permutation_search_geometry(**pinned).estimated_device_peak_bytes_per_rank == min(
        dense_peak, delta_peak)
    with pytest.raises(ValueError, match="cannot fit"):
        plan_permutation_search_geometry(**dict(pinned, hbm_budget_bytes=args["hbm_budget_bytes"] - 1))
    evaluated = []
    work = geometry._layout_work

    def record(**kwargs):
        result = work(**kwargs)
        evaluated.append((kwargs["shards"], kwargs["parents"], kwargs["window"], result.s4_span))
        return result

    monkeypatch.setattr(geometry, "_layout_work", record)
    reduced = plan_permutation_search_geometry(**args)
    assert (1, 563, 1, 1024) in evaluated
    calls = len(evaluated)
    evaluated.clear()
    # Restore the previous descending loop. All admission checks, the
    # early break and tie resolution are shared by the two real calls.
    monkeypatch.setattr(geometry, "_structural_parent_counts",
                        lambda *, maximum, **kw: range(maximum, 0, -1))
    exhaustive = plan_permutation_search_geometry(**args)
    assert (1, 562, 1, 2048) in evaluated
    assert reduced == exhaustive
    assert calls < len(evaluated)


def test_structural_work_counts_every_shard_and_exact_key_word_limit(monkeypatch):
    monkeypatch.delenv("TPUBS_EXPERIMENTAL_S3_RANK11", raising=False)
    from tpu_beam_search.beam_stream3_capacity import uses_extent_table, uses_shard_directory

    def plan(ranks, shards, parents, bins, **options):
        return plan_permutation_search_geometry(
            rank_count=ranks, beam_width=1 << 20, move_count=30, state_width=160,
            shard_count=shards, parents_per_slot=parents, score_bins=bins, reuse_frontier=True, **options)

    limit = 0xffffffff // (30 * 512)
    wide = plan(4, 16, 512, limit)
    # 6 bits for 64 destinations, one spill bit for the 19-bit score and 14-bit lane.
    assert (wide.work.sort_planes, wide.work.sort_prefix_bits, wide.work.sort_retry_planes) == (3, 57, 7)
    assert plan(4, 16, 512, limit + 1).work.sort_planes == 3
    # Explicit payloads can use a joint key only below the sentinel.
    assert plan(4, 16, 512, limit, rings_per_consume=1).work.sort_planes == 6
    assert plan(4, 16, 512, limit + 1, rings_per_consume=1).work.sort_planes == 8
    small = plan(4, 64, 128, limit)
    assert small.work.sort_slots == wide.work.sort_slots == 8388608
    assert small.work.admission_words == 2048 * 64 * 8 * 128
    assert wide.work.admission_words == 512 * 16 * 8 * 128
    assert small.work.extent_words == 2048 * 64 * 4 * 4
    assert uses_shard_directory(64, 8) and uses_shard_directory(65, 8)
    assert uses_extent_table(64, 8) and not uses_extent_table(65, 8)
    direct, sequential = plan(8, 64, 128, limit), plan(8, 65, 128, limit)
    assert direct.work.partition_slots == 0 and direct.work.extent_words > 0
    assert sequential.work.partition_slots == sequential.work.extent_words == 0
    assert sequential.work.scatter_plan_words == 1024 * 8 * (65 * 4 + 1) * 128


def test_search_automatically_prices_only_matching_ready_requests(monkeypatch):
    from tpu_beam_search import beam_permutation_search as api
    from tpu_beam_search import beam_search_observations as observations
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth
    from tpu_beam_search.beam_history import RankHistoryStore, HistoryEntry

    # Keep both ordinary public calls and real history/replay. Supply
    # deterministic time at the two expensive execution boundaries.
    now = [0.]
    cost = [1., 7.]
    change_link = [False]
    built = []
    monkeypatch.setattr(observations, 'perf_counter', lambda: now[0])
    def prepare_calls(mesh, **options):
        built.append(options['final_chunk_width'])
        now[0] += cost[0]
        return object()

    class Driver:
        frontier_codec = k1_neighborhood = None
        def _search_from_root(self, start, **kw):
            history = RankHistoryStore(world_size=1)
            for depth in range(2):
                rows = [(0, HistoryEntry(0, int(change_link[0] and depth == 0))),
                        (1, HistoryEntry(depth, 1))]
                history.append_rank_layer(0, rows, target_count=2)
            now[0] += cost[1]
            return BeamSearchResult(PublishedBeamDepth(2, (), (2,), history), None,
                                    'depth_limit', 2, api.SolvedExtraction((), (0,), (False,)))

    monkeypatch.setattr(api, 'make_sharded_search_calls', prepare_calls)
    monkeypatch.setattr(api, 'prepare_sharded_search_session', lambda *a, **kw: Driver())
    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    score = lambda states, weights: jnp.zeros((states.shape[0], 2))
    def prepare(**options):
        return prepare_permutation_search(
            [[1, 0, 2], [0, 2, 1]], [0, 1, 2], score, (), mesh=mesh, beam_width=2,
            max_steps=2, score_scale=1, score_max_q=2, **options)

    root = [2, 1, 0]
    control = prepare()
    base = control.geometry.final_chunk_width
    reference, _ = control.search(root)
    # An ordered digest alone cannot detect a stale final row.
    from dataclasses import replace
    valid = np.array([root, root], np.uint8)  # each parent takes its own inverse
    publication = replace(reference.published, frontiers=(valid,))
    assert control.verify_frontier(root, publication)['checked_links'] == 4
    with pytest.raises(ValueError, match='row 0'):
        control.verify_frontier(root, replace(publication, frontiers=(valid[:, ::-1],)))
    assert prepare().geometry.final_chunk_width == base
    cost[:] = [9., 1.]
    expensive, _ = prepare(final_chunk_width=2 * base).search(root)
    assert prepare().geometry.final_chunk_width == base  # faster search, higher total
    cost[:] = [1., 1.]
    change_link[0] = True
    incorrect, _ = prepare(final_chunk_width=4 * base).search(root)
    assert prepare().geometry.final_chunk_width == base  # same counts, wrong earlier link
    change_link[0] = False
    different, _ = prepare(final_chunk_width=8 * base).search([1, 0, 2])
    assert prepare().geometry.final_chunk_width == base
    cheaper, _ = prepare(final_chunk_width=16 * base).search(root)
    assert prepare().geometry.final_chunk_width == built[-1] == 16 * base
    assert prepare(final_chunk_width=base).geometry.final_chunk_width == base
    # A previous repeat of the same option used more HBM. A tighter
    # allowance cannot keep just the fast repeat. Use the actual model
    # estimates as the boundary so the trial itself fits exactly.
    trial = observations._live[cheaper.published.history]
    budget = max(control.geometry.estimated_device_peak_bytes_per_rank,
                 trial.geometry.estimated_device_peak_bytes_per_rank)
    observations._live[cheaper.published.history] = replace(trial, peaks=(budget,))
    constrained = replace(control.geometry, device_memory_budget_bytes=budget)
    def pick():
        return observations.choose_observed(constrained, control.geometry_timing_target,
                                             2, None, (None,) * 5).final_chunk_width
    assert pick() == 16 * base
    repeat, _ = prepare(final_chunk_width=16 * base).search(root)
    observations._live[repeat.published.history] = replace(trial, peaks=(budget + 1,))
    assert pick() == base
    del repeat
    # Only callers own the actual data. No retained history means no live pair.
    del cheaper
    assert prepare().geometry.final_chunk_width == base


def test_ordinary_delivery_updates_only_the_same_verified_plan(tmp_path):
    from dataclasses import replace
    from tpu_beam_search.beam_delivery_evidence import DeliveryEvidence

    plan = plan_permutation_search_geometry(
        rank_count=1, beam_width=512, move_count=2, state_width=16)
    tasks = [("query", [0, 1])]
    devices = [dict(allocator=dict(peak_bytes_in_use=1))]
    result = dict(status="depth_limit", history_mode="ram", counts=[512],
                  depth=3, paths=[], replayed=0, attempted_by_rank=[0])

    def choose():
        return DeliveryEvidence(tmp_path, "host", tasks=tasks).select(plan, 3, pinned=False)

    def record(geometry, seconds, *, audit=False, **changes):
        cache = DeliveryEvidence(tmp_path, "host", tasks=tasks)
        cache.select(geometry, 3, pinned=True)
        row = dict(result, **changes)
        if audit:
            row["verification"] = dict(layers=["a", "b", "c"])
        return cache.observe(geometry, tasks, [row], seconds, devices,
                             dict(cache_hits=int(not audit), compile_requests_use_cache=1))

    trial = replace(plan, final_chunk_width=plan.final_chunk_width // 2)
    assert not record(trial, 3.)  # cannot self-authorize
    assert record(plan, 10., audit=True)
    assert record(trial, 5., audit=True)
    assert choose() == trial.final_chunk_width
    assert record(plan, 1.)
    assert record(trial, 3.)  # warm pair contradicts the cold lead
    assert choose() == plan.final_chunk_width
    assert not record(trial, 1., attempted_by_rank=[1])
    assert not record(trial, 1., paths=[[0]])  # missing replay


def test_verified_delivery_cost_survives_process_and_requires_equal_evidence(tmp_path):
    from dataclasses import replace
    from tpu_beam_search.beam_delivery_evidence import DeliveryEvidence

    plan = plan_permutation_search_geometry(
        rank_count=1, beam_width=512, move_count=2, state_width=16)
    base = plan.final_chunk_width
    assert base >= 256
    def add(width, start, seconds, *, links="ordered", hits=0, peak=123, target="host", check=None):
        cache = DeliveryEvidence(tmp_path, target, verify_frontier=check is not None)
        chosen = replace(plan, final_chunk_width=width)
        assert cache.select(chosen, 3, pinned=True) == width
        saved = dict(status="depth_limit", history_mode="ram", counts=[plan.beam_width], paths=[],
                     verification={"layers": [links]})
        devices = [{"allocator": {"peak_bytes_in_use": peak}}] * plan.rank_count
        if check is not None:
            saved["verification"]["seconds"] = check
        return cache.observe(chosen, [("problem", start)], [saved], seconds,
                             devices, dict(cache_hits=hits, compile_requests_use_cache=1),
                             verification_events={}, verification_devices=devices)

    assert add(base, [2, 1], 10.)
    assert add(base // 2, [2, 1], 4.)
    assert add(base // 2, [2, 1], 6.)  # a repeat is not a distinct input
    assert add(base // 4, [2, 1], 1., links="wrong")
    assert add(base, [1, 2], 1.)
    def pick(geometry=plan, target="host", *, start=None, verify=False):
        tasks = None if start is None else [("problem", start)]
        cache = DeliveryEvidence(tmp_path, target, tasks=tasks, verify_frontier=verify)
        width = cache.select(geometry, 3, pinned=False)
        return width, cache.decision

    assert pick()[0] == base  # missing a case
    # A new, one-sided request does not erase a complete pair on a known
    # start. The new request itself still has no applicable comparison.
    assert pick(start=[2, 1])[0] == base // 2
    assert pick(start=[1, 2])[0] == base
    assert pick(start=[0, 1])[0] == base
    # The same physical score tile can cover a different CSR interval.
    compact = replace(plan, logical_parents_per_slot=plan.parents_per_slot + 1)
    assert pick(compact, start=[2, 1])[0] == base
    assert add(base // 2, [1, 2], 2.)
    assert add(base // 4, [1, 2], .5)
    width, report = pick()
    assert width == base // 2
    assert report["estimates"]["no_hits"]["samples"] == 2
    assert pick(start=[0, 1])[0] == base // 2  # unseen, complete general comparison
    # On this input half loses. Quarter appears to win, but its other
    # verified start has a different ordered history and must veto it.
    assert pick(start=[1, 2])[0] == base
    assert pick(replace(plan, device_memory_budget_bytes=122), start=[2, 1])[0] == base

    # The same checked executions support different requested results.
    for width, seconds, check in ((base, 10., 1.), (base // 2, 9., 5.), (base // 4, 9.5, .25)):
        assert add(width, [2, 1], seconds, check=check, target="with-replay")
    assert pick(target="with-replay", start=[2, 1])[0] == base // 2
    checked, info = pick(target="with-replay", start=[2, 1], verify=True)
    assert checked == base // 4
    assert info["estimates"]["unknown_cache_pairing"]["expected_gain_seconds"] == 1.25
    # A failed request only censors observations on the same ordered starts.
    constrained = replace(plan, device_memory_budget_bytes=123)
    failed = DeliveryEvidence(tmp_path, "with-replay")
    trial = replace(constrained, final_chunk_width=checked)
    failed.select(trial, 3, pinned=True)
    failed.device_oom(trial, [("other", [1, 2])])
    assert pick(constrained, "with-replay", start=[2, 1], verify=True)[0] == checked
    failed.device_oom(trial, [("problem", [2, 1])])
    assert pick(constrained, "with-replay", start=[2, 1], verify=True)[0] == base
    # A previous control is still the oracle after free HBM shrinks.
    # The alternative at the limit is slower but valid. A faster result
    # with the wrong links or a larger peak may not rescue the search.
    budget = constrained.device_memory_budget_bytes
    target = "reduced-headroom"
    assert add(base, [2, 1], 1., target=target, peak=budget + 1)
    assert add(base // 2, [2, 1], 2., target=target, peak=budget)
    assert add(base // 4, [2, 1], .5, target=target, peak=budget, links="wrong")
    assert add(base * 2, [2, 1], .5, target=target, peak=budget + 1)
    assert pick(constrained, target, start=[2, 1])[0] == base
    failed = DeliveryEvidence(tmp_path, target)
    failed.select(constrained, 3, pinned=True)
    failed.device_oom(constrained, [("problem", [2, 1])])
    retry, info = pick(constrained, target, start=[2, 1])
    assert retry == base // 2 and info["method"] == "paired_hbm_recovery"

    # Same program, horizon and monitoring. Short measurements must
    # not inherit savings earned by finishing all three layers.
    from tpu_beam_search.beam_delivery_evidence import delivery_target
    normal = delivery_target("host", timed=True, tasks=1)
    sample = delivery_target("host", timed=True, tasks=1, measure_full_layer=True)
    assert add(base, [2, 1], 10., target=normal)
    assert add(base // 2, [2, 1], 4., target=normal)
    assert pick(target=normal)[0] == base // 2
    assert pick(target=sample)[0] == base

    def add_sample(target, width, seconds, **overrides):
        measured = DeliveryEvidence(tmp_path, target)
        chosen = replace(plan, final_chunk_width=width)
        measured.select(chosen, 11, pinned=True)
        last = dict(status="published", depth=10, counts=[512], input_counts=[512],
                    seconds=1., traced=False, events={})
        last.update(overrides)
        saved = dict(status="sample_limit", history_mode="ram", depth=10, counts=[512], paths=[],
                     layers=[last], verification=dict(final_rows=512, layers=list(range(10))))
        return measured.observe(chosen, [("problem", [2, 1])], [saved], seconds,
                                [{"allocator": {"peak_bytes_in_use": 123}}], {})

    assert not add_sample(normal, base, 9.)
    assert not add_sample(sample, base, 9., events={"backend_events": 1})
    assert add_sample(sample, base, 9.)
    assert add_sample(sample, base // 4, 3.)
    assert DeliveryEvidence(tmp_path, sample).select(plan, 11, pinned=False) == base // 4
    assert DeliveryEvidence(tmp_path, normal).select(plan, 11, pinned=False) == base
    assert report["estimates"]["no_hits"]["expected_gain_seconds"] == 2.
    assert pick(target="other")[0] == base
    assert pick(replace(plan, device_memory_budget_bytes=122))[0] == base
    assert add(base, [2, 1], 3., hits=1)
    assert pick(start=[2, 1])[0] == base  # unmatched cache regime
    assert add(base // 2, [2, 1], 4., hits=1)
    assert pick()[0] == base  # cannot transfer the win across a cache regime

    # Matched cold and matched warm comparisons both favor the challenger.
    # When only the control is a hit it wins by 97 seconds.
    for width, cold, warm in ((base, 100., 2.), (base // 2, 99., 1.)):
        assert add(width, [2, 1], cold, target="seeded")
        assert add(width, [2, 1], warm, hits=1, target="seeded")
    assert pick(target="seeded")[0] == base
    # Divergent histories cannot count as evidence even when the same
    # mismatch occurs in both methods on a cache hit.
    for width, cold, warm in ((base, 100., 90.), (base // 2, 10., 9.)):
        assert add(width, [2, 1], cold, target="drift")
        assert add(width, [2, 1], warm, hits=1, target="drift", links="other")
    assert pick(target="drift")[0] == base

    # The previously hard-coded staging ceiling was 32K rows. All legal
    # transfer widths compete even when a balanced layer exceeds it.
    plan = plan_permutation_search_geometry(
        rank_count=8, beam_width=(1 << 20) + 1, move_count=30, state_width=160,
        reuse_frontier=True)
    base = plan.final_chunk_width
    assert base == 16384  # ceil(K/R²) capped at the variable DMA maximum
    # The structural arm can use all of its peak for the wire. A smaller
    # measured arm has room for staging even above both former limits.
    staged = plan_permutation_search_geometry(
        rank_count=plan.rank_count, beam_width=plan.beam_width, move_count=30, state_width=160,
        reuse_frontier=True, shard_count=plan.shard_count, parents_per_slot=plan.parents_per_slot,
        final_chunk_width=8192)
    assert staged.deferred_response_rows > 0
    assert dict(staged.device_memory_phases)['final_deferred'] <= staged.estimated_device_peak_bytes_per_rank
    assert add(base, [2, 1], 10.)
    assert add(8192, [2, 1], 4.)
    assert pick(plan)[0] == 8192
    assert pick(replace(plan, device_memory_budget_bytes=122))[0] == base


def test_measured_peer_wave_reaches_worker_without_combining_unmeasured_choices(tmp_path, monkeypatch):
    from tpu_beam_search import beam_permutation_search as api
    from tpu_beam_search.beam_delivery_evidence import DeliveryEvidence

    devices = jax.devices("cpu")
    if len(devices) < 8:
        pytest.skip("eight logical devices required for host planning")
    mesh = jax.sharding.Mesh(np.asarray(devices[:8]), ("core",))
    built = []
    def build(mesh, **kw):
        built.append((kw["final_chunk_width"], kw["s3_peer_batch_size"]))
        return object()

    monkeypatch.setattr(api, "make_sharded_search_calls", build)
    monkeypatch.setattr(api, "prepare_sharded_search_session", lambda *args, **kw: object())
    def run(*, chunk=None, peer=None, seconds=None, signature="same", fail=None,
            budget=1 << 30):
        db = DeliveryEvidence(tmp_path, "same-installed-program-and-mesh")
        app = prepare_permutation_search(
            [[1, 0, 2], [0, 2, 1]], [0, 1, 2], lambda x, _: x[:, :2], (),
            mesh=mesh, beam_width=2049, max_steps=3, final_chunk_width=chunk,
            s3_peer_batch_size=peer, _delivery_evidence=db, hbm_budget_bytes=budget)
        plan = app.geometry
        assert built[-1] == (plan.final_chunk_width, plan.s3_peer_batch_size)
        if fail:
            from tpu_beam_search.beam_delivery_evidence import FullInputEvidence
            def oom():
                db.device_oom(plan, [("problem", [2, 1, 0])])
            with pytest.raises(type(fail)):
                with FullInputEvidence(tmp_path, "program").track(
                        plan, history_mode="ram", reader="words", on_device_oom=oom) as attempt:
                    attempt.update(stage="search")
                    raise fail
        if seconds is not None:
            result = dict(status="depth_limit", history_mode="ram", counts=[1] * 8,
                          paths=[], verification={"layers": [signature]})
            assert db.observe(plan, [("problem", [2, 1, 0])], [result], seconds,
                              [{"allocator": {"peak_bytes_in_use": 200}}] * 8, {})
        return built[-1]

    # CPU coordinates are unavailable. The structural arm uses its
    # implicit serial schedule. Only measured pairs can replace it.
    base, _ = run(seconds=10.)
    run(chunk=2 * base, seconds=6.)
    run(peer=2, seconds=4.)
    run(peer=3, seconds=1., signature="other")
    assert run() == (base, 2)
    assert run(peer=1) == (base, 1)
    assert run(chunk=2 * base) == (2 * base, None)
    from jax.errors import JaxRuntimeError
    message = "RESOURCE_EXHAUSTED: out of memory allocating HBM"
    run(fail=MemoryError(message))
    assert run() == (base, 2)  # host issue, even with identical text
    run(fail=JaxRuntimeError(message))
    assert run() == (2 * base, None)
    assert run(budget=(1 << 30) + 1) == (base, 2)
    run(peer=2, seconds=4.)  # a verified retry resolves the device failure
    assert run() == (base, 2)
    run(peer=2, fail=JaxRuntimeError(message))
    run(chunk=2 * base, fail=JaxRuntimeError(message))
    assert run() == (base, None)  # faster divergent links remain ineligible
    run(chunk=base, fail=JaxRuntimeError(message))
    run(chunk=2 * base, seconds=18.)  # now slower than the failed control
    assert run() == (2 * base, None)
    with pytest.raises(ValueError, match="peer"):
        run(peer=8)


@pytest.mark.parametrize("integer_hamming", [True, False])
def test_verified_delivery_rebuilds_only_compatible_layouts(tmp_path, monkeypatch, integer_hamming):
    from tpu_beam_search import beam_permutation_search as api
    from tpu_beam_search.beam_delivery_evidence import DeliveryEvidence

    mesh = jax.sharding.Mesh(np.asarray(jax.devices("cpu")[:1]), ("core",))
    monkeypatch.setattr(api, "make_sharded_search_calls", lambda *a, **kw: kw)
    monkeypatch.setattr(api, "prepare_sharded_search_session", lambda calls, **kw: dict(kw, calls=calls))
    scorer = () if integer_hamming else (lambda x, _: x[:, :2].astype(jnp.float32), ())
    tasks = [("problem", [2, 1, 0])]
    peaks = []

    def prepare(*, cost=None, links="ordered", parents=8, window=1, mode=None, **pins):
        cache = DeliveryEvidence(tmp_path, "same-graph-model-and-mesh")
        app = prepare_permutation_search(
            [[1, 0, 2], [0, 2, 1]], [0, 1, 2], *scorer, mesh=mesh, beam_width=2,
            max_steps=3, parents_per_slot=parents, shard_count=1, rings_per_consume=window,
            solution_mode=mode, interpret=True, _delivery_evidence=cache, **pins)
        plan = app.geometry
        if cost is not None:
            # Supply host-only timing fixtures at the installed cache boundary.
            row = dict(status="depth_limit", history_mode="ram", counts=[2],
                       paths=[], verification={"layers": [links]})
            peaks.append(plan.estimated_device_peak_bytes_per_rank)
            assert cache.observe(plan, tasks, [row], cost,
                                 [{"allocator": {"peak_bytes_in_use": peaks[-1]}}], {})
        return app, cache

    # Two logical rings and a measured larger physical window. Even a
    # matching path cannot authorize changing a callback's input shape.
    control, _ = prepare(cost=9., parents=1, window=None, mode="first")
    assert control.geometry.rings_per_consume == 2
    prepare(cost=2., parents=1, window=3, mode="first")
    windowed, db = prepare(parents=1, window=None, mode="first")
    expected = 3 if integer_hamming else 2
    assert windowed._session["calls"]["rings_per_consume"] == expected
    assert windowed.geometry.rings_per_consume == expected
    if integer_hamming:
        limit = max(peaks)
        windowed, db = prepare(parents=1, window=None, mode="first", hbm_budget_bytes=limit)
        assert windowed.geometry.rings_per_consume == 3
        db.device_oom(windowed.geometry, tasks)
        retry, _ = prepare(parents=1, window=None, mode="first", hbm_budget_bytes=limit)
        assert retry.geometry.rings_per_consume == 2

    control, _ = prepare(cost=10.)
    assert control.geometry.frontier_arena_count == 2
    delta = control.sparse_s2
    fixed = dict(reuse_frontier=True, final_chunk_width=control.geometry.final_chunk_width)
    prepare(**fixed, sparse_s2=delta, packed_frontier_moves=False, cost=6.)
    prepare(**fixed, sparse_s2=delta, packed_frontier_moves=True, cost=1., links="different")
    prepare(**fixed, sparse_s2=not delta, packed_frontier_moves=True, cost=4.)

    budget = max(peaks)
    active, cache = prepare(hbm_budget_bytes=budget)
    if not integer_hamming:
        # An equal logical slice does not authorize a different padded input
        # to a model even when the sampled histories happened to match.
        assert active.geometry.frontier_arena_count == 2
        assert active._session["generators"].shape[-1] == 16
        return
    assert active.geometry.frontier_arena_count == 1
    assert active._session["generators"].shape[-1] == 160
    assert active._session["calls"]["packed_move_plan"] is not None
    assert active._session["sparse_s2"] != delta
    assert prepare(reuse_frontier=False)[0].geometry.frontier_arena_count == 2
    assert prepare(sparse_s2=delta)[0]._session["calls"]["packed_move_plan"] is None

    # The failure belongs to the selected tables, not the structural control.
    cache.device_oom(active.geometry, tasks)
    retry, _ = prepare(hbm_budget_bytes=budget)
    assert retry.geometry.frontier_arena_count == 1
    assert retry._session["sparse_s2"] == delta
    assert retry._session["calls"]["packed_move_plan"] is None


def test_live_capacity_evidence_distinguishes_fill_replay_and_machine(tmp_path):
    from dataclasses import replace
    from tpu_beam_search.beam_delivery_evidence import FullInputEvidence, project_remaining, ready_transition

    plan = plan_permutation_search_geometry(
        rank_count=1, beam_width=512, move_count=2, state_width=16)
    devices = [dict(allocator=dict(peak_bytes_in_use=123))]
    evidence = FullInputEvidence(tmp_path, 'program')
    row = dict(status='depth_limit', history_mode='ram', reader='words', full_transition=False)
    assert not evidence.observe(plan, [row], devices)  # first fill only
    row.update(full_transition=True, verification={'final_rows': 512})
    step = dict(status='published', input_counts=[512], counts=[512],
                seconds=2.0, traced=False, events={})
    row['layers'] = [dict(step, seconds=100., events={'backend_events': 1}),
                     step, dict(step, traced=True, seconds=50.)]
    assert evidence.observe(plan, [row], devices)
    assert evidence.observe(plan, [dict(row, layers=[])], [dict(allocator=dict(peak_bytes_in_use=17))])
    assert [ready_transition(layer, 512) for layer in row['layers']] == [False, True, False]
    assert not ready_transition(dict(step, input_counts=[511]), 512)
    sampled = dict(row, depth=3, status="sample_limit", layers=[dict(step, depth=3)])
    forecast = project_remaining(sampled, beam=512, horizon=8, elapsed=103., budget=112.)
    assert forecast["total_seconds"] == 113. and forecast["margin_seconds"] == -1.
    assert forecast["remaining_seconds_per_depth"] == 1.8
    assert project_remaining(dict(sampled, status="stop"), beam=512, horizon=8,
                             elapsed=103.)["status"] == "early_terminal"
    assert project_remaining(dict(row, depth=3), beam=512, horizon=8,
                             elapsed=103.)["status"] == "no_ready_transition"
    # A capacity lookup reuses the elapsed prefix once. The larger
    # width had a faster cached run and a slower cold one. Neither the
    # shorter prefix nor the faster steady state can be cherry-picked.
    from types import SimpleNamespace
    key = dict(horizon=8, starts="same ordered roots")
    priced = FullInputEvidence(tmp_path / "priced", 'program', forecast_request=key)
    prior = dict(sampled, forecast=forecast)
    assert priced.observe(plan, [prior], devices, events={})
    larger = replace(plan, beam_width=1024, frontier_capacity=1024)
    layer = dict(step, depth=3, input_counts=[1024], counts=[1024])
    for elapsed, speed, hits in ((107., 1., 1), (99., 3., 0)):
        observation = dict(prior, layers=[dict(layer, seconds=speed)], verification={},
                           forecast=dict(horizon=8, elapsed_seconds=elapsed))
        assert priced.observe(larger, [observation], devices, events={
            "cache_hits": hits, "compile_requests_use_cache": 1})
    ceiling = replace(larger, device_memory_budget_bytes=max(123, plan.estimated_device_peak_bytes_per_rank))
    def quote(seconds, source=priced, fits=True):
        return source.timed_capacity(ceiling, seconds, history_for=lambda k, cap, arenas:
            SimpleNamespace(mode="ram", full_horizon_payload_fits=fits))
    assert quote(112.)["status"] == "no_supported_fit"
    assert quote(113.)["largest_projected"]["beam"] == 512
    fit = quote(114.)
    assert fit["largest_projected"]["beam"] == 1024
    assert fit["largest_projected"]["projected_seconds_range"] == [112., 114.]
    assert fit["largest_replayed"]["beam"] == 512
    assert quote(114., fits=False)["largest_projected"] is None
    other = FullInputEvidence(tmp_path / "priced", "program",
                              forecast_request=dict(key, starts="another root"))
    assert quote(114., other)["status"] == "no_matching_sample"

    # A successful short sample does not establish that a later allocation
    # fits. A different root and a second short prefix cannot clear the OOM.
    from jax.errors import JaxRuntimeError
    with pytest.raises(JaxRuntimeError):
        with priced.track(ceiling, history_mode="ram", reader="words") as attempt:
            attempt.update(stage="search", depth=6)
            raise JaxRuntimeError("RESOURCE_EXHAUSTED: out of memory allocating HBM")
    assert quote(114.)["largest_projected"]["beam"] == 512
    for probe, index, status, expected in (
            (other, 0, "depth_limit", 512), (priced, 1, "depth_limit", 512),
            (priced, 0, "sample_limit", 512), (priced, 0, "depth_limit", 1024)):
        with probe.track(ceiling, history_mode="ram", reader="words") as attempt:
            attempt.update(stage="terminal", task_index=index, status=status,
                           verified=True, full_transition=True)
        assert quote(114.)["largest_projected"]["beam"] == expected
    assert evidence.observe(larger, [dict(row, verification={}, layers=[])], devices)
    report = FullInputEvidence(tmp_path, 'program').report(
        replace(plan, device_memory_budget_bytes=122))
    assert report['largest_committed']['beam'] == 1024
    assert report['largest_committed']['ready_median_seconds'] is None
    verified = report['largest_replayed']
    assert verified['beam'] == 512 and verified['ready_median_seconds'] == 2.
    assert verified['ready_layers'] == 1 and not verified['observed_peak_within_budget']
    assert FullInputEvidence(tmp_path, 'other').report(plan)['largest_committed'] is None

    # A later failed attempt is visible alongside the previous success.
    # Do not call a host error an HBM cap or attach it to a different shape.
    with pytest.raises(MemoryError, match='private'):
        with evidence.track(plan, history_mode="ram", reader="words") as run:
            run.update(stage="sync_history", depth=2)
            raise MemoryError("private input, RESOURCE_EXHAUSTED: HBM allocation")
    report = FullInputEvidence(tmp_path, 'program').report(larger)
    assert report["latest_for_layout"] is None
    entry = report["largest_replayed"]
    assert entry["beam"] == 512
    assert entry["latest_for_layout"]["failure"] == "host_memory_error"
    assert entry["latest_for_layout"]["stage"] == "sync_history"
    assert "private" not in str(entry)
    # The reader may switch when the first full input becomes available.
    with evidence.track(plan, history_mode="ram", reader="words") as run:
        run.update(status="solved_overflow", stage="terminal", reader="aligned")
    latest = evidence.report(plan, reader="aligned")["latest_for_layout"]
    assert latest["status"] == "solved_overflow" and latest["reader"] == "aligned"
    assert "failure" not in latest
    matched = evidence.report(plan, reader="words")
    assert matched["latest_for_layout"]["failure"] == "host_memory_error"
    assert matched["largest_replayed"]["matches_layout"]
    for other, shape, reader in (
        (evidence, plan, "aligned"),
        (evidence, replace(plan, logical_parents_per_slot=plan.parents_per_slot + 1), "words"),
        (evidence, replace(plan, work=replace(plan.work, sparse_s2=not plan.work.sparse_s2)), "words"),
        (FullInputEvidence(tmp_path, "program", packed_frontier_moves=True), plan, "words"),
    ):
        historical = other.report(shape, reader=reader)
        assert not historical["largest_replayed"]["matches_layout"]
        assert historical["largest_replayed"]["ready_median_seconds"] == 2.
        assert historical["latest_for_layout"] == (latest if reader == "aligned" else None)
    # A second reader at the same K must not overwrite the first timing.
    assert evidence.observe(plan, [dict(row, reader="aligned", layers=[dict(step, seconds=1.)])], devices)
    assert evidence.report(plan, reader="words")["largest_replayed"]["ready_median_seconds"] == 2.
    assert evidence.report(plan, reader="aligned")["largest_replayed"]["ready_median_seconds"] == 1.
    # A previously installed schema lacks these dimensions. Its maxima
    # survive, but cannot be associated with current executable attempts.
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(evidence.path)) as db, db:
        db.execute("""CREATE TABLE committed_transfers (
            program TEXT, beam INTEGER, replayed INTEGER, peak_bytes INTEGER)""")
        db.execute("INSERT INTO committed_transfers VALUES ('program', 2048, 0, 73)")
    historical = evidence.report(plan, reader="words")
    assert historical["largest_committed"]["beam"] == 2048
    assert not historical["largest_committed"]["matches_layout"]
    assert historical["largest_committed"]["latest_for_layout"] is None
    assert historical["largest_replayed"]["matches_layout"]


def test_registered_tensorcore_planning_without_a_physical_allocation(capsys):
    """Exercise the pinned JAX hardware registry, with no simulated run time."""
    from types import SimpleNamespace as NS
    from tpu_beam_search.beam_hardware import tensorcore_info, word_tiles_supported

    # One logical TensorCore, no replication. Nominal HBM is a hypothetical
    # input to sizing. It cannot substitute for a live allocator or a K -> K run.
    def target(kind):
        device = jax.sharding.AbstractDevice(device_kind=kind, num_cores=1, platform='tpu')
        abstract = jax.sharding.AbstractMesh((1,), ('core',), abstract_device=device)
        return tensorcore_info(NS(devices=np.asarray([device], dtype=object), abstract_mesh=abstract))

    plans = []
    for kind in ('TPU7x', 'TPU8i'):
        info = target(kind)
        assert word_tiles_supported(info)
        core = info["per_tensorcore"]
        plan = plan_permutation_search_geometry(
            rank_count=1, beam_width='max', move_count=30, state_width=160,
            reuse_frontier=True, hbm_budget_bytes=core["hbm_capacity_bytes"])
        _check_admission(plan, 30)
        plans.append(plan)
        with capsys.disabled():
            print('JAX abstract placement only', kind, core, 'K', plan.beam_width,
                  'shards', plan.shard_count, 'bank', plan.bank_capacity, 'parents', plan.parents_per_slot)
    assert plans[1].beam_width > plans[0].beam_width
    assert target("unregistered accelerator") is None


def test_mesh_capabilities_distinguish_chiplets_and_unknown_word_tiles(monkeypatch):
    from types import SimpleNamespace as NS
    from jax.experimental.pallas import tpu
    from tpu_beam_search.beam_hardware import chip_grid, location, tensorcore_info, word_tiles_supported
    from tpu_beam_search.beam_remote_exchange import canonical_peer_override, packed_peer_wave

    # Same physical coordinates, separate HBM. No marketing name is needed.
    devices = [NS(coords=(x, y, 0), core_on_chip=local, platform="tpu",
                  device_kind="unfamiliar", num_cores=1)
               for x in range(2) for y in range(2) for local in range(2)]
    abstract = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ("test_target",)).abstract_mesh
    mesh = NS(devices=np.asarray(devices), size=len(devices), abstract_mesh=abstract)
    assert len(chip_grid(devices)) == 4 and len(set(map(location, devices))) == 8
    assert packed_peer_wave(mesh) == 4
    assert canonical_peer_override(mesh, 4) is None
    assert canonical_peer_override(mesh, 2) == 2
    for d in devices:
        d.coords = (*d.coords, d.core_on_chip)
    assert len(chip_grid(devices)) == 4 and packed_peer_wave(mesh) == 4
    devices[-1].coords = None
    assert chip_grid(devices) is None and packed_peer_wave(mesh) == 1
    assert canonical_peer_override(mesh, 1) == 1  # separate ready/ack slots

    def fields():
        assert jax.sharding.get_abstract_mesh() == abstract
        return NS(num_sublanes=8, num_lanes=128, mxu_column_size=256)

    monkeypatch.setattr(tpu, "get_tpu_info", fields)
    info = tensorcore_info(mesh)
    assert word_tiles_supported(info) and info["per_tensorcore"]["num_accumulators"] is None
    monkeypatch.setattr(tpu, "get_tpu_info", lambda: NS(num_sublanes=16, num_lanes=128))
    assert not word_tiles_supported(tensorcore_info(mesh))
    devices[0].device_kind = "heterogeneous"
    assert not word_tiles_supported(tensorcore_info(mesh))


def test_paid_reader_choice_prices_complete_windows_and_excludes_other_targets(tmp_path):
    from dataclasses import replace
    from tpu_beam_search.beam_delivery_evidence import GatherEvidence

    base = plan_permutation_search_geometry(
        rank_count=1, beam_width=513, move_count=2, state_width=160, reuse_frontier=True,
        parents_per_slot=128, rings_per_consume=2)
    def fresh(plan=base, target="mesh"):
        return GatherEvidence(tmp_path, target, plan, 3)

    # Two full 256-parent windows at each of two completed transitions.
    # The final singleton in each layer earns no assumed saving.
    search = dict(status="depth_limit", history_mode="ram",
                  verification=dict(layers=[dict(count=513)] * 3))
    observed = dict(selected="aligned", checked_rows=256, input_depth=1,
                    build_seconds={"aligned": 3.}, events={},
                    gain_per_window={"expected_gain_seconds": 1.})
    devices = [{"allocator": {"peak_bytes_in_use": 124}}]
    assert not fresh().observe(0, [1], dict(status="depth_limit", history_mode="ram"), observed, devices)
    assert fresh().observe(0, [1], search, observed, devices)
    second = fresh()
    assert second.select(0, 1)
    assert second.decision["estimates"]["cold"]["expected_gain_seconds"] == 1.
    assert not second.select(0, 2) and not second.select(1, 1)
    assert not fresh(target="other").select(0, 1)
    assert not fresh(replace(base, device_memory_budget_bytes=123)).select(0, 1)
    # Ordinary runs can invalidate a profitable but biased calibration.
    # A full final output without another attempted layer gives no sample.
    work = dict(status="depth_limit", history_mode="ram", first_full_depth=1, full_transitions=2)
    assert not fresh().remember_work(0, [3], dict(work, first_full_depth=3, full_transitions=0))
    assert not fresh().remember_work(0, [3], dict(work, status="error"))
    assert fresh().remember_work(0, [1], work)
    assert fresh().select(0, 1)
    early = dict(work, status="stop", full_transitions=0)
    assert fresh().remember_work(0, [2], early)
    more = fresh()
    assert not more.select(0, 1)
    assert more.decision["net_gain_range_seconds"]["cold"] == [-1., -1.]
    exposure_only = fresh()
    assert not exposure_only.select(0, 1, start=[2])
    assert exposure_only.decision["net_gain_range_seconds"]["cold"] == [-3., -3.]
    stopped = dict(search, status="stop", verification=dict(layers=[dict(count=513)]))
    assert fresh().observe(0, [2], stopped, observed, devices)
    assert not fresh().select(0, 1)  # the early stop paid for a load but gained no full depth
    assert fresh().select(0, 1, start=[1])
    assert not fresh().select(0, 1, start=[2])
    assert not fresh().select(0, 1, start=[3])  # unseen start uses both examples
    # Both paired runs saved a second per window, but the early stop
    # made their mean net gain negative. The next input has previously
    # completed four windows. Its direct gain is 4*1-3, not (1-3)/2.
    assert fresh().remember_work(0, [3], work)
    projected = fresh()
    assert projected.select(0, 1, start=[3]) and not projected.probe_due
    assert projected.decision["estimates"]["cold"]["expected_gain_seconds"] == 1.
    hits = dict(observed, events=dict(cache_hits=1, compile_requests_use_cache=1))
    assert fresh().observe(0, [2], stopped, hits, devices)
    unpaired = fresh()
    assert not unpaired.select(0, 1, start=[1])
    assert unpaired.decision["method"] == "incomplete_regime_coverage"
    assert fresh().observe(0, [1], search, hits, devices)
    assert fresh().select(0, 1, start=[1])

    # The first full input is known, but its speed difference has not
    # been observed. Two distinct checked starts differ by -1 and +1 s
    # per unit. One more draw moves the mean to -1/3 or +1/3. Only the
    # latter would switch. At 48 units the expected saving (8 s) is
    # exactly the price of compiling, checking and timing the pair.
    def prior(budget=124, *, horizon=26):
        return GatherEvidence(tmp_path, "adaptive", replace(base, device_memory_budget_bytes=budget), horizon)

    calibrated = dict(observed, baseline="words", tuning_seconds=8., build_seconds={"aligned": 1.})
    terminal = dict(search, verification=dict(layers=[dict(count=513)] * 26))
    for vertex, sign in ((1, -1.), (2, 1.)):
        assert prior().observe(0, [vertex], terminal, dict(
            calibrated, gain_per_window={"expected_gain_seconds": sign}), devices)
    for vertex, length in ((3, 24), (4, 25), (5, 0)):
        assert prior().remember_work(0, [vertex], dict(work, full_transitions=length))
    for vertex in (1, 3, 5, 6):
        choice = prior()
        choice.select(0, 1, start=[vertex])
        assert not choice.probe_due  # measured, break-even, early stop or unknown exposure
    # A longer depth cap reuses prices for the same read program only.
    # It needs its own terminal work and cannot inherit 50 windows.
    longer = prior(horizon=27)
    assert not longer.select(0, 1, start=[4]) and not longer.probe_due
    for vertex, full in ((6, 24), (7, 25), (8, 25)):
        finished = dict(work, full_transitions=full, paths=[], replayed=0, counts=[513], depth=1+full)
        assert longer.remember_work(0, [vertex], finished)
    assert not longer.select(0, 1, start=[6]) and not longer.probe_due
    assert not longer.select(0, 1, start=[7]) and longer.probe_due
    _, observed_window = longer.measure(lambda: calibrated)
    assert longer.observe(0, [7], finished, observed_window, devices)
    repeated = prior(horizon=27)
    assert repeated.select(0, 1, start=[7]) and not repeated.probe_due
    assert repeated.decision["same_input_window"]
    assert repeated.decision["estimates"]["cold"]["expected_gain_seconds"] == pytest.approx(50/3-1)
    # No new case is licensed for another input. A different terminal
    # result also prevents reuse on the original start.
    assert not repeated.select(0, 1, start=[8]) and repeated.probe_due
    _, measured = repeated.measure(lambda: calibrated)
    assert not repeated.observe(0, [8], dict(finished, counts=[512]), measured, devices)
    assert not repeated.select(0, 1, start=[8]) and not repeated.probe_due
    assert repeated.decision["method"] == "reader_rejected"
    choice = prior()
    assert not choice.select(0, 1, start=[4]) and choice.probe_due
    assert choice.decision["probe_forecast"]["cold"]["net_value"] == pytest.approx(50 / 6 - 8)
    switched, paid_choice = choice.measure(lambda: calibrated)
    assert switched and paid_choice["selected"] == "aligned"
    assert choice.decision["updated_gain_per_window"]["cold"] == pytest.approx(1 / 3)
    assert not choice.probe_due
    # No repeat charge on this input before terminal validation.
    again = prior()
    assert not again.select(0, 1, start=[4]) and not again.probe_due
    assert choice.observe(0, [4], terminal, paid_choice, devices)
    assert prior().select(0, 1, start=[4])
    prior().device_oom(0, 1, probing=False)
    assert not prior().select(0, 1, start=[4])
    assert prior(125).select(0, 1, start=[4])  # more headroom
    assert prior().observe(0, [4], terminal, paid_choice, devices)
    assert prior().select(0, 1, start=[4])  # verified retry

    # A line-compatible TPU uses aligned reads during the ramp. Only the
    # cost of switching away from that reader belongs in its next decision.
    from tpu_beam_search.beam_paged_word_gather import aligned_reader_bytes
    paid = GatherEvidence(tmp_path, "mesh", base, 3, baseline="aligned")
    assert not paid.select(0, 1)
    reversed_choice = dict(observed, selected="words", baseline="aligned",
                           gain_per_window={"expected_gain_seconds": -1.},
                           build_seconds={"words": 3., "aligned": 0.})
    assert paid.observe(0, [1], search, reversed_choice, devices)
    assert paid.select(0, 1) and paid.decision["selected"] == "words"
    price = 256 * 4 * 128 * 4
    cap = dict(base.device_memory_phases)["candidate_windows"] + price
    allowed = replace(base, device_memory_budget_bytes=cap)
    assert aligned_reader_bytes(allowed, lanes=128, sublanes=8) == price
    assert aligned_reader_bytes(allowed, lanes=256, sublanes=8) is None
    assert aligned_reader_bytes(replace(base, device_memory_budget_bytes=cap-1),
                                lanes=128, sublanes=8) is None


def test_measured_geometry_reaches_the_worker_and_prices_the_forward_horizon(monkeypatch):
    from dataclasses import replace
    from tpu_beam_search import GeometryTiming, beam_permutation_search as api

    actual = []
    def capture(mesh, **kw):
        actual.append((kw['parents_per_slot'], kw['shard_count'],
                       kw['rings_per_consume'], kw['final_chunk_width']))
        return object()

    monkeypatch.setattr(api, 'make_sharded_search_calls', capture)
    monkeypatch.setattr(api, 'prepare_sharded_search_session', lambda *a, **kw: object())
    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    score = lambda states, weights: jnp.zeros((states.shape[0], 3))
    options = dict(mesh=mesh, beam_width=16, score_scale=1, score_max_q=2)

    def prepare(depth, timings=(), model=score, **pins):
        return prepare_permutation_search(
            # At least 16 distinguishable states. Three positions only
            # admit six, regardless of the nominal branching factor.
            [[1, 2, 3, 4, 0], [2, 0, 1, 4, 3], [4, 1, 3, 0, 2]],
            [0, 1, 2, 3, 4], model, (),
            max_steps=depth, geometry_timings=timings, **options, **pins)

    control = prepare(20)
    # Different logical tail lengths can switch the preferred hash kernel.
    # Price the scheduling difference on one common S2 implementation.
    trial = prepare(20, parents_per_slot=256, shard_count=2, rings_per_consume=2,
                    final_chunk_width=256, sparse_s2=control.sparse_s2)
    target = control.geometry_timing_target
    assert target == trial.geometry_timing_target
    key = ('input-a/ordered-output-a', 'input-b/ordered-output-b')
    peak = max(s.geometry.estimated_device_peak_bytes_per_rank for s in (control, trial))
    a = GeometryTiming(control.geometry, 0, (3., 4.), key, (peak,), target)
    b = GeometryTiming(trial.geometry, 5, (2., 3.), key, (peak,), trial.geometry_timing_target)
    # 3**2 < 16 <= 3**3. With six forward steps, even perfect reuse of
    # the three possible full layers cannot repay the five-second cost.
    def select(steps, candidate=b, **kw):
        return prepare(steps, (a, candidate), expected_full_layers=7, **kw).geometry

    assert select(6) == control.geometry
    assert select(10) == trial.geometry
    assert actual[-1] == (256, 2, 2, 256)
    # Radius changes the table and S2 memory bill. Compare with the same
    # task without measurements from the direct-goal program.
    assert select(10, touch_bfs_radius=2) == prepare(10, touch_bfs_radius=2).geometry
    assert prepare(10, (a, b)).geometry == control.geometry  # early stop is unresolved
    assert select(10, replace(b, layer_seconds=(2., 5.))) == control.geometry
    # Paired gains of 2 and -0.25 per layer cover the 5 s setup after
    # seven layers in expectation, even with a crossover on one input.
    assert select(10, replace(b, layer_seconds=(1., 4.25))) == trial.geometry
    assert select(10, replace(b, sample_ids=key[::-1])) == control.geometry
    assert select(10, replace(b, layer_seconds=())) == control.geometry
    assert select(10, replace(b, peak_bytes_by_rank=(peak + 1,)),
                  hbm_budget_bytes=peak).parents_per_slot == control.geometry.parents_per_slot
    assert select(10, model=lambda x, w: score(x, w)) == control.geometry
    opposite = prepare(20, sparse_s2=not control.sparse_s2)
    assert select(10, replace(b, target=opposite.geometry_timing_target)) == control.geometry
    assert select(10, parents_per_slot=128).parents_per_slot == 128

    # No early-stop probability is known. A cheaper setup saves ten
    # seconds at every horizon. The low steady cost saves 0..15 s.
    # Their worst losses at the two endpoints are 5 s and 10 s respectively.
    first = replace(a, startup_seconds=10., layer_seconds=(2., 2.))
    quick = replace(b, startup_seconds=0., layer_seconds=(2., 2.))
    sustained = replace(a, geometry=replace(a.geometry, final_chunk_width=512),
                        startup_seconds=10., layer_seconds=(.5, .5))
    choices = (first, quick, sustained)
    assert prepare(13, choices).geometry == trial.geometry
    assert prepare(13, choices, expected_full_layers=0).geometry == trial.geometry
    assert prepare(13, choices, expected_full_layers=10).geometry.final_chunk_width == 512

    # An unrelated observation cannot veto a packed layout. This graph
    # has five-label position orbits and a padded 160-byte wide ABI.
    labels = np.arange(150, dtype=np.uint8)
    permutation = np.roll(np.arange(150).reshape(-1, 5), 1, axis=1).ravel()
    def auto(timings):
        return prepare_permutation_search(
            [permutation, np.argsort(permutation), np.arange(150)], labels, score, (),
            mesh=mesh, beam_width=1 << 14, max_steps=20, geometry_timings=timings)
    stock = auto(())
    assert stock.geometry.frontier_arena_count == 1
    assert auto((a, b)).geometry == stock.geometry


@pytest.mark.parametrize('solution_mode,raw_capacity', [(None, 128), ('first', 1024)])
def test_public_single_rank_uses_donor_s5_period(monkeypatch, solution_mode, raw_capacity):
    from tpu_beam_search import beam_permutation_search

    class SessionFactoryReached(Exception):
        pass

    def check_round_configuration(mesh, *, period, shard_count, **_):
        assert (mesh.size, shard_count, period) == (1, 1, 64)
        return object()

    def check_session_configuration(_calls, *, round_state_template, **_):
        assert round_state_template.solved.shape == (1, 10, raw_capacity)
        raise SessionFactoryReached

    monkeypatch.setattr(beam_permutation_search, 'make_sharded_search_calls', check_round_configuration)
    monkeypatch.setattr(beam_permutation_search, 'prepare_sharded_search_session', check_session_configuration)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    with pytest.raises(SessionFactoryReached):
        prepare_permutation_search(
            [[1, 0]], [0, 1], lambda parents, _: jnp.zeros((parents.shape[0], 1)), (),
            mesh=mesh, beam_width=4, max_steps=1, shard_count=1, score_scale=1, score_max_q=2,
            solution_mode=solution_mode)


def test_large_beam_is_checked_against_device_memory_before_ring_sizing():
    with pytest.raises(ValueError, match='two padded frontiers'):
        plan_permutation_search_geometry(
            rank_count=8, beam_width=2_000_000_000, move_count=30, state_width=160,
            hbm_budget_bytes=16 << 30)


    with pytest.raises(ValueError, match='signed histogram counts both siblings'):
        plan_permutation_search_geometry(
            rank_count=8, beam_width=2_000_000_000, move_count=30, state_width=160,
            hbm_budget_bytes=1 << 46)


def test_window_admission_and_host_history_account_for_peak_lifetimes():
    from tpu_beam_search.beam_history_budget import _choose
    # 256 rows / 16 parents = 16 rings. Two sets of eight implicit
    # candidate rings, 8 words + goal hit + valid mask per lane.
    options = dict(rank_count=1, beam_width=256, state_width=16,
                   parents_per_slot=16, move_count=8, shard_count=1)
    banks = 2 * (10 * 512 + 256) * 4
    cap = banks + 256 * 16 + 2 * 8 * 128 * 10 * 4
    plan = plan_permutation_search_geometry(**options, hbm_budget_bytes=cap)
    assert plan.rings_per_consume == 8
    assert dict(plan.device_memory_phases)['candidate_windows'] == cap
    with pytest.raises(ValueError, match='candidate_windows'):
        plan_permutation_search_geometry(**options, hbm_budget_bytes=cap - 1, rings_per_consume=8)
    assert plan_permutation_search_geometry(
        **options, hbm_budget_bytes=cap - 1).rings_per_consume < 8
    # One Q window can coexist with a previous candidate slot. The
    # non-donating head retains labels, the hidden matrix and scores.
    from tpu_beam_search.beam_score_layout import SplitQLayout
    layout = SplitQLayout(12, 4, 256, 8, 2, 64, 64, 128, 128)
    # The scheduler retains all 16 bytes for S2 while the logical
    # 12-byte input is held by the split Q scorer through readout.
    needed = banks + 256 * 16 + 8 * 128 * 10 * 4 + 128 * (16 + 12 + 2 * (256 + 8))
    sized = plan_permutation_search_geometry(
        **options, score_layout=layout, rings_per_consume=8, hbm_budget_bytes=needed)
    assert dict(sized.device_memory_phases)["candidate_windows"] == needed
    assert layout.report(sized)["readout_tiles"] == 2 * 2 * 2
    # Step two sees eight parents even though it could produce 64.
    from tpu_beam_search.beam_graph_structure import analyse_permutations
    from tpu_beam_search.beam_search_geometry import _input_envelope
    goal = np.arange(12, dtype=np.uint8)
    moves = np.tile(goal, (8, 1))
    for i in range(8):
        moves[i, i:i+2] = [i + 1, i]
    graph = analyse_permutations(moves, goal, state_width=16)
    short = plan_permutation_search_geometry(
        **options, structure=graph, score_layout=layout, forward_depth=2)
    assert _input_envelope(64, 8, 2, graph) == (8, 0)
    assert _input_envelope(64, 8, 3, graph) == (64, 1)
    assert short.beam_width == short.frontier_capacity == sized.beam_width
    assert short.bank_capacity == sized.bank_capacity
    assert short.work.live_parents_upper_bound == 8
    assert short.work.rings == short.rings_per_consume == 1
    assert layout.report(short)["readout_tiles"] == 16 * 2
    assert layout.report(short, rings=short.work.rings)["readout_tiles"] == 2
    # One 64x128 embedding tile and one 64x128 readout tile with 16x256
    # unpadded hidden values. The 128 logical Q slots are already included.
    assert short.work.score_slots == 16 * 8
    assert short.work.score_positions == 64*128 + 16*256 + 64*128
    with pytest.raises(ValueError, match="candidate_windows"):
        plan_permutation_search_geometry(
            **options, score_layout=layout, rings_per_consume=8, hbm_budget_bytes=needed-1)
    # K1 adds solution hash and suffix planes, retaining implicit ordinals.
    assert plan_permutation_search_geometry(
        **options, hbm_budget_bytes=cap, immediate=False).rings_per_consume < 8
    # The unpruned active prefix has 8, 64, 256, 256 rows. A pending
    # D2H transfer may still contain a full padded generation.
    kept = (8 + 64 + 256 + 256) * 4
    room = kept + 256 * 4
    settings = dict(actions=8, depth=4, explicit=False, disk=kept)
    assert _choose(plan, **settings, ram=room).mode == 'ram'
    disk = _choose(plan, **settings, ram=room - 1)
    assert (disk.mode, disk.disk_payload_bytes, disk.full_horizon_payload_fits) == (
        'temporary', kept, True)

    # Replay the sizing query recorded by the hosted v5e-8 job 52131434065.
    # The first five layers fit below K. Sizing a 111-step upper bound
    # needs no state allocations and does not establish TPU capacity.
    from types import SimpleNamespace
    beam = 632_123_392
    layout = SimpleNamespace(rank_count=8, frontier_capacity=beam // 8,
                             frontier_arena_count=1, beam_width=beam)
    rows = sum(30**i for i in range(1, 6)) + (111 - 5) * beam
    def host(ram, *, explicit=False, actions=30):
        return _choose(layout, actions=actions, depth=111, explicit=explicit,
                       ram=ram, disk=95_079_305_216)
    limit = 5 * rows + 12 * beam
    projected = host(393_018_310_656)
    assert (projected.mode, projected.memory_payload_bytes, projected.unpacked_memory_payload_bytes,
            projected.full_horizon_payload_fits) == ('packed_ram', 5*rows, 12*rows, True)
    assert host(12 * (beam + rows)).mode == 'ram'
    assert host(limit).mode == 'packed_ram'
    assert host(limit - 1).mode == 'temporary'
    assert not host(limit - 1).full_horizon_payload_fits
    assert host(limit, explicit=True).mode == 'persistent'
    assert host(limit, actions=33).mode == 'temporary'


def test_public_maximum_beam_requires_full_step_verification_before_preparation(monkeypatch, tmp_path):
    from tpu_beam_search import beam_permutation_search

    def unexpected_preparation(*args, **kwargs):
        pytest.fail('unverified maximum must fail before preparing device calls')

    monkeypatch.setattr(beam_permutation_search, 'make_sharded_search_calls', unexpected_preparation)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    with pytest.raises(ValueError, match='solved arena alone needs 21,474,836,480'):
        prepare_permutation_search(
            [[1, 0]], [0, 1], lambda parents, _: jnp.zeros((parents.shape[0], 1)), (),
            mesh=mesh, beam_width=1, max_steps=1, solved_capacity=1 << 29,
            hbm_budget_bytes=16 << 30)
    with pytest.raises(ValueError, match='requires full-step capacity verification'):
        prepare_permutation_search(
            [[1, 0]], [0, 1], lambda parents, _: jnp.zeros((parents.shape[0], 1)), (),
            mesh=mesh, beam_width='max', max_steps=1, hbm_budget_bytes=1 << 30)

    from tpu_beam_search import cli
    graph = tmp_path / "input.json"
    graph.write_text('{"goal":[0,1],"start":[1,0],"generators":{"swap":[1,0]}}')
    args = cli._parser().parse_args([
        'solve', str(graph), '--cpu', '--cache-dir', str(tmp_path), '--beam', 'max',
        '--max-steps', '4', '--plan', '--hbm-budget-bytes', str(1 << 30),
        '--forecast-budget-seconds', '113'])
    # Avoid changing the process-wide JAX backend and cache for later tests.
    monkeypatch.setattr(cli.jax.config, 'update', lambda *args: None)
    report = cli._run(args, cli.Events())
    assert report['requested_beam'] == 'max' and report['geometry']['beam_width'] > 2
    assert report['status'] == 'estimated' and not report['hardware_verified']
    assert report['full_input_layers_upper_bound'] == 0
    assert report["observed_capacity"]["time_budget"]["largest_projected"] is None
    assert report['history_budget']['max_rows'] == 4 and report['searches'] == []
    graph.write_text('{"goal":[0,1],"start":[1,0],"generators":{"identity":[0,1]}}')
    with pytest.raises(ValueError, match='orbit'):
        cli._run(args, cli.Events())


@pytest.mark.parametrize('reuse_frontier,parents,limit,budget', [
    pytest.param(False, 64, 8_388_608, 784_465_920, id='compact-history'),
    # B1M minus the complete local+peer ring reserve, over 64 shards and 8 ranks.
    pytest.param(True, 256, (1_048_576 - 8 * 30 * 256) * 64 * 8, 16 << 30,
                 id='pinned-resident-ring'),
])
def test_maximum_named_beam_fits_exactly_at_layout_limits(reuse_frontier, parents, limit, budget):
    options = dict(rank_count=8, move_count=30, state_width=160, shard_count=64,
                   parents_per_slot=parents, reuse_frontier=reuse_frontier)
    with pytest.raises(ValueError, match='requires hbm_budget_bytes'):
        plan_permutation_search_geometry(**options, beam_width='max')

    result = plan_permutation_search_geometry(**options, beam_width='max', hbm_budget_bytes=budget)
    assert result.beam_width == limit
    assert (result.shard_count, result.parents_per_slot) == (64, parents)
    with pytest.raises(ValueError, match='cannot fit') as refusal:
        plan_permutation_search_geometry(**options, beam_width=limit + 1, hbm_budget_bytes=budget)
    assert f'largest named-array estimate beam_width={limit:,}' in str(refusal.value)
    assert f'pinned axes: parents_per_slot={parents}, shard_count=64; automatic axes: none' in str(refusal.value)
    assert 'excludes XLA scratch and execution peaks' in str(refusal.value)
    if reuse_frontier:
        assert limit == 505_413_632
        automatic = plan_permutation_search_geometry(
            **(options | {'parents_per_slot': None}), beam_width=limit + 1, hbm_budget_bytes=budget)
        # Admission now allows a decrement smaller than 64 parents.
        assert automatic.beam_width == limit + 1 and automatic.parents_per_slot < parents
        _check_admission(automatic, 30)
    else:
        # 1,048,576 compact rows/rank and 64 two-bank shards of 32,768 records.
        assert result.known_device_bytes_per_rank == budget
        with pytest.raises(ValueError, match='cannot fit') as minimum_refusal:
            plan_permutation_search_geometry(**options, beam_width=1, hbm_budget_bytes=50_000)
        assert 'largest named-array estimate' not in str(minimum_refusal.value)


def test_paged_capacity_counts_compact_history_until_first_wide_tile(monkeypatch):
    monkeypatch.delenv('TPUBS_EXPERIMENTAL_R8_HISTORY', raising=False)
    options = dict(rank_count=8, move_count=30, state_width=160, shard_count=64,
                   parents_per_slot=64, reuse_frontier=True)
    rows = 1 << 20
    # Packed arena, locator and page IDs, six words of temporary and history
    # data, and 64 pairs of banks with resident histograms.
    resident = 2 * 64 * (10 * 32768 + 256) * 4
    budget = rows * (96 + 4 + 6 * 4) + rows // 128 * 4 + resident
    # With both raw banks still live, routing has six input and five
    # output words per owner slot. It does not inherit the history discount.
    route_peak = rows * 100 + rows // 128 * 4 + 64 * 64 * 32768 + 44 * (1 << 22)
    assert (budget, route_peak) == (297_959_424, 423_657_472)
    limit = plan_permutation_search_geometry(**options, beam_width='max', hbm_budget_bytes=route_peak)
    assert (limit.beam_width, limit.known_device_bytes_per_rank) == (8 * rows, budget)
    assert dict(limit.device_memory_phases)['final_route'] == limit.estimated_device_peak_bytes_per_rank == route_peak
    with pytest.raises(ValueError, match="final_route"):
        plan_permutation_search_geometry(**options, beam_width=8 * rows, hbm_budget_bytes=route_peak - 1)
    wide = plan_permutation_search_geometry(**options, beam_width=8 * rows + 1)
    assert wide.frontier_capacity == rows + 128
    assert wide.known_device_bytes_per_rank == resident + (rows + 128) * (96 + 4 + 8 * 4) + (rows // 128 + 1) * 4
    monkeypatch.setenv('TPUBS_EXPERIMENTAL_R8_HISTORY', '0')
    control = plan_permutation_search_geometry(**options, beam_width=8 * rows)
    assert control.known_device_bytes_per_rank == budget + 8 * rows


def test_selection_carrier_step_within_one_tile_and_wide_route_lifetime():
    options = dict(rank_count=3, move_count=30, state_width=160, shard_count=64,
                   parents_per_slot=64, reuse_frontier=True)
    width = 1 << 21
    budget = 699136 * 100 + 699136 // 128 * 4 + 2 * 64 * 32768 * 32 + 44 * width
    permitted = plan_permutation_search_geometry(**options, beam_width="max", hbm_budget_bytes=budget)
    assert permitted.beam_width == width
    next_plan = plan_permutation_search_geometry(**options, beam_width=width + 1)
    assert next_plan.frontier_capacity == permitted.frontier_capacity == 699136
    assert dict(next_plan.device_memory_phases)["final_route"] == budget + 44 * width
    # The split wide path parks the histograms after the request map is ready.
    wide = dict(rank_count=8, move_count=10, state_width=32, shard_count=64,
                parents_per_slot=128, beam_width=1 << 26)
    plan = plan_permutation_search_geometry(**wide)
    assert dict(plan.device_memory_phases)["final_route"] == 3_087_138_816
    with pytest.raises(ValueError, match="final_route"):
        plan_permutation_search_geometry(**wide, hbm_budget_bytes=3_087_138_815)


def test_maximum_named_beam_searches_beyond_the_row_dma_layout_boundary():
    options = dict(rank_count=4, move_count=30, state_width=160, shard_count=64,
                   parents_per_slot=64, hbm_budget_bytes=5 << 29)
    boundary = 16_777_216
    with pytest.raises(ValueError, match='cannot fit'):
        plan_permutation_search_geometry(**options, beam_width=boundary)
    indexed = plan_permutation_search_geometry(**options, beam_width=boundary + 1)
    assert indexed.known_device_bytes_per_rank == 2_130_882_048

    result = plan_permutation_search_geometry(**options, beam_width='max')
    assert (result.beam_width, result.known_device_bytes_per_rank) == (23_139_328, 2_684_341_248)
    assert (result.shard_count, result.parents_per_slot) == (64, 64)
    with pytest.raises(ValueError, match='cannot fit'):
        plan_permutation_search_geometry(**options, beam_width=result.beam_width + 1)


@pytest.mark.parametrize('width, shards, bank, parents', [
    (24_000_000, 4, 1048576, 256),
    (32_000_000, 2, 2097152, 256),
    (100_000_000, 4, 4194304, 256),
    (130_000_000, 4, 4194304, 256),
    (236_978_176, 4, 8388608, 256),
])
def test_bulk_geometry_compares_larger_banks_with_more_shards(width, shards, bank, parents):
    options = dict(rank_count=8, beam_width=width, move_count=30, state_width=160)
    plan = plan_permutation_search_geometry(**options, hbm_budget_bytes=16 << 30)
    _check_admission(plan, 30)
    plan = plan_permutation_search_geometry(**options, shard_count=shards, parents_per_slot=parents,
                                            hbm_budget_bytes=16 << 30)
    assert plan.bank_capacity == bank
    assert plan.receive_capacity == 7 * parents * 30
    assert plan.resident_reserve + plan.max_live_candidates + plan.receive_capacity <= bank
    exact = plan_permutation_search_geometry(
        **options, shard_count=shards, parents_per_slot=parents,
        hbm_budget_bytes=plan.estimated_device_peak_bytes_per_rank)
    assert exact.known_device_bytes_per_rank == plan.known_device_bytes_per_rank
    with pytest.raises(ValueError, match='resident A/B and an aligned local and peer ring'):
        plan_permutation_search_geometry(
            **options, shard_count=shards, parents_per_slot=parents,
            hbm_budget_bytes=plan.estimated_device_peak_bytes_per_rank - 1)
    if width == 236_978_176:
        # Manual historical profiles remain available. Automatic profiles now
        # compare banks beyond1M; these choices predict work, not physical speed.
        manual = plan_permutation_search_geometry(
            **options, shard_count=64, parents_per_slot=256, hbm_budget_bytes=16 << 30)
        assert (manual.shard_count, manual.bank_capacity, manual.parents_per_slot) == (64, 524288, 256)
        assert manual.resident_reserve + manual.max_live_candidates + manual.receive_capacity == 524288
        assert manual.known_device_bytes_per_rank - plan.known_device_bytes_per_rank == 122880


def test_bulk_geometry_compares_deeper_banks_before_smaller_banks_are_full():
    limit = (524288 - 8 * 64 * 30) * 64 * 8
    options = dict(rank_count=8, move_count=30, state_width=160, hbm_budget_bytes=32 << 30)
    for offset, bank in ((0, 524288), (1, 1048576)):
        beam = limit + offset
        explicit = plan_permutation_search_geometry(
            **options, beam_width=beam, shard_count=64, parents_per_slot=64)
        assert explicit.bank_capacity == bank
        automatic = plan_permutation_search_geometry(**options, beam_width=beam)
        _check_admission(automatic, 30)
        assert automatic == plan_permutation_search_geometry(
            **options, beam_width=beam, parents_per_slot=automatic.parents_per_slot,
            shard_count=automatic.shard_count)


def test_paged_bulk_ranker_prefers_supported_sibling_widths_and_preserves_manual_axes():
    options = dict(rank_count=8, move_count=30, state_width=160,
                   reuse_frontier=True, hbm_budget_bytes=16 << 30)

    def plan(width, **pins):
        item = plan_permutation_search_geometry(**options, beam_width=width, **pins)
        _check_admission(item, 30)
        return item

    # Replay the measured shapes through explicit pins. Compare the arithmetic
    # limit with +1 row, without encoding the old table as automatic winners.
    for shards, bank in ((32, 524288), (32, 1048576), (64, 1048576), (32, 2097152)):
        limit = 8 * shards * (bank - 8 * 256 * 30)
        fixed = plan(limit, shard_count=shards, parents_per_slot=256)
        assert fixed.bank_capacity == bank
        assert fixed.resident_reserve + fixed.max_live_candidates + fixed.receive_capacity == bank
        if shards * bank < 1 << 26:
            assert plan(limit + 1, shard_count=shards, parents_per_slot=256).bank_capacity == 2 * bank
        else:
            with pytest.raises(ValueError, match='cannot fit'):
                plan(limit + 1, shard_count=shards, parents_per_slot=256)
        plan(limit + 1)
    for width in (100_000_000, 236_978_176, 300_000_000, 300_001_024, 470_253_568):
        auto = plan(width)
        assert auto == plan(width, shard_count=auto.shard_count, parents_per_slot=auto.parents_per_slot)
        # Chunk size is independent of the S3 directory and source lanes.
        changed = plan(width, final_chunk_width=auto.final_chunk_width * 2)
        assert (changed.shard_count, changed.bank_capacity, changed.parents_per_slot) == (
            auto.shard_count, auto.bank_capacity, auto.parents_per_slot)
    assert plan(236_978_176, shard_count=4, parents_per_slot=256).bank_capacity == 8388608
    assert plan(300_000_000, shard_count=64, parents_per_slot=448).bank_capacity == 1048576


def test_paged_geometry_budgets_the_selected_carrier_step_before_preparation():
    from tpu_beam_search.beam_permutation_search import _available_plan_bytes
    ranks = [dict(bytes_limit=1024, bytes_in_use=128, peak_bytes_in_use=1024),
             dict(bytes_limit=2048, bytes_in_use=1664, bytes_reserved=2048)]
    # The larger chip has less space left. Both already hold 128 B of weights.
    assert _available_plan_bytes(ranks, 128, None) == 512
    assert _available_plan_bytes(ranks, 128, 384) == 384
    assert _available_plan_bytes(ranks, 0, None) == 384
    assert _available_plan_bytes([{}, dict(bytes_limit=1024)], 128, None) == 1024
    options = dict(rank_count=8, beam_width=505_413_632, move_count=30, state_width=160,
                   parents_per_slot=256, reuse_frontier=True)
    steady = plan_permutation_search_geometry(**options, shard_count=64)
    stepped = plan_permutation_search_geometry(**options, shard_count=65)
    f = 63_176_704
    arena = 100 * f + 4 * (f // 128)
    # 2*S*B crosses 2**27 at shard65. The four-plane carrier doubles,
    # while the original named bank total grows by only one shard pair.
    stable_phases, step_phases = dict(steady.device_memory_phases), dict(stepped.device_memory_phases)
    assert stable_phases['final_compact'] == arena + 4_328_522_264
    assert step_phases['final_compact'] == arena + 6_534_857_752
    assert stable_phases['final_route'] == arena + 4_294_967_296
    budget = arena + 8_589_934_592
    assert step_phases['final_route'] == budget == stepped.estimated_device_peak_bytes_per_rank
    assert stepped.known_device_bytes_per_rank < budget
    exact = plan_permutation_search_geometry(**options, shard_count=65, hbm_budget_bytes=budget)
    assert exact == stepped.__class__(**(stepped.__dict__ | {'device_memory_budget_bytes': budget}))
    with pytest.raises(ValueError, match='cannot fit'):
        plan_permutation_search_geometry(**options, shard_count=65, hbm_budget_bytes=budget - 1)
    maximum = plan_permutation_search_geometry(
        **(options | {'beam_width': 'max'}), shard_count=65, hbm_budget_bytes=budget)
    assert maximum.beam_width == 505_413_632


def test_paged_geometry_larger_bank_keeps_the_complete_resident_and_peer_reserve():
    options = dict(rank_count=8, move_count=30, state_width=160, parents_per_slot=256,
                   shard_count=32, reuse_frontier=True, hbm_budget_bytes=16 << 30)
    # One 2M sibling per selected shard: H=2M - 8*256*30.
    limit = 521_142_272
    result = plan_permutation_search_geometry(**options, beam_width=limit)
    assert (result.bank_capacity, result.resident_reserve,
            result.max_live_candidates, result.receive_capacity) == (2_097_152, 2_035_712, 7680, 53760)
    assert sum((result.resident_reserve, result.max_live_candidates,
                result.receive_capacity)) == result.bank_capacity
    # The unsorted request2 fallback is one sibling pair, not all32 shards.
    arena = 100 * result.frontier_capacity + 4 * (result.frontier_capacity // 128)
    assert dict(result.device_memory_phases)['resident_work'] == arena + 5_368_774_656 + 469_762_048
    with pytest.raises(ValueError, match='cannot fit'):
        plan_permutation_search_geometry(**options, beam_width=limit + 1)


@pytest.mark.parametrize('radius,disk,collect', [
    pytest.param(0, False, False, id='False-0'),
    pytest.param(1, False, False, id='False-1'),
    pytest.param(0, True, False, id='True-0'),
    pytest.param(1, True, False, id='True-1'),
    pytest.param(1, True, True, id='k1-disk-collect'),
])
def test_public_permutation_search_reuses_preparation_and_replays_distinct_starts(radius, disk, collect, tmp_path,
                                                                                monkeypatch):
    wide_disk = disk and radius == 0
    if wide_disk:
        # Exercise the ordinary wide-device -> packed-disk publisher at a
        # bounded test shape; the other disk cases retain uint32 compact history.
        from tpu_beam_search import beam_history
        monkeypatch.setattr(beam_history, 'COMPACT_HISTORY_PARENT_CAPACITY', 0)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    width = 9
    goal = np.arange(width, dtype=np.uint8)
    generators = np.tile(np.arange(width, dtype=np.int32), (4, 1))
    for move in range(4):
        left = 2 * move
        generators[move, left:left + 2] = (left + 1, left)

    @jax.jit
    def score_ring(parents, weights):
        assert parents.shape[1] == width
        moves, target = weights
        return jnp.sum(jnp.take(parents, moves, axis=1) != target, axis=2).astype(jnp.float32)

    # Run the same search and history/replay assertions with a public
    # default and with an explicit floating callback over the children.
    model = {} if wide_disk else dict(score_ring=score_ring, weights=(generators, goal),
                                     score_scale=1, score_max_q=width)
    session = prepare_permutation_search(
        generators, goal, mesh=mesh, **model,
        beam_width=7, max_steps=3, touch_bfs_radius=radius, sparse_s2=radius == 0,
        stop_on_found=not collect, interpret=True)
    expected_depth = 2 if collect else 2 - radius
    expected_status = 'depth_limit' if collect else 'stop'
    histories = []
    for moves in ((0, 1, 2), (1, 2, 3)):
        start = goal.copy()
        for move in moves:
            start = start[generators[move]]
        result, solutions = session.search(start, history_directory=tmp_path / 'history' if disk else None)
        assert isinstance(result, BeamSearchResult) and result.status == expected_status
        assert result.published.depth == result.depths_completed == expected_depth
        assert result.published.counts == ((4, 7)[expected_depth - 1],)
        assert solutions and all(isinstance(solution, ReplayedSolution) for solution in solutions)
        if collect:
            assert len(solutions) == 6
        for solution in solutions:
            assert tuple(sorted(solution.path.moves)) == moves
            assert len(solution.path.suffix_moves) == radius
            assert solution.replay.reached_goal and solution.replay.final_state == tuple(goal)
        history = result.published.history
        histories.append(history)
        previous = [start]
        for depth in range(result.depths_completed):
            count = (4, 7)[depth]
            layer = []
            for index in range(count):
                entry = history.read_entry(0, depth, index)
                layer.append(previous[entry.parent_idx][generators[entry.route_packed & 255]])
            assert len({row.tobytes() for row in layer}) == count
            previous = layer
        np.testing.assert_array_equal(result.published.frontiers[0][:len(previous), :width], previous)
    assert histories[0] is not histories[1]
    if disk:
        assert histories[0].directory != histories[1].directory
        assert all(history.directory.is_dir() for history in histories)
        if wide_disk:
            for history in histories:
                assert sorted(path.stat().st_size for path in history.directory.glob('layer-*/rank-*')) == [20, 35]
                assert not list(history.directory.rglob('*.wide'))
    else:
        assert all(history.directory is None for history in histories)

    epoch = session._session.pool.next_epoch
    if disk:
        invalid_directory = tmp_path / 'not-a-directory'
        invalid_directory.write_text('occupied')
        with pytest.raises(FileExistsError):
            session.search(goal, history_directory=invalid_directory)
        assert session._session.pool.next_epoch == epoch
    with pytest.raises(ValueError, match='integer bytes'):
        session.search([*goal[:-1], 256])
    with pytest.raises(ValueError, match='multiset'):
        session.search([*goal[:-1], 0])
    solved, paths = session.search(goal.tolist())
    assert solved.status == 'already_at_goal'
    assert len(paths) == 1 and paths[0].path.moves == () and paths[0].replay.reached_goal
    assert session._session.pool.next_epoch == epoch
    assert all(state == 'Free' for _, state in session._session.pool.snapshot())


def test_explicit_first_prefers_shorter_touch_path_and_reuses_the_session():
    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    session = prepare_permutation_search(
        [[0, 1], [1, 0]], [0, 1], lambda parents, _: jnp.zeros((parents.shape[0], 2)), (),
        mesh=mesh, beam_width=4, max_steps=2, touch_bfs_radius=1, score_scale=1,
        score_max_q=2, interpret=True, solution_mode='first', stop_on_found=False)
    # Move 0 reaches a one-step neighbor. Move 1 reaches the goal directly.
    result, solutions = session.search([1, 0])
    assert result.status == 'stop' and result.depths_completed == 0
    assert result.solved.attempted_by_rank == (2,)
    assert len(solutions) == 1 and result.solved.hits == (solutions[0].path.hit,)
    assert solutions[0].path.moves == (1,) and solutions[0].replay.reached_goal
    root, solutions = session.search([0, 1])
    assert root.status == 'already_at_goal' and not root.solved.hits
    assert len(solutions) == 1 and solutions[0].path.moves == ()


def test_explicit_first_reduces_competing_ranks_after_drain_and_rejects_failed_hits(monkeypatch):
    from tpu_beam_search import beam_depth_driver as driver, beam_permutation_search as public
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth
    from tpu_beam_search.beam_history import HistoryEntry

    devices = jax.devices('cpu')[:2]
    if len(devices) != 2:
        pytest.skip('requires JAX_NUM_CPU_DEVICES=2')
    mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
    goal = np.arange(6, dtype=np.uint8)
    moves = np.array([[1, 0, 2, 3, 4, 5], [0, 1, 3, 2, 4, 5], [0, 1, 2, 3, 5, 4]], np.int32)
    start = goal[moves[0]][moves[1]]

    def prepare(*args, **kwargs):
        assert not kwargs['stop_on_found']  # keep all rings eligible until the depth vote
        return driver.make_sharded_search_calls(*args, **kwargs)

    monkeypatch.setattr(public, 'make_sharded_search_calls', prepare)
    session = prepare_permutation_search(
        moves, goal, lambda parents, _: jnp.zeros((parents.shape[0], 3)), (),
        mesh=mesh, beam_width=4, max_steps=2, score_scale=1, score_max_q=6,
        solution_mode='first', solved_capacity=128)

    # Seed two local rank roots of a second depth. Rank 0 parent 1 solves
    # via (0,1); rank 1 parent 0 solves via (1,0) and wins before route.
    old = []
    def seeded_depth(start, *, history):
        frontiers, records = [], []
        for device, prefixes in zip(devices, ((2, 0), (1,)), strict=True):
            local = np.zeros(session._session.final_state_template.frontier.shape[1:], np.uint8)
            local[:len(prefixes), :6] = start[moves[list(prefixes)]]
            frontiers.append(jax.device_put(local, device))
            records.append(tuple((idx, HistoryEntry(0, move)) for idx, move in enumerate(prefixes)))
        history.append_all_rank_layer(records, target_counts=(2, 1), depth=0)
        old.append(PublishedBeamDepth(1, tuple(frontiers), (2, 1), history))
        return old[-1]

    def drained(_calls, _pool, state, *_args, **kwargs):
        assert int(kwargs['depth'][0]) == 2
        controls = np.zeros(state.solved_control.shape, np.uint32)
        arena = np.zeros(state.solved.shape, np.uint32)
        controls[:, (0, 2), 0] = 1
        arena[0, 4, :] = 1
        arena[0, 7:9, :] = np.array([[1], [2]])
        arena[1, 7:9, 0] = (0x10100, 2)
        if status == 'solved_overflow':
            controls[0, :2, 0] = (129, 1)
        error = state.error.at[:, 0, 0].set(int(status == 'error'))
        return state._replace(solved=jnp.asarray(arena), solved_control=jnp.asarray(controls),
                              error=error), ()

    monkeypatch.setattr(session._session, '_initial_depth', seeded_depth)
    monkeypatch.setattr(driver, 'run_sharded_frontier_depth', drained)
    for status in ('error', 'solved_overflow', 'stop'):
        result, solutions = session.search(start)
        assert result.status == status and result.published is old[-1]
        assert result.solved.overflow_by_rank == (status == 'solved_overflow', False)
        assert result.solved.hits == tuple(solution.path.hit for solution in solutions)
        if status != 'stop':
            assert not solutions
    assert result.solved.attempted_by_rank == (1, 1)
    assert np.all(np.asarray(result.round_state.stop)[:, 0, 0] == 1)
    assert len(solutions) == 1 and solutions[0].path.hit.rank == 1
    assert solutions[0].path.moves == (1, 0) and solutions[0].replay.reached_goal


def test_public_bounded_collection_stops_before_publishing_the_terminal_depth():
    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    goal = np.arange(8, dtype=np.uint8)
    generators = np.arange(8, dtype=np.int32).reshape(1, 8).repeat(4, axis=0)
    for move in range(4):
        left = 2 * move
        generators[move, left:left + 2] = (left + 1, left)

    @jax.jit
    def score_ring(parents, weights):
        moves, target = weights
        return jnp.sum(jnp.take(parents, moves, axis=1) != target, axis=2).astype(jnp.float32)

    session = prepare_permutation_search(
        generators, goal, score_ring, (generators, goal), mesh=mesh,
        beam_width=7, max_steps=5, touch_bfs_radius=1, score_scale=1,
        score_max_q=8, interpret=True, solution_mode='collect', max_collected_solutions=3)
    histories = []
    for scramble, expected_status, raw_hits in (
            ((0, 1), 'collection_window', 4), ((1, 2, 3), 'collection_capacity', 6)):
        start = goal
        for move in scramble:
            start = start[generators[move]]
        epoch = session._session.pool.next_epoch
        result, solutions = session.search(start)
        assert result.status == expected_status
        assert result.depths_completed == result.published.depth == 1
        assert result.published.counts == (4,)
        assert result.round_state.solved.shape[-1] == 1024
        assert result.solved.attempted_by_rank == (raw_hits,)
        assert result.solved.overflow_by_rank == (False,)
        assert result.solved.hits == tuple(solution.path.hit for solution in solutions)
        history = result.published.history
        histories.append(history)
        prefix_moves = [history.read_entry(0, 0, parent).route_packed & 255 for parent in range(4)]
        np.testing.assert_array_equal(result.published.frontiers[0][:4, :8], start[generators[prefix_moves]])
        # The donor orders same-length hits by parent index and then move.
        expected = [(0, 1), (1, 0)] if len(scramble) == 2 else [
            (prefix, move, next(item for item in scramble if item not in (prefix, move)))
            for prefix in prefix_moves if prefix in scramble
            for move in scramble if move != prefix
        ][:3]
        assert [solution.path.moves for solution in solutions] == expected
        assert all(solution.replay.reached_goal for solution in solutions)
        assert session._session.pool.next_epoch == epoch + 2
        assert all(state == 'Free' for _, state in session._session.pool.snapshot())
    assert histories[0] is not histories[1]


def test_public_scalar_child_search_uses_bn_keys_and_replays_both_paths():
    from tpu_beam_search.stream1_architecture import Stream1Architecture
    from tpu_beam_search.stream1_inference import (
        make_jitted_stream1_inference, stream1_weights_from_pytorch_state_dict,
    )

    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    goal = np.arange(8, dtype=np.uint8)
    moves = np.tile(np.arange(8, dtype=np.int32), (4, 1))
    positions = np.arange(0, 8, 2)
    moves[np.arange(4), positions], moves[np.arange(4), positions + 1] = positions + 1, positions
    start = goal[moves[0]][moves[1]][moves[2]]

    # Each active swap contributes a distinct bit to the regression score.
    first = np.zeros((4, 64), np.float32)
    first[np.arange(4), positions * 8 + positions + 1] = 1
    identity = np.eye(4, dtype=np.float32)
    checkpoint = {'output_layer.weight': np.array([[0.25, 0.5, 1, 2]], np.float32),
                  'output_layer.bias': np.zeros(1, np.float32)}
    for linear, bn, kernel, bias, mean, scale, shift in (
            ('input_layer', 'bn1', first, 3, 3, 4, 1),
            ('hidden_layer', 'bn2', identity, 2, 3, 2, 0),
            ('residual_blocks.0.fc1', 'residual_blocks.0.bn1', identity, 5, 5, 2, 0),
            ('residual_blocks.0.fc2', 'residual_blocks.0.bn2', identity, 7, 7, 2, 0)):
        checkpoint[f'{linear}.weight'] = kernel
        for key, value in ((f'{linear}.bias', bias), (f'{bn}.running_mean', mean),
                           (f'{bn}.running_var', 4), (f'{bn}.weight', scale), (f'{bn}.bias', shift)):
            checkpoint[key] = np.full(4, value, np.float32)
    architecture = Stream1Architecture.from_pytorch_state_dict(
        checkpoint, STATE_LEN=8, STATE_STORAGE_LEN=8, NUM_CLASSES=8)
    weights = stream1_weights_from_pytorch_state_dict(checkpoint, architecture, BN_EPSILON=0)
    scorer = make_jitted_stream1_inference(
        architecture, bm=128, bk_input=128, bn_input=128, bk_hidden=128, bn_hidden=128,
        bk_residual=128, bn_residual=128, bk_output=128, bn_output=128, interpret=True)
    session = prepare_permutation_search(
        moves, goal, scorer, weights, mesh=mesh, beam_width=2, max_steps=3,
        score_mode='scalar_children', score_scale=1, score_max_q=15, interpret=True,
        rings_per_consume=2)
    prepared = session._session
    frontier = np.zeros(prepared.final_state_template.frontier.shape, np.uint8)
    frontier[0, 0, :goal.size] = start
    ring = prepared.calls.frontier_calls.producer(
        jax.device_put(frontier, prepared.final_state_template.frontier.sharding),
        jnp.array([1], jnp.uint32), jnp.array([0], jnp.uint32),
        prepared.weights, prepared.generators, prepared.central, prepared.zobrist, None, None)
    np.testing.assert_array_equal(ring.batch.words[0, 6, :4], [6, 5, 3, 15])
    np.testing.assert_array_equal(ring.batch.words[0, 7, :4], np.arange(4))

    result, solutions = session.search(start)
    assert result.status == 'stop' and result.published.depth == result.depths_completed == 2
    assert result.published.counts == (2,)
    history = result.published.history
    states = [start]
    for depth, expected in enumerate(([3, 5], [1, 2])):
        entries = [history.read_entry(0, depth, i) for i in range(2)]
        states = [states[entry.parent_idx][moves[entry.route_packed & 255]] for entry in entries]
        keys = (np.asarray(states)[:, positions] != goal[positions]) @ np.array([1, 2, 4, 8])
        np.testing.assert_array_equal(np.sort(keys), expected)
    np.testing.assert_array_equal(result.published.frontiers[0][:2, :goal.size], states)
    assert {solution.path.moves for solution in solutions} == {(2, 0, 1), (2, 1, 0)}
    assert all(solution.replay.reached_goal and solution.replay.final_state == tuple(goal)
               for solution in solutions)


def test_public_scalar_child_search_rejects_q_shaped_model_output():
    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    session = prepare_permutation_search(
        [[1, 0, 2], [0, 2, 1]], [0, 1, 2],
        lambda rows, _: jnp.zeros((rows.shape[0], 2), jnp.float32), (),
        mesh=mesh, beam_width=2, max_steps=2, score_mode='scalar_children', interpret=True)
    with pytest.raises(ValueError, match='scalar child scorer must return'):
        session.search([2, 0, 1])


def test_orbit_storage_selection_uses_width_and_alphabet_and_preserves_hashes(monkeypatch):
    from tpu_beam_search import beam_permutation_search as api

    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    monkeypatch.setattr(api, 'make_sharded_search_calls', lambda *a, **kw: kw)
    monkeypatch.setattr(api, 'prepare_sharded_search_session', lambda calls, **kw: kw)
    def prepare(width, alphabet, **options):
        # One long orbit, more positions than available ordinals, repeated labels.
        goal = (129 + np.arange(width) % alphabet).astype(np.uint8)
        generators = np.roll(np.arange(width), 1)[None]
        return prepare_permutation_search(
            generators, goal, lambda x, _: x[:, :1], (), mesh=mesh,
            beam_width=4096, max_steps=2, parents_per_slot=128, shard_count=1,
            score_scale=1, score_max_q=255, sparse_s2=False, **options)

    assert prepare(145, 32).geometry.frontier_arena_count == 1
    assert prepare(145, 33).geometry.frontier_arena_count == 2
    assert prepare(151, 32).geometry.frontier_arena_count == 2
    with pytest.raises(ValueError, match='five-bit'):
        prepare(145, 33, reuse_frontier=True)
    wide = prepare(140, 32, touch_bfs_radius=1)
    packed = prepare(140, 32, reuse_frontier=True, touch_bfs_radius=1)
    assert wide.geometry.frontier_arena_count == 2
    w = np.asarray(wide._session['zobrist']).reshape(4, 144, -1)
    p = np.asarray(packed._session['zobrist']).reshape(4, 160, -1)
    np.testing.assert_array_equal(w, p[:, :144])
    np.testing.assert_array_equal(p[:, 140:], 0)
    np.testing.assert_array_equal(packed._session['k1_neighborhood'].table.words,
                                  wide._session['k1_neighborhood'].table.words)
    # Only the packed plan can be admitted with this amount of memory.
    bound = packed.geometry.estimated_device_peak_bytes_per_rank
    assert bound < wide.geometry.estimated_device_peak_bytes_per_rank
    assert prepare(140, 32, hbm_budget_bytes=bound, touch_bfs_radius=1).geometry.frontier_arena_count == 1


@pytest.mark.parametrize('constrained', [False, True])
def test_paged_permutation_uses_real_action_ids_and_recovers_short_roots(tmp_path, monkeypatch, constrained):
    from tpu_beam_search.beam_paged_publication import recover_paged_depth

    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    # 129 has ordinal 0 in one orbit and 1 in the other. The physical
    # suffix is zero even though neither alphabet contains that label.
    goal = np.array([129, 130, 131, 132, 133, 128, 129], np.uint8)
    gen = np.tile(np.arange(len(goal), dtype=np.int32), (32, 1))
    gen[0, 5:] = [6, 5]
    gen[31, :5] = np.roll(gen[31, :5], 1)
    start = goal[gen[31]][gen[31]]

    def scorer(rows, weights):
        assert rows.shape[1] == len(goal)
        return jnp.zeros((rows.shape[0], len(gen)), dtype=jnp.uint32)

    if constrained:
        # Exercise the same wire as large parent domains without a giant arena.
        monkeypatch.setenv("TPUBS_EXPERIMENTAL_R8_HISTORY", "0")
    session = prepare_permutation_search(
        gen, goal, scorer, (), mesh=mesh, beam_width=5, max_steps=3,
        parents_per_slot=8, score_scale=1, score_max_q=1, sparse_s2=True,
        reuse_frontier=True, interpret=True)
    choices = []
    if constrained:
        from tpu_beam_search import beam_history_budget
        # At most 3*5 stored rows, plus one uncompressed pending export.
        free = 12 * session.geometry.frontier_capacity + 3 * 5 * 5
        monkeypatch.setattr(beam_history_budget, '_linux_free_bytes', lambda: free)
    result, solutions = session.search(start, history_directory=None if constrained else tmp_path,
                                       on_gather_choice=choices.append)
    if constrained:
        history = result.published.history
        assert history.directory is None
        assert [layer._data.nbytes for layer in history._layers[0]] == [3*5, 5*5]
    assert result.status == 'stop' and result.published.depth == 2
    # Even though the beam filled, it cannot provide one complete window.
    choice, = choices
    assert choice['input_depth'] == 2 and choice['selected'] == 'configured'
    assert solutions and tuple(solutions[0].path.moves) == (31, 31, 31)
    assert solutions[0].replay.reached_goal
    accepted = result.published
    assert accepted.counts == (5,)
    assert session.verify_frontier(start, accepted)['checked_links'] == 8
    rows = np.asarray(accepted.read_rank(0, np.arange(5)))
    assert np.all(rows[:, len(goal):] == 0)
    accepted.storage.arena.delete()
    rebuilt = recover_paged_depth(accepted, session._session.generators, mesh)
    np.testing.assert_array_equal(rebuilt.read_rank(0, np.arange(5)), rows)


def test_auto_hash_admission_uses_smaller_orbit_table_before_rejecting_beam():
    # A high global alphabet, but no orbit has a high/low column conflict.
    # Pin the physical geometry so that shrinking a window cannot hide a veto.
    goal = np.arange(100, 256, dtype=np.uint8)
    moves = np.tile(np.arange(len(goal), dtype=np.int32), (3, 1))
    for i, move in enumerate(moves):
        move[i:i+2] = [i+1, i]
    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))

    def prepare(**options):
        return prepare_permutation_search(
            moves, goal, lambda rows, _: jnp.zeros((len(rows), len(moves)), jnp.uint32),
            (), mesh=mesh, beam_width=6, max_steps=2, parents_per_slot=128, shard_count=1,
            rings_per_consume=1, score_scale=1, score_max_q=1, interpret=True, **options)

    sparse = prepare(sparse_s2=True)
    assert sparse.structure.delta_bytes < 4 * 160 * 256 * 4
    budget = sparse.geometry.estimated_device_peak_bytes_per_rank
    automatic = prepare(hbm_budget_bytes=budget)
    assert automatic.sparse_s2
    assert automatic.geometry.device_memory_phases == sparse.geometry.device_memory_phases
    with pytest.raises(ValueError):
        prepare(hbm_budget_bytes=budget, sparse_s2=False)


def test_partial_s2_tiles_preserve_the_last_action_and_the_next_slot():
    from tpu_beam_search.beam_candidate_ring import assemble_candidate_ring
    from tpu_beam_search.beam_stream2_batch import pallas_stream2_batch
    from tpu_beam_search.beam_stream2_sparse import (
        pallas_sparse_hash_goal_window, prepare_sparse_hash_inputs)

    # With 255 moves the first exactly aligned P would need 32640 slots.
    # The only solution in the last lane must still be found and replayed.
    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    goal = np.arange(16, dtype=np.uint8)
    moves = np.tile(goal.astype(np.int32), (255, 1))
    moves[-1, :2] = [1, 0]
    start = goal[moves[-1]]
    session = prepare_permutation_search(
        moves, goal, mesh=mesh, beam_width=2, max_steps=1, interpret=True)
    _check_admission(session.geometry, 255)
    assert session.geometry.max_live_candidates == 255
    result, paths = session.search(start)
    assert result.status == 'stop' and paths[0].path.moves == (254,)
    assert paths[0].replay.reached_goal

    # Two physically aligned S2 blocks must feed one contiguous S3 ring.
    table = np.random.default_rng(0).integers(2**32, size=(4, 16*16), dtype=np.uint32)
    plan = prepare_sparse_hash_inputs(moves, goal, table)
    states = jnp.asarray(np.tile(start, (1, 2, 1, 1)))
    counts = jnp.ones((1, 2), jnp.uint32)
    tiles = pallas_sparse_hash_goal_window(states, plan, counts, interpret=True)
    live = jnp.zeros((2, 128), jnp.uint32).at[:, 0].set(1)
    batches = tuple(pallas_stream2_batch(
        states[0, i], jnp.asarray(moves), jnp.asarray(goal), plan, counts[0, i:i+1],
        jnp.arange(255, dtype=jnp.uint32)[None], jnp.uint32([i, 0]), jnp.uint32([i*255]),
        sparse_hash_goal=tuple(x[0, i] for x in tiles), interpret=True)
        for i in range(2))
    ring = assemble_candidate_ring(
        batches, live, slot_candidate_capacity=255, move_count=255,
        candidate_capacity=512, interpret=True)
    np.testing.assert_array_equal(np.flatnonzero(ring.valid_mask), np.arange(510))
    np.testing.assert_array_equal(np.flatnonzero(ring.batch.found), [254, 509])
    np.testing.assert_array_equal(ring.batch.payload[0, :510], np.arange(510))
    np.testing.assert_array_equal(ring.batch.words[4, :510], np.arange(510) // 255)
    np.testing.assert_array_equal(ring.batch.words[7, :510], np.arange(510) % 255)
    np.testing.assert_array_equal(ring.batch.words[6, 510:], [0xffffffff, 0xffffffff])
    assert int(ring.error[0, 0]) == 0 and int(ring.live_count[0, 0]) == 510


def test_scalar_s2_pads_one_parent_tile_per_ring_before_admission():
    # One full producer window. Only Q scoring can fuse the sixteen
    # partial tiles. The two scorers must keep their original input ABI.
    mesh = jax.sharding.Mesh(np.asarray(jax.devices("cpu")[:1]), ("core",))
    goal = np.arange(64, dtype=np.uint8)
    generators = np.tile(np.arange(64, dtype=np.int32), (16, 1))
    for i, row in enumerate(generators):
        row[i], row[i + 1] = row[i + 1], row[i]

    def session(mode):
        def score(rows, weights):
            shape = (len(rows),) if mode == "scalar_children" else (len(rows), 16)
            return jnp.zeros(shape, dtype=jnp.uint32)
        return prepare_permutation_search(
            generators, goal, score, (), mesh=mesh, score_mode=mode, beam_width=128,
            max_steps=2, parents_per_slot=8, rings_per_consume=16, interpret=True)

    scalar, q = session("scalar_children"), session("parent_q")
    assert not scalar.sparse_s2 and q.sparse_s2
    assert q.geometry.work.hash_positions == 128 * (80 + 128)
    assert scalar.geometry.work.hash_positions == 2 * 128 * 80
    assert scalar.geometry.work.sparse_s2 is False and q.geometry.work.sparse_s2 is True
    assert q.structure.s2_positions(80, 8, 16) == (163840, 26624)
    assert scalar.structure.s2_positions(80, 8, 16, window_scorer=False) == (163840, 425984)
    # The tail ring reuses an existing result only on the scalar path.
    assert scalar.structure.s2_positions(80, 8, 16, window_scorer=False, rings=17) == (174080, 452608)
    assert q.structure.s2_positions(80, 8, 16, rings=17) == (327680, 53248)


def test_move_stable_equalities_reduce_corrections_without_merging_scores():
    from math import factorial
    from tpu_beam_search.beam_graph_structure import analyse_permutations
    from tpu_beam_search.beam_stream2_sparse import prepare_sparse_hash_inputs, pallas_sparse_hash_goal

    # Two synchronised cycles. The third named move also swaps the two
    # copies. Its child matches the first move, but it has a separate score.
    order = np.arange(16, dtype=np.int32).reshape(2, 8)
    left = np.roll(order, 1, axis=1)
    g = np.stack([left, np.roll(order, -1, axis=1), left[::-1]]).reshape(3, 16)
    goal = np.tile(np.array([255, 129, 0, 4, 7, 8, 13, 127], np.uint8), 2)
    graph = analyse_permutations(g, goal, state_width=16)
    assert graph.equal_positions and graph.fold_equal
    assert graph.state_upper_bound == factorial(8)
    assert graph.delta_positions == 16 and graph.effective_actions == 2
    invalid = goal.copy()
    invalid[[0, 1]] = invalid[[1, 0]]
    assert len(graph.orbits) == 1
    with pytest.raises(ValueError, match='positions must agree'):
        graph.check_start(invalid, goal)
    # Same alphabets and position count, one independent shift splits all pairs.
    broken = g.copy()
    broken[2, :8] = order[0]
    broken[2, 8:] = left[1]
    independent = analyse_permutations(broken, goal, state_width=16)
    assert not independent.equal_positions and independent.state_upper_bound == factorial(8) ** 2

    table = np.random.default_rng(13).integers(2**32, size=(4, 16, 256), dtype=np.uint32)
    keys = table.reshape(4, -1)
    raw = prepare_sparse_hash_inputs(g, goal, keys)
    plan = prepare_sparse_hash_inputs(g, goal, keys, _checked_equal=graph.equal_positions,
                                      _checked_graph=graph)
    assert raw.base_keys.shape[1] == 2 and plan.base_keys.shape[1] == 1
    assert graph.s2_high_xor not in (None, 0)  # 255 and 127 alias under a plain bit mask
    assert sum(b.sources.size for b in raw.buckets) == 48
    assert sum(b.sources.size for b in plan.buckets) == 16
    assert sum(x.nbytes for x in jax.tree.leaves(plan)) == graph.delta_bytes
    assert plan.move_count == 3 and plan.restore_order.tolist() == [0, 1, 0]
    # Cover the full orbit, including exact hits, high labels and inactive lanes.
    parents = np.stack([goal[np.roll(order, n, axis=1)].ravel() for n in range(8)] + [invalid])
    hashes, hit, live = map(np.asarray, pallas_sparse_hash_goal(
        jnp.asarray(parents), plan, jnp.uint32([8]), interpret=True))
    np.testing.assert_array_equal(np.flatnonzero(live), np.arange(24))
    for i, state in enumerate(parents[:8]):
        graph.check_start(state, goal)
        for move, row in enumerate(g):
            child, slot = state[row], 3 * i + move
            expected = np.bitwise_xor.reduce(table[:, np.arange(16), child], axis=1)
            np.testing.assert_array_equal(hashes[:, slot], expected)
            assert hit[0, slot] == np.array_equal(child, goal)
    assert not hashes[:, 24:].any() and not hit[:, 24:].any()


def test_conjugate_orbits_share_s2_only_after_label_and_named_edge_checks():
    from math import factorial
    from tpu_beam_search.beam_graph_structure import analyse_permutations
    from tpu_beam_search.beam_stream2_sparse import pallas_sparse_hash_goal

    # Two clocks advance by the same named odd steps. Position order,
    # byte encoding and repeated labels all matter. Every common depth
    # permits at most eight rotations, instead of the product 8*8.
    ids = np.arange(16, dtype=np.int32)
    rng = np.random.default_rng(13)
    image = rng.permutation(ids) + len(ids)
    moves = np.empty((3, 32), np.int32)
    for row, step in zip(moves, (1, -1, 3), strict=True):
        row[ids] = np.roll(ids, step)
        row[image] = np.roll(image, step)
    goal = np.zeros(32, np.uint8)
    goal[ids] = np.r_[np.arange(15), 0]
    goal[image] = np.r_[np.arange(127, 141), 255, 127]
    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    session = prepare_permutation_search(
        moves, goal, lambda rows, _: jnp.zeros((len(rows), 3), jnp.uint32), (),
        mesh=mesh, beam_width=128, max_steps=20, parents_per_slot=128, shard_count=1,
        score_scale=1, score_max_q=1, interpret=True, zobrist_seed=13)
    graph, plan = session.structure, session._session.zobrist
    assert session.sparse_s2 and graph.fold_aligned and not graph.equal_positions
    # Each column's three distinct sources require at least two
    # corrections. One named basis uses 8 + 16 + 16 padded lanes.
    # A tied optimal assignment may save even the padding of the first.
    assert 2 * len(ids) <= graph.delta_positions <= 8 + 2 * len(ids)
    assert graph.reference_move is not None or graph.reference_permutation
    assert graph.state_upper_bound == factorial(16) // 2 and graph.max_layer_states == 8
    assert graph.s2_high_xor not in (None, 0)
    assert sum(x.nbytes for x in jax.tree.leaves(plan)) == graph.delta_bytes
    wrong = goal.copy()
    wrong[image] = np.roll(wrong[image], 1)
    with pytest.raises(ValueError, match="aligned orbits"):
        session.search(wrong)
    starts = np.stack([goal[np.roll(ids, i)] for i in ids])
    parents = np.zeros((len(ids) + 1, 48), np.uint8)
    parents[:-1, ids] = starts
    parents[:-1, image] = np.stack([np.roll(goal[image], i) for i in ids])
    table = np.random.default_rng(13).integers(2**32, size=(4, 48, 256), dtype=np.uint32)
    hashes, hits, live = map(np.asarray, pallas_sparse_hash_goal(
        jnp.asarray(parents), plan, jnp.uint32([16]), interpret=True))
    np.testing.assert_array_equal(np.flatnonzero(live), np.arange(48))
    for i, parent in enumerate(parents[:-1, :32]):
        graph.check_start(parent, goal)
        for m, move in enumerate(moves):
            child = parent[move]
            expected = np.bitwise_xor.reduce(table[:, np.arange(32), child], axis=1)
            np.testing.assert_array_equal(hashes[:, 3*i+m], expected)
            assert hits[0, 3*i+m] == np.array_equal(child, goal)
    # Isomorphic unlabelled cycles cannot justify merging named actions.
    moves[2, image] = np.roll(image, 5)
    independent = analyse_permutations(moves, goal, state_width=48)
    assert not independent.aligned_orbits and independent.max_layer_states == 64


def test_common_action_is_removed_only_from_static_s2_tables():
    from tpu_beam_search.beam_stream2_sparse import pallas_sparse_hash_goal

    # Every generator moves all 120 positions, yet they are identical up
    # to individual swaps. A non-involutive base exposes direction errors.
    base = np.roll(np.arange(120, dtype=np.int32), 11)
    generators = np.tile(base, (8, 1))
    for i in range(1, len(generators)):
        generators[i, [2*i, 2*i+1]] = generators[i, [2*i+1, 2*i]]
    goal = np.arange(120, dtype=np.uint8)
    goal[-1] = 128  # low columns 0..118 used. The only safe shared mask is 119.
    mesh = jax.sharding.Mesh(np.asarray(jax.devices('cpu')[:1]), ('core',))
    session = prepare_permutation_search(
        generators, goal, lambda rows, _: jnp.zeros((len(rows), 8), jnp.uint32), (),
        mesh=mesh, beam_width=128, max_steps=2, parents_per_slot=128, shard_count=1,
        score_scale=1, score_max_q=1, interpret=True, zobrist_seed=13)
    graph = session.structure
    assert graph.supports == (120,) * 8
    assert session.sparse_s2 and graph.reference_move == 0
    from tpu_beam_search.beam_graph_structure import analyse_permutations
    single = np.roll(np.arange(129, dtype=np.int32), 1)[None, :]
    assert analyse_permutations(single, np.arange(129, dtype=np.uint8),
                                state_width=144).s2_high_xor is None
    assert graph.s2_positions(128, 128, 1) == (128 * 1024, 128 * 192)
    plan = session._session.zobrist
    assert sum(x.nbytes for x in jax.tree.leaves(plan)) == graph.delta_bytes
    np.testing.assert_array_equal(np.asarray(session._session.generators)[:, :120], generators)
    assert graph.s2_high_xor == 119 and plan.base_keys.shape[1] == 1
    table = np.random.default_rng(13).integers(2**32, size=(4, 128, 129), dtype=np.uint32)
    starts = np.stack([goal[np.argsort(row)] for row in generators])
    parents = np.pad(starts, ((0, 1), (0, 8)))
    hashes, hit, live = map(np.asarray, pallas_sparse_hash_goal(
        jnp.asarray(parents), plan, jnp.uint32([8]), interpret=True))
    np.testing.assert_array_equal(np.flatnonzero(live), np.arange(64))
    for i, parent in enumerate(starts):
        for move, row in enumerate(generators):
            child = parent[row]
            expected = np.bitwise_xor.reduce(table[:, np.arange(120), child], axis=1)
            np.testing.assert_array_equal(hashes[:, i * 8 + move], expected)
            assert hit[0, i * 8 + move] == (move == i)
    assert not hashes[:, 64:].any() and not hit[:, 64:].any()

    # The first orbit forbids masks 0..63 and the second 64..127.
    # Aligned copies must still use their own original Zobrist columns.
    ids = np.arange(16, dtype=np.int32)
    cycles = np.stack([np.roll(ids, step) for step in (1, -1, 3)])
    moves = np.column_stack((cycles, cycles + 16))
    target = np.r_[0:8, 128:192:8, 8:16, 255:192:-8].astype(np.uint8)
    search = prepare_permutation_search(
        moves, target, mesh=mesh, beam_width=128, max_steps=2,
        parents_per_slot=128, shard_count=1, interpret=True, zobrist_seed=13)
    graph, plan = search.structure, search._session.zobrist
    assert search.sparse_s2 and graph.fold_aligned and plan.base_keys.shape[1] == 1
    assert sum(x.nbytes for x in jax.tree.leaves(plan)) == graph.delta_bytes
    starts = target[np.argsort(moves, axis=1)]
    parents = np.pad(starts, ((0, 1), (0, 16)))
    hashes, hit, live = map(np.asarray, pallas_sparse_hash_goal(
        jnp.asarray(parents), plan, jnp.uint32([3]), interpret=True))
    table = np.random.default_rng(13).integers(2**32, size=(4, 48, 256), dtype=np.uint32)
    children = starts[:, moves].reshape(-1, 32)
    expected = np.bitwise_xor.reduce(table[:, np.arange(32), children], axis=-1)
    np.testing.assert_array_equal(np.flatnonzero(live), np.arange(len(children)))
    np.testing.assert_array_equal(hashes[:, :len(children)], expected)
    np.testing.assert_array_equal(hit[0, :len(children)], (children == target).all(axis=1))

    # Two coupled copies, three different support widths. The common
    # cycle itself is absent. Each position votes for it twice out of
    # three. Best named basis costs 8+24+32, the assignment 8+16+24.
    common = np.roll(np.arange(48, dtype=np.int32), 1)
    raw = np.tile(common, (3, 1))
    for row, a, b in zip(raw, (0, 8, 24), (8, 24, 48), strict=True):
        row[a:b] = np.roll(row[a:b], 1)
    moves = np.column_stack((raw, raw + 48))
    target = np.tile(np.r_[np.arange(47, dtype=np.uint8), np.uint8(128)], 2)
    search = prepare_permutation_search(
        moves, target, lambda rows, _: jnp.zeros((len(rows), 3), jnp.uint32), (),
        mesh=mesh, beam_width=128, max_steps=2, parents_per_slot=128, shard_count=1,
        score_scale=1, score_max_q=1, interpret=True, zobrist_seed=13)
    graph, plan = search.structure, search._session.zobrist
    assert graph.fold_equal and search.sparse_s2
    assert graph.reference_permutation == tuple(np.r_[common, common + 48])
    assert graph.delta_positions == 48 and [b.sources.shape[1] for b in plan.buckets] == [8, 16, 24]
    assert sum(x.nbytes for x in jax.tree.leaves(plan)) == graph.delta_bytes
    table = np.random.default_rng(13).integers(2**32, size=(4, 112, 129), dtype=np.uint32)
    starts = np.stack([target[np.argsort(g)] for g in moves])
    parents = np.pad(starts, ((0, 1), (0, 16)))
    h, hits, live = map(np.asarray, pallas_sparse_hash_goal(
        jnp.asarray(parents), plan, jnp.uint32([3]), interpret=True))
    np.testing.assert_array_equal(np.flatnonzero(live), np.arange(9))
    for i, parent in enumerate(starts):
        for j, g in enumerate(moves):
            child = parent[g]
            np.testing.assert_array_equal(h[:, 3*i+j], np.bitwise_xor.reduce(
                table[:, np.arange(96), child], axis=1))
            assert hits[0, 3*i+j] == np.array_equal(child, target)


def test_common_depth_images_size_work_and_history_without_changing_beam():
    from math import factorial
    from tpu_beam_search.beam_graph_structure import analyse_permutations
    from tpu_beam_search.beam_history_budget import _choose
    from tpu_beam_search.beam_search_geometry import _full_layer_limit

    # Translations by 1, 5, 9 all advance the same residue modulo four.
    # All twelve translations occur over time, only three on any one layer.
    goal = np.arange(12, dtype=np.uint8)
    moves = np.array([(goal + step) % 12 for step in (1, 5, 9)])
    graph = analyse_permutations(moves, goal, state_width=16)
    assert graph.state_upper_bound == factorial(12)
    assert graph.max_layer_states == 3
    assert _full_layer_limit(4, 3, 100, graph) == 0
    beam = 1 << 20
    plan = plan_permutation_search_geometry(rank_count=1, beam_width=beam,
        move_count=3, state_width=16, structure=graph)
    assert plan.frontier_capacity == plan.beam_width == beam
    assert plan.work.rings == plan.rings_per_consume == 1
    assert plan.work.padded_parents == 3
    assert (plan.max_live_candidates, plan.candidate_capacity) == (9, 128)
    assert graph.s2_positions(16, 3, 2)[0] == 2 * 128 * 16
    assert _choose(plan, actions=3, depth=100, explicit=False, ram=None,
                   disk=None, structure=graph).max_rows == 300

    # The two swaps of blocks do not commute. At depth two both blocks
    # can reverse independently, so the one-point bound would be unsafe.
    moves = np.array([[2, 3, 0, 1], [2, 3, 1, 0]])
    graph = analyse_permutations(moves, goal[:4], state_width=16)
    assert graph.max_layer_states == len({tuple(a[b]) for a in moves for b in moves}) == 4
    from tpu_beam_search.beam_graph_structure import layer_bounds
    assert not graph.commuting
    assert layer_bounds(4, 2, 2, graph).last == 4

    # A single word advances nine cycles. All d+1 exponents d..2d
    # differ below their joint period. A repeated action still has its
    # own labelled slot and no effect on the count of distinct images.
    lengths = (2, 3, 5, 7, 11, 13, 17, 19, 23)
    labels = np.arange(sum(lengths), dtype=np.uint8)
    shift = np.concatenate([np.roll(part, 1) for part in
                            np.split(labels, np.cumsum(lengths)[:-1])])
    graph = analyse_permutations(np.stack([shift, shift[shift], shift]), labels, state_width=112)
    assert graph.commuting and graph.action_images == 2
    assert graph.max_layer_states > beam
    limited = plan_permutation_search_geometry(rank_count=1, beam_width=beam,
        move_count=3, state_width=112, structure=graph, forward_depth=111)
    assert limited.beam_width == beam
    assert limited.work.live_parents_upper_bound == 111
    assert _full_layer_limit(beam, 3, 111, graph) == 0
    assert _choose(limited, actions=3, depth=111, explicit=False, ram=None,
                   disk=None, structure=graph).max_rows == sum(range(2, 113))
    # A long horizon must count the capped tail without enumeration.
    assert layer_bounds(4, 3, 10**12, graph).history_rows == 2 + 3 + 4 * (10**12 - 2)


def test_orbits_bound_growth_without_dropping_labelled_actions():
    from tpu_beam_search.beam_graph_structure import analyse_permutations
    from tpu_beam_search.beam_search_geometry import _full_layer_limit

    g = np.array([[1, 0, 2, 3, 4], [1, 0, 3, 2, 4], [0, 1, 3, 2, 4]])
    goal = np.array([0, 1, 1, 1, 2], np.uint8)
    graph = analyse_permutations(g, goal, state_width=16)
    assert graph.orbits == ((0, 1), (2, 3), (4,))
    assert graph.state_upper_bound == graph.effective_actions == 2
    assert graph.supports == (2, 4, 2)
    from tpu_beam_search.beam_stream2_sparse import prepare_sparse_hash_inputs, pallas_sparse_hash_goal
    from tpu_beam_search.cli import _hamming_targets, _hamming_q
    from tpu_beam_search.beam_history_budget import _choose

    padded = np.tile(np.arange(16, dtype=np.int32), (3, 1))
    padded[:, :5] = g
    root = np.pad(goal, (0, 11))
    table = np.random.default_rng(13).integers(2**32, size=(4, 16, 3), dtype=np.uint32)
    saved = padded.copy()
    raw = prepare_sparse_hash_inputs(padded, root, table.reshape(4, -1))
    assert sum(len(b.sources) for b in raw.buckets) == 3
    sparse = prepare_sparse_hash_inputs(padded, root, table.reshape(4, -1),
                                        _checked_fixed=graph.fixed_positions)
    assert sum(len(b.sources) for b in sparse.buckets) == 2
    assert sparse.move_count == 3 and sparse.restore_order.tolist() == [0, 0, 1]
    assert sum(x.nbytes for x in jax.tree.leaves(sparse)) == graph.delta_bytes
    np.testing.assert_array_equal(padded, saved)
    parents = np.stack([root[padded[1]], root, root])
    h, hit, live = map(np.asarray, pallas_sparse_hash_goal(
        jnp.asarray(parents), sparse, jnp.uint32([2]), interpret=True))
    np.testing.assert_array_equal(np.flatnonzero(live), np.arange(6))
    for parent in range(2):
        for move in range(3):
            child = parents[parent, padded[move]]
            pos = 3 * parent + move
            np.testing.assert_array_equal(h[:, pos], np.bitwise_xor.reduce(
                table[:, np.arange(16), child], axis=1))
            assert hit[0, pos] == np.array_equal(child, root)
    assert not (h[:, 6:].any() or hit[:, 6:].any())
    # Hamming-equivalent actions need not generate equal child bytes.
    labels = np.asarray([1, 1, 0], np.uint8)
    actions = np.array([[0, 1, 2], [1, 0, 2], [1, 2, 0]])
    states = np.array([[1, 0, 1], [0, 1, 1]], np.uint8)
    weights = _hamming_targets(actions, labels)
    assert len(weights[0]) == 2 and not np.array_equal(states[:, actions[0]], states[:, actions[1]])
    assert weights.reference is None
    np.testing.assert_array_equal(_hamming_q(jnp.asarray(states), weights),
                                  np.count_nonzero(states[:, actions] != labels, axis=2))
    # Inverse direction matters for the cycle. Include unequal supports,
    # a duplicate action, an identity and the largest legal byte index.
    goal256 = np.arange(256, dtype=np.uint8)
    moves = np.tile(goal256.astype(np.int32), (131, 1))
    for i in range(128):
        moves[i, 2*i:2*i+2] = [2*i+1, 2*i]
    moves[-2, [0, 7, 255]] = [7, 255, 0]
    moves[-1] = moves[0]
    sparse_q = _hamming_targets(moves, goal256)
    assert sparse_q.columns.max() == 255
    assert sparse_q.work(256)['comparisons'] == 256 + 2 * 130 * 3
    inputs = np.stack([goal256, goal256[::-1], goal256[moves[0]], goal256[moves[-2]]])
    actual = jax.jit(_hamming_q)(jnp.asarray(inputs), sparse_q)
    np.testing.assert_array_equal(actual, np.count_nonzero(inputs[:, moves] != goal256, axis=2))

    # One global permutation should not inflate every local comparison.
    # A repeated action checks composition with the original restore table.
    labels64 = np.arange(64, dtype=np.uint8)
    local = np.tile(labels64.astype(np.int32), (8, 1))
    for i in range(len(local)):
        local[i, 2*i:2*i+2] = [2*i+1, 2*i]
    wide = np.roll(labels64, 1)[None, :]
    actions64 = np.concatenate((local[:4], wide, local[4:], local[:1]))
    mixed = _hamming_targets(actions64, labels64)
    work = mixed.work(64)
    assert (work["method"], work["delta_targets"], work["dense_targets"]) == ("mixed", 8, 1)
    assert work["comparisons"] == 2 * 64 + 2 * 8 * 2
    assert work["table_bytes"] == sum(x.nbytes for x in jax.tree.leaves(mixed)) == 200
    parents64 = np.stack((labels64, labels64[::-1], labels64[local[1]], np.roll(labels64, -1)))
    np.testing.assert_array_equal(jax.jit(_hamming_q)(jnp.asarray(parents64), mixed),
                                  np.count_nonzero(parents64[:, actions64] != labels64, axis=2))
    # Leading outlier with no duplicates can retain order without a gather.
    ordered = np.concatenate((wide, local))
    direct = _hamming_targets(ordered, labels64)
    assert direct.restore is None and direct.work(64)["table_bytes"] == 160
    np.testing.assert_array_equal(_hamming_q(jnp.asarray(parents64), direct),
                                  np.count_nonzero(parents64[:, ordered] != labels64, axis=2))
    plan = plan_permutation_search_geometry(rank_count=1, beam_width=1 << 20,
                                            move_count=3, state_width=16)
    assert _choose(plan, actions=3, depth=100, explicit=False, ram=None, disk=None,
                   structure=graph).max_rows == 200
    assert _full_layer_limit(3, 3, 200, graph) == 0
    assert _full_layer_limit(2, 3, 3, graph) == 2
    graph.check_start(goal[g[1]], goal)
    with pytest.raises(ValueError, match='orbit'):
        graph.check_start(np.array([0, 1, 1, 2, 1], np.uint8), goal)


def test_paired_cost_accounts_for_covariance_and_rules_out_expensive_pilots():
    from tpu_beam_search.beam_decision import expected_product_range, paired_posterior
    # Uniform marginals of different sizes. With two reader gains (-1,3)
    # and three workloads (0,1,5), the six equal masses yield -8/6 or 32/6.
    assert expected_product_range([3, -1], [1, 0, 5]) == (-8 / 6, 32 / 6)
    # W is uniform on [0,1]. Gain = 3W - (1-W), mean 1 and variance 4/3.
    post = paired_posterior([3, -1])
    assert post.expected_gain_seconds == 1
    assert post.posterior_sd_seconds ** 2 == pytest.approx(4/3)
    assert post.rule_out_probe(1) and not post.rule_out_probe(0)
    assert not paired_posterior([3]).rule_out_probe(1)
    # Perfect information about the mean could help here. Another
    # measurement cannot change the winner, including after observing -1.
    from tpu_beam_search.beam_decision import next_paired_probe
    trial = next_paired_probe({"ready": [(-1., 0., 8.), (3., 0., 8.)]}, 80)["ready"]
    assert trial.direct_value == trial.after_measurement == 80.
    assert trial.net_value == -8.
