import jax
import numpy as np
import pytest

from tpu_beam_search.beam_final_birth_placement import plan_final_birth_routes


@pytest.mark.parametrize("count", [0, 262_144])
def test_balanced_births_do_not_move_even_when_owner_differs(count):
    # Each winner was deduplicated at the next rank after its birth.
    winners = np.zeros((2, 4, 4), dtype=np.uint32)
    winners[0, [1, 2, 3, 0], np.arange(4)] = count
    quotas = np.full(4, count, dtype=np.uint32)

    routes, bases = jax.jit(plan_final_birth_routes)(winners, quotas)

    expected_bases = np.array([
        [[0, 0, 0, 0], [0, 0, 0, 1], [1, 0, 0, 1], [1, 1, 0, 1]],
        [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]],
    ], dtype=np.uint32) * np.uint32(count)
    np.testing.assert_array_equal(routes, np.diag(quotas))
    np.testing.assert_array_equal(bases, expected_bases)


def test_surplus_births_consume_shared_target_room_across_score_phases():
    # Counts from MultiGPUBeamSearch's staged_stripes fixture. Births 0 and
    # 2 compete for space at rank 3, and dedup rank 2 is empty in both phases.
    winners = np.array([
        [[3, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]],
        [[1, 0, 1, 0], [0, 0, 1, 0], [0, 0, 0, 0], [1, 0, 2, 0]],
    ], dtype=np.uint32)
    quotas = np.full(4, 3, dtype=np.uint32)

    routes, bases = jax.jit(plan_final_birth_routes)(winners, quotas)

    np.testing.assert_array_equal(routes, [
        [3, 3, 0, 1], [0, 0, 0, 0], [0, 0, 3, 2], [0, 0, 0, 0],
    ])
    np.testing.assert_array_equal(bases, [
        [[0, 0, 0, 0], [3, 0, 0, 0], [3, 2, 0, 0], [3, 2, 0, 0]],
        [[3, 2, 1, 0], [3, 3, 2, 0], [3, 3, 3, 0], [3, 3, 3, 0]],
    ])


def test_birth_quota_precedes_low_numbered_targets_with_asymmetric_quotas():
    # Birth 3 keeps its first two winners, then sends two each to 0 and 1.
    # Some earlier rows already contribute winners from births 0 and 2.
    winners = np.array([
        [[1, 0, 1, 1], [0, 0, 0, 2], [0, 0, 0, 0], [0, 0, 0, 1]],
        [[0, 0, 0, 2], [0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
    ], dtype=np.uint32)
    quotas = np.array([3, 2, 2, 2], dtype=np.uint32)

    lowered = jax.jit(plan_final_birth_routes).lower(winners, quotas)
    routes, bases = lowered.compile()(winners, quotas)

    assert routes.dtype == bases.dtype == np.uint32
    np.testing.assert_array_equal(routes, [
        [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 2, 0], [2, 2, 0, 2],
    ])
    np.testing.assert_array_equal(bases, [
        [[0, 0, 0, 0], [1, 0, 1, 1], [2, 0, 1, 2], [2, 0, 1, 2]],
        [[3, 0, 1, 2], [3, 2, 1, 2], [3, 2, 2, 2], [3, 2, 2, 2]],
    ])


def test_paged_routing_short_prefix_and_one_owner_overflow(monkeypatch):
    from types import SimpleNamespace
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from tpu_beam_search import beam_final_depth
    from tpu_beam_search.beam_frontier_scheduler import candidate_round_state_specs

    devices = jax.devices('cpu')[:8]
    if len(devices) != 8:
        pytest.skip('requires eight CPU devices to exercise the rank collective')
    mesh = Mesh(np.asarray(devices), ('core',))
    observed = []
    prepare = beam_final_depth.pallas_final_delivery_plan

    def observe(rows, *args, **kwargs):
        if not kwargs['reuse_packed']:
            width = rows.shape[1]
            jax.debug.callback(lambda r: observed.append((int(r), width)),
                               jax.lax.axis_index('core'))
        return prepare(rows, *args, **kwargs)

    monkeypatch.setattr(beam_final_depth, 'pallas_final_delivery_plan', observe)
    width = 512
    final = beam_final_depth.make_sharded_final_depth_call(
        mesh, SimpleNamespace(freeze_final_resident=object()),
        state_specs=candidate_round_state_specs(), state_len=150, move_count=30,
        max_beam_count=width, final_birth_placement=True, paged_capacity=128, interpret=True)
    for count, routed_width in ((128, 128), (129, width)):
        # Only owner 7 crosses the short boundary. The two score phases
        # share births and inactive request lanes contain poisoned words.
        packed = np.full((8, 6, width), 0xa5a5a5a5, np.uint32)
        packed[:, 5] = 0
        lane = np.arange(count, dtype=np.uint32)
        packed[7, :, :count] = [lane + 7, lane + 9, ((lane % 3) << 16) | (7 << 8) | (lane % 30),
                                lane, lane * 0, lane * 0 + 1]
        keep = np.zeros((2, 128), np.uint32)
        keep[0, 0] = count
        counts = np.zeros_like(keep)
        counts[:, 7] = (39, count - 39)
        error = np.zeros((8, 1, 128), np.uint32)
        routed, targets = final.paged_routing(packed, keep, error, counts)
        private = jax.device_put(packed.copy(), NamedSharding(mesh, P('core', None, None)))
        full, full_targets = final.owned_paged_routing(private, keep, error, counts)
        np.testing.assert_array_equal(routed[4], 0)
        np.testing.assert_array_equal(routed[0].words, full[0].words[:, :4])
        np.testing.assert_array_equal(routed[0].ordinals, full[0].ordinals)
        np.testing.assert_array_equal(routed[0].ordinals[7, 0, count:], width)
        jax.tree.map(np.testing.assert_array_equal, (routed[1:], targets), (full[1:], full_targets))
        jax.effects_barrier()
        assert sorted(observed) == [(r, routed_width) for r in range(8)]
        observed.clear()


@pytest.mark.parametrize("joint_history", [False, True])
def test_four_cpu_ranks_prepare_donor_placement_and_reject_invalid_birth(joint_history):
    from types import SimpleNamespace

    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from tpu_beam_search.beam_final_chunk import IndexedFinalPayload, pallas_pack_final_chunk
    from tpu_beam_search.beam_final_delivery import pallas_final_delivery_plan
    from tpu_beam_search.beam_final_delivery_exchange import pallas_prepare_delivery_exchange
    from tpu_beam_search.beam_final_depth import make_sharded_final_depth_call
    from tpu_beam_search.beam_final_live_tiles import OWNED_ORDINAL_INVALID, OWNED_ORDINAL_PAD
    from tpu_beam_search.beam_frontier_scheduler import candidate_round_state_specs

    devices = jax.devices('cpu')[:4]
    if len(devices) != 4:
        pytest.skip('requires four CPU devices to exercise the rank collective')
    mesh = Mesh(np.asarray(devices), ('core',))

    # Donor staged_stripes, with each owner's accepted equal row appended to
    # its less row. IDs 11, 9, 12 must stay in that order on target 3 even
    # though their births are 2, 0, 2. Rank 2 selects no records at all.
    selected = ((1, 2, 3, 7, 8), (4, 5, 10), (), (6, 11, 9, 12))
    # Rank 3 has a less record and an equal record for birth 2 on either
    # side of a tile boundary. All other slots carry poisoned padding.
    input_lanes = ((0, 31, 127, 129, 255), (127, 128, 240), (), (127, 128, 170, 255))
    width = 256
    births = (None, 0, 0, 0, 0, 0, 2, 2, 0, 0, 2, 2, 2)
    placed = ((1, 2, 3), (4, 5, 8), (6, 7, 10), (11, 9, 12))
    target_slot = {ident: (target, slot) for target, row in enumerate(placed)
                   for slot, ident in enumerate(row)}
    # Global tie ordinals follow dedup rows, so logical IDs 11,9 and 10
    # cannot be used directly as the packed global ordinal in the equal row.
    ordinal = {ident: index for index, ident in
               enumerate((1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 9, 12))}
    packed = np.full((4, 11, width), 0xA5A5A5A5, dtype=np.uint32)
    packed[:, 10, :] = 0
    counts = np.zeros((2, 128), dtype=np.uint32)
    counts[:, :4] = [[3, 2, 0, 1], [2, 1, 0, 5]]
    keep = np.zeros((2, 128), dtype=np.uint32)
    keep[0, 0] = 12
    error = np.zeros((1, 128), dtype=np.uint32)
    expected_requests = np.zeros((4, 4, width), dtype=np.uint32)
    expected_history = np.zeros((4, 5, width), dtype=np.uint32)
    expected_sources = np.zeros((4, 1, width), dtype=np.uint32)
    expected_targets = np.zeros_like(expected_sources)
    for owner, row in enumerate(selected):
        for lane, ident in zip(input_lanes[owner], row, strict=True):
            birth = births[ident]
            destination, slot = target_slot[ident]
            low, high, move = 0xFF000000 + ident, 0xABCD0000 + ident, ident % 3
            route = (birth << 16) | (owner << 8) | move
            packed[owner, :, lane] = [ident, 0, 0, 0, low, high, 16 if ident <= 6 else 24,
                                      route, ordinal[ident], 0, 1]
            expected_requests[owner, :, lane] = [low, high, slot, (move << 16) | destination]
            expected_history[owner, :, lane] = [low, high, route, slot, 1]
            expected_sources[owner, 0, lane] = birth
            expected_targets[owner, 0, lane] = destination

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=(P('core'), P(), P(), P()),
                   out_specs=(P('core'), P('core')), check_vma=False)
    def run(packed, keep, counts, error):
        plan = pallas_final_delivery_plan(
            packed[0], keep, error, world_size=4, birth_counts=counts,
            history_from_requests=joint_history, interpret=True)
        prepared = pallas_prepare_delivery_exchange(
            plan, world_size=4, include_balance_intervals=joint_history, interpret=True)
        return jax.tree.map(lambda value: value[None], (plan, prepared))

    executables = {}

    def compare_owned_projection(projection, reference_plan, reference_routing):
        cpu_sharding = NamedSharding(mesh, P('core', None, None))
        private = jax.device_put(projection, cpu_sharding)
        status = jax.device_put(np.broadcast_to(error, (4, *error.shape)).copy(), cpu_sharding)
        args = private, keep, status, counts
        planes = projection.shape[1]
        if planes not in executables:
            own = final.owned_paged_routing.lower(*args).compile()
            assert own.memory_analysis().alias_size_in_bytes == projection[0].nbytes
            executables[planes] = own
        own = executables[planes]
        routed, targets = jax.block_until_ready(own(*args))
        assert private.is_deleted() and not status.is_deleted()
        np.testing.assert_array_equal(targets, reference_plan.target_counts[0])

        requests, *controls = routed
        source, *source_controls = reference_routing
        assert requests.words.shape == projection.shape
        if planes == 6:
            np.testing.assert_array_equal(requests.words[:, 4:], 0)
        np.testing.assert_array_equal(requests.words[:, :4], source.words)
        np.testing.assert_array_equal(requests.ordinals, source.ordinals)
        jax.tree.map(np.testing.assert_array_equal, controls, source_controls)

        for intervals in (1, 5):
            wire = pack(requests.words, requests.ordinals, routed[intervals], routed[4])
            expected = pack(source.words, source.ordinals, reference_routing[intervals], reference_routing[4])
            jax.tree.map(np.testing.assert_array_equal, wire, expected)

    def compare_owned_routing(packed, reference_plan, reference_routing):
        wide = packed[:, [4, 5, 7, 8, 9, 10]]
        compact = wide[:, :4].copy()
        compact[:, 3] = np.where(wide[:, 5] == 0, np.uint32(OWNED_ORDINAL_PAD),
            np.where((wide[:, 4] != 0) | (wide[:, 3] >= 1 << 31),
                     np.uint32(OWNED_ORDINAL_INVALID), wide[:, 3]))
        compare_owned_projection(wide, reference_plan, reference_routing)
        compare_owned_projection(compact, reference_plan, reference_routing)

    if joint_history:
        final = make_sharded_final_depth_call(
            mesh, SimpleNamespace(freeze_final_resident=object()),
            state_specs=candidate_round_state_specs(), state_len=150, move_count=30,
            max_beam_count=12, final_birth_placement=True, paged_capacity=128, interpret=True)

        @jax.jit
        @jax.shard_map(mesh=mesh, in_specs=(P('core'),) * 4,
                       out_specs=(P('core'), P('core')), check_vma=False)
        def pack(words, ordinals, intervals, status):
            wire, control = pallas_pack_final_chunk(
                IndexedFinalPayload(words[0], ordinals[0]), intervals[0],
                jnp.array([0], jnp.uint32), world_size=4, prior_error=status[0], interpret=True)
            return wire[None], control[None]

    plan, prepared = run(packed, keep, counts, error)
    np.testing.assert_array_equal(plan.requests, expected_requests)
    np.testing.assert_array_equal(plan.sources, expected_sources)
    np.testing.assert_array_equal(plan.valid[:, 0], expected_history[:, 4])
    np.testing.assert_array_equal(plan.destinations, expected_targets)
    np.testing.assert_array_equal(plan.boundaries[:, 0, :5], [[0, 3, 6, 9, 12]] * 4)
    np.testing.assert_array_equal(plan.target_counts[:, 0, :4], [[3, 3, 3, 3]] * 4)
    np.testing.assert_array_equal(plan.error, 0)
    grouped_requests, request_intervals, grouped_history, history_intervals, prepared_error = prepared[:5]
    np.testing.assert_array_equal(prepared_error, 0)
    streams = []
    if joint_history:
        compare_owned_routing(packed, plan, prepared)
        assert plan.request_placement is not None
        assert plan.history is grouped_history is None
        np.testing.assert_array_equal(history_intervals, 0)
        np.testing.assert_array_equal(grouped_requests.words, expected_requests)
        for owner, lanes in enumerate(input_lanes):
            slots = np.asarray(lanes, np.int32)
            keys = expected_sources[owner, 0, slots]
            ordered = slots[np.argsort(keys, kind='stable')]
            np.testing.assert_array_equal(grouped_requests.ordinals[owner, 0, :len(lanes)], ordered)
            np.testing.assert_array_equal(grouped_requests.ordinals[owner, 0, len(lanes):], width)
            peer_counts = np.bincount(keys, minlength=4)
            np.testing.assert_array_equal(request_intervals[owner, 0, :4], peer_counts.cumsum() - peer_counts)
            np.testing.assert_array_equal(request_intervals[owner, 1, :4], peer_counts)
    else:
        assert plan.request_placement is None
        np.testing.assert_array_equal(plan.history, expected_history)
        streams.append((grouped_requests, request_intervals, expected_requests, expected_sources))
        streams.append((grouped_history, history_intervals, expected_history, expected_targets))
    for grouped, intervals, payload, peers in streams:
        for owner, lanes in enumerate(input_lanes):
            live = len(lanes)
            keys = peers[owner, 0, list(lanes)]
            order = np.argsort(keys, kind='stable')
            ordered_lanes = np.asarray(lanes, np.int32)[order]
            np.testing.assert_array_equal(grouped[owner, :, :live], payload[owner][:, ordered_lanes])
            np.testing.assert_array_equal(grouped[owner, :, live:], 0)
            peer_counts = np.bincount(keys, minlength=4)
            np.testing.assert_array_equal(intervals[owner, 0, :4], peer_counts.cumsum() - peer_counts)
            np.testing.assert_array_equal(intervals[owner, 1, :4], peer_counts)
            np.testing.assert_array_equal(intervals[owner, :2, 4:], 0)

    # Only rank 3 receives the invalid selected birth. All plans and both
    # prepared streams must be empty, including those of healthy ranks.
    bad_lane = input_lanes[3][1]
    bad_birth = packed.copy()
    bad_birth[3, 7, bad_lane] = (packed[3, 7, bad_lane] & np.uint32(0xFFFF)) | np.uint32(4 << 16)
    bad_plan, bad_prepared = run(bad_birth, keep, counts, error)
    expected_error = np.tile(error, (4, 1, 1))
    expected_error[:, 0, 0] = 1
    np.testing.assert_array_equal(bad_plan.error, expected_error)
    np.testing.assert_array_equal(bad_prepared[4], expected_error)
    bad_requests, *bad_streams, _ = bad_prepared[:5]
    if joint_history:
        compare_owned_routing(bad_birth, bad_plan, bad_prepared)
        # A nonzero high word, a low at K, and a live value colliding with
        # the compact padding marker must all reject every rank's sends.
        for low, high in ((0, 1), (12, 0), (0xffffffff, 0)):
            bad_ordinal = packed.copy()
            bad_ordinal[3, 8:10, bad_lane] = (low, high)
            ordinal_plan, ordinal_routing = run(bad_ordinal, keep, counts, error)
            np.testing.assert_array_equal(ordinal_routing[4], expected_error)
            np.testing.assert_array_equal(ordinal_routing[1][:, 1], 0)
            compare_owned_routing(bad_ordinal, ordinal_plan, ordinal_routing)
        np.testing.assert_array_equal(bad_requests.ordinals, width)
        bad_requests = bad_requests.words
    for value in jax.tree.leaves((*bad_plan[:5], bad_requests, *bad_streams)):
        np.testing.assert_array_equal(value, 0)
