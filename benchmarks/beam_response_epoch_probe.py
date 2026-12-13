"""Eight physical TPU response routing gate; no frontier publication/timing."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.beam_external_dedup_probe import digest
from benchmarks.beam_response_epoch_fixture import (
    expected_epoch,
    fixtures,
    focused_four_rank_fixtures,
)
from tpu_beam_search.beam_final_transport import pallas_wire_to_planes
from tpu_beam_search.beam_final_response_routing import pallas_prepare_final_response_exchange
from tpu_beam_search.beam_final_response_chunk import make_final_response_chunk_call
from tpu_beam_search.beam_final_chunk import pallas_pack_final_chunk
from tpu_beam_search.beam_final_materialize import pallas_materialize_final
from tpu_beam_search.beam_final_response import pallas_unpack_response
from tpu_beam_search.beam_final_response_consumer import make_final_response_consumer


def validate_epoch(actual, expected):
    wire, control = map(np.asarray, actual)
    want_wire, want_control = map(np.asarray, expected)
    shape_ok = (wire.shape == want_wire.shape
                and control.shape == want_control.shape
                and wire.ndim == 3 and control.ndim == 3
                and wire.shape[0] == control.shape[0]
                and wire.shape[2] == 128 and control.shape[1:] == (2, 128))
    dtype_ok = (wire.dtype == want_wire.dtype == np.dtype('uint8')
                and control.dtype == want_control.dtype == np.dtype('uint32'))
    hash_ok = digest((wire, control)) == digest((want_wire, want_control))
    rank_count = wire.shape[0]
    mismatches = ([[int(np.count_nonzero(a[rank] != b[rank])) for rank in range(rank_count)]
                   for a, b in ((wire, want_wire), (control, want_control))]
                  if shape_ok else None)
    exact = bool(shape_ok and dtype_ok and hash_ok
                 and all(not any(row) for row in mismatches))
    return dict(exact=exact, shape_ok=shape_ok, dtype_ok=dtype_ok,
                hash_ok=hash_ok, mismatches=mismatches,
                wire_shape=list(wire.shape), control_shape=list(control.shape),
                wire_dtype=str(wire.dtype), control_dtype=str(control.dtype),
                output_sha256=digest((wire, control)))


def diagnose_self_epoch(wire, prepared, actual, expected):
    """Bounded failure evidence for the first nonempty self-routed epoch."""
    grouped, intervals, error = map(np.asarray, prepared)
    got_wire, got_control = map(np.asarray, actual)
    want_wire, want_control = map(np.asarray, expected)
    live = 129
    grouped_mismatches = []
    interval_mismatches = []
    rank_count = wire.shape[0]
    for rank in range(rank_count):
        words = wire[rank, :live].copy().view('<u4').T
        grouped_mismatches.append(int(np.count_nonzero(grouped[rank, :32, :live] != words)))
        want_intervals = np.zeros((3, 128), np.uint32)
        want_intervals[1, rank] = live
        want_intervals[0, rank+1:rank_count] = live
        interval_mismatches.append(int(np.count_nonzero(intervals[rank] != want_intervals)))
    differences = got_wire != want_wire
    positions = np.argwhere(differences)
    samples = [[int(x) for x in (*position, got_wire[tuple(position)], want_wire[tuple(position)])]
               for position in positions[:32]]
    return dict(grouped_live_word_mismatches=grouped_mismatches,
                interval_mismatches=interval_mismatches,
                preparation_error=[int(error[rank, 0, 0]) for rank in range(8)],
                wire_mismatches_by_byte_column=np.count_nonzero(differences, axis=(0, 1)).astype(int).tolist(),
                wire_mismatches_by_row=np.count_nonzero(differences, axis=2).astype(int).tolist(),
                first_wire_mismatches=samples,
                control_mismatches=int(np.count_nonzero(got_control != want_control)))


def diagnose_self_packet(packet, controls, wire):
    packet, controls = map(np.asarray, (packet, controls))
    mismatches = []
    control_mismatches = []
    rank_count = wire.shape[0]
    for rank in range(rank_count):
        expected = np.zeros((rank_count,32,128),np.uint32)
        expected[rank] = wire[rank,:128].copy().view('<u4').T
        expected_control = np.zeros((rank_count,2,128),np.uint32)
        expected_control[rank,0,0] = 128
        mismatches.append(int(np.count_nonzero(packet[rank] != expected)))
        control_mismatches.append(int(np.count_nonzero(controls[rank] != expected_control)))
    return dict(packet_word_mismatches=mismatches,
                packet_control_mismatches=control_mismatches)


def expected_preparation(inputs):
    """Independent host oracle for byte unpack, stable group, and intervals."""
    wire, requests, control, validation = map(np.asarray, inputs)
    rank_count, capacity, byte_width = wire.shape
    payload_planes = byte_width // 4
    planes = wire.copy().view('<u4').reshape(
        rank_count, capacity, payload_planes).transpose(0, 2, 1).copy()
    grouped = np.zeros((rank_count, payload_planes + 3, capacity), np.uint32)
    intervals = np.zeros((rank_count, 3, 128), np.uint32)
    errors = np.zeros((rank_count, 1, 128), np.uint32)
    for source in range(rank_count):
        live_count = int(control[source, 0, 0])
        bad = bool(control[source, 1].any() or validation[source, 0].any()
                   or live_count > capacity)
        live_count = min(live_count, capacity)
        destinations = requests[source, 3, :live_count] & np.uint32(0xffff)
        routes = requests[source, 3, :live_count]
        bad |= bool(np.any(destinations >= rank_count)
                    or np.any(routes >> np.uint32(24) != 0))
        if bad:
            errors[source, 0, 0] = 1
            continue
        ordinals = np.arange(live_count, dtype=np.uint32)
        order = np.lexsort((ordinals, destinations))
        grouped[source, :payload_planes, :live_count] = planes[source, :, :live_count][:, order]
        grouped[source, payload_planes, :live_count] = destinations[order]
        grouped[source, payload_planes + 1, :live_count] = ordinals[order]
        grouped[source, payload_planes + 2, :live_count] = 1
        counts = np.bincount(destinations.astype(np.int64), minlength=rank_count)
        intervals[source, 1, :rank_count] = counts.astype(np.uint32)
        if rank_count > 1:
            intervals[source, 0, 1:rank_count] = np.cumsum(
                counts[:-1], dtype=np.uint32)
    return planes, grouped, intervals, errors


def assess_tuple(actual, expected):
    actual, expected = tuple(map(np.asarray, actual)), tuple(map(np.asarray, expected))
    exact = (len(actual) == len(expected)
             and all(a.shape == b.shape and a.dtype == b.dtype
                     and np.array_equal(a, b) for a, b in zip(actual, expected, strict=True)))
    return dict(exact=bool(exact),
                shapes=[list(value.shape) for value in actual],
                dtypes=[str(value.dtype) for value in actual],
                expected_sha256=digest(expected),
                output_sha256=digest(actual))


def verify_publication_rollback(devices, status, completed_work):
    """Feed a physical common route error through the normal commit boundary."""
    from tpu_beam_search.beam_history import HistoryEntry, RankHistoryStore
    from tpu_beam_search.beam_final_publication import (
        PublishedBeamDepth,
        commit_final_publication,
    )

    old_frontiers = []
    next_frontiers = []
    empty_histories = []
    for rank, device in enumerate(devices):
        old = np.full((2, 120), rank + 1, np.uint8)
        candidate = np.full((2, 120), 0xa0 + rank, np.uint8)
        old_frontiers.append(jax.device_put(old, device))
        next_frontiers.append(jax.device_put(candidate, device))
        empty_histories.append(jax.device_put(np.zeros((5, 128), np.uint32), device))
    history = RankHistoryStore(world_size=len(devices))
    for depth in range(4):
        records = tuple(((0, HistoryEntry(0, (rank << 16))),)
                        for rank in range(len(devices)))
        history.append_all_rank_layer(
            records, target_counts=(1,) * len(devices), depth=depth)
    current = PublishedBeamDepth(
        4, tuple(old_frontiers), (1,) * len(devices), history)
    proposed = commit_final_publication(
        current,
        frontier_by_rank=tuple(next_frontiers),
        history_by_rank=tuple(empty_histories),
        target_counts=status[:, 0, 0],
        common_error=status[:, 1:2, :],
        completed_work=completed_work,
        move_count=30)
    return dict(exact=proposed is current, prior_depth=current.depth,
                published_depth=proposed.depth,
                prior_counts=list(current.counts),
                common_error_by_rank=np.asarray(status[:, 1, 0]).astype(int).tolist())


def source_identity():
    """Report the base revision separately from a transferred source overlay."""
    inherited_head = os.environ.get('TPU_BEAM_SOURCE_HEAD')
    if inherited_head:
        return inherited_head, os.environ.get(
            'TPU_BEAM_SOURCE_BASIS', 'working_tree_overlay')
    try:
        head = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
        return head, 'git_checkout'
    except (OSError, subprocess.CalledProcessError):
        return 'unbound_source_snapshot', 'source_snapshot_without_git'


def needs_publication_rollback(focused_four_rank, case_name):
    return bool(focused_four_rank and case_name == 'invalid_route')


def local_pack_probe(mesh):
    spec=jax.sharding.PartitionSpec('core',None,None)
    replicated=jax.sharding.PartitionSpec()
    def call(grouped,intervals,error,index):
        packet,control=pallas_pack_final_chunk(grouped[0,:32],intervals[0],index,
            world_size=mesh.size,prior_error=error[0])
        return packet[None],control[None]
    return jax.jit(jax.shard_map(call,mesh=mesh,
        in_specs=(spec,spec,spec,replicated),out_specs=(spec,spec),check_vma=False))


def local_calls(mesh):
    def prepare(wire,requests,control,validation):
        return tuple(x[None] for x in pallas_prepare_final_response_exchange(
            wire[0],requests[0],control[0],validation[0],world_size=mesh.size))
    call=make_final_response_chunk_call(mesh,wire_width=128)
    def epoch(grouped,intervals,error,index):
        return tuple(x[None] for x in call(grouped[0],intervals[0],error[0],index))
    return prepare,epoch


def production_unaligned_target_probe(mesh, output):
    """Exercise materialize -> group -> ICI -> unpack -> private frontier.

    The two live records use target indices 41605 and 107141. At STATE_LEN=150
    they have identical low 16 bits and differ only in target byte 2, matching
    the rank-0 duplicate witness from the K=1M run.
    """
    from tpu_beam_search.beam_final_response_routing import pallas_prepare_final_response_exchange

    ranks, state_len, width = mesh.size, 150, 256
    if ranks != 4:
        raise ValueError('unaligned target witness requires four ranks')
    targets = np.asarray([41605, 107141], np.uint32)
    target_counts = np.asarray([107154, 107153, 107153, 107153], np.uint32)
    frontier_capacity = ((int(target_counts.max()) + 127) // 128) * 128
    parents = np.zeros((ranks, 1, width), np.uint8)
    for source in range(ranks):
        parents[source, 0, :state_len] = (
            np.arange(state_len, dtype=np.uint16) * 3 + 17 + source * 61
        ).astype(np.uint8)
    requests = np.zeros((ranks, 4, 128), np.uint32)
    source_counts = np.zeros((ranks, 1), np.uint32)
    for source, target in enumerate(targets):
        requests[source, 2, 0] = target
        # Both responses route to destination 0; source ranks differ.
        requests[source, 3, 0] = np.uint32(0)
        source_counts[source, 0] = 1
    generators = np.tile(np.arange(width, dtype=np.int32), (30, 1))

    def prepare_local(local_parents, local_requests, local_count,
                      destination_counts, local_generators):
        wire, validation = pallas_materialize_final(
            local_parents[0], local_generators, local_requests[0], local_count[0],
            destination_counts[:1], state_len=state_len,
            return_counts=destination_counts)
        control = jnp.zeros((2, 128), jnp.uint32)
        control = control.at[0, 0].set(local_count[0, 0])
        grouped, intervals, error = pallas_prepare_final_response_exchange(
            wire, local_requests[0], control, validation,
            world_size=ranks)
        return (wire[:2][None], validation[None], grouped[None],
                intervals[None], error[None])

    from jax.sharding import PartitionSpec as P
    prepare = jax.jit(jax.shard_map(
        prepare_local, mesh=mesh,
        in_specs=(P('core', None, None), P('core', None, None),
                  P('core', None), P(), P()),
        out_specs=(P('core', None, None), P('core', None, None),
                   P('core', None, None), P('core', None, None),
                   P('core', None, None)),
        check_vma=False))
    prepare_inputs = (
        jax.device_put(parents, jax.sharding.NamedSharding(
            mesh, P('core', None, None))),
        jax.device_put(requests, jax.sharding.NamedSharding(
            mesh, P('core', None, None))),
        jax.device_put(source_counts, jax.sharding.NamedSharding(
            mesh, P('core', None))),
        jax.device_put(target_counts, jax.sharding.NamedSharding(mesh, P())),
        jax.device_put(generators, jax.sharding.NamedSharding(mesh, P())),
    )
    lowered = prepare.lower(*prepare_inputs)
    (output / 'production_response_prepare.mlir').write_text(lowered.as_text())
    prepare_exe = lowered.compile()
    (output / 'production_response_prepare.hlo.txt').write_text(prepare_exe.as_text())
    prepared_device = jax.block_until_ready(prepare_exe(*prepare_inputs))
    prepared = tuple(np.asarray(value) for value in prepared_device)
    materialized, validation, grouped, intervals, errors = prepared

    expected_materialized = np.zeros_like(materialized)
    for source, target in enumerate(targets):
        expected_materialized[source, 0, :state_len] = parents[source, 0, :state_len]
        expected_materialized[source, 0, state_len:state_len + 4] = np.frombuffer(
            int(target).to_bytes(4, 'little'), dtype=np.uint8)
    materialize_exact = np.array_equal(materialized, expected_materialized)

    expected_grouped = np.zeros_like(grouped)
    expected_intervals = np.zeros_like(intervals)
    expected_validation = np.zeros_like(validation)
    for source in range(2):
        wire_row = expected_materialized[source, 0]
        expected_grouped[source, :width // 4, 0] = np.frombuffer(
            wire_row.tobytes(), dtype='<u4')
        expected_grouped[source, width // 4, 0] = 0  # destination rank
        expected_grouped[source, width // 4 + 1, 0] = 0  # source ordinal
        expected_grouped[source, width // 4 + 2, 0] = 1
        expected_intervals[source, 1, 0] = 1
        expected_intervals[source, 0, 1:ranks] = 1
    expected_validation[:, 1, 0] = np.uint32(0xffffffff)
    grouped_exact = np.array_equal(grouped, expected_grouped)
    intervals_exact = np.array_equal(intervals, expected_intervals)
    validation_exact = np.array_equal(validation, expected_validation)
    preparation_error_clear = not errors.any()
    preparation_exact = (grouped_exact and intervals_exact
                         and validation_exact and preparation_error_clear)
    def mismatch_preview(actual, expected):
        positions = np.argwhere(actual != expected)
        return [[int(x) for x in (*position, actual[tuple(position)],
                                  expected[tuple(position)])]
                for position in positions[:8]]

    exchange = make_final_response_chunk_call(
        mesh, wire_width=width, chunk_width=128)
    def exchange_local(local_grouped, local_intervals, local_error, index):
        wire, status = exchange(local_grouped[0], local_intervals[0],
                                local_error[0], index)
        return wire[None], status[None]
    step = jax.jit(jax.shard_map(
        exchange_local, mesh=mesh,
        in_specs=(P('core', None, None), P('core', None, None),
                  P('core', None, None), P()),
        out_specs=(P('core', None, None), P('core', None, None)),
        check_vma=False))
    index = jax.device_put(np.asarray([0], np.uint32),
                           jax.sharding.NamedSharding(mesh, P()))
    step_lowered = step.lower(*prepared_device[2:], index)
    (output / 'production_response_exchange.mlir').write_text(step_lowered.as_text())
    step_exe = step_lowered.compile()
    (output / 'production_response_exchange.hlo.txt').write_text(step_exe.as_text())
    received, status = (np.asarray(value) for value in jax.block_until_ready(
        step_exe(*prepared_device[2:], index)))
    expected_received = np.zeros_like(received)
    expected_status = np.zeros_like(status)
    expected_received[0, 0] = expected_materialized[0, 0]
    expected_received[0, 1] = expected_materialized[1, 0]
    expected_status[0, 0, 0] = 2
    exchange_exact = (np.array_equal(received, expected_received)
                      and np.array_equal(status, expected_status))

    frontier = np.zeros((ranks, frontier_capacity, width), np.uint8)
    seen = np.zeros((ranks, 1, frontier_capacity), np.uint32)
    coverage = np.zeros((ranks, 2, 128), np.uint32)
    local_target_counts = target_counts[:, None].copy()
    prior = np.zeros((ranks, 1, 128), np.uint32)
    consumer = make_final_response_consumer(mesh, state_len=state_len)
    def consume_local(local_frontier, local_seen, local_coverage, local_wire,
                      local_status, local_target_count, local_prior):
        _, decoded = pallas_unpack_response(local_wire[0, 0], state_len=state_len)
        new_frontier, new_seen, new_coverage, common = consumer(
            local_frontier[0], local_seen[0], local_coverage[0], local_wire[0, 0],
            local_status[0, 0], local_target_count[0], local_prior[0])
        locations = jnp.asarray([targets[0], targets[1]], jnp.int32)
        return (decoded[0, :2][None], new_frontier[locations][None],
                new_seen[0, locations][None], new_coverage[None], common[None])
    consume = jax.jit(jax.shard_map(
        consume_local, mesh=mesh,
        in_specs=(P('core', None, None), P('core', None, None),
                  P('core', None, None), P('core', None, None, None),
                  P('core', None, None, None), P('core', None),
                  P('core', None, None)),
        out_specs=(P('core', None), P('core', None, None), P('core', None),
                   P('core', None, None), P('core', None, None)),
        check_vma=False))
    consume_inputs = tuple(jax.device_put(value, jax.sharding.NamedSharding(mesh, spec))
        for value, spec in (
            (frontier, P('core', None, None)),
            (seen, P('core', None, None)),
            (coverage, P('core', None, None)),
            (received[:, None], P('core', None, None, None)),
            (status[:, None], P('core', None, None, None)),
            (local_target_counts, P('core', None)),
            (prior, P('core', None, None)),
        ))
    consume_lowered = consume.lower(*consume_inputs)
    (output / 'production_response_consumer.mlir').write_text(consume_lowered.as_text())
    consume_exe = consume_lowered.compile()
    (output / 'production_response_consumer.hlo.txt').write_text(consume_exe.as_text())
    decoded, samples, marks, controls, common = (
        np.asarray(value) for value in jax.block_until_ready(consume_exe(*consume_inputs)))

    expected_decoded = np.zeros((ranks, 2), np.uint32)
    expected_decoded[0] = targets
    expected_samples = np.zeros((ranks, 2, width), np.uint8)
    expected_samples[0, 0, :state_len] = parents[0, 0, :state_len]
    expected_samples[0, 1, :state_len] = parents[1, 0, :state_len]
    expected_marks = np.zeros((ranks, 2), np.uint32)
    expected_marks[0] = 1
    expected_controls = np.zeros((ranks, 2, 128), np.uint32)
    # A fresh coverage control stores UINT32_MAX in lanes 1 and 2 as the
    # no-failure ordinal/target sentinels.  Lane 3 remains reason=0.
    expected_controls[:, 1, 1:3] = np.uint32(0xffffffff)
    expected_controls[0, 0, 0] = 2
    decoded_exact = np.array_equal(decoded, expected_decoded)
    samples_exact = np.array_equal(samples, expected_samples)
    marks_exact = np.array_equal(marks, expected_marks)
    controls_exact = np.array_equal(controls, expected_controls)
    common_clear = not common.any()
    consumer_exact = (decoded_exact and samples_exact and marks_exact
                      and controls_exact and common_clear)
    return dict(
        targets=targets.astype(int).tolist(),
        destination_target_counts=target_counts.astype(int).tolist(),
        frontier_capacity=frontier_capacity,
        materialized_wire_exact=bool(materialize_exact),
        preparation_exact=bool(preparation_exact),
        preparation_components=dict(
            grouped_exact=bool(grouped_exact),
            intervals_exact=bool(intervals_exact),
            validation_exact=bool(validation_exact),
            error_clear=bool(preparation_error_clear),
            grouped_first_mismatches=mismatch_preview(grouped, expected_grouped),
            interval_first_mismatches=mismatch_preview(intervals, expected_intervals),
            validation_first_mismatches=mismatch_preview(validation, expected_validation),
            error_lane0=errors[:, 0].astype(int).tolist()),
        exchange_exact=bool(exchange_exact),
        unpack_and_frontier_exact=bool(consumer_exact),
        consumer_components=dict(
            decoded_exact=bool(decoded_exact),
            frontier_samples_exact=bool(samples_exact),
            target_marks_exact=bool(marks_exact),
            coverage_controls_exact=bool(controls_exact),
            common_error_clear=bool(common_clear),
            frontier_first_mismatches=mismatch_preview(samples, expected_samples),
            target_marks_actual=marks.astype(int).tolist(),
            coverage_nonzero_positions=np.argwhere(controls != 0).astype(int).tolist()[:16],
            common_error_by_rank=common[:, 0].astype(int).tolist()),
        decoded_target_samples=decoded.astype(int).tolist(),
        consumer_control_lane0=controls[:, :, 0].astype(int).tolist(),
        common_error_by_rank=common[:, 0].astype(int).tolist(),
        exact=bool(materialize_exact and preparation_exact and exchange_exact
                   and consumer_exact),
    )


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--focused-four-rank',action='store_true')
    parser.add_argument('--production-target-only',action='store_true')
    cli_args=parser.parse_args()
    output=cli_args.output
    output.mkdir(parents=True,exist_ok=False)
    devices=jax.devices()
    focused_four_rank = cli_args.focused_four_rank
    if cli_args.production_target_only and not focused_four_rank:
        raise ValueError('--production-target-only requires --focused-four-rank')
    expected_ranks = 4 if focused_four_rank else 8
    if len(devices)!=expected_ranks or any(d.platform!='tpu' for d in devices):
        raise RuntimeError(f'requires {expected_ranks} physical TPU devices')
    rank_count = len(devices)
    case_fixtures = (() if cli_args.production_target_only else
                     (focused_four_rank_fixtures()
                      if focused_four_rank else fixtures()))
    source_sha, source_basis = source_identity()
    report=dict(source_sha=source_sha,source_basis=source_basis,
        runtime={k:importlib.metadata.version(k) for k in ('jax','jaxlib','libtpu')},
        devices=[dict(id=d.id,kind=d.device_kind) for d in devices],
        world_size=rank_count,
        scope=('focused production response materialization, routing, grouping, ICI, unpack and frontier consumer'
               if cli_args.production_target_only else
               ('focused byte-adapter, grouping, response exchange and error rollback'
               if focused_four_rank else
               'routed response epochs, no materialization/publication or timing')),
        exact=False,cases=[])
    def save():
        (output/'response_epoch.json').write_text(json.dumps(report,indent=2))
    save()
    mesh=jax.sharding.Mesh(np.asarray(devices),('core',))
    spec=jax.sharding.PartitionSpec('core',None,None)
    replicated=jax.sharding.PartitionSpec()
    sharding=jax.sharding.NamedSharding(mesh,spec)
    prepare,epoch=local_calls(mesh)
    def adapter_local(value):
        return pallas_wire_to_planes(value[0])[None]
    adapter_call=jax.jit(jax.shard_map(adapter_local,mesh=mesh,
        in_specs=(spec,),out_specs=spec,check_vma=False))
    prep=jax.jit(jax.shard_map(prepare,mesh=mesh,in_specs=(spec,)*4,
        out_specs=(spec,)*3,check_vma=False))
    step=jax.jit(jax.shard_map(epoch,mesh=mesh,in_specs=(spec,spec,spec,replicated),
        out_specs=(spec,spec),check_vma=False))
    adapter_exe=prep_exe=step_exe=None
    for name,inputs in case_fixtures:
        row=dict(name=name,input_sha256=digest(inputs),epochs=[],exact=False)
        report['cases'].append(row)
        save()
        args=tuple(jax.device_put(x,sharding) for x in inputs)
        wire,requests,control,validation=inputs
        expected_planes,expected_grouped,expected_intervals,expected_errors = expected_preparation(inputs)
        if adapter_exe is None:
            adapter_lowered=adapter_call.lower(args[0])
            (output/'adapter.mlir').write_text(adapter_lowered.as_text())
            adapter_exe=adapter_lowered.compile()
            (output/'adapter.hlo.txt').write_text(adapter_exe.as_text())
        adapter_device=adapter_exe(args[0])
        adapter_actual=np.asarray(jax.block_until_ready(adapter_device))
        adapter_exact=assess_tuple((adapter_actual,), (expected_planes,))
        row['byte_unpack']=adapter_exact
        if prep_exe is None:
            lowered=prep.lower(*args)
            (output/'prepare.mlir').write_text(lowered.as_text())
            prep_exe=lowered.compile()
            (output/'prepare.hlo.txt').write_text(prep_exe.as_text())
        prepared_device=jax.block_until_ready(prep_exe(*args))
        prepared=tuple(np.asarray(value) for value in prepared_device)
        row['preparation']=assess_tuple(
            prepared, (expected_grouped,expected_intervals,expected_errors))
        row['first_divergence'] = (
            'byte_unpack' if not row['byte_unpack']['exact'] else
            'grouping_or_intervals' if not row['preparation']['exact'] else None)
        if row['first_divergence'] is not None:
            save()
            raise RuntimeError(f'{name}: first divergence at {row["first_divergence"]}')
        for index in range(3):
            wire,requests,control,validation=inputs
            expected=expected_epoch(wire,requests,control[:,0,0],
                (control[:,1,0]!=0)|(validation[:,0,0]!=0),index)
            item=dict(epoch=index,expected_sha256=digest(expected),exact=False)
            row['epochs'].append(item)
            save()
            print(name,index,flush=True)
            number=jax.device_put(np.array([index],np.uint32),
                jax.sharding.NamedSharding(mesh,replicated))
            if step_exe is None:
                lowered=step.lower(*prepared,number)
                (output/'epoch.mlir').write_text(lowered.as_text())
                step_exe=lowered.compile()
                (output/'epoch.hlo.txt').write_text(step_exe.as_text())
            actual_device=jax.block_until_ready(step_exe(*prepared_device,number))
            actual=tuple(np.asarray(x) for x in actual_device)
            item.update(validate_epoch(actual,expected))
            if not item['exact'] and row['first_divergence'] is None:
                row['first_divergence'] = 'response_exchange_or_receive'
            if not item['exact'] and name == 'self' and index == 0:
                item['diagnostic'] = diagnose_self_epoch(wire,prepared,actual,expected)
                packet,packet_controls=jax.block_until_ready(local_pack_probe(mesh)(*prepared,number))
                item['diagnostic'].update(diagnose_self_packet(packet,packet_controls,wire))
            save()
            if not item['exact']:
                raise RuntimeError(f'{name} epoch{index}: response mismatch')
            if needs_publication_rollback(focused_four_rank, name) and index==0:
                item['publication_rollback']=verify_publication_rollback(
                    devices,actual_device[1],(prepared_device,actual_device))
                save()
                if not item['publication_rollback']['exact']:
                    raise RuntimeError('common route error replaced accepted publication')
        row['exact']=True
        row['exact'] = (row['byte_unpack']['exact']
                        and row['preparation']['exact']
                        and all(item.get('exact') is True for item in row['epochs']))
        if needs_publication_rollback(focused_four_rank, name):
            rollback = row['epochs'][0].get('publication_rollback', {})
            row['exact'] = row['exact'] and rollback.get('exact') is True
        if not row['exact']:
            save()
            raise RuntimeError(f'{name}: one or more response stages failed')
        save()
    if focused_four_rank:
        report['production_unaligned_target'] = production_unaligned_target_probe(
            mesh, output)
        save()
        if not report['production_unaligned_target']['exact']:
            raise RuntimeError('unaligned production target response diverged; see response_epoch.json')
    report['exact']=True
    save()


if __name__=='__main__':
    main()
