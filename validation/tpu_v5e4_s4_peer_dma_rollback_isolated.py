"""Physical four-chip control-flow probe for speculative S4 rollback.

The real S4 service and ring-round control flow run on v5e-4. The S3
collector is replaced with a deterministic error injector so that the probe
reaches the late common-refusal branch after the S4 callback has run. It does
not claim peer-DMA or full transport acceptance.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

from tpu_beam_search.beam_runner import StreamRoundState


def digest(value):
    array = np.ascontiguousarray(np.asarray(value))
    return sha256(array.tobytes()).hexdigest()


def build_inputs(ranks):
    def zeros(*shape):
        return np.zeros((ranks, *shape), dtype=np.uint32)

    a = zeros(1, 8, 128)
    b = a.copy()
    a[:, :, 6] = np.uint32(0xffffffff)
    b[:, :, 6] = np.uint32(0xffffffff)
    controls = zeros(1, 8, 128)
    for rank in range(ranks):
        # One valid clean S4 record on every logical rank. Its score is within
        # the configured histogram bins and below the uninitialized cutoff.
        a[rank, 0, 0, 0] = np.uint32(100 + rank)
        a[rank, 0, 4, 0] = np.uint32(rank)
        a[rank, 0, 6, 0] = np.uint32(2)
        controls[rank, 0, 0, 0] = np.uint32(1)
    hist_active = zeros(1, 128)
    hist_active[:, 0, :2] = [1, 0]
    threshold_a = zeros(2, 128)
    threshold_a[:, :, 0] = [0xffffffff, 0]
    state = StreamRoundState(
        a=a, b=b, controls=controls,
        hist_a=zeros(2, 128), hist_b=zeros(2, 128),
        hist_active=hist_active, epoch=zeros(4, 128),
        threshold_a=threshold_a, threshold_b=zeros(2, 128),
        threshold_active=zeros(1, 128))
    beam = zeros(2, 128)
    beam[:, 0, 0] = np.uint32(1)
    force = zeros(1)
    neutral = a[:, 0].copy()
    words = np.zeros((ranks, 1, 8, 128), dtype=np.uint32)
    words[:, :, 6, :] = np.uint32(0xffffffff)
    parent_counts = np.zeros((ranks, 1, 128), dtype=np.uint32)
    slot_errors = np.zeros_like(parent_counts)
    return state, words, parent_counts, slot_errors, beam, force, neutral


def run_mode(mesh, inputs, *, enabled, injected_denial=False):
    from tpu_beam_search import beam_ring_round as module

    real_collect_factory = module.make_ring_stream3_collect_call
    real_reservation_factory = module.make_round_reservation_call

    def accepted_reservation_factory(mesh_arg, **options):
        assert mesh_arg.size == mesh.size

        def reserve(pairs, epoch, slots, beam, force, count):
            # Isolate the late S3-refusal branch from B+R admission. Reservation
            # has its own physical capacity suite and is not under test here.
            # A second mode injects its common denial to test state packaging.
            denied = jnp.full((1, 128), injected_denial, jnp.uint32)
            return pairs, epoch, slots, denied

        return reserve

    def injected_collect_factory(mesh_arg, *, pre_collect_fn, **options):
        # Keep the callback returned by production make_ring_stream_round_call;
        # replace only the S3 outcome with a rank-wide late refusal.
        assert mesh_arg.size == mesh.size

        def collect(a, b, controls, words, parent_counts, slot_errors,
                    threshold, neutral, *, pre_collect_value=None, **unused):
            private = None
            if pre_collect_fn is not None:
                a, b, controls, private = pre_collect_fn(
                    a, b, controls, pre_collect_value)
                _, _, pre_error, jobs = private
                job_committed = ((jobs[0][0, 0] == jnp.uint32(1))
                                 & (pre_error[0, 0] == jnp.uint32(0)))
                error_code = (jnp.uint32(7) if injected_denial else
                              jnp.where(job_committed, jnp.uint32(1), jnp.uint32(2)))
            else:
                error_code = jnp.uint32(7) if injected_denial else jnp.uint32(1)
            # Force the same post-callback S3 failure on every rank. The
            # error code 1 also certifies that the actual S4 callback returned
            # a ready job and no pre-service error on the enabled path.
            local_error = jnp.where(jnp.arange(128)[None] == 0,
                                    error_code, jnp.uint32(0))
            result = (a, b, controls, local_error)
            if private is not None:
                result += (private,)
            return result

        return collect

    module.make_ring_stream3_collect_call = injected_collect_factory
    module.make_round_reservation_call = accepted_reservation_factory
    try:
        round_call = module.make_ring_stream_round_call(
            mesh, parent_batch=1, move_count=1, slot_count=1,
            padded_slot_capacity=128, bins=8, period=2**31,
            clean_ready_threshold=1, dirty_trigger=1,
            recv_slot_capacity=2, force_clean=True,
            experimental_split_peer_transport=True,
            experimental_overlap_local_transport=True,
            experimental_s4_during_peer_dma=enabled)
    finally:
        module.make_ring_stream3_collect_call = real_collect_factory
        module.make_round_reservation_call = real_reservation_factory

    part = jax.sharding.PartitionSpec('core')
    state_spec = StreamRoundState(*(part,) * len(StreamRoundState._fields))

    def local(*args):
        next_state, error, jobs = round_call(
            *jax.tree.map(lambda value: value[0], args))
        return (jax.tree.map(lambda value: value[None], next_state),
                error[None], jobs[None])

    call = jax.jit(jax.shard_map(
        local, mesh=mesh,
        in_specs=(state_spec, *(part,) * 6),
        out_specs=(state_spec, part, part),
        check_vma=False))
    result = jax.device_get(call(*inputs))
    next_state, error, jobs = result
    state_fingerprints = {
        name: digest(getattr(next_state, name))
        for name in StreamRoundState._fields
    }
    report = {
        'enabled': enabled,
        'injected_reservation_denial': injected_denial,
        'state_fingerprints': state_fingerprints,
        'error_by_rank': np.asarray(error[:, 0, 0]).astype(int).tolist(),
        'jobs_nonzero': bool(np.asarray(jobs).any()),
        'hist_active_lane0': np.asarray(next_state.hist_active[:, 0, :8]).astype(int).tolist(),
        'epoch_lane0': np.asarray(next_state.epoch[:, :, 0]).astype(int).tolist(),
    }
    assert report['error_by_rank'] == [1, 1, 1, 1], report
    assert not report['jobs_nonzero'], report
    return report


def main():
    output = Path(sys.argv[1])
    devices = jax.devices('tpu')
    if len(devices) != 4:
        raise RuntimeError(f'expected four physical TPU devices, got {len(devices)}')
    mesh = jax.sharding.Mesh(np.asarray(devices, dtype=object), ('core',))
    inputs = build_inputs(len(devices))
    source_path = Path('src/tpu_beam_search/beam_ring_round.py')
    source_sha = sha256(source_path.read_bytes()).hexdigest()
    late_modes = [run_mode(mesh, inputs, enabled=False),
                  run_mode(mesh, inputs, enabled=True)]
    denied_modes = [run_mode(mesh, inputs, enabled=False, injected_denial=True),
                    run_mode(mesh, inputs, enabled=True, injected_denial=True)]
    late_parity = late_modes[0]['state_fingerprints'] == late_modes[1]['state_fingerprints']
    denied_parity = (denied_modes[0]['state_fingerprints']
                     == denied_modes[1]['state_fingerprints'])
    late_differences = [name for name in StreamRoundState._fields
                        if late_modes[0]['state_fingerprints'][name]
                        != late_modes[1]['state_fingerprints'][name]]
    denied_differences = [name for name in StreamRoundState._fields
                          if denied_modes[0]['state_fingerprints'][name]
                          != denied_modes[1]['state_fingerprints'][name]]
    report = {
        'status': 'passed' if late_parity and denied_parity else 'failed_state_parity',
        'runtime': {
            'backend': jax.default_backend(),
            'devices': [{'id': int(device.id), 'kind': device.device_kind}
                        for device in devices],
        },
        'source_sha256': source_sha,
        'probe_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
        'late_common_refusal': True,
        'reservation': 'explicitly accepted to isolate the late rollback branch',
        's3_collector': 'deterministic late-error injector; real transport not exercised',
        's4_service': 'production Pallas S4 service on four TPU ranks',
        'enabled_mode_error_code_one_requires_s4_job_and_zero_pre_service_error': True,
        'late_refusal_state_parity': late_parity,
        'late_refusal_different_state_fields': late_differences,
        'denied_reservation_state_parity': denied_parity,
        'denied_reservation_different_state_fields': denied_differences,
        'late_refusal_modes': late_modes,
        'denied_reservation_modes': denied_modes,
    }
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    if not late_parity or not denied_parity:
        raise AssertionError('rollback mismatch: '
            f'late={late_differences}, denied={denied_differences}')


if __name__ == '__main__':
    main()
