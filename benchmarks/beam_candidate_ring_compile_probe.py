"""Compile-isolation probes for producer Pallas stages on the existing v5e-4.

This is not a workload or acceptance gate. It preserves the producer's exact
ring geometry and four-device sharding while compiling only ring validity.
"""
import argparse
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from tpu_beam_search.beam_candidate_ring import pallas_candidate_ring_validity
from tpu_beam_search.beam_candidate_metadata import pallas_candidate_metadata
from tpu_beam_search.beam_score import pallas_score_keys
from tpu_beam_search.beam_stream2 import pallas_hash_goal
from tpu_beam_search.beam_stream2_batch import pallas_stream2_batch


def _mesh_inputs():
    devices = jax.devices()
    if len(devices) != 4 or any(device.platform != 'tpu' for device in devices):
        raise RuntimeError('requires the existing four-device TPU v5e VM')
    mesh = Mesh(np.asarray(devices), ('core',))
    sharded = NamedSharding(mesh, P('core', None, None))
    return mesh, sharded


def _probe_ring_validity(mesh, sharded):

    parent_counts = np.zeros((4, 2, 128), np.uint32)
    parent_counts[:, :, 0] = 256
    child_counts = np.zeros((4, 2, 128), np.uint32)
    child_counts[:, :, 0] = 256 * 30
    parent_counts = jax.device_put(parent_counts, sharded)
    child_counts = jax.device_put(child_counts, sharded)

    def local(counts, reported):
        print('LOCAL_RING_INPUT', counts.shape, counts.dtype,
              reported.shape, reported.dtype, flush=True)
        result = pallas_candidate_ring_validity(
            counts[0],
            slot_candidate_capacity=7680,
            move_count=30,
            candidate_capacity=16384,
            slot_candidate_counts=reported[0],
            interpret=False,
        )
        return jax.tree.map(lambda value: value[None, ...], result)

    call = jax.jit(jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(P('core', None, None), P('core', None, None)),
        out_specs=(P('core', None, None),
                   P('core', None, None),
                   P('core', None, None)),
        check_vma=False,
    ))
    print('COMPILE isolated_candidate_ring_validity', flush=True)
    call.lower(parent_counts, child_counts).compile()
    print('PASS isolated_candidate_ring_validity', flush=True)


def _probe_stream2(mesh):
    parent_states = jax.device_put(
        np.zeros((4, 256, 128), np.uint8),
        NamedSharding(mesh, P('core', None, None)))
    generators_host = np.broadcast_to(
        np.arange(128, dtype=np.int32)[None, :], (30, 128)).copy()
    generators = jax.device_put(generators_host, NamedSharding(mesh, P()))
    central = jax.device_put(np.zeros((128,), np.uint8), NamedSharding(mesh, P()))
    zobrist = jax.device_put(np.zeros((4, 384), np.uint32), NamedSharding(mesh, P()))
    parent_counts = jax.device_put(
        np.full((4, 1), 256, np.uint32), NamedSharding(mesh, P('core', None)))
    scores_host = np.broadcast_to(
        np.arange(7680, dtype=np.uint32)[None, None, :], (4, 1, 7680)).copy()
    scores = jax.device_put(
        scores_host, NamedSharding(mesh, P('core', None, None)))
    parent_bases = jax.device_put(
        np.zeros((4, 2), np.uint32), NamedSharding(mesh, P('core', None)))
    payload_bases = jax.device_put(
        np.zeros((4, 1), np.uint32), NamedSharding(mesh, P('core', None)))

    def local(parents, gen, center, random_words, counts, score_keys, bases, payload):
        batch = pallas_stream2_batch(
            parents[0], gen, center, random_words, counts[0], score_keys[0],
            bases[0], payload[0], interpret=False)
        return tuple(value[None, ...] for value in batch)

    out = (P('core', None, None), P('core', None, None), P('core', None),
           P('core', None, None), P('core', None, None),
           P('core', None, None), P('core', None, None))
    call = jax.jit(jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(P('core', None, None), P(), P(), P(), P('core', None),
                  P('core', None, None), P('core', None), P('core', None)),
        out_specs=out,
        check_vma=False,
    ))
    print('COMPILE isolated_stream2_slot', flush=True)
    call.lower(parent_states, generators, central, zobrist, parent_counts,
               scores, parent_bases, payload_bases).compile()
    print('PASS isolated_stream2_slot', flush=True)


def _probe_stream2_hash(mesh):
    parents = jax.device_put(
        np.zeros((4, 256, 128), np.uint8),
        NamedSharding(mesh, P('core', None, None)))
    generators = jax.device_put(
        np.broadcast_to(np.arange(128, dtype=np.int32)[None, :],
                        (30, 128)).copy(), NamedSharding(mesh, P()))
    central = jax.device_put(np.zeros((128,), np.uint8), NamedSharding(mesh, P()))
    zobrist = jax.device_put(np.zeros((4, 384), np.uint32), NamedSharding(mesh, P()))
    counts = jax.device_put(np.full((4, 1), 256, np.uint32),
                            NamedSharding(mesh, P('core', None)))

    def local(pr, gen, center, random_words, count):
        outputs = pallas_hash_goal(pr[0], gen, center, random_words, count[0],
                                   interpret=False)
        return tuple(value[None, ...] for value in outputs)

    specs = (P('core', None, None),) * 3
    call = jax.jit(jax.shard_map(
        local, mesh=mesh,
        in_specs=(P('core', None, None), P(), P(), P(), P('core', None)),
        out_specs=specs, check_vma=False))
    print('COMPILE isolated_stream2_hash', flush=True)
    call.lower(parents, generators, central, zobrist, counts).compile()
    print('PASS isolated_stream2_hash', flush=True)


def _probe_candidate_metadata(mesh):
    hashes = jax.device_put(np.zeros((4, 4, 7680), np.uint32),
                            NamedSharding(mesh, P('core', None, None)))
    scores = jax.device_put(np.zeros((4, 1, 7680), np.uint32),
                            NamedSharding(mesh, P('core', None, None)))
    valid = jax.device_put(np.ones((4, 1, 7680), np.uint32),
                           NamedSharding(mesh, P('core', None, None)))
    counts = jax.device_put(np.full((4, 1), 256, np.uint32),
                            NamedSharding(mesh, P('core', None)))
    bases = jax.device_put(np.zeros((4, 2), np.uint32),
                           NamedSharding(mesh, P('core', None)))
    payload = jax.device_put(np.zeros((4, 1), np.uint32),
                             NamedSharding(mesh, P('core', None)))

    def local(h, s, v, n, b, p):
        outputs = pallas_candidate_metadata(
            h[0], s[0], v[0], n[0], b[0], p[0], move_count=30,
            interpret=False)
        return tuple(value[None, ...] for value in outputs)

    specs = (P('core', None, None), P('core', None, None), P('core', None),
             P('core', None, None))
    call = jax.jit(jax.shard_map(
        local, mesh=mesh,
        in_specs=(P('core', None, None), P('core', None, None),
                  P('core', None, None), P('core', None), P('core', None),
                  P('core', None)),
        out_specs=specs, check_vma=False))
    print('COMPILE isolated_candidate_metadata', flush=True)
    call.lower(hashes, scores, valid, counts, bases, payload).compile()
    print('PASS isolated_candidate_metadata', flush=True)


def _probe_score_keys(mesh):
    score_matrix = jax.device_put(
        np.zeros((4, 256, 30), np.float32),
        NamedSharding(mesh, P('core', None, None)))
    counts = jax.device_put(np.full((4, 1), 256, np.uint32),
                            NamedSharding(mesh, P('core', None)))

    def local(scores, parent_count):
        keys, error = pallas_score_keys(
            scores[0], parent_count[0], score_scale=1024,
            score_max_q=300.0, interpret=False)
        return keys[None, ...], error[None, ...]

    call = jax.jit(jax.shard_map(
        local, mesh=mesh,
        in_specs=(P('core', None, None), P('core', None)),
        out_specs=(P('core', None, None), P('core', None, None)),
        check_vma=False))
    print('COMPILE isolated_score_keys', flush=True)
    call.lower(score_matrix, counts).compile()
    print('PASS isolated_score_keys', flush=True)


def _probe_hash_jaxpr():
    inputs = (
        jax.ShapeDtypeStruct((256, 128), jnp.uint8),
        jax.ShapeDtypeStruct((30, 128), jnp.int32),
        jax.ShapeDtypeStruct((128,), jnp.uint8),
        jax.ShapeDtypeStruct((4, 384), jnp.uint32),
        jax.ShapeDtypeStruct((1,), jnp.uint32),
    )
    traced = jax.make_jaxpr(
        lambda parents, generators, central, zobrist, count:
            pallas_hash_goal(parents, generators, central, zobrist, count,
                             interpret=False)
    )(*inputs)
    seen = set()

    def shape(variable):
        return getattr(getattr(variable, 'aval', None), 'shape', None)

    def visit(value, path):
        if id(value) in seen:
            return
        if hasattr(value, 'jaxpr'):
            seen.add(id(value))
            visit(value.jaxpr, path)
            return
        if hasattr(value, 'eqns'):
            seen.add(id(value))
            for index, equation in enumerate(value.eqns):
                current = f'{path}/{equation.primitive.name}[{index}]'
                if equation.primitive.name == 'gather':
                    print('GATHER', current,
                          'inputs=', tuple(shape(v) for v in equation.invars),
                          'outputs=', tuple(shape(v) for v in equation.outvars),
                          'dimension_numbers=', equation.params.get('dimension_numbers'),
                          'slice_sizes=', equation.params.get('slice_sizes'),
                          flush=True)
                    print('GATHER_SOURCE', equation.source_info, flush=True)
                for key, nested in equation.params.items():
                    visit(nested, f'{current}.{key}')
            return
        if isinstance(value, dict):
            for key, nested in value.items():
                visit(nested, f'{path}.{key}')
        elif isinstance(value, (tuple, list)):
            for index, nested in enumerate(value):
                visit(nested, f'{path}[{index}]')

    visit(traced, 'hash')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('ring-validity', 'stream2',
                                            'stream2-hash', 'metadata',
                                            'score-keys', 'hash-jaxpr'),
                        required=True)
    args = parser.parse_args()
    mesh, sharded = _mesh_inputs()
    if args.stage == 'ring-validity':
        _probe_ring_validity(mesh, sharded)
    elif args.stage == 'stream2':
        _probe_stream2(mesh)
    elif args.stage == 'stream2-hash':
        _probe_stream2_hash(mesh)
    elif args.stage == 'metadata':
        _probe_candidate_metadata(mesh)
    elif args.stage == 'score-keys':
        _probe_score_keys(mesh)
    else:
        _probe_hash_jaxpr()


if __name__ == '__main__':
    main()
