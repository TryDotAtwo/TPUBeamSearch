"""Host scheduling for rank-sharded, donor-style candidate rings."""
from contextvars import ContextVar
from functools import partial
import os
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P

from .beam_adjacency import GraphTransitions
from .beam_candidate_ring import CandidateRingBatch
from .beam_frontier_ring import (
    FrontierRingInputs, gather_frontier_ring, gather_frontier_window, validate_rings_per_consume,
    word_feature_window,
)
from .beam_stream2_batch import Stream2Batch
from .beam_stream2_sparse import SparseHashPlan
from .tpu_layout import pad_to_multiple


_consumer_window_observer = ContextVar('consumer_window_observer', default=None)


def _gather_cube555_features(frontier, live_count, indices, arithmetic, *,
                             parents_per_slot, move_count, ring_relative_payload, interpret, aligned=False):
    """Gather one rank's single-slot window in the exact prefix's input shape."""
    from .beam_final_paged_arena import _gather_words
    from .beam_frontier_ring import _ring_controls
    from .beam_score import _cube555_word_features

    starts, failed, controls = _ring_controls(
        indices, live_count[0], frontier.locator.size, parents_per_slot, 1,
        parents_per_slot, parents_per_slot * move_count, ring_relative_payload=ring_relative_payload)
    rows = starts[:, None] + jnp.arange(parents_per_slot, dtype=jnp.int32)
    live = (~failed[:, None]) & (rows < live_count[0].astype(jnp.int32))
    logical = jnp.where(live, rows, 0)
    if aligned and frontier.arena.shape[1:] == (24, 128):
        from .beam_paged_word_gather import gather_paged_word_rows

        with jax.named_scope('orbit_aligned_read'):
            slots = jnp.take(frontier.locator, logical.reshape(-1), mode='clip')
            sources, bases = gather_paged_word_rows(frontier.arena, slots)
        labels = _cube555_word_features(sources, arithmetic, bases=bases, interpret=interpret)
    else:
        with jax.named_scope('orbit_scalar_read'):
            words = _gather_words(frontier, logical)
        labels = _cube555_word_features(words.reshape((-1, 24)), arithmetic, interpret=interpret)
    return FrontierRingInputs(jnp.where(live.reshape((-1, 1)), labels, jnp.uint8(0)), *controls)


class _ConsumerBlock(NamedTuple):
    width: int
    producer: object
    consumer: object
    call: object
    produce_window: object | None
    owned_call: object | None = None
    tune_gather: object | None = None
    owned_without_jobs: object | None = None
    activate_alternative: object | None = None


class ShardedFrontierCalls(NamedTuple):
    producer: object
    consumer: object
    world_size: int
    candidate_capacity: int
    parents_per_slot: int
    slot_count: int
    move_count: int
    bucket_count: int
    suffix_count: int
    has_k1_table: bool
    has_suffix_words: bool
    mesh: object
    consumer_block: _ConsumerBlock | None = None
    prepare_edges: object | None = None


def candidate_round_state_specs():
    """Partition every per-rank round-state leaf on its leading mesh axis."""
    from .beam_candidate_round import CandidateRoundState
    from .beam_runner import StreamRoundState

    stream_specs = StreamRoundState(
        P('core', None, None, None),
        P('core', None, None, None),
        P('core', None, None, None),
        P('core', None, None),
        P('core', None, None),
        P('core', None, None),
        P('core', None, None),
        P('core', None, None),
        P('core', None, None),
        P('core', None, None),
    )
    return CandidateRoundState(
        stream_specs,
        P('core', None, None),
        P('core', None, None),
        P('core', None, None),
        P('core', None, None),
    )


def _ring_specs():
    return CandidateRingBatch(
        Stream2Batch(
            P('core', None, None),
            P('core', None, None),
            P('core', None),
            P('core', None, None),
            P('core', None, None),
            P('core', None, None),
            P('core', None, None),
        ),
        P('core', None, None),
        P('core', None, None),
        P('core', None, None),
    )


def _register_terminal_controls(state, pending):
    """Retain only the small asynchronous error/stop controls between rings."""
    for name in ('error', 'stop'):
        value = getattr(state, name, None)
        if callable(getattr(value, 'is_ready', None)):
            pending.append(value)


def _ready_terminal_status(pending):
    """Read ready lane-zero error/stop controls, never candidate data.

    This mirrors the donor dispatcher checking its solved/fatal control after
    CUDA events complete. An unresolved control does not stall independent
    producer work; ring reuse already supplies a bounded wait point.
    """
    unresolved = []
    for control in pending:
        ready = getattr(control, 'is_ready', None)
        if not callable(ready) or not ready():
            unresolved.append(control)
            continue
        host = jax.device_get(control)
        if getattr(host, 'ndim', 0) and host.shape[-1] == 128:
            host = host[..., 0]
        if any(int(value) != 0 for value in host.reshape(-1)):
            return True, unresolved
    return False, unresolved


_OWNED_STREAM_BUFFERS = ('a', 'b', 'hist_a', 'hist_b')


def _split_owned_stream_buffers(state):
    streams = state.streams
    buffers = {name: getattr(streams, name) for name in _OWNED_STREAM_BUFFERS}
    return buffers, state._replace(streams=streams._replace(**dict.fromkeys(buffers)))


def _make_consumer_block(consumer, mesh, width, *, capture_jobs=True):
    rank_stacked = NamedSharding(mesh, P(None, 'core'))
    replicated = NamedSharding(mesh, P())

    def terminal(state):
        flags = []
        for name in ('error', 'stop'):
            value = getattr(state, name, None)
            if value is not None:
                if value.ndim and value.shape[-1] == 128:
                    value = value[..., 0]
                flags.append((value != 0).reshape(-1))
        # This reduction sees the global rank axis. Every rank must execute
        # the same number of consumers because the body contains collectives.
        return lax.with_sharding_constraint(
            jnp.any(jnp.concatenate(flags)) if flags else jnp.bool_(False),
            replicated)

    @jax.jit
    def call(state, rings, count, depth, beam, force, neutral):
        if isinstance(rings, CandidateRingBatch):
            stacked = jax.tree.map(
                lambda value: lax.with_sharding_constraint(value, rank_stacked), rings)
            example_ring = jax.tree.map(
                lambda value: jax.ShapeDtypeStruct(value.shape[1:], value.dtype), stacked)
        else:
            stacked = jax.tree.map(
                lambda *values: lax.with_sharding_constraint(
                    jnp.stack(values), rank_stacked), *rings)
            example_ring = rings[0]
        jobs = ()
        if capture_jobs:
            _, job_spec = jax.eval_shape(
                consumer, state, example_ring, depth, beam, force, neutral)
            jobs = lax.with_sharding_constraint(
                jnp.zeros((width, *job_spec.shape), job_spec.dtype), rank_stacked)

        def condition(carry):
            index, _, _, stopped = carry
            return (index < count) & ~stopped

        def consume(carry):
            index, state, jobs, _ = carry
            ring = jax.tree.map(lambda values: lax.dynamic_index_in_dim(
                values, index, axis=0, keepdims=False), stacked)
            state, job = consumer(state, ring, depth, beam, force, neutral)
            if capture_jobs:
                jobs = lax.dynamic_update_index_in_dim(jobs, job, index, axis=0)
            return index + 1, state, jobs, terminal(state)

        completed, state, jobs, stopped = lax.while_loop(
            condition, consume, (jnp.int32(0), state, jobs, terminal(state)))
        # Keep the existing per-ring diagnostic tuple without launching
        # one device slice per ring from Python.
        status = jnp.stack((completed, stopped.astype(jnp.int32)))
        diagnostics = tuple(jobs[i] for i in range(width)) if capture_jobs else ()
        return state, diagnostics, status

    def call_owned(buffers, state, *args):
        # Keep only the depth-private banks and histogram storage in the donated
        # argument. In particular, old jobs and solved controls can be observed
        # by the caller after the new window has started.
        state = state._replace(streams=state.streams._replace(**buffers))
        return call(state, *args)

    from .beam_owned_aot import _optional_owned_consumer_aot

    owned = jax.jit(call_owned, donate_argnums=(0,))
    # Serialized consumers have the original diagnostic result ABI.
    return call, (_optional_owned_consumer_aot(owned, mesh, width) if capture_jobs else owned)


def make_sharded_frontier_calls(local_round_call, mesh, *, state_specs,
                                score_one_slot=None, score_ring=None,
                                score_ring_by_ring=None,
                                parents_per_slot, logical_parents_per_slot=None,
                                slot_count, move_count, weights_example,
                                bucket_count=0, k1_table_example=None,
                                suffix_words_example=None, suffix_count=0,
                                rings_per_consume=1, compact_immediate_solutions=False,
                                implicit_window_ordinals=False, frontier_codec=None,
                                decoded_state_width=160, ring_relative_payload=False,
                                direct_word_features=False, prefer_aligned_gather=False,
                                allow_aligned_gather=True):
    """Build rank-local producer and collective consumer ``shard_map`` calls.

    ``frontier_counts`` is a replicated host-published vector. Each producer
    selects its own count with ``axis_index('core')`` on device. Candidate data
    remains in rank-sharded JAX arrays from frontier gather through Stream3.
    ``score_ring_by_ring`` receives the runtime device ring ordinal in addition
    to states and weights, for fixed score tables or other ring-indexed inputs.
    ``rings_per_consume`` optionally groups bounded S3–S5 consumers in one
    dispatch. The external ``score_ring`` then scores a rank-local batch of
    that many rings, keeping its own compilation boundary. Indexed and local
    scorers still produce one ring at a time. Immediate-goal windows can
    reuse candidate hashes and an implicit zero suffix in solved append.
    Checked frontier windows can use physical lanes as S3 tie ordinals.
    ``ring_relative_payload`` uses those ordinals for explicit payloads on every
    producer path. Parent positions remain absolute rank-local indices.
    """
    ranks = getattr(mesh, 'size', None)
    if (type(ranks) is not int or ranks < 1
            or 'core' not in getattr(mesh, 'axis_names', ())):
        raise ValueError("mesh must have a 'core' axis and at least one rank")
    validate_rings_per_consume(rings_per_consume)
    scorers = (score_one_slot, score_ring, score_ring_by_ring)
    if (sum(scorer is not None for scorer in scorers) != 1
            or any(scorer is not None and not callable(scorer)
                   for scorer in scorers)):
        raise ValueError(
            'supply exactly one callable scorer: score_one_slot, score_ring, '
            'or score_ring_by_ring')
    capacity = getattr(local_round_call, 'candidate_capacity', None)
    if (type(capacity) is not int or capacity < 128
            or capacity > 16384 or capacity & (capacity - 1)):
        raise ValueError('local round call must expose a supported candidate_capacity')
    if (type(parents_per_slot) is not int or parents_per_slot <= 0
            or type(slot_count) is not int or not 1 <= slot_count <= 128
            or type(move_count) is not int or not 1 <= move_count <= 256
            or parents_per_slot * slot_count * move_count > capacity):
        raise ValueError('invalid fixed candidate-ring slot geometry')
    if type(bucket_count) is not int or bucket_count < 0:
        raise ValueError('bucket_count must be a nonnegative static integer')
    if type(suffix_count) is not int or suffix_count < 0:
        raise ValueError('suffix_count must be a nonnegative static integer')
    if (k1_table_example is None
            and (bucket_count != 0 or suffix_words_example is not None
                 or suffix_count != 0)):
        raise ValueError('K1/K2 options require the corresponding table inputs')
    if k1_table_example is not None and bucket_count == 0:
        raise ValueError('an enabled K1 table requires a positive bucket_count')
    if ((suffix_words_example is None) != (suffix_count == 0)):
        raise ValueError('suffix words and count must be supplied together')
    frontier_specs = P('core', None, None)
    if frontier_codec is not None:
        from .beam_final_paged_arena import PagedFrontier

        if score_one_slot is not None:
            raise ValueError('paged frontier requires an external ring scorer')
        frontier_specs = PagedFrontier(P('core'), P('core'), P('core'))

    weights_specs = jax.tree.map(lambda _: P(), weights_example)
    k1_specs = None if k1_table_example is None else jax.tree.map(
        lambda _: P(), k1_table_example)
    suffix_specs = None if suffix_words_example is None else jax.tree.map(
        lambda _: P(), suffix_words_example)

    produce_window = None
    tune_gather = None
    activate_alternative = None
    if score_one_slot is not None:
        relative_options = {'ring_relative_payload': True} if ring_relative_payload else {}

        def produce_local(frontier, frontier_counts, ring_index, weights,
                          generators, central, zobrist, k1_table, suffix_words):
            rank = lax.axis_index('core')
            local_frontier = frontier[0]
            local_count = lax.dynamic_index_in_dim(
                frontier_counts, rank, axis=0, keepdims=False).reshape((1,))
            ring, _ = local_round_call.produce_frontier_ring(
                local_frontier, local_count, ring_index, score_one_slot, weights,
                generators, central, zobrist,
                parents_per_slot=parents_per_slot, slot_count=slot_count,
                k1_table=k1_table, bucket_count=bucket_count,
                suffix_words=suffix_words, suffix_count=suffix_count, **relative_options)
            return jax.tree.map(lambda value: value[None, ...], ring)

        producer = jax.jit(jax.shard_map(
            produce_local,
            mesh=mesh,
            in_specs=(P('core', None, None), P(), P(), weights_specs,
                      P(), P(), P(), k1_specs, suffix_specs),
            out_specs=_ring_specs(),
            check_vma=False,
        ))
    else:
        input_specs = FrontierRingInputs(
            P('core', None, None, None),
            P('core', None, None),
            P('core', None, None),
            P('core', None),
            P('core', None, None),
        )

        def rank_local_count(frontier_counts):
            rank = lax.axis_index('core')
            return lax.dynamic_index_in_dim(
                frontier_counts, rank, axis=0, keepdims=False).reshape((1,))

        def gather_paged(frontier, count, indices):
            from .beam_frontier_ring import gather_paged_frontier_rings

            return gather_paged_frontier_rings(
                jax.tree.map(lambda x: x[0], frontier), count, indices, frontier_codec,
                parents_per_slot=parents_per_slot, slot_count=slot_count,
                move_count=move_count, state_width=decoded_state_width,
                ring_relative_payload=ring_relative_payload)

        def gather_local(frontier, frontier_counts, ring_index):
            count = rank_local_count(frontier_counts)
            if frontier_codec is None:
                inputs = gather_frontier_ring(
                    frontier[0], count, ring_index, parents_per_slot=parents_per_slot,
                    slot_count=slot_count, move_count=move_count,
                    ring_relative_payload=ring_relative_payload)
            else:
                inputs = gather_paged(frontier, count, ring_index[0])
            return jax.tree.map(lambda value: value[None, ...], inputs)

        gather = jax.jit(jax.shard_map(
            gather_local,
            mesh=mesh,
            in_specs=(frontier_specs, P(), P()),
            out_specs=input_specs,
            check_vma=False,
        ))

        def assemble_ring(inputs, score_slots, generators, central, zobrist,
                          k1_table, suffix_words, *, implicit_ordinals=False,
                          sparse_hash_goals=None):
            ring_options = {'emit_payload': False} if implicit_ordinals else {}
            if sparse_hash_goals is not None:
                ring_options['sparse_hash_goals'] = sparse_hash_goals
            ring = local_round_call.produce_ring(
                inputs.parent_slots, generators, central, zobrist,
                inputs.parent_counts[:, :1], score_slots,
                inputs.parent_bases, inputs.payload_ring_base,
                k1_table=k1_table, bucket_count=bucket_count,
                suffix_words=suffix_words, suffix_count=suffix_count, **ring_options)

            batch = ring.batch
            extra_count = inputs.error[0, 0]
            old_count = batch.error[0, 0]
            total_error = jnp.where(
                old_count > jnp.uint32(0xffffffff) - extra_count,
                jnp.uint32(0xffffffff), old_count + extra_count)
            first_error = jnp.minimum(
                batch.error[1, 0],
                jnp.where(extra_count != 0, inputs.error[1, 0],
                          jnp.uint32(0xffffffff)))
            lanes = jnp.arange(128, dtype=jnp.uint32)
            merged_error = jnp.stack((
                jnp.where(lanes == 0, total_error, jnp.uint32(0)),
                jnp.where(lanes == 0, first_error, jnp.uint32(0))))
            batch = batch._replace(
                count=jnp.where(extra_count != 0,
                                jnp.zeros_like(batch.count), batch.count),
                error=merged_error,
                found=jnp.where(extra_count != 0,
                                jnp.zeros_like(batch.found), batch.found))
            return ring._replace(batch=batch, error=merged_error)

        def assemble_local(inputs, score_slots, generators, central, zobrist,
                           k1_table, suffix_words):
            ring = assemble_ring(jax.tree.map(lambda value: value[0], inputs),
                                 score_slots[0], generators, central, zobrist,
                                 k1_table, suffix_words)
            return jax.tree.map(lambda value: value[None, ...], ring)

        assembler = jax.jit(jax.shard_map(
            assemble_local,
            mesh=mesh,
            in_specs=(input_specs, P('core', None, None, None),
                      P(), P(), P(), k1_specs, suffix_specs),
            out_specs=_ring_specs(),
            check_vma=False,
        ))

        def validate_frontier(frontier):
            if frontier_codec is None:
                valid = (frontier.ndim == 3 and frontier.shape[0] == ranks
                         and frontier.dtype == jnp.uint8)
            else:
                valid = (isinstance(frontier, PagedFrontier) and frontier.locator.ndim == 2
                         and frontier.locator.shape[0] == ranks)
            if not valid:
                raise ValueError('frontier must be rank-sharded uint8 [ranks,capacity,state]')

        def reshape_scores(scores, parent_count, slots_shape):
            expected_scores = (parent_count, move_count)
            if (not hasattr(scores, 'shape') or scores.shape != expected_scores
                    or not hasattr(scores, 'dtype')
                    or not (jnp.issubdtype(scores.dtype, jnp.floating)
                            or scores.dtype == jnp.uint32)):
                raise ValueError(
                    'external score callback must return floating or uint32 '
                    f'{expected_scores} scores for the flattened gathered parents')
            return jnp.reshape(scores, (*slots_shape[:-1], move_count))

        def produce_with_external_scorer(frontier, frontier_counts,
                                         ring_index, weights, generators,
                                         central, zobrist, k1_table,
                                         suffix_words):
            validate_frontier(frontier)
            inputs = gather(frontier, frontier_counts, ring_index)
            states = inputs.parent_slots.reshape((-1, inputs.parent_slots.shape[-1]))
            if score_ring_by_ring is None:
                scores = score_ring(states, weights)
            else:
                scores = score_ring_by_ring(states, weights, ring_index)
            return assembler(
                inputs, reshape_scores(scores, states.shape[0], inputs.parent_slots.shape),
                generators, central, zobrist,
                k1_table, suffix_words)

        # Keep the exact model's compiled inference calls outside the producer
        # JIT. Parent and score arrays remain device values between these calls.
        producer = produce_with_external_scorer

        if score_ring is not None and rings_per_consume > 1:
            width = rings_per_consume
            window_slots = width * slot_count
            # Only a scorer accepting 150 logical labels may bypass the
            # 160-byte decode. S2 still receives its neutral ten-byte tail.
            word_features = word_feature_window(
                direct_word_features and getattr(frontier_codec, 'arithmetic', None) is not None,
                decoded_state_width, parents_per_slot, slot_count, width)
            window_specs = (input_specs._replace(parent_slots=P('core', None))
                            if word_features else input_specs)
            sparse_window_saves_tiles = (
                pad_to_multiple(window_slots * parents_per_slot, 128)
                < window_slots * pad_to_multiple(parents_per_slot, 128))

            def gather_window_local(frontier, frontier_counts, first, count, *, aligned):
                live = rank_local_count(frontier_counts)
                if frontier_codec is None:
                    inputs = gather_frontier_window(
                        frontier[0], live, first, count, width=width,
                        parents_per_slot=parents_per_slot, slot_count=slot_count,
                        move_count=move_count, ring_relative_payload=ring_relative_payload)
                else:
                    offsets = jnp.minimum(jnp.arange(width, dtype=jnp.uint32), count - 1)
                    if word_features:
                        inputs = _gather_cube555_features(
                            jax.tree.map(lambda x: x[0], frontier), live, first[0] + offsets,
                            frontier_codec.arithmetic, parents_per_slot=parents_per_slot,
                            move_count=move_count, aligned=aligned,
                            ring_relative_payload=ring_relative_payload,
                            interpret=(isinstance(mesh, jax.sharding.Mesh)
                                       and mesh.devices.flat[0].platform == 'cpu'))
                        return FrontierRingInputs(inputs.parent_slots,
                                                  *(x[None, ...] for x in inputs[1:]))
                    inputs = gather_paged(frontier, live, first[0] + offsets)
                return jax.tree.map(lambda value: value[None, ...], inputs)

            def build_gather(aligned):
                return jax.jit(jax.shard_map(
                    partial(gather_window_local, aligned=aligned), mesh=mesh,
                    in_specs=(frontier_specs, P(), P(), P()),
                    out_specs=window_specs, check_vma=False,
                ))

            aligned_override = os.environ.get('TPUBS_EXPERIMENTAL_R8_GATHER')
            preferred = prefer_aligned_gather if aligned_override is None else aligned_override == '1'
            # The session has already checked line shape and live memory.
            # A rejected implementation cannot be reached by calibration,
            # retained evidence, or a manual preference override.
            aligned = allow_aligned_gather and preferred
            gather_window = build_gather(aligned)

            if word_features and allow_aligned_gather and aligned_override is None:
                primary = 'aligned' if aligned else 'words'
                readers = {primary: gather_window}
                # A successful read-only pilot can hand its exact executable
                # to this same search. Keep lazy jit callables for later shapes.
                pilot = {}

                def reader(name):
                    if name not in readers:
                        readers[name] = build_gather(name == 'aligned')
                    return readers[name]

                def activate_alternative():
                    nonlocal gather_window
                    previous = gather_window
                    alternate = 'words' if aligned else 'aligned'
                    gather_window = pilot.pop(alternate, None) or reader(alternate)

                    def restore():
                        nonlocal gather_window
                        gather_window = previous
                    return restore

                def tune_gather(frontier, counts, measure, *, apply=True):
                    """Calibrate one live window outside the ring loop, without donation."""
                    nonlocal gather_window
                    from dataclasses import asdict
                    from math import ceil
                    from time import perf_counter
                    from .beam_timing import paired_seconds
                    validate_frontier(frontier)
                    if frontier.arena.shape[2:] != (24, 128):
                        return dict(selected='configured', reason='unsupported_page_layout')
                    if (len(counts) != ranks or any(
                            type(n) is not int or not 0 <= n <= frontier.locator.shape[1]
                            for n in counts)):
                        raise ValueError('invalid published rank counts for gather calibration')
                    if min(counts) < width * parents_per_slot:
                        return dict(selected='configured', reason='no_complete_window')
                    began = perf_counter()
                    # Use production placement. Otherwise a measurement can
                    # pay for a second program on the first real window.
                    controls = NamedSharding(mesh, P())
                    args = (frontier, jax.device_put(np.asarray(counts, np.uint32), controls),
                            jax.device_put(np.asarray([0], np.uint32), controls),
                            jax.device_put(np.uint32(width), controls))
                    choices = {key: reader(key) for key in ('words', 'aligned')}
                    cases, build_seconds = {}, {}
                    for name, call in choices.items():
                        started = perf_counter()
                        cases[name] = (call.lower(*args).compile(), args)
                        build_seconds[name] = perf_counter() - started
                    # Compare the complete logical labels and S2 controls on device.
                    # The host sees one boolean. No scorer, candidate pool or A/B work.
                    def equal(x, y):
                        matches = jax.tree.map(lambda a, b: jnp.all(a == b), x, y)
                        return jnp.all(jnp.stack(jax.tree.leaves(matches)))

                    if not bool(jax.device_get(jax.jit(equal)(
                            cases['words'][0](*args), cases['aligned'][0](*args)))):
                        from .beam_decision import ReaderMismatch
                        raise ReaderMismatch('aligned gather changed labels or ring controls')
                    report = measure(cases, warmups=1, repeats=2)
                    # One AB and one BA round balance a constant order
                    # effect. At this point the build and validation costs
                    # are sunk. The selected reader does not recompile.
                    posterior = paired_seconds(report, 'words', 'aligned')
                    gain = posterior.expected_gain_seconds
                    selected = 'aligned' if gain > 0 else 'words'
                    if apply:
                        gather_window = choices[selected]
                    else:
                        alternate = 'words' if aligned else 'aligned'
                        pilot[alternate] = cases[alternate][0]
                    paid = perf_counter() - began
                    improvement = gain if not aligned else -gain
                    return dict(selected=selected, baseline=primary, timing=report,
                                checked_rows=ranks * width * parents_per_slot,
                                build_seconds=build_seconds, tuning_seconds=paid,
                                gain_per_window=asdict(posterior),
                                gross_payback_windows=(ceil(paid / improvement)
                                                       if improvement > 0 else None))

            def assemble_window_local(inputs, score_slots, generators, central,
                                      zobrist, k1_table, suffix_words):
                local_inputs = jax.tree.map(lambda value: value[0], inputs)
                if word_features:
                    padded = jnp.pad(inputs.parent_slots, ((0, 0), (0, 10)))
                    local_inputs = local_inputs._replace(
                        parent_slots=padded.reshape((width, 1, parents_per_slot, 160)))
                hash_goals = None
                if (sparse_window_saves_tiles and isinstance(zobrist, SparseHashPlan)
                        and k1_table is None):
                    hash_goals = local_round_call.sparse_hash_goal_window(
                        local_inputs.parent_slots, zobrist, local_inputs.parent_counts[..., 0])

                def assemble(item):
                    ring_inputs, ring_scores, sparse_hash_goals = item
                    ring = assemble_ring(ring_inputs, ring_scores, generators,
                                         central, zobrist, k1_table, suffix_words,
                                         implicit_ordinals=implicit_window_ordinals,
                                         sparse_hash_goals=sparse_hash_goals)
                    if compact_immediate_solutions and k1_table_example is None:
                        ring = ring._replace(batch=ring.batch._replace(
                            solution_hashes=None, suffix_ids=None))
                    return ring

                items = (local_inputs, score_slots[0], hash_goals)
                if (hash_goals is not None and slot_count == 1
                        and implicit_window_ordinals and compact_immediate_solutions):
                    # Sparse hashes already span the window. Batch independent
                    # S2 checks here, keeping admission and stop in ring order.
                    rings = jax.vmap(assemble)(items)
                else:
                    rings = lax.map(assemble, items)
                # Preserve the assembled window. A tuple of ring slices would
                # require rebuilding every leaf at the consumer JIT boundary.
                return jax.tree.map(lambda value: value[:, None, ...], rings)

            assemble_window = jax.jit(jax.shard_map(
                assemble_window_local, mesh=mesh,
                in_specs=(window_specs, P('core', None, None, None, None),
                          P(), P(), P(), k1_specs, suffix_specs),
                out_specs=jax.tree.map(lambda spec: P(None, *spec), _ring_specs()),
                check_vma=False,
            ))

            def produce_window(frontier, frontier_counts, first, count, weights,
                               generators, central, zobrist, k1_table, suffix_words):
                validate_frontier(frontier)
                inputs = gather_window(frontier, frontier_counts, first, count)
                # Rank is the leading axis before and after the exact scorer.
                # Flattening leaves all consecutive rings of a rank together.
                states = inputs.parent_slots.reshape((-1, inputs.parent_slots.shape[-1]))
                scores = score_ring(states, weights)
                slots_shape = ((ranks, width, 1, parents_per_slot, 150)
                               if word_features else inputs.parent_slots.shape)
                return assemble_window(
                    inputs, reshape_scores(scores, states.shape[0], slots_shape),
                    generators, central, zobrist, k1_table, suffix_words)

    prepare_edges = None
    if logical_parents_per_slot is not None and not isinstance(weights_example, GraphTransitions):
        raise ValueError("only CSR inputs can compact logical parent rings")
    if isinstance(weights_example, GraphTransitions) and (
            weights_example.extended_edges or logical_parents_per_slot is not None):
        from .beam_edge_stream import make_edge_stream
        if (slot_count != 1 or move_count != weights_example.move_count or score_ring is None
                or k1_table_example is not None or frontier_codec is not None):
            raise ValueError("edge streaming requires one immediate graph slot")
        prepare_edges, producer, produce_window = make_edge_stream(
            mesh, weights_example, _ring_specs(), assemble_ring,
            parents_per_slot=parents_per_slot, rings_per_consume=rings_per_consume,
            implicit_ordinals=implicit_window_ordinals, compact_immediate=compact_immediate_solutions,
            ring_relative_payload=ring_relative_payload, logical_parents_per_slot=logical_parents_per_slot)

    def consume_local(state, ring, depth, beam, force, neutral):
        local_state = jax.tree.map(lambda value: value[0], state)
        local_ring = jax.tree.map(lambda value: value[0], ring)
        next_state, jobs = local_round_call.consume_ring(
            local_state, local_ring, depth, beam, force, neutral)
        next_state = jax.tree.map(lambda value: value[None, ...], next_state)
        return next_state, jobs[None, ...]

    consumer = jax.jit(jax.shard_map(
        consume_local,
        mesh=mesh,
        in_specs=(state_specs, _ring_specs(), P(), P(), P(), P()),
        out_specs=(state_specs, P('core', None, None, None)),
        check_vma=False,
    ))
    consumer_block = None
    if rings_per_consume > 1:
        block_call, owned_block_call = _make_consumer_block(consumer, mesh, rings_per_consume)
        # Construct a lazy JIT, no second compile. Existing serialized
        # programs must continue to load with the wide result signature.
        lean = None
        if not hasattr(owned_block_call, 'aot_status'):
            _, lean = _make_consumer_block(consumer, mesh, rings_per_consume, capture_jobs=False)
        consumer_block = _ConsumerBlock(
            rings_per_consume, producer, consumer, block_call, produce_window,
            owned_block_call, tune_gather, lean, activate_alternative)
    return ShardedFrontierCalls(
        producer, consumer, ranks, capacity, logical_parents_per_slot or parents_per_slot, slot_count,
        move_count, bucket_count, suffix_count,
        k1_table_example is not None, suffix_words_example is not None, mesh,
        consumer_block, prepare_edges)


def _ring_origin(index, table, lanes):
    """Encode the existing replicated launch offset, without a device read.

    For regular wide rows, split the absolute position before narrowing to
    u32. Python integers cover even a layer with over 2**32 logical rings.
    CSR offsets already fit in a signed device index.
    """
    if (isinstance(table, GraphTransitions) and table.extended_edges
            and table.row_stride is not None):
        return divmod(index * lanes, table.row_stride)
    return (index,)


def _run_consumer_blocks(block, pool, state, frontier, rank_counts, ring_epochs,
                         weights, generators, central, zobrist, depth, beam,
                         force, neutral, k1_table, suffix_words, *, own_stream_buffers,
                         capture_jobs, replicated=None, ring_lanes=None):
    if block.width > pool.ring_count:
        raise ValueError('candidate ring pool must cover rings_per_consume')
    pool.wait_for_consumers()
    initial_controls = []
    _register_terminal_controls(state, initial_controls)
    if _ready_terminal_status(initial_controls)[0]:
        return state, ()

    consume = block.call
    if own_stream_buffers and block.owned_call is not None:
        owned = block.owned_call
        if not capture_jobs and getattr(block, 'owned_without_jobs', None) is not None:
            owned = block.owned_without_jobs

        def consume(state, *args):
            return owned(*_split_owned_stream_buffers(state), *args)

    # The frontier and message data remain sharded. These immutable controls
    # already live on the host and all ranks use identical values. Place them
    # in the P() layout consumed by the window calls without first executing
    # scalar conversion programs on the default TPU. Only the full count and
    # (when present) one tail count can be live, regardless of search width.
    count_controls = {}

    def counts(count):
        if count not in count_controls:
            if replicated is None:
                pair = (jnp.uint32(count), jnp.int32(count))
            else:
                pair = (jax.device_put(np.uint32(count), replicated),
                        jax.device_put(np.int32(count), replicated))
            count_controls[count] = pair
        return count_controls[count]

    def produce(rings, first, count):
        if block.produce_window is None:
            for index in range(first, first + count):
                rings.append(block.producer(
                    frontier, rank_counts, jnp.asarray(_ring_origin(index, generators, ring_lanes), jnp.uint32),
                    weights, generators, central, zobrist, k1_table, suffix_words))
            # Reuse the last live ring to keep the same tail shape.
            rings.extend([rings[-1]] * (block.width - count))
            for ring in rings:
                pool.validate_ring(ring)
        else:
            origin = _ring_origin(first, generators, ring_lanes)
            offset = (jnp.asarray(origin, jnp.uint32) if replicated is None else
                      jax.device_put(np.asarray(origin, np.uint32), replicated))
            rings.append(block.produce_window(
                frontier, rank_counts, offset,
                counts(count)[0], weights, generators, central, zobrist,
                k1_table, suffix_words))
            pool.validate_ring(rings[0], window_width=block.width)

    # Window production reads only the immutable frontier and scorer inputs.
    # Reserve room for both fixed-shape windows and use one controller to
    # submit whole-mesh calls in the same order on every rank.
    frontier_array = getattr(frontier, 'arena', getattr(frontier, 'ends', frontier))
    lookahead = (block.produce_window is not None
                 and getattr(frontier_array, 'is_fully_addressable', False)
                 and pool.ring_count >= 2 * block.width)
    jobs = []
    rings = []
    prefetched = []
    result = None
    observer = _consumer_window_observer.get()
    try:
        for first in range(0, ring_epochs, block.width):
            count = min(block.width, ring_epochs - first)
            epoch = pool.next_epoch
            if observer is not None:
                observer.begin(first, count, epoch)
            if not rings:
                produce(rings, first, count)
            inputs = tuple(rings) if block.produce_window is None else rings[0]
            span = counts(count)[1] if block.produce_window is not None else jnp.int32(count)
            result = consume(state, inputs, span, depth, beam, force, neutral)

            prefetch_error = None
            next_first = first + block.width
            if lookahead and next_first < ring_epochs:
                try:
                    produce(prefetched, next_first,
                            min(block.width, ring_epochs - next_first))
                except Exception as error:
                    # The current consumer may still succeed or stop. Its
                    # completion owns the earlier epochs and takes precedence.
                    prefetch_error = error

            state, block_jobs, status = jax.block_until_ready(result)
            completed, stopped = map(int, jax.device_get(status))
            if not 0 <= completed <= count or (completed != count and not stopped):
                raise RuntimeError('invalid device consumer block completion')
            pool.record_consumed_block(epoch=epoch, count=completed)
            if observer is not None:
                observer.finish(completed, bool(stopped))
            if capture_jobs:
                jobs.extend(block_jobs[:completed])
            if stopped:
                drain_error = pool._block_value(prefetched)
                if drain_error is not None:
                    raise drain_error
                break
            if prefetch_error is not None:
                raise prefetch_error

            rings, prefetched = prefetched, []
            result = None
    except BaseException as failure:
        drain_error = pool._block_value((result, rings, prefetched))
        if drain_error is not None and drain_error is not failure:
            failure.add_note(f'error draining submitted window work: {drain_error!r}')
        raise
    return state, tuple(jobs)


def run_sharded_frontier_depth(calls, pool, state, frontier,
                               frontier_counts, weights, generators,
                               central, zobrist, *, depth, beam, force,
                               neutral, k1_table=None, suffix_words=None,
                               _own_stream_buffers=False, capture_jobs=True):
    """Queue one common ring sequence across all ranks and consume in order.

    Rank counts are published host metadata. Parent states, scores, hashes,
    payload IDs, and consumer state remain device arrays. Producer launches for
    later rings are independent of earlier Stream3 state; consumers are
    sequential because every ring updates the same A/B state. If the state
    exposes asynchronous ``error`` or ``stop`` arrays, the host checks only
    ready lane-zero controls before issuing another ring. At most the already
    configured ring pool can be outstanding while a new control is unresolved;
    no new ring is issued after the stop/fatal value is observed. Set
    ``capture_jobs=False`` to release completed diagnostic tiles per window.
    """
    from .beam_candidate_outer_ring import CandidateOuterRingPool

    if not isinstance(pool, CandidateOuterRingPool):
        raise TypeError('pool must be a CandidateOuterRingPool')
    if pool.rank_count != calls.world_size:
        raise ValueError('outer-ring pool rank_count must match the sharded calls')
    if pool.candidate_capacity != calls.candidate_capacity:
        raise ValueError('outer-ring pool capacity must match the sharded calls')
    if (not isinstance(frontier_counts, (tuple, list))
            or len(frontier_counts) != calls.world_size
            or any(type(count) is not int or count < 0 for count in frontier_counts)):
        raise ValueError('frontier_counts must contain one nonnegative integer per rank')
    locator = getattr(frontier, 'locator', None)
    if locator is None:
        valid = (frontier.ndim == 3 and frontier.dtype == jnp.uint8
                 and frontier.shape[0] == calls.world_size)
        capacity = frontier.shape[1] if valid else 0
    else:
        valid = locator.ndim == 2 and locator.shape[0] == calls.world_size
        capacity = locator.shape[1] if valid else 0
    if not valid or any(count > capacity for count in frontier_counts):
        raise ValueError('frontier storage does not cover the published rank counts')
    if len(generators.shape) != 2 or generators.shape[0] != calls.move_count:
        raise ValueError('generator table does not match the compiled move_count')
    if (k1_table is not None) != calls.has_k1_table:
        raise ValueError('K1 table presence must match the compiled sharded calls')
    if (suffix_words is not None) != calls.has_suffix_words:
        raise ValueError('suffix table presence must match the compiled sharded calls')

    parents_per_ring = calls.parents_per_slot * calls.slot_count
    ring_lanes = parents_per_ring * calls.move_count
    prepare_edges = getattr(calls, 'prepare_edges', None)
    if prepare_edges is None:
        ring_epochs = (max(frontier_counts) + parents_per_ring - 1) // parents_per_ring
    else:
        frontier, edge_count = prepare_edges(frontier, frontier_counts, generators)
        ring_epochs = (edge_count + ring_lanes - 1) // ring_lanes
    block = getattr(calls, 'consumer_block', None)
    # Benchmark capture and caller-provided executables replace these fields.
    # Honor the overridden calls through the existing per-ring scheduler.
    if (block is not None and calls.producer is block.producer
            and calls.consumer is block.consumer):
        replicated = (NamedSharding(calls.mesh, P())
                      if block.produce_window is not None and isinstance(calls.mesh, jax.sharding.Mesh)
                      else None)
        rank_counts = (jnp.asarray(frontier_counts, jnp.uint32) if replicated is None else
                       jax.device_put(np.asarray(frontier_counts, np.uint32), replicated))
        return _run_consumer_blocks(
            block, pool, state, frontier, rank_counts, ring_epochs, weights,
            generators, central, zobrist, depth, beam, force, neutral,
            k1_table, suffix_words, own_stream_buffers=_own_stream_buffers,
            capture_jobs=capture_jobs, replicated=replicated, ring_lanes=ring_lanes)
    rank_counts = jnp.asarray(frontier_counts, jnp.uint32)
    job_batches = []
    pending_terminal_controls = []
    _register_terminal_controls(state, pending_terminal_controls)
    for ring_index in range(ring_epochs):
        stop_requested, pending_terminal_controls = _ready_terminal_status(
            pending_terminal_controls)
        if stop_requested:
            break
        epoch = pool.next_epoch
        pool.wait_until_reusable(epoch=epoch)
        stop_requested, pending_terminal_controls = _ready_terminal_status(
            pending_terminal_controls)
        if stop_requested:
            break
        pool.begin_production(epoch=epoch)
        ring = None
        try:
            ring = calls.producer(
                frontier, rank_counts, jnp.asarray(_ring_origin(ring_index, generators, ring_lanes), jnp.uint32),
                weights, generators, central, zobrist, k1_table, suffix_words)
            pool.publish_ready(epoch=epoch, ring=ring)
        except BaseException as failure:
            try:
                pool.abort_production(epoch=epoch, completion=ring)
            except BaseException as cleanup_failure:
                raise cleanup_failure from failure
            raise

        try:
            ring = pool.begin_stream3(epoch=epoch)
        except BaseException as failure:
            try:
                pool.abort_ready(epoch=epoch)
            except BaseException as cleanup_failure:
                raise cleanup_failure from failure
            raise
        try:
            completion = calls.consumer(state, ring, depth, beam, force, neutral)
        except BaseException as failure:
            try:
                pool.abort_stream3(epoch=epoch)
            except BaseException as cleanup_failure:
                raise cleanup_failure from failure
            raise
        try:
            state, jobs = completion
            pool.release_after_consumer(epoch=epoch, completion=completion)
        except BaseException as failure:
            try:
                pool.abort_stream3(epoch=epoch, completion=completion)
            except BaseException as cleanup_failure:
                raise cleanup_failure from failure
            raise
        if capture_jobs:
            job_batches.append(jobs)
        _register_terminal_controls(state, pending_terminal_controls)
    pool.wait_for_consumers()
    return state, tuple(job_batches)
