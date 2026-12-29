"""Passive timing of the first complete request on live permutation programs.

A fresh preparation is the decision point here. Include preparation, first
compile/load, search, solution replay and final history readiness exactly
once. This record is separate from the steady-state per-layer timing API.
No extra TPU invocation and no synchronization inside a depth.
"""
from dataclasses import dataclass
from math import isfinite
from statistics import fmean
from threading import Lock
from time import perf_counter
from weakref import WeakKeyDictionary

from .beam_decision import paired_posterior


@dataclass(frozen=True)
class _Observation:
    geometry: object
    key: tuple
    seconds: float
    peaks: tuple


# The search owns its history. Retain neither its last frontier nor its
# parents for tuning. The model references inside the target are weak too.
_live = WeakKeyDictionary()
_lock = Lock()


def _axes(plan):
    return (plan.shard_count, plan.parents_per_slot, plan.rings_per_consume,
            plan.final_chunk_width, plan.s3_peer_batch_size)


class FirstRequest:
    """One measurement opportunity per fresh session, including cache loads."""

    def __init__(self, started):
        self.setup = perf_counter() - started

    def take(self):
        setup, self.setup = self.setup, None
        return None if setup is None else (setup, perf_counter())


def remember(session, clock, start, result, solutions):
    if clock is None or result.status not in ('depth_limit', 'stop', 'collection_capacity',
                                              'collection_window', 'exhausted'):
        return
    history = result.published.history
    plan, target = session.geometry, session.geometry_timing_target
    if history.directory is not None or not history.has_full_transition(plan.beam_width):
        return
    # This completes the already scheduled copy for the last publication.
    history.wait_for_transfers()
    elapsed = clock[0] + (perf_counter() - clock[1])
    if not isfinite(elapsed) or elapsed <= 0:
        return
    try:
        peaks = tuple(int((device.memory_stats() or {}).get('peak_bytes_in_use') or 0)
                      for device in target[0])
    except (AttributeError, RuntimeError, NotImplementedError):
        # Missing optional telemetry must not turn a published result into an error.
        peaks = ()
    key = (target, plan.beam_width, session._max_steps, session._collect_limits,
           start.tobytes(), result.status, result.published.depth,
           tuple(tuple(solution.path.moves) for solution in solutions),
           tuple(getattr(result.solved, 'attempted_by_rank', ())))
    with _lock:
        _live[history] = _Observation(plan, key, elapsed, peaks)


def choose_observed(plan, target, max_steps, limits, pins, *, windows=()):
    """Select only from matched, resident histories of normal, fresh searches.

    Compare complete costs on the same inputs and horizon. Keep S3
    partitioning, logical rings and termination fixed. Only accept other
    execution windows when the caller knows that keys are invariant.
    Comparing links on past starts cannot establish this by itself.
    """
    if target is None:
        return plan
    scope = (target, plan.beam_width, max_steps, limits)
    with _lock:
        records = [(history, obs) for history, obs in _live.items()
                   if obs.key[:4] == scope]
    # Equal physical S2 rows can represent different logical CSR epochs.
    records = [(history, obs) for history, obs in records
               if obs.geometry.logical_parents_per_slot == plan.logical_parents_per_slot
               and obs.geometry.bank_capacity == plan.bank_capacity
               and obs.geometry.frontier_capacity == plan.frontier_capacity
               and obs.geometry.collector_cache == plan.collector_cache]
    baseline = _axes(plan)
    references = [(history, obs) for history, obs in records if _axes(obs.geometry) == baseline]
    if not references:
        return plan
    options = {}
    budget = plan.device_memory_budget_bytes
    for history, obs in records:
        axes = _axes(obs.geometry)
        if axes == baseline or any(pin is not None and pin != value for pin, value in zip(pins, axes)):
            continue
        if axes[:2] != baseline[:2] or axes[2] not in (windows or (baseline[2],)):
            continue
        options.setdefault(axes, []).append((history, obs))

    def cases(samples):
        grouped = {}
        for history, sample in samples:
            # Group by the pre-search input. A different termination or
            # ordered history invalidates the trial, including repeat runs.
            grouped.setdefault(sample.key[4], []).append((history, sample))
        return grouped

    controls = cases(references)
    best, gain = plan, 0.0
    for samples in options.values():
        # A peak belongs to an execution of this whole option. Dropping
        # only that execution could hide a mismatched outcome and bias
        # the posterior toward the cheapest surviving repeat.
        if budget is not None and any(
                len(obs.peaks) != plan.rank_count or
                any(not 0 < peak <= budget for peak in obs.peaks) or
                obs.geometry.estimated_device_peak_bytes_per_rank > budget
                for _, obs in samples):
            continue
        trials = cases(samples)
        if trials.keys() != controls.keys():
            continue
        differences = []
        for start, before in controls.items():
            after = trials[start]
            original, earlier = before[0]
            if any(obs.key != earlier.key or not original.same_published_links(history)
                   for history, obs in before[1:] + after):
                break
            differences.append(fmean(obs.seconds for _, obs in before)
                               - fmean(obs.seconds for _, obs in after))
        else:
            posterior = paired_posterior(differences)
            if posterior.expected_gain_seconds > gain:
                gain = posterior.expected_gain_seconds
                best = samples[0][1].geometry
    return best
