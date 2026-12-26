"""Passive timing of the first complete request on live permutation programs.

A fresh preparation is the decision point here. Include preparation, first
compile/load, search, solution replay and final history readiness exactly
once. This record is separate from the steady-state per-layer timing API.
No extra TPU invocation and no synchronization inside a depth.
"""
from dataclasses import dataclass
from math import isfinite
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
    return (plan.shard_count, plan.parents_per_slot, plan.rings_per_consume, plan.final_chunk_width)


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
           tuple(tuple(solution.path.moves) for solution in solutions))
    with _lock:
        _live[history] = _Observation(plan, key, elapsed, peaks)


def choose_observed(plan, target, max_steps, limits, pins):
    """Select only from matched, resident histories of normal, fresh searches.

    Compare complete costs on the same inputs and horizon. Only vary
    final chunking automatically between starts. Changing S3 shards can
    change ties, and changing ring shapes can change S1 rounding or stop.
    Comparing links on past starts cannot justify such a change.
    """
    if target is None:
        return plan
    scope = (target, plan.beam_width, max_steps, limits)
    with _lock:
        records = [(history, obs) for history, obs in _live.items()
                   if obs.key[:4] == scope]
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
        if axes[:3] != baseline[:3]:
            continue
        if budget is not None and (len(obs.peaks) != plan.rank_count or not all(obs.peaks) or max(obs.peaks) > budget
                                   or obs.geometry.estimated_device_peak_bytes_per_rank > budget):
            continue
        options.setdefault(axes, []).append((history, obs))

    best, gain = plan, 0.0
    for samples in options.values():
        differences = []
        for original, earlier in references:
            matches = [(history, later) for history, later in samples if later.key == earlier.key]
            if not matches:
                break
            # Only the complete link sequence can establish identical
            # publications. Keep the same case weights for every layout.
            if not all(original.same_published_links(history) for history, _ in matches):
                break
            differences.append(earlier.seconds - sum(obs.seconds for _, obs in matches) / len(matches))
        else:
            posterior = paired_posterior(differences)
            if posterior.expected_gain_seconds > gain:
                gain = posterior.expected_gain_seconds
                best = samples[0][1].geometry
    return best
