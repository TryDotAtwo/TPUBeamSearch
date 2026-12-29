"""Host lifetime on one managed Cloud TPU queued resource.

Same provisioning product and environment only. Use occupied seconds as
the unit of cost at the same all-in rate. No persistent disk survives
release. Queue time affects elapsed time only. The provider does not
offer stop/restore on this API.
"""
import time
from math import fsum, isfinite
from statistics import fmean


def seconds(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def return_samples(history, now, horizon):
    """Only use fully observed intervals, including windows without demand.

    Resolve a return by a routed continuation or a later compatible
    submission after release. A failed submission has no setup credit.
    The controller supplies observations from before this request.
    """
    records = sorted((r for r in history if seconds(r.get("submitted"))
                      and r["submitted"] <= now), key=lambda r: r["submitted"])
    samples = []
    for prior in records:
        for gap in prior.get("empty", ()):
            start = gap.get("at")
            if not seconds(start) or start + horizon > now:
                continue  # right censored
            events = []
            if seconds(gap.get("delay")) and gap["delay"] <= horizon:
                events.append((gap["delay"], gap))
            for later in records:
                if start < later["submitted"] <= start + horizon:
                    events.append((later["submitted"] - start, later))
                    break
            if not events:
                samples.append((None, 0., 0., 0.))
                continue
            delay, event = min(events, key=lambda pair: pair[0])
            paid, queue, work = (event.get(k) for k in ("setup", "queue", "work"))
            if not all(map(seconds, (paid, queue, work))) or not work:
                samples.append((delay, 0., 0., 0.))
            else:
                samples.append((delay, paid, queue, work))
    return samples


def decide(samples, *, spent, idle_left, time_left, lookup, current_setup):
    """Price one wake, condition again if the queue is still empty.

    Bayesian bootstrap predictive weights are 1/n per opportunity, including
    nonreturns. Between observed arrival times waiting cannot add a hit.
    Charge for detecting a return late, for idle misses and for the extra
    read. Require improvement in both paid and wall seconds without an
    arbitrary exchange rate. Reserve work including a possible cold build.
    """
    out = dict(action="release", stop_available=False, idle_seconds=0.,
               break_even_idle_if_certain=current_setup,
               reason="no_authorized_idle")
    if not all(map(seconds, (spent, idle_left, time_left, lookup, current_setup))):
        raise ValueError("invalid lease duration")
    if not idle_left:
        return out
    pool = [row for row in samples if row[0] is None or row[0] > spent]
    out.update(samples=len(pool), no_return=sum(r[0] is None for r in pool))
    if len(pool) < 2:
        # A single observation has zero residual degrees of freedom.
        return dict(out, reason="unknown_return_distribution")
    out["reason"] = "no_payback_within_lease"
    best = (0., 0.)
    for at in sorted({r[0] for r in pool if r[0] is not None}):
        wake = at - spent
        charge = wake + lookup
        if charge > min(idle_left, time_left):
            continue
        hits = [r for r in pool if r[0] is not None and r[0] <= at]
        if any(work <= 0 or charge + work > time_left for _, _, _, work in hits):
            continue
        # Credit only common setup. Do not assume a cache hit, cheaper
        # model installation, or locally available data on the next task.
        avoided = [min(current_setup, r[1]) for r in hits]
        saving = fsum(avoided) / len(pool) - charge
        latency = fsum(net + queue - (at + lookup - delay)
                       for net, (delay, _, queue, _) in zip(avoided, hits)) / len(pool)
        if saving > 0 and latency > 0 and (latency, saving) > best:
            best = latency, saving
            out.update(action="keep", reason="lower_time_and_occupancy",
                       idle_seconds=wake, probability_by_wake=len(hits) / len(pool),
                       expected_paid_seconds_saved=saving, expected_wall_seconds_saved=latency,
                       conditional_return_seconds=fmean(r[0] - spent for r in hits))
    return out


class Session:
    """Share one hard idle allowance and one retirement deadline across revisions."""

    def __init__(self, policy, *, born, setup):
        self.setup = setup
        self.left = policy.get("idle", 0)
        self.samples = list(policy.get("samples", ()))
        self.active_gap = None
        submitted = policy.get("submitted", born)
        self.log = dict(scope=policy.get("scope"), submitted=submitted,
                        queue=max(0., born - submitted), setup=setup,
                        idle_seconds=0., empty=[])

    def completed(self, duration):
        if "work" not in self.log:
            self.log["work"] = duration
        if self.active_gap is not None:
            # The observed delay is an upper endpoint from the next read.
            # Fresh startup was avoided. Do not impute a queue advantage.
            self.active_gap.update(work=duration, setup=self.setup, queue=0.)
            self.active_gap = None

    def following(self, read, deadline, lookup, *, before_wait=None):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None, "deadline"
        job, reason = read(remaining)
        if reason != "empty":
            return job, reason
        gap = dict(at=time.time(), decisions=[])
        self.log["empty"].append(gap)
        start = time.monotonic()
        while True:
            now = time.monotonic()
            action = decide(self.samples, spent=now - start, idle_left=self.left,
                            time_left=max(0., deadline - now), lookup=lookup,
                            current_setup=self.setup)
            gap["decisions"].append(action)
            if action["action"] != "keep":
                return None, "empty"
            end = min(deadline, now + self.left)
            if before_wait is not None:
                # Save the completed result before the first paid wait.
                # Outbox latency consumes this interval too.
                before_wait()
                before_wait = None
            wake = min(end, now + action["idle_seconds"])
            time.sleep(max(0., wake - time.monotonic()))
            remaining = end - time.monotonic()
            if remaining <= 0:
                job, reason = None, "deadline"
            else:
                job, reason = read(remaining)
            after = time.monotonic()
            idle = after - now
            self.log["idle_seconds"] += idle
            self.left = max(0., self.left - idle)
            if job is not None:
                gap["delay"] = after - start
                self.active_gap = gap
            if reason != "empty":
                return job, reason
