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
                samples.append((None, None, None, None, False))
                continue
            delay, event = min(events, key=lambda pair: pair[0])
            failed = event.get("failed") is True or event.get("ok") is False
            # Keep missing measurements distinct from an unsuccessful
            # attempt of measured duration. These rows enter the VM startup
            # script as literals. Never pass arbitrary outbox fields to it.
            elapsed = "elapsed_seconds" if failed else "work"
            values = [event.get(k) for k in ("setup", "queue", elapsed)]
            samples.append((delay, *(x if seconds(x) else None for x in values), failed))
    return samples


def _return_bounds(row, remaining, current_setup):
    """Net credit before idle and detection costs, in paid and wall seconds.

    Count a failed attempt as potentially wasted work on the retained
    host. Cap that debit by its remaining lifetime. Do not infer success
    from an arrival. The upper credit for an unmeasured setup is limited
    to the environment we already have. An unknown queue has no finite
    measured upper bound and earns no guaranteed wall-time credit.
    """
    _, setup, queue, work, *flags = row
    if flags and flags[0]:
        low = -min(remaining, work) if seconds(work) else -remaining
        high = low if seconds(work) else 0.
        return "failed", low, high, low, high
    timed = seconds(work) and work > 0
    if timed and work > remaining:
        # A replay of this particular job would hit the hard deadline.
        # It can waste the rest of this lease, never a second lease.
        return "too_long", -remaining, -remaining, -remaining, -remaining

    known = timed and seconds(setup) and seconds(queue)
    high = min(current_setup, setup) if seconds(setup) else current_setup
    low = (high if seconds(setup) else 0.) if timed else -remaining
    wall_low = low + (queue if timed and seconds(queue) else 0.)
    wall_high = high + queue if seconds(queue) else None
    return "completed" if known else "unmeasured", low, high, wall_low, wall_high


def decide(samples, *, spent, idle_left, time_left, lookup, current_setup):
    """Price one wake, condition again if the queue is still empty.

    Bayesian bootstrap predictive weights are 1/n per opportunity, including
    failures and nonreturns. Every outcome pays the idle interval and
    lookup. An arrival additionally pays its detection delay. Buy a wait
    only when both lower bounds beat release at the current tariff.
    """
    out = dict(action="release", stop_available=False, idle_seconds=0.,
               break_even_idle_if_certain=current_setup,
               reason="no_authorized_idle")
    if not all(map(seconds, (spent, idle_left, time_left, lookup, current_setup))):
        raise ValueError("invalid lease duration")
    if not idle_left:
        return out
    pool = [row for row in samples if row[0] is None or row[0] > spent]
    n = len(pool)
    out.update(samples=n, no_return=sum(r[0] is None for r in pool))
    if n < 2:
        # A single observation has zero residual degrees of freedom.
        return dict(out, reason="unknown_return_distribution")
    out["reason"] = "no_payback_within_lease"
    best = None
    for at in sorted({r[0] for r in pool if r[0] is not None}):
        wake = at - spent
        charge = wake + lookup
        if charge > idle_left or charge >= time_left:
            # No workload can be served at or past the retirement deadline.
            if best is None:
                out["reason"] = "insufficient_time" if charge >= time_left else "idle_limit"
            break
        hits = [r for r in pool if r[0] is not None and r[0] <= at]
        bounds = [_return_bounds(r, time_left - charge, current_setup) for r in hits]
        outcomes, low, high, wall_low, wall_high = zip(*bounds)
        delay = fsum(at + lookup - r[0] for r in hits)
        paid = (fsum(low) / n - charge, fsum(high) / n - charge)
        wall = ((fsum(wall_low) - delay) / n,
                None if None in wall_high else (fsum(wall_high) - delay) / n)
        saving, latency = paid[0], wall[0]
        keep = saving > 0 and latency > 0
        possible = paid[1] > 0 and (wall[1] is None or wall[1] > 0)
        # If no wake pays under both lower bounds, report the most
        # informative rejected option. An optimistic endpoint cannot
        # authorize a wait.
        ordering = (keep, possible, latency, saving)
        if best is not None and ordering <= best:
            continue
        best = ordering
        reason = ("lower_time_and_occupancy" if keep else
                  "uncertain_payback" if possible else "no_payback_within_lease")
        out.update(action="keep" if keep else "release", reason=reason,
                   idle_seconds=wake if keep else 0., evaluated_idle_seconds=wake,
                   probability_by_wake=len(hits) / n,
                   outcomes_by_wake={key: outcomes.count(key) for key in sorted(set(outcomes))},
                   expected_paid_seconds_bounds=paid, expected_wall_seconds_bounds=wall,
                   expected_paid_seconds_saved=saving if paid[0] == paid[1] else None,
                   expected_wall_seconds_saved=latency if wall[0] == wall[1] else None,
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
