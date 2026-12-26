"""Decisions from matched wall-time differences, with no speculative launches."""
from dataclasses import dataclass
from math import fsum, hypot, isfinite, sqrt
from statistics import fmean, pvariance


@dataclass(frozen=True)
class PairedPosterior:
    samples: int
    expected_gain_seconds: float
    posterior_sd_seconds: float | None
    value_of_information_upper_seconds: float | None
    observed_range_seconds: tuple[float, float]

    def rule_out_probe(self, incremental_cost_seconds):
        """A bound can reject a probe. Passing this screen never purchases one."""
        if not isfinite(incremental_cost_seconds) or incremental_cost_seconds < 0:
            raise ValueError('probe cost must be finite and nonnegative')
        bound = self.value_of_information_upper_seconds
        return bound is not None and bound <= incremental_cost_seconds


def paired_posterior(gains):
    """Bayesian bootstrap on complete matched cases, positive means trial faster.

    With no external pseudo-observations, the posterior over the empirical
    support is Dirichlet(1,...,1), one unit per observed pair. For the
    posterior mean gain G, E[G] is the sample mean and Var[G] is the
    population variance divided by n+1. Pair *before* applying these moments
    to retain covariance between the two runs. No assumed timing noise.

    Under linear time loss the expected value of perfect information is
    (E|G| - |E G|)/2. Cauchy-Schwarz bounds E|G| by sqrt(E G^2). This is a
    bound on this choice under the observed support, not a universal bound
    for an unmeasured architecture or workload. A singleton does not
    estimate dispersion.
    """
    values = tuple(map(float, gains))
    if not values or not all(map(isfinite, values)):
        raise ValueError('expected nonempty finite paired gains')
    mean = fmean(values)
    sd = bound = None
    if len(values) > 1:
        sd = sqrt(pvariance(values, mean) / (len(values) + 1))
        bound = (hypot(mean, sd) - abs(mean)) / 2
    return PairedPosterior(len(values), mean, sd, bound, (min(values), max(values)))


def expected_product_range(gains, exposures):
    """Bounds for empirical posterior mean gain with unknown pairing.

    Each distinct case contributes one unit to its marginal distribution.
    Match their quantiles in opposite and equal order for the two extremal
    couplings (rearrangement inequality). Counts can differ. The sweep uses
    integer masses on the common n*m grid without materializing that grid.
    The bounds describe these marginals only, not a confidence interval.
    """
    g, x = sorted(gains), sorted(exposures)
    n, m = len(g), len(x)
    if not n or not m or not all(map(isfinite, g + x)) or x[0] < 0:
        raise ValueError("need finite gains and nonnegative measured work")

    def products(work):
        i = j = at = 0
        while at < n * m:
            stop = min((i + 1) * m, (j + 1) * n)
            yield g[i] * work[j] * (stop - at)
            at = stop
            i, j = at // m, at // n

    return tuple(fsum(products(work)) / (n * m) for work in (x[::-1], x))


def matched_horizons(reference, trial, horizons):
    """Price setup once, then the paired cost through ready history.

    Require nonnegative expected gain over every supplied horizon. If
    exposure is unknown, compare the two endpoints of the feasible
    interval since the expectation is affine in its length.
    """
    startup = reference.startup_seconds - trial.startup_seconds
    return tuple(paired_posterior(
        startup + n * (before - after)
        for before, after in zip(reference.layer_seconds, trial.layer_seconds, strict=True)
    ) for n in horizons)
