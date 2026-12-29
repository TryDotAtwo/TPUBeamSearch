"""Bayesian decisions from matched work, including the price of measuring it."""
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


class ReaderMismatch(ValueError):
    """Alternative reader changed labels or control words before commit."""


@dataclass(frozen=True)
class ProbeForecast:
    """A pre-decision estimate for one paid comparison, in wall seconds."""
    cases: int
    gain_per_unit: float
    units: float
    direct_value: float
    after_measurement: float
    measurement_cost: float
    net_value: float

    def updated_mean(self, observed_gain):
        if not isfinite(observed_gain):
            raise ValueError("non-finite paired gain")
        return (self.cases * self.gain_per_unit + observed_gain) / (self.cases + 1)


def next_paired_probe(regimes, units):
    """Price a single observation of a new comparable case before seeing it.

    Each cache regime maps to (gain per unit, incremental activation time,
    total comparison time) per distinct case. The estimates condition on
    compatible measurements and exchangeable gains. A repeat of a known
    case must not be submitted as a new draw. Units are remaining useful
    executions, not the maximum number allowed by the request.

    A Bayesian bootstrap predictive draw has mass 1/n at each observed
    gain. Observing g adds one count and gives mean (sum + g)/(n+1).
    The post-probe decision sees only g. It uses the alternative if every
    applicable regime agrees, with both executables now resident. Price
    this same rule under each regime before paying. Use the best direct
    choice within each regime as the comparison, even though a caller
    ignorant of the regime may do worse. Runtime covers the full paid
    interval including activation, so there is no second build charge.
    """
    if not regimes or not isfinite(units) or units < 0:
        raise ValueError("need observations and finite remaining work")
    samples, forecasts = {}, {}
    for name, rows in regimes.items():
        rows = tuple(rows)
        if not rows or any(not all(map(isfinite, (gain, build, cost))) or
                           not 0 <= build <= cost or cost <= 0
                           for gain, build, cost in rows):
            raise ValueError("need full nonnegative costs for every observed pair")
        gains, builds, costs = zip(*rows, strict=True)
        samples[name] = gains
        mean = fmean(gains)
        forecasts[name] = ProbeForecast(
            len(rows), mean, units, max(0., units * mean - fmean(builds)),
            0., fmean(costs), 0.)
    result = {}
    # Updating after one observation is affine. A common positive sign
    # requires g > -sum(gains) for each regime, even if the cache is hidden.
    switch_above = max(-v.cases * v.gain_per_unit for v in forecasts.values())
    for name, value in forecasts.items():
        after = units * fmean(value.updated_mean(g) if g > switch_above else 0.
                              for g in samples[name])
        net = after - value.direct_value - value.measurement_cost
        if not isfinite(net):
            raise ValueError("non-finite forecast")
        result[name] = ProbeForecast(value.cases, value.gain_per_unit, units,
                                     value.direct_value, after, value.measurement_cost, net)
    return result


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
