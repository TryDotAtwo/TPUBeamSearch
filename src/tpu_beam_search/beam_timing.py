"""Synchronized paired timing for precompiled search alternatives."""

from __future__ import annotations

import math
from numbers import Integral
from statistics import median
from time import perf_counter

import jax

from .beam_decision import paired_posterior


def _positive_count(name, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _compiled_only(call):
    # A lazy jax.jit object can compile on invocation after a shape change.
    # Requiring the public AOT type makes the same-executable scope explicit.
    if not isinstance(call, jax.stages.Compiled):
        raise TypeError("call must be an already compiled jax.stages.Compiled executable")


def _elapsed_ms(start):
    elapsed = (perf_counter() - start) * 1000.0
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("elapsed time must be finite and nonnegative")
    return elapsed


def _summary(samples):
    return {
        "samples_ms": samples,
        "median_ms": float(median(samples)),
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def paired_seconds(report, baseline, alternative):
    """Net benefit of the already built trial, matched by dispatch round."""
    pairs = zip(report["cases"][baseline]["samples_ms"],
                report["cases"][alternative]["samples_ms"], strict=True)
    return paired_posterior((before - after) / 1000 for before, after in pairs)


def paired_interleaved_measure(cases, *, warmups=5, repeats=12):
    """Measure synchronized calls in alternating forward/reverse rounds.

    ``cases`` maps names to ``(compiled_executable, positional_args_tuple)``.
    The insertion order defines the first round. Two cases therefore run ABBA
    across two rounds. ``execution_order`` contains timed rounds only; warmup
    rounds use the same alternating policy and reset before timed rounds.
    Input synchronization and warmups are outside the measured intervals.
    """
    _positive_count("warmups", warmups)
    _positive_count("repeats", repeats)
    if not cases:
        raise ValueError("cases must not be empty")
    for call, args in cases.values():
        _compiled_only(call)
        if not isinstance(args, tuple):
            raise TypeError("case arguments must be a tuple")
    for _, args in cases.values():
        jax.block_until_ready(args)

    names = list(cases)
    for repeat in range(warmups):
        for name in names if repeat % 2 == 0 else reversed(names):
            call, args = cases[name]
            jax.block_until_ready(call(*args))

    samples = {name: [] for name in names}
    execution_order = []
    for repeat in range(repeats):
        order = names[:] if repeat % 2 == 0 else list(reversed(names))
        execution_order.append(order)
        for name in order:
            call, args = cases[name]
            start = perf_counter()
            jax.block_until_ready(call(*args))
            samples[name].append(_elapsed_ms(start))
    return {
        "label": "paired_interleaved_synchronous_same_executable",
        "warmups": int(warmups),
        "repeats": int(repeats),
        "execution_order": execution_order,
        "cases": {name: _summary(values) for name, values in samples.items()},
    }
