"""Diagnostic timing of already compiled JAX executables, never compilation.

These measurements neither establish numerical acceptance nor change a Q gate.
Queued repeated inputs are not a compiled scan or a real chunked beam workload.
All failures propagate so the caller can record them against the affected case.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import jax

from tpu_beam_search.beam_timing import (
    _compiled_only, _elapsed_ms, _positive_count, _summary, paired_interleaved_measure,
)


def queued_measure(call, *args, queue_depth=8, warmups=5, repeats=5):
    """Queue identical calls; report batch wall time and amortized per-call cost.

    Every output pytree is retained and synchronized before the timer stops.
    ``samples_ms`` and its median/min/max are batch durations divided by
    ``batch_call_count``: queued throughput cost, not single-call latency.
    There is no JIT, scan, new executable, or changed argument dependency graph.
    Warmups are individual synchronized calls, not queued batches.
    """
    _positive_count("queue_depth", queue_depth)
    _positive_count("warmups", warmups)
    _positive_count("repeats", repeats)
    _compiled_only(call)
    jax.block_until_ready(args)
    for _ in range(warmups):
        jax.block_until_ready(call(*args))

    batch_samples = []
    for _ in range(repeats):
        start = perf_counter()
        outputs = [call(*args) for _ in range(queue_depth)]
        jax.block_until_ready(outputs)
        batch_samples.append(_elapsed_ms(start))
        # Do not keep the previous batch live during the next allocation wave.
        del outputs
    return {
        "label": "queued_same_executable_not_real_scan",
        "warmups": int(warmups),
        "repeats": int(repeats),
        "queue_depth": int(queue_depth),
        "batch_call_count": int(queue_depth),
        "timed_call_count": int(queue_depth * repeats),
        "batch_samples_ms": batch_samples,
        **_summary([elapsed / queue_depth for elapsed in batch_samples]),
    }


def diagnostic_profile(call, *args, directory, iterations=3):
    """Trace an existing executable, independent of optimization acceptance.

    The caller chooses whether/where to profile and records per-case failures.
    No numerical gate, global JAX configuration, or executable is modified.
    """
    _positive_count("iterations", iterations)
    _compiled_only(call)
    trace_directory = str(Path(directory))
    jax.block_until_ready(args)
    with jax.profiler.trace(trace_directory, create_perfetto_link=False):
        for _ in range(iterations):
            jax.block_until_ready(call(*args))
    return {
        "label": "diagnostic_only",
        "directory": trace_directory,
        "iterations": int(iterations),
    }
