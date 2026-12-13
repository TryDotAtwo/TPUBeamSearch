"""Run the donor-default v5e S3 gate through the external score_ring ABI.

This composes the external scorer callback boundary with the real donor-style
rank-sharded outer-ring producer, S3 consumer, A/B request-2 service, and
consumer-gated ring reuse. The deterministic synthetic scorer intentionally
matches the CPU oracle used by beam_candidate_donor_default_physical_gate; it
is not a trained-model or score-quality result.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import jax.numpy as jnp

from benchmarks import beam_candidate_donor_default_physical_gate as donor_gate


def _synthetic_external_score_ring(states, runtime_weights):
    """Return the donor gate's deterministic parent-id score fixture.

    This runs at the scheduler's external score_ring boundary. The S2 producer
    then receives these device-resident scores, and the existing independent
    CPU oracle checks its packed words, payloads, and final S3 banks.
    """
    del runtime_weights
    powers = jnp.asarray([3**index for index in range(9)], jnp.uint32)
    parent_ids = jnp.sum(
        states[:, :9].astype(jnp.uint32) * powers[None, :], axis=1)
    per_parent = parent_ids.astype(jnp.float32) / jnp.float32(1024.0)
    return jnp.broadcast_to(
        per_parent[:, None], (states.shape[0], donor_gate.MOVE_COUNT))


class _ExternalProducerProxy:
    """Adapt the donor harness's compile hook to the external-call ABI.

    The actual producer is a Python coordinator: rank-sharded gather, external
    score_ring call, then compiled device-side S2 assembly. It therefore has no
    single ``lower().compile()`` executable of its own.
    """

    def __init__(self, producer):
        self._producer = producer

    def __call__(self, *args, **kwargs):
        return self._producer(*args, **kwargs)

    def lower(self, *args, **kwargs):
        del args, kwargs
        return self

    def compile(self, *args, **kwargs):
        del args, kwargs
        return self


def install_external_scorer_path():
    original_factory = donor_gate.make_sharded_frontier_calls
    original_save = donor_gate._save

    def external_factory(local_round_call, mesh, **kwargs):
        if kwargs.pop("score_one_slot", None) is None:
            raise AssertionError("donor harness did not provide its S1 fixture")
        kwargs["score_ring"] = _synthetic_external_score_ring
        calls = original_factory(local_round_call, mesh, **kwargs)
        return calls._replace(producer=_ExternalProducerProxy(calls.producer))

    def annotated_save(report, output):
        report["scope"] = report["scope"].replace(
            "synthetic device-side scorer",
            "synthetic external score_ring callback with device-resident scores")
        report["external_scorer"] = {
            "input_shape": [
                donor_gate.RANKS * donor_gate.SLOT_COUNT
                * donor_gate.PARENTS_PER_SLOT,
                donor_gate.STATE_WIDTH,
            ],
            "output_shape": [
                donor_gate.RANKS * donor_gate.SLOT_COUNT
                * donor_gate.PARENTS_PER_SLOT,
                donor_gate.MOVE_COUNT,
            ],
            "score_fixture": (
                "base-3 parent id divided by 1024; same deterministic keys "
                "as the pinned donor gate CPU oracle"),
            "transfer": "JAX arrays remain device values between gather, scorer, and S2",
            "producer_compilation": (
                "external Python coordinator; gather and S2 assembler are "
                "compiled calls, with no single producer executable"),
        }
        return original_save(report, output)

    donor_gate.make_sharded_frontier_calls = external_factory
    donor_gate._save = annotated_save


def run_gate(output, *, source_head="unknown", donor_head="unknown",
             source_bundle_sha256="unknown"):
    install_external_scorer_path()
    started = time.perf_counter()
    report = donor_gate.run_gate(
        output,
        source_head=source_head,
        donor_head=donor_head,
        source_bundle_sha256=source_bundle_sha256,
    )
    report["external_scorer"]["whole_gate_seconds"] = time.perf_counter() - started
    donor_gate._save(report, Path(output))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-head", default="unknown")
    parser.add_argument("--donor-head", default="unknown")
    parser.add_argument("--source-bundle-sha256", default="unknown")
    args = parser.parse_args()
    run_gate(
        args.output,
        source_head=args.source_head,
        donor_head=args.donor_head,
        source_bundle_sha256=args.source_bundle_sha256,
    )


if __name__ == "__main__":
    main()
