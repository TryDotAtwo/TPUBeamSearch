"""Full-shape Artgor scorer integration with the donor ring on a v5e-4.

Uses synthetic zero-valued weights because the published checkpoint is not
available in this workspace. It exercises the full Artgor tensor contract,
the two-dispatch exact scorer, rank-sharded gather, and donor candidate-ring
producer on physical TPU devices. It is not a model-quality or search-result
validation.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks import beam_candidate_donor_default_physical_gate as donor_gate
from tpu_beam_search.artgor_exact_inference import (
    ARTGOR_Q_CONTRACT,
    ArtgorExactConfig,
    prepare_artgor_exact_inference_from_weights,
)
from tpu_beam_search.beam_candidate_round import make_candidate_round_call
from tpu_beam_search.beam_frontier_scheduler import (
    candidate_round_state_specs,
    make_sharded_frontier_calls,
)
from tpu_beam_search.stream1_architecture import (
    DenseWeights,
    InputEncodingKind,
    LayerNormDenseWeights,
    LayerNormResidualWeights,
    LayerNormStream1Weights,
    LayerNormWeights,
    NormalizationKind,
    Stream1Architecture,
)


def _version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _zero_dense(rows, columns):
    return DenseWeights(
        jnp.zeros((rows, columns), jnp.bfloat16),
        jnp.zeros((columns,), jnp.bfloat16),
    )


def _norm(width):
    return LayerNormWeights(
        jnp.ones((width,), jnp.bfloat16),
        jnp.zeros((width,), jnp.bfloat16),
    )


def _synthetic_full_shape_weights():
    architecture = Stream1Architecture(
        STATE_LEN=150,
        STATE_STORAGE_LEN=150,
        NUM_CLASSES=150,
        HIDDEN1=1024,
        HIDDEN2=1024,
        RESIDUAL_COUNT=10,
        MOVE_COUNT=30,
        NORMALIZATION=NormalizationKind.LAYER_NORM,
        INPUT_ENCODING=InputEncodingKind.EMBEDDING_GATHER,
        EMBED_DIM=24,
    )
    hidden = architecture.HIDDEN1
    residuals = tuple(
        LayerNormResidualWeights(
            first=LayerNormDenseWeights(_zero_dense(hidden, hidden), _norm(hidden)),
            second=LayerNormDenseWeights(_zero_dense(hidden, hidden), _norm(hidden)),
        )
        for _ in range(architecture.RESIDUAL_COUNT)
    )
    weights = LayerNormStream1Weights(
        embedding=jnp.zeros(
            (architecture.NUM_CLASSES, architecture.EMBED_DIM), jnp.bfloat16),
        input=LayerNormDenseWeights(
            _zero_dense(architecture.STATE_LEN * architecture.EMBED_DIM, hidden),
            _norm(hidden),
        ),
        residuals=residuals,
        output=_zero_dense(hidden, architecture.MOVE_COUNT),
    )
    return architecture, weights


def _save(report, output):
    path = output / "beam_artgor_external_scorer_physical_gate.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True),
                         encoding="utf-8")
    temporary.replace(path)


def _compare_producer_to_cpu_zero_scores(ring, problem, epoch):
    expected = donor_gate._expected_ring(problem, epoch=epoch)
    for rank, live_count in enumerate(expected["live_count"][:, 0, 0]):
        # The all-zero Artgor fixture quantizes to CUDA score key 0 at the
        # donor default score_scale=1024. Keep invalid padding at its sentinel.
        expected["words"][rank, 6, :int(live_count)] = np.uint32(0)
    actual = {
        "words": np.asarray(ring.batch.words),
        "payload": np.asarray(ring.batch.payload),
        "count": np.asarray(ring.batch.count),
        "valid_mask": np.asarray(ring.valid_mask),
        "live_count": np.asarray(ring.live_count),
        "error": np.asarray(ring.batch.error),
        "ring_error": np.asarray(ring.error),
    }
    for name in expected:
        np.testing.assert_array_equal(
            actual[name], expected[name],
            err_msg=f"external full-shape producer epoch={epoch} {name}")

    unique_hashes = []
    duplicate_hashes = []
    for rank in range(4):
        live = actual["valid_mask"][rank, 0] != 0
        hashes = [tuple(map(int, row)) for row in
                  actual["words"][rank, :4][:, live].T]
        unique_hashes.append(len(set(hashes)))
        duplicate_hashes.append(len(hashes) - len(set(hashes)))
    expected_unique = [int(value) - 30
                       for value in actual["live_count"][:, 0, 0]]
    if unique_hashes != expected_unique or duplicate_hashes != [30] * 4:
        raise AssertionError(
            f"unexpected hash dedup: unique={unique_hashes}, "
            f"expected={expected_unique}, duplicates={duplicate_hashes}")
    return {
        "cpu_exact": True,
        "score_key_oracle": "all-zero model scores quantize to uint32 key 0",
        "live_candidates_per_rank": actual["live_count"][:, 0, 0].tolist(),
        "unique_hashes_per_rank": unique_hashes,
        "expected_unique_hashes_per_rank": expected_unique,
        "duplicate_hashes_per_rank": duplicate_hashes,
        "epoch": epoch,
        "words_sha256": hashlib.sha256(
            np.ascontiguousarray(actual["words"]).view(np.uint8)).hexdigest(),
        "payload_sha256": hashlib.sha256(
            np.ascontiguousarray(actual["payload"]).view(np.uint8)).hexdigest(),
    }


def run_gate(output, *, source_head="unknown", donor_head="unknown",
             source_bundle_sha256="unknown"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "running",
        "exact": False,
        "source_head": source_head,
        "donor_head": donor_head,
        "source_bundle_sha256": source_bundle_sha256,
        "scope": (
            "four physical TPU v5e devices; donor-default one 256-parent slot "
            "per rank; 1024 gathered states scored by the full Artgor Q tensor "
            "contract using synthetic zero weights; 30 moves; exact split "
            "prefix/head calls; donor S2 candidate-ring producer across 20 "
            "frontier rings including a 33-parent tail; exact CPU byte/hash "
            "oracle on every ring; no trained checkpoint, S3 search, "
            "score-quality, CUDA parity, or overlap claim"),
        "artgor_contract": list(ARTGOR_Q_CONTRACT),
        "input_fixture_state_width": donor_gate.STATE_WIDTH,
        "synthetic_weights": "all-zero model tensors; LayerNorm scales one",
        "jax": jax.__version__,
        "jaxlib": _version("jaxlib"),
        "libtpu": _version("libtpu"),
    }
    _save(report, output)
    try:
        devices = jax.devices()
        if len(devices) != 4 or any(device.platform != "tpu" for device in devices):
            raise RuntimeError("requires exactly four physical TPU devices (v5e-4)")
        report["devices"] = [
            {"id": device.id, "kind": device.device_kind,
             "process_index": device.process_index}
            for device in devices
        ]
        mesh = jax.sharding.Mesh(np.asarray(devices), ("core",))
        P = jax.sharding.PartitionSpec
        replicated = jax.sharding.NamedSharding(mesh, P())
        frontier_sharding = jax.sharding.NamedSharding(
            mesh, P("core", None, None))

        problem = donor_gate._build_problem()
        frontier = jax.device_put(problem.frontier, frontier_sharding)
        rank_counts = jax.device_put(
            np.asarray(problem.rank_counts, np.uint32), replicated)
        generators = jax.device_put(problem.generators, replicated)
        central = jax.device_put(problem.central, replicated)
        zobrist = jax.device_put(problem.zobrist, replicated)

        architecture, logical_weights = _synthetic_full_shape_weights()
        config = ArtgorExactConfig(prefix_bm=256)
        started = time.perf_counter()
        engine, prepared = prepare_artgor_exact_inference_from_weights(
            logical_weights, architecture, mesh=mesh, config=config)
        prepared = jax.tree.map(
            lambda value: (None if value is None else
                           jax.device_put(value, replicated)), prepared)
        report["weight_preparation_seconds"] = time.perf_counter() - started

        round_call = make_candidate_round_call(
            mesh,
            bins=donor_gate.BINS,
            period=donor_gate.S5_PERIOD,
            clean_ready_threshold=4096,
            dirty_trigger=1,
            stop_on_found=False,
            candidate_capacity=donor_gate.CANDIDATE_CAPACITY,
            receive_capacity=donor_gate.RECEIVE_CAPACITY,
            interpret=False,
        )
        state_specs = candidate_round_state_specs()

        def exact_score_padded_ring(states, runtime_weights):
            # Donor ring states use 128 storage bytes; the full Artgor model
            # contract consumes 150 categorical state bytes. Padding by zero
            # keeps this synthetic fixture valid for the scorer's input range.
            model_states = jnp.pad(states, ((0, 0), (0, 150 - states.shape[1])))
            return engine(model_states, runtime_weights)

        score_observation = {}
        score_call_count = 0
        original_score = exact_score_padded_ring

        def observed_score(states, runtime_weights):
            nonlocal score_call_count
            scores = original_score(states, runtime_weights)
            score_observation["scores"] = scores
            score_call_count += 1
            return scores

        # The model still runs through the same two compiled exact-inference
        # dispatches; this wrapper retains only its device-resident score result.
        calls = make_sharded_frontier_calls(
            round_call,
            mesh,
            state_specs=state_specs,
            score_ring=observed_score,
            parents_per_slot=donor_gate.PARENTS_PER_SLOT,
            slot_count=donor_gate.SLOT_COUNT,
            move_count=architecture.MOVE_COUNT,
            weights_example=prepared,
        )

        print(
            f"RUN full_artgor_shape_external_scorer_rings="
            f"{donor_gate.RING_EPOCHS}", flush=True)
        oracle_rings = []
        producer_seconds_by_ring = []
        for epoch in range(donor_gate.RING_EPOCHS):
            ring_index = jax.device_put(
                np.asarray([epoch], np.uint32), replicated)
            started = time.perf_counter()
            ring = calls.producer(
                frontier,
                rank_counts,
                ring_index,
                prepared,
                generators,
                central,
                zobrist,
                None,
                None,
            )
            jax.block_until_ready(ring.batch.words)
            producer_seconds_by_ring.append(time.perf_counter() - started)
            oracle_rings.append(
                _compare_producer_to_cpu_zero_scores(ring, problem, epoch))
            report["completed_rings"] = epoch + 1
            report["producer_seconds_by_ring"] = producer_seconds_by_ring
            report["producer_cpu_oracles"] = oracle_rings
            _save(report, output)
            print(f"ORACLE epoch={epoch} exact=true", flush=True)
        report["producer_seconds_by_ring"] = producer_seconds_by_ring
        report["producer_seconds_total"] = sum(producer_seconds_by_ring)

        scores = score_observation["scores"]
        jax.block_until_ready(scores)
        score_array = np.asarray(scores)
        if score_array.shape != (4 * donor_gate.PARENTS_PER_SLOT,
                                 architecture.MOVE_COUNT):
            raise AssertionError(f"unexpected scorer shape {score_array.shape}")
        if score_call_count != donor_gate.RING_EPOCHS:
            raise AssertionError(
                f"expected {donor_gate.RING_EPOCHS} score calls, "
                f"got {score_call_count}")
        if np.any(score_array != 0):
            raise AssertionError("zero synthetic model must return only zero scores")
        report["scorer_output"] = {
            "shape": list(score_array.shape),
            "dtype": str(score_array.dtype),
            "all_zero": True,
            "scorer_calls": score_call_count,
            "sha256": hashlib.sha256(score_array.view(np.uint8)).hexdigest(),
        }

        report["geometry"] = {
            "physical_devices": 4,
            "gathered_parent_states": int(score_array.shape[0]),
            "parents_per_rank": donor_gate.PARENTS_PER_SLOT,
            "move_count": architecture.MOVE_COUNT,
            "candidate_capacity_per_rank": donor_gate.CANDIDATE_CAPACITY,
            "frontier_count_per_rank": donor_gate.FRONTIER_COUNT,
            "ring_epochs": donor_gate.RING_EPOCHS,
            "last_ring_parents_per_rank": 33,
            "live_candidates_total": (
                4 * donor_gate.FRONTIER_COUNT * architecture.MOVE_COUNT),
            "padded_candidates_scanned_total": (
                4 * donor_gate.RING_EPOCHS *
                donor_gate.CANDIDATE_CAPACITY),
            "state_padding_from_donor_fixture": 150 - donor_gate.STATE_WIDTH,
        }
        report["status"] = "complete"
        report["exact"] = True
        _save(report, output)
        print(json.dumps(report, sort_keys=True), flush=True)
        return report
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = repr(error)
        report["traceback"] = traceback.format_exc()
        _save(report, output)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-head", default="unknown")
    parser.add_argument("--donor-head", default="unknown")
    parser.add_argument("--source-bundle-sha256", default="unknown")
    args = parser.parse_args()
    run_gate(args.output, source_head=args.source_head,
             donor_head=args.donor_head,
             source_bundle_sha256=args.source_bundle_sha256)


if __name__ == "__main__":
    main()
