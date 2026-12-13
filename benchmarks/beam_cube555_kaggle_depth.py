"""Measure the offline Kaggle Cube555 baseline on one fixed frontier depth."""

from __future__ import annotations

import argparse
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np

from benchmarks.layernorm_quality import load_puzzle


STATE_SIZE = 150
STORAGE_WIDTH = 160
MOVE_COUNT = 30
HISTORY_DEPTH = 4
STEP_TIMING_ENDPOINT = (
    "device frontier and rolling hash history ready, "
    "host backpointers and goal control ready"
)


def open_raw(path, dtype, shape):
    expected = int(np.prod(shape)) * np.dtype(dtype).itemsize
    actual = path.stat().st_size
    if actual != expected:
        raise ValueError(f"{path} has {actual} bytes, expected {expected} for {shape}")
    return np.memmap(path, dtype=dtype, shape=shape, mode="r")


def sha256_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare_inputs(args):
    if args.ranks not in (1, 2, 4, 8) or not 1 <= args.b_local <= 2**24:
        raise ValueError("rank count or beam width exceeds the packed backpointer ABI")
    if args.internal_bs < 1 or args.b_local % args.internal_bs:
        raise ValueError("internal batch size must divide the rank-local beam")
    if 2 * args.b_local % args.ranks:
        raise ValueError("the two-beam send budget must divide into equal peer quotas")
    shape = args.ranks, args.b_local
    packed_frontier = open_raw(args.frontier, np.uint8, (*shape, STORAGE_WIDTH))
    if np.any(packed_frontier[..., STATE_SIZE:]):
        raise ValueError("Cube555 frontier padding must be zero")
    frontier = packed_frontier[..., :STATE_SIZE]
    for rank, rows in enumerate(frontier):
        if np.any(rows > STATE_SIZE - 1) or np.any(~np.any(rows, axis=1)):
            raise ValueError(f"frontier rank {rank} contains invalid stickers or padding parents")
    history_shape = (args.ranks, HISTORY_DEPTH, args.b_local)
    history = (np.full(history_shape, -1, dtype=np.int64) if args.history is None
               else open_raw(args.history, "<i8", history_shape))
    if args.history is not None:
        for rows in history:
            if np.any(rows < -1) or np.any(rows[:, 1:] < rows[:, :-1]):
                raise ValueError("Kaggle history rows must be sorted signed int64 hashes with -1 padding")
    incoming = (np.full(shape, -1, np.int8) if args.incoming_moves is None
                else open_raw(args.incoming_moves, np.int8, shape))
    if np.any(incoming < -1) or np.any(incoming >= MOVE_COUNT):
        raise ValueError("incoming moves must be -1 or a Cube555 action ID")
    return frontier, history, incoming


def load_source(name, path):
    spec = spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load baseline module at {path}")
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def measure(args, puzzle, prepared, report):
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    jax.config.update("jax_enable_x64", True)
    devices = jax.devices(args.backend)
    if len(devices) != args.ranks:
        raise ValueError(f"expected {args.ranks} {args.backend} devices, found {devices}")
    if args.backend == "tpu" and (len(devices) != 4 or any(
            "v5e" not in dev.device_kind.lower() and "v5 lite" not in dev.device_kind.lower()
            for dev in devices)):
        raise RuntimeError(f"expected four v5e TPU devices, found {devices}")
    model = load_source("jax_model", args.model_source)
    engine = load_source("jax_beam_spmd_v_only", args.engine)
    start = time.perf_counter()
    parameters = model.load_params_from_pt(args.checkpoint)
    jax.block_until_ready(parameters)
    report["model_load_s"] = time.perf_counter() - start

    ranks, b_local, peer_quota = args.ranks, args.b_local, 2 * args.b_local // args.ranks
    mesh = engine.make_mesh(devices)
    sharding = NamedSharding(mesh, P("cores"))
    state_hash = np.random.default_rng(0).integers(0, int(1e15), STATE_SIZE, dtype=np.int64)
    owner_hash = np.random.default_rng(12345).integers(
        0, np.iinfo(np.uint32).max, STATE_SIZE, dtype=np.uint32)
    step, lower_s, compile_s = engine._compile_packed_step(
        v_params=parameters, all_moves=jnp.asarray(puzzle.moves, jnp.int32),
        V0=jnp.asarray(puzzle.solved, jnp.uint8), hash_vec=jnp.asarray(state_hash),
        V0_hash_host=int(np.dot(puzzle.solved.astype(np.int64), state_hash)),
        mesh=mesh, sharding_states=sharding, B_local=b_local, world_size=ranks,
        K_per_peer=peer_quota, n_gen=MOVE_COUNT, state_size=STATE_SIZE,
        num_steps=2, dtype=jnp.bfloat16, internal_bs=args.internal_bs,
        parent_chunk=None, pack_v_score=True, q_mode=True,
        owner_hash_vec=jnp.asarray(owner_hash), trace_prefix_hashes=None,
        history_depth=HISTORY_DEPTH, hist_bits_n=0, history_exact=True,
        hist_rows=HISTORY_DEPTH, hist_size=0, eg_hashes=None, eg_ztab=None,
        inv_move_tbl=jnp.asarray(puzzle.inverse, jnp.int32), qv_consistency=0.0,
        pre_topk_mult=0, progress_every=1,
    )
    frontier, history, incoming = prepared
    host_carry = (
        frontier, np.full((ranks, 2), 1e6, np.float32),
        np.full(ranks, -1, np.int32), np.full(ranks, -1, np.int32),
        np.full(ranks, -1, np.int32), np.zeros((ranks, STATE_SIZE), np.uint8),
        history, incoming,
    )
    output_path = args.output.with_suffix(".backptr.u32")
    iterations = args.warmup + args.samples
    backptr = np.memmap(output_path, dtype="<u4", shape=(iterations, ranks, b_local), mode="w+")
    step_index = jnp.int32(1)

    @jax.jit
    def count_outputs(hist):
        selected = hist[:, -1, :]
        real = selected != -1
        new_hash = jnp.concatenate((jnp.ones((ranks, 1), jnp.bool_),
                                    selected[:, 1:] != selected[:, :-1]), axis=1)
        return jnp.sum(real, axis=1), jnp.sum(real & new_hash, axis=1)

    timings = []
    for index in range(iterations):
        # The baseline donates the carry. Place the same snapshot afresh outside timing.
        carry = tuple(jax.make_array_from_callback(
            item.shape, sharding, lambda idx, item=item: np.ascontiguousarray(item[idx]))
            for item in host_carry)
        jax.block_until_ready((carry, step_index))
        start = time.perf_counter()
        result = step(*carry, step_index)
        jax.block_until_ready(result)
        ready = time.perf_counter()
        host_ptr = np.asarray(result[1])
        copied = time.perf_counter()
        found = np.asarray(result[3]).tolist()
        published = time.perf_counter()
        backptr[index] = host_ptr
        written = time.perf_counter()
        counts, unique_counts = (np.asarray(part).tolist() for part in count_outputs(result[7]))
        children = np.asarray(result[0][:, 0])
        for rank, count in enumerate(counts):
            if count:
                record = int(host_ptr[rank, 0])
                source = (record >> engine.BPTR_RANK_SHIFT) & engine.BPTR_RANK_MASK
                parent = record & engine.BPTR_PL_MASK
                move = record >> engine.BPTR_MOVE_SHIFT
                if source >= ranks or parent >= b_local or move >= MOVE_COUNT or not np.array_equal(
                        frontier[source, parent, puzzle.moves[move]], children[rank]):
                    raise ValueError(f"baseline backpointer replay disagrees at output rank {rank}, slot 0")
        timing = {"device_s": ready - start, "copy_s": copied - ready,
                  "control_copy_s": published - copied, "step_s": published - start,
                  "write_s": written - published, "step_with_artifact_write_s": written - start,
                  "output_nonpadding_by_rank": counts,
                  "output_unique_hashes_by_rank": unique_counts,
                  "sampled_backpointer_replays": sum(count > 0 for count in counts),
                  "goal_step_by_rank": found}
        timings.append(timing)
        del carry, result, host_ptr

    start = time.perf_counter()
    backptr.flush()
    flush_s = time.perf_counter() - start
    samples = timings[args.warmup:]
    report.update(
        status="measured", jax=jax.__version__, devices=[device.device_kind for device in devices],
        lower_s=lower_s, compile_s=compile_s, warmup=timings[:args.warmup],
        first_synchronized_execution_s=timings[0]["step_s"],
        samples=samples, median_step_s=statistics.median(row["step_s"] for row in samples),
        step_timing_endpoint=STEP_TIMING_ENDPOINT,
        host_backpointer_bytes_per_survivor=np.dtype("<u4").itemsize,
        median_step_with_artifact_write_s=statistics.median(
            row["step_with_artifact_write_s"] for row in samples),
        all_measured_outputs_nonpadding=all(
            row["output_nonpadding_by_rank"] == [b_local] * ranks for row in samples),
        all_measured_outputs_unique=all(
            row["output_unique_hashes_by_rank"] == [b_local] * ranks for row in samples),
        backpointer_path=str(output_path), backpointer_flush_s=flush_s,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("frontier", "engine", "model-source", "checkpoint", "puzzle-info", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--b-local", type=int, default=262144)
    parser.add_argument("--internal-bs", type=int, default=16384)
    parser.add_argument("--warmup", type=int, default=2,
                        help="untimed executions, including the first synchronized execution")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--history", type=Path, help="optional rank-major sorted <i8 [rank,4,B_local]")
    parser.add_argument("--incoming-moves", type=Path, help="optional rank-major int8 [rank,B_local]")
    parser.add_argument("--backend", choices=("tpu", "cpu"), default="tpu")
    parser.add_argument("--preflight", action="store_true", help="validate files without importing JAX")
    args = parser.parse_args()
    if args.warmup < 1 or args.samples < 1:
        parser.error("--warmup and --samples must be positive")
    puzzle = load_puzzle(args.puzzle_info, state_len=STATE_SIZE, move_count=MOVE_COUNT)
    prepared = prepare_inputs(args)
    report = {
        "status": "preflight", "ranks": args.ranks, "b_local": args.b_local,
        "global_input_parents": args.ranks * args.b_local,
        "logical_q_values": args.ranks * args.b_local * MOVE_COUNT,
        "frontier_dtype": "rank-major uint8", "frontier_storage_width": STORAGE_WIDTH,
        "logical_state_bytes": STATE_SIZE, "history_depth": HISTORY_DEPTH,
        "initial_history": "supplied_sorted_hash64" if args.history else "empty",
        "incoming_moves": "supplied" if args.incoming_moves else "unknown_minus_one",
        "selection": "owner32 per-peer quota, all_to_all, owner-local hash64 dedup and top-K",
        "k_per_peer": 2 * args.b_local // args.ranks,
        "scorer_dtype": "bfloat16", "scorer_internal_bs": args.internal_bs,
        "frontier_sha256": sha256_file(args.frontier),
        "engine_sha256": sha256_file(args.engine),
        "model_source_sha256": sha256_file(args.model_source),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "puzzle_info_sha256": puzzle.sha256,
    }
    if args.history:
        report["history_sha256"] = sha256_file(args.history)
    if args.incoming_moves:
        report["incoming_moves_sha256"] = sha256_file(args.incoming_moves)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.preflight:
        measure(args, puzzle, prepared, report)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
