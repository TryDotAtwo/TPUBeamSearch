"""Audit an underfilled Cube555 root from a private report on hosted CPU."""
import hashlib
import json
from pathlib import Path
import os
import numpy as np

from benchmarks.beam_cube555_model_search_physical_gate import make_scrambled_task, make_zobrist_table
from benchmarks.beam_one_depth_external_scorer_physical_gate import _hash_shard, donor_gate
from benchmarks.layernorm_quality import load_puzzle
from inputs import prepare


def root_links(puzzle, cfg, state_digest):
    task, _ = make_scrambled_task(
        puzzle, scramble_depth=cfg["scramble_depth"], seed=cfg["scramble_seed"])
    if hashlib.sha256(task.initial_state.tobytes()).hexdigest() != state_digest:
        raise ValueError("Wrong starting state")
    count, width = puzzle.moves.shape
    ranks, shards = cfg["chips"], cfg["shards"]
    if count >= cfg["beam"]:
        raise ValueError("Root audit requires a strictly underfilled first level")
    pitch = (width + 4 + 15) // 16 * 16
    classes = int(puzzle.solved.max()) + 1
    z = make_zobrist_table(state_width=pitch, class_count=classes,
                           active_positions=width, seed=0x555E4)
    children = task.initial_state[puzzle.moves]
    columns = np.arange(width) * classes + children
    hashes = np.bitwise_xor.reduce(z[:, columns], axis=-1).T
    if len(set(map(tuple, hashes))) != count:
        raise ValueError("Root audit needs distinct hashes")
    winners = []
    for move, h in enumerate(hashes):
        owner = donor_gate._owner(h, ranks)
        shard = _hash_shard(h, shard_count=shards)
        winners.append((owner, shard, tuple(map(int, h[::-1])), move))
    # Every child was born on rank zero. Surplus fills the other ranks
    # in rank order. The fresh cutoff is UINT32_MAX on underfill.
    edges = [(count * i + ranks - 1) // ranks for i in range(ranks + 1)]
    counts = np.diff(edges)
    routes = np.array([(owner << 8) | move for owner, _, _, move in sorted(winners)], "<u4")
    digest = hashlib.sha256(np.array([1, *counts], "<u8").tobytes())
    for lo, hi in zip(edges[:-1], edges[1:]):
        digest.update(np.zeros(hi - lo, "<u8").tobytes())
        digest.update(routes[lo:hi].tobytes())
    return counts.tolist(), routes.tolist(), digest.hexdigest()


def check_delivery(puzzle, args, output):
    """Replay a complete root request stream through stage, ICI and publication.

    Construct the post-placement requests directly from the CPU transitions.
    No scorer, candidate sort or A/B bank is needed for this underfilled case.
    """
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from tpu_beam_search.beam_cube555_frontier_codec import (
        prepare_cube555_frontier_codec, prepare_cube555_packed_move_plan)
    from tpu_beam_search.beam_final_chunk import IndexedFinalPayload
    from tpu_beam_search.beam_final_paged_delivery import make_paged_final_delivery
    from tpu_beam_search.beam_paged_publication import make_initial_paged_depth, publish_paged_depth
    from benchmarks.beam_cube555_model_search_physical_gate import paired_history_sha256

    trace = {}
    def mark(phase, **fields):
        trace.update(phase=phase, **fields)
        output.write_text(json.dumps(trace))

    mark("input")
    task, _ = make_scrambled_task(puzzle, scramble_depth=args.scramble_depth, seed=args.scramble_seed)
    counts, routes, expected = root_links(
        puzzle, vars(args), hashlib.sha256(task.initial_state.tobytes()).hexdigest())
    ranks, chunk = args.chips, args.final_chunk
    capacity = ((args.beam + 128*ranks - 1) // (128*ranks)) * 128
    if len(routes) > chunk or any(count > capacity for count in counts):
        raise ValueError("The underfilled root must fit one request epoch")
    words = np.zeros((ranks, 4, chunk), np.uint32)
    indices = np.full((ranks, 1, chunk), chunk, np.uint32)
    full = np.zeros((ranks, 3, 128), np.uint32)
    tail = np.zeros_like(full)
    target = np.zeros((2, 128), np.uint32)
    target[0, :ranks] = counts
    cursor = 0
    for dest, count in enumerate(counts):
        for lane in range(count):
            route = routes[cursor]
            owner = (route >> 8) & 255
            index = int(full[owner, 1, 0])
            words[owner, 2:, index] = lane, ((route & 255) << 16) | dest
            indices[owner, 0, index] = index
            full[owner, 1, 0] += 1
            tail[owner, int(dest != 0), 0] += 1
            cursor += 1
    full[:, 0, 1:ranks] = full[:, 1, :1]
    tail[:, 0, 1:ranks] = full[:, 1, :1]
    mark("create")
    devices = jax.local_devices(backend="tpu")
    if len(devices) != ranks:
        raise ValueError("Wrong physical device count")
    mesh = Mesh(np.asarray(devices), ("core",))
    put = lambda x: jax.device_put(x, NamedSharding(mesh, P("core")))
    replicate = lambda x: jax.device_put(x, NamedSharding(mesh, P()))
    codec = prepare_cube555_frontier_codec(puzzle.moves, puzzle.solved)
    initial = make_initial_paged_depth(task.initial_state, codec, mesh, capacity)
    moves, length = puzzle.moves.shape
    padded = np.tile(np.arange((length + 19) // 16 * 16, dtype=np.int32), (moves, 1))
    padded[:, :length] = puzzle.moves
    generators = replicate(padded)
    move_plan = replicate(prepare_cube555_packed_move_plan(padded))
    stage, apply = make_paged_final_delivery(
        mesh, capacity=capacity, final_chunk_width=chunk, move_count=moves,
        include_balance_intervals=True, packed_move_plan=move_plan)
    prepared = (IndexedFinalPayload(put(words), put(indices)), put(full), None,
                put(np.zeros_like(full)), put(np.zeros((ranks, 1, 128), np.uint32)), put(tail))
    tile = replicate(target)
    old = replicate(np.asarray(initial.counts, np.uint32))
    mark("stage")
    plan = jax.block_until_ready(stage(initial.storage, prepared, tile, old))
    if np.asarray(plan.error).any():
        raise ValueError("Root stage rejected the request intervals")
    local = np.asarray(plan.history)[0, -1, :counts[0]].tolist()
    mark("balance", stage_words=local)
    arena, raw, error = jax.block_until_ready(apply(
        initial.storage, plan, prepared, tile, old, generators))
    if np.asarray(error).any():
        raise ValueError("Root response failed")
    recorded = np.asarray(raw)
    out_words = [int(x) for r,n in enumerate(counts) for x in recorded[r,-1,:n]]
    mark("publish", words=out_words)
    pub = publish_paged_depth(initial, arena, counts, raw)
    pub.history.wait_for_transfers()
    observed = paired_history_sha256(pub)
    parents, decoded, state_match = [], [], []
    cursor = 0
    for rank, count in enumerate(counts):
        if not count:
            continue
        relative = np.arange(count, dtype=np.int32)
        p, r = pub.history.read_many(rank, 0, relative)
        parents.extend(p.tolist())
        decoded.extend(r.tolist())
        child = np.asarray(pub.read_rank(rank, relative))[:, :length]
        wanted = np.asarray(routes[cursor:cursor+count]) & 255
        state_match.extend(np.all(child == task.initial_state[puzzle.moves[wanted]], axis=1).tolist())
        cursor += count
    valid = (observed == expected and routes == decoded and not any(parents) and all(state_match))
    mark("verified" if valid else "mismatch", expected_routes=routes, parents=parents,
         decoded=decoded, matching_children=sum(state_match), observed=observed)
    if not valid:
        raise ValueError("Root publication differs from CPU transitions")


def check_readback(puzzle, args, initial):
    """Exercise both retained layouts with the same independently ordered links."""
    import jax
    from types import SimpleNamespace
    from tpu_beam_search.beam_history import RankHistoryStore, pack_final_history_word
    from benchmarks.beam_cube555_model_search_physical_gate import paired_history_sha256

    counts, routes, key = root_links(puzzle, vars(args), hashlib.sha256(initial.tobytes()).hexdigest())
    for compact in (False, True):
        offset, rows = 0, []
        for count in counts:
            records = np.zeros((3, 128), np.uint32)
            records[2, :count] = routes[offset:offset+count]
            offset += count
            values = jax.device_put(records)
            if compact:
                values = pack_final_history_word(values[0], values[2], world_size=args.chips)[None]
            rows.append(values)
        history = RankHistoryStore(world_size=args.chips)._stage_checked_device_layer(
            rows, target_counts=counts, depth=0)
        history.wait_for_transfers()
        actual = paired_history_sha256(SimpleNamespace(history=history, counts=counts, depth=1))
        if actual != key:
            raise ValueError(f"Host readback mismatch with compact={compact}")
    print("Host history readback agrees in both layouts for all root children")


def main():
    work = Path(os.environ["RUNNER_TEMP"])
    receipt = json.loads((work / "tpu-private.json").read_bytes())
    prepare(work / "root")
    puzzle = load_puzzle(work / "root/payload/model/puzzle_info.json")
    ref = receipt["arms"]["control"]
    expected, routes, key = root_links(puzzle, ref["configuration"], ref["input"]["state_sha256"])
    print("Root oracle", expected, "ordered source/owner/move", routes, "history", key)
    for name in ("control", "candidate"):
        arm = receipt["arms"][name]
        if arm["input"] != ref["input"] or arm["input"]["puzzle_sha256"] != puzzle.sha256:
            raise ValueError("Different problem or input")
        first = arm["layers"][0]
        observed = first["history_sha256"]
        print(name, "root counts", first["published_counts"], "history", observed,
              "matches root", first["published_counts"] == expected and observed == key)


if __name__ == "__main__":
    main()
