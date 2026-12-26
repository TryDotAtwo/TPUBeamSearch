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
