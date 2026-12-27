"""Generate a layered directed graph with a hand-computable saturated cut.

Run python examples/layered_graph.py 32 4 graph.npz, followed by
tpubeam solve graph.npz --beam 1048576 --max-steps 6 --verify-frontier.
A depth-d prefix tree has K=b**d leaves. Each leaf sends at least one
edge into the same K-element ring of distractors. Each even leaf also
owns two distinct best-priority destinations, covering exactly K. Only
the penultimate best destination reaches the terminal. The search
receives ordinary CSR arrays with no indication of this construction.
--parallel-prefix adds that many copies of the first distractor to one
row per sibling group and before the terminal. It changes the required
edge ordinals while preserving all winning vertices.
"""
import argparse
import numpy as np


def write_graph(b, d, path, *, parallel_prefix=0):
    if not 4 <= b <= 256 or b % 2 or d < 1:
        raise ValueError("use an even branching factor 4..256 and positive prefix depth")
    if not isinstance(parallel_prefix, int) or parallel_prefix < 0:
        raise ValueError("parallel prefix must be a nonnegative integer")
    k = b ** d
    leaves = (k - 1) // (b - 1)
    best = leaves + k
    other = best + k
    goal = other + k
    extras = (k // b + 1) * parallel_prefix
    if goal + 1 >= np.iinfo(np.int32).max or b * (leaves + k) + 1 + extras > np.iinfo(np.int32).max:
        raise ValueError("requested example exceeds signed device indexing")
    leaf = np.arange(k, dtype=np.int32)
    distractors = 1 + leaf % (b - 2)
    prefix = (leaf % b == b - 2) * np.int32(parallel_prefix)
    offsets = np.empty(goal + 2, np.int32)
    offsets[:leaves + 1] = np.arange(leaves + 1, dtype=np.int32) * b
    offsets[leaves + 1:best + 1] = offsets[leaves] + np.cumsum(
        prefix + distractors + 2 * (leaf % 2 == 0), dtype=np.int32)
    offsets[best + 1:other - 1] = offsets[best]
    offsets[other - 1:] = offsets[best] + parallel_prefix + 1
    edges = np.empty(int(offsets[-1]), np.int32)
    edges[:leaves * b] = np.arange(1, leaves * b + 1, dtype=np.int32)
    write = offsets[leaves:best]
    if parallel_prefix:
        sources = leaf[prefix > 0]
        for j in range(parallel_prefix):
            edges[write[sources] + j] = other + sources
        edges[-1 - parallel_prefix:-1] = other
    write = write + prefix
    for j in range(b - 2):
        take = distractors > j
        edges[write[take] + j] = other + (leaf[take] + j) % k
    even = leaf[::2]
    first = write[::2] + distractors[::2]
    edges[first], edges[first + 1] = best + even, best + even + 1
    edges[-1] = goal
    scores = np.zeros(goal + 1, np.uint8)
    scores[other:goal] = 1
    np.savez(path, start=0, goal=goal, indptr=offsets, targets=edges, scores=scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branching", type=int)
    parser.add_argument("prefix", type=int)
    parser.add_argument("output")
    parser.add_argument("--parallel-prefix", default=0, type=int)
    args = parser.parse_args()
    write_graph(args.branching, args.prefix, args.output, parallel_prefix=args.parallel_prefix)
