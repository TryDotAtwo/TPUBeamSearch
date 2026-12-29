"""Generate JSON for tpubeam solve. No TPU packages required."""
import argparse
import json


def problem(n, *, copies=1):
    """Three distinct leaf swaps. Every touched leaf must be visited to undo them."""
    if not 4 <= n <= 256:
        raise ValueError("Choose 4..256 positions for three swaps and byte labels")
    goal = list(range(n))
    start = goal.copy()
    moves = {}
    for leaf in range(1, n):
        swap = goal.copy()
        swap[0], swap[leaf] = swap[leaf], swap[0]
        moves[f"swap-{leaf}"] = swap
    for leaf in (n - 1, n // 2, 1):
        start[0], start[leaf] = start[leaf], start[0]
    if type(copies) is not int or copies < 1:
        raise ValueError("copies must be a positive integer")
    # The same named swap acts in each disjoint copy. A cyclic relabelling
    # keeps every word's action and distance while the logical state and
    # number of changed positions grow. The search sees only ordinary JSON.
    def labels(row):
        return [(value + i) % n for i in range(copies) for value in row]

    return dict(goal=labels(goal), start=labels(start),
                generators={name: [j + n * i for i in range(copies) for j in row]
                            for name, row in moves.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("positions", type=int)
    parser.add_argument("--copies", type=int, default=1,
                        help="disjoint relabelled copies moved by the same action")
    args = parser.parse_args()
    print(json.dumps(problem(args.positions, copies=args.copies)))
