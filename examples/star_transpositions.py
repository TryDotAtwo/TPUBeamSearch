"""Generate JSON for tpubeam solve. No TPU packages required."""
import argparse
import json


def problem(n):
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
    return dict(goal=goal, start=start, generators=moves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("positions", type=int)
    args = parser.parse_args()
    print(json.dumps(problem(args.positions)))
