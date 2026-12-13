"""Compare same-source trained 262,144-wide searches and independently replay them."""

from hashlib import sha256
import json
from pathlib import Path
import sys


SOURCE_SHA = "0d6e61e41e55b973fa4bd9d6d6294ca81f1132df8bf9fdb8c6257dfaea5eb816"
MODEL_SHA = "07d89f7bf4c7dc368603a9b3852932046655de0d04253d56c1cd4934080bfeb4"


def load(path: Path):
    return json.loads(path.read_bytes())


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare RESULTS_DIR OUTPUT_JSON")
    results, output = Path(sys.argv[1]), Path(sys.argv[2])
    reports = [load(results / f"trained-beam262144-shards4-rings-{count}.json") for count in (1, 4)]
    graph_bytes = Path("/opt/tpu-beam-run/model/puzzle_info.json").read_bytes()
    graph = json.loads(graph_bytes)
    names = list(graph["generators"])
    permutations = list(graph["generators"].values())
    scramble_indices = (0, 4, 2, 8, 6, 10, 14, 20, 22, 16, 18, 12, 1, 15, 7, 21, 9, 13, 23, 5)
    scramble = [names[index] for index in scramble_indices]

    for expected_rings, report in zip((1, 4), reports, strict=True):
        assert report["status"] == "solved"
        assert report["replay_verified"] is True
        assert report["depth"] == 20
        assert report["beam_width"] == 262144
        assert report["parent_capacity_per_rank"] == 65536
        assert report["final_counts"] == [65536] * 4
        assert report["solved_overflow_ranks"] == []
        assert report["bank_capacity"] == 16384
        assert report["resident_shards_per_rank"] == 4
        assert report["experimental_split_peer_s2_overlap"] is True
        assert report["experimental_s2_ready_rings"] == expected_rings
        assert report["graph_sha256"] == sha256(graph_bytes).hexdigest()
        assert report["scramble"] == scramble
        assert report["solution_moves"] == [names[index] for index in report["solution_indices"]]
        assert len(report["solution_indices"]) == report["depth"]
        state = list(graph["central_state"])
        for index in (*scramble_indices, *report["solution_indices"]):
            state = [state[position] for position in permutations[index]]
        assert state == graph["central_state"]

    left, right = reports
    assert left.keys() == right.keys()
    differences = {key for key in left if left[key] != right[key]}
    assert differences == {"experimental_s2_ready_rings"}, differences
    receipt = {
        "status": "passed",
        "search_depth": 20,
        "beam_width": 262144,
        "parent_capacity_per_rank": 65536,
        "bank_capacity": 16384,
        "resident_shards_per_rank": 4,
        "ready_ring_counts": [1, 4],
        "final_counts_each_run": [65536] * 4,
        "solved_overflow_ranks_each_run": [[], []],
        "reports_identical_except_ready_ring_count": True,
        "solutions_independently_replayed": 2,
        "wall_seconds_by_ring_count": {
            str(count): int((results / f"trained-beam262144-shards4-rings-{count}-wall-seconds").read_text().strip())
            for count in (1, 4)
        },
        "report_sha256": [
            sha256((results / f"trained-beam262144-shards4-rings-{count}.json").read_bytes()).hexdigest()
            for count in (1, 4)
        ],
        "graph_sha256": sha256(graph_bytes).hexdigest(),
        "base_source_archive_sha256": SOURCE_SHA,
        "diagnostic_api_overlay_sha256": "350ee86ad263db2ffc86d960b963a8a051754f0f271906e59dc5b26d262093b0",
        "source_identity": "base source archive plus error-reporting-only beam_search_api.py overlay",
        "model_archive_sha256": MODEL_SHA,
        "scope": "same-source full trained 20-move Megaminx search at beam 262144 with resident_shards=4 on v5e-4; not a warmed throughput benchmark or CUDA parity",
    }
    output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
