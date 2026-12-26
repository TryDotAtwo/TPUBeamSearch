"""Compare timed layer inputs and published history across two public TPU runs."""
import json
from pathlib import Path
import re
from urllib.parse import quote
from urllib.request import urlopen

DATASET = "datasets/TryDotAtwo/TPUBeamSearch-results"


def load_report(ref):
    rev, path = ref.split(":", 1)
    if (not re.fullmatch("[0-9a-f]{40}", rev) or ".." in path or path.startswith("/")
            or not path.endswith(".json")):
        raise ValueError("Expected a dataset revision and a relative report.json path")
    with urlopen(f"https://huggingface.co/{DATASET}/resolve/{rev}/{quote(path)}", timeout=40) as stream:
        report = json.load(stream)
    if report["status"] != "passed":
        raise ValueError("Incomplete search")
    print("Source", report["source"], "variant", report["variant"],
          "sample depths", report["warm_full_layer_sample_depths"])
    return report


def compare(before, after, depths):
    if (not depths or len(set(depths)) != len(depths)
            or any(type(d) is not int or d < 1 for d in depths)):
        raise ValueError("Select distinct positive timed depths")
    remaining = set(depths)
    for report in (before, after):
        if not remaining.issubset(report["warm_full_layer_sample_depths"]):
            raise ValueError("Requested a depth outside the ready measurements")
    links = 0
    for a, b in zip(before["layers"], after["layers"], strict=True):
        depth = a["published_depth"]
        if (b["published_depth"] != depth or not a["history_sha256"]
                or a["history_sha256"] != b["history_sha256"]
                or a["published_counts"] != b["published_counts"]):
            raise ValueError(f"Published history or count mismatch at depth {depth}")
        links += sum(a["published_counts"])
        if depth not in remaining:
            continue
        x, y = a["paired_input"], b["paired_input"]
        if (x["input_depth"] != depth - 1 or y["input_depth"] != depth - 1
                or any(not x[k] or x[k] != y[k] for k in (
                    "counts", "shape", "logical_frontier_sha256", "frontier_sha256"))):
            raise ValueError(f"Frontier mismatch before depth {depth}")
        print("Input before depth", depth, sum(x["counts"]), x["logical_frontier_sha256"])
        remaining.remove(depth)
    if remaining:
        raise ValueError(f"Missing timed depths {sorted(remaining)}")
    print("Matched logical and padded inputs at", depths, "and", links, "ordered history links")


if __name__ == "__main__":
    request = json.loads(Path(__file__).with_name("request.json").read_text())
    compare(load_report(request["reference"]), load_report(request["measurement"]), request["depths"])
