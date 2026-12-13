"""Strictly compare large physical pressure and denied-ring runs after rollback fix."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def load(results: Path, mode: str, enabled: int):
    label = f"s4-peer-dma-{mode}-{enabled}"
    assert (results / f"{label}.exit").read_text().strip() == "0", label
    data = json.loads((results / f"{label}.json").read_text(encoding="utf-8"))
    assert data["status"] == "passed", label
    assert data["s4_during_peer_dma"] is bool(enabled), label
    assert data["s4_peer_dma_mode"] == mode, label
    assert data["runtime"]["backend"] == "tpu", label
    assert {device["id"] for device in data["runtime"]["devices"]} == {0, 1, 2, 3}, label
    assert all(device["kind"].lower() in {"tpu v5 lite", "tpu v5e"}
               for device in data["runtime"]["devices"]), label
    return data


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare RESULTS_DIR OUTPUT_JSON")
    results, output = Path(sys.argv[1]), Path(sys.argv[2])
    pressure = [load(results, "pressure", enabled) for enabled in (0, 1)]
    denied = [load(results, "denied", enabled) for enabled in (0, 1)]

    for data in pressure:
        assert data["parent_capacity_per_rank"] == 65536
        assert data["bank_capacity"] == 2048
        assert data["beam_width"] == 1024
        assert data["prepared_tie_boundary"]["equal_total"] == 2185
        assert [event["case"] for event in data["events"]] == [
            "all_ranks", "next_depth", "one_empty_rank", "parent_count_overflow"]
        assert min(data["events"][0]["pressure_updates_per_rank"]) >= 1
    for left, right in zip(pressure[0]["events"], pressure[1]["events"], strict=True):
        assert {key: value for key, value in left.items() if key != "seconds"} == {
            key: value for key, value in right.items() if key != "seconds"}, left["case"]
    assert pressure[0]["source_sha256"] == pressure[1]["source_sha256"]

    for data in denied:
        assert data["candidate_slots"] == 524288
        assert data["prepared_tie_boundary"]["equal_total"] == 18975
        assert min(data["pressure_updates_per_rank"]) >= 1
    for key in ("initial_input_sha256", "prepared_tie_boundary", "all_array_fingerprints"):
        assert denied[0][key] == denied[1][key], key
    assert denied[0]["source_sha256"] == denied[1]["source_sha256"]

    report = {
        "status": "passed",
        "physical_chips": 4,
        "pressure_events_compared": 4,
        "pressure_event_state_equal_except_timing": True,
        "pressure_cutoff_ties": 2185,
        "oversubscribed_candidate_slots": 524288,
        "denied_cutoff_ties": 18975,
        "denied_all_array_fingerprints_identical": True,
        "s4_during_peer_dma_modes": [False, True],
        "source_sha256": pressure[0]["source_sha256"],
        "beam_ring_round_sha256": "cb6713a1107c85e144311be7fc04ac2e931abe8c022f66cb9769fe311c00bcfb",
        "beam_search_api_diagnostic_overlay_sha256": "350ee86ad263db2ffc86d960b963a8a051754f0f271906e59dc5b26d262093b0",
        "report_sha256": {
            f"{mode}-{enabled}": sha256((results / f"s4-peer-dma-{mode}-{enabled}.json").read_bytes()).hexdigest()
            for mode in ("pressure", "denied") for enabled in (0, 1)
        },
        "scope": "four-chip v5e-4 pressure and failed-admission parity after common-error rollback; not CUDA dispatcher parity",
    }
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
