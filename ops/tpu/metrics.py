"""Select public, reusable paired measurements from the private TPU response."""
import json
import os
import re
from statistics import median

from controller import NAME, RESULT, SHA, WORK


def select(obj, fields):
    return {k: obj[k] for k in fields.split() if k in obj}


def arm_metrics(raw, name):
    out = select(raw, """status input runtime_versions first_depth_seconds_including_compilation
        observed_layer_backend_compile_seconds setup_seconds wall_seconds warm_full_layers
        warm_full_layer_median_seconds warm_full_layer_sample_depths allocator_peak_bytes_by_rank
        verified_solution_count shortest_solution_move_ids""")
    out["geometry"] = {k: v for k, v in raw["geometry"].items() if type(v) in (int, bool)}
    out["devices"] = [select(d, "kind rank coords core_on_chip") for d in raw["devices"]]
    out["model"] = select(raw["model_contract"],
                          "precision_policy move_count useful_dense_scorer_flops_per_parent")
    out["configuration"] = select(raw["configuration"], """chips beam shards rings parents
        s3_peer_batch_size final_chunk scramble_seed scramble_depth reuse_frontier
        packed_frontier_moves tune_paged_gather full_layers""")
    if "gather_tuning" in raw:
        out["gather_tuning"] = select(raw["gather_tuning"], "selected seconds checked_rows timing")
    out["layers"] = []
    for sample in raw["layers"]:
        layer = select(sample, """status full attempted_depth published_depth input_count
            published_count input_counts published_counts history_ready history_wait_seconds
            backend_compile_seconds seconds history_sha256 paired_reference_matched""")
        if "paired_input" in sample:
            layer["paired_input"] = select(sample["paired_input"],
                "input_depth counts shape logical_frontier_sha256 frontier_sha256")
            # These are replayed moves and backpointers on a generated scramble.
            layer["paired_replay"] = sample["paired_replay"]
        if "paged_phase_profile" in sample:
            layer["paged_phase_profile"] = select(
                sample["paged_phase_profile"], "seconds request_schedule")
        out["layers"].append(layer)
    out["source"] = SHA
    out["run"] = NAME
    out["variant"] = name
    geometry = out["geometry"]
    out["live_keys_per_full_layer"] = geometry["beam_width"] * out["model"]["move_count"]
    out["history_payload_bytes_per_full_layer"] = (
        geometry["history_transport_bytes_per_state"] * geometry["beam_width"])
    rings = -(-geometry["frontier_capacity"] // geometry["parents_per_slot"])
    out["s2_capacity_slots_per_full_layer"] = rings * geometry["candidate_capacity"] * geometry["rank_count"]
    return out


def write_metrics(out, destination):
    payload = json.dumps(out, allow_nan=False, indent=2, sort_keys=True) + "\n"
    (destination / (out["variant"] + ".json")).write_text(payload)


def public_metrics(receipt, destination):
    if receipt.get("sha") != SHA or receipt.get("launch") != NAME:
        raise ValueError("Unexpected run")
    if not receipt.get("ok"):
        # Never emit the driver's traceback, shell logs, runtime paths or credentials.
        stage = receipt.get("stage", "unknown")
        last = receipt.get("arms", {}).get(stage, {})
        kind = last.get("failure_kind", receipt.get("error", "interrupted"))
        depth = last.get("in_flight_layer", {}).get("attempted_depth", 0)
        details = [stage, last.get("stage", "worker"), kind, str(depth), str(receipt.get("exit", 0))]
        if all(re.fullmatch(r"[-a-zA-Z0-9_]{1,64}", v) for v in details):
            print("Stopped at arm/stage/error/depth/exit", *details)
        control = receipt.get("arms", {}).get("control", {})
        if control.get("status") == "passed":
            write_metrics(arm_metrics(control, "control"), destination)
            with open(os.environ["GITHUB_OUTPUT"], "a") as out:
                print("partial=true", file=out)
            print("Saved completed control only. No paired speed claim.")
        raise RuntimeError("TPU worker did not finish both searches")

    arms = {name: arm_metrics(receipt["arms"][name], name) for name in ("control", "candidate")}
    control, candidate = arms.values()
    if control["input"] != candidate["input"] or control["devices"] != candidate["devices"]:
        raise ValueError("Input or device mismatch")
    if control["model"] != candidate["model"] or control["runtime_versions"] != candidate["runtime_versions"]:
        raise ValueError("Model or runtime mismatch")
    if control["warm_full_layer_sample_depths"] != candidate["warm_full_layer_sample_depths"]:
        raise ValueError("Different timed input depths")
    samples = candidate["warm_full_layer_sample_depths"]
    if len(samples) != candidate["configuration"]["full_layers"] - 1:
        raise ValueError("Compile or missing warm sample in paired timing")
    for a, b in zip(control["layers"], candidate["layers"], strict=True):
        if (a["history_sha256"] != b["history_sha256"] or a["published_depth"] != b["published_depth"]
                or a["published_counts"] != b["published_counts"]):
            raise ValueError("Ordered parents, routes or rank counts differ")
        if a["full"] and (not b.get("paired_reference_matched")
                          or not b["paired_replay"]["cross_rank_targets_found"]):
            raise ValueError("Missing ordered input or cross-rank replay comparison")
    for name, arm in arms.items():
        if arm["status"] != "passed":
            raise ValueError("Incomplete search")
        times = [s["seconds"] for s in arm["layers"] if s["published_depth"] in samples]
        if median(times) != arm["warm_full_layer_median_seconds"]:
            raise ValueError("Timing sample mismatch")
    return arms


def main():
    if not RESULT.exists():
        raise RuntimeError("No measurement received from Google")
    destination = WORK / "public"
    destination.mkdir()
    arms = public_metrics(json.loads(RESULT.read_text()), destination)
    for name, arm in arms.items():
        write_metrics(arm, destination)
        print(name, "ready median seconds", arm["warm_full_layer_median_seconds"],
              "depths", arm["warm_full_layer_sample_depths"],
              "observed compile seconds", arm["observed_layer_backend_compile_seconds"],
              "history payload bytes", arm["history_payload_bytes_per_full_layer"],
              "peak bytes by rank", arm["allocator_peak_bytes_by_rank"])
    print("Both searches matched on all published links, paired frontier bytes and replay samples.")


if __name__ == "__main__":
    main()
