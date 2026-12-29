"""Select public, reusable paired measurements from the private TPU response."""
import json
import os
import re
import sys
from statistics import median

from controller import BASE, NAME, RESULT, SHA, WORK, fetch


def select(obj, fields):
    return {k: obj[k] for k in fields.split() if k in obj}


def pressure_summaries(profile):
    """Retain numeric evidence. Paths, compiler names and raw XPlane stay private."""
    for capture in profile["captures"]:
        for receipt in capture.get("device_summaries", []):
            summary = receipt["summary"]
            result = select(summary, """expected_ranks requested_window_range
                device_coverage_verified request2_coverage_verified""")
            result["sampled_backend_compile_seconds"] = capture["sampled_backend_compile_seconds"]
            rows = result["ranks"] = {}
            for rank, row in summary.get("device_ranks", {}).items():
                item = select(row, """sampled_consumer_windows sampled_consumer_windows_with_device_ops
                    producer_module_union_seconds consumer_module_union_seconds
                    candidate_module_union_seconds device_ops_union_seconds""")
                if summary.get("device_coverage_verified"):
                    item["consumer_ops"] = {
                        name: select(values, "event_count clipped_union_seconds")
                        for name, values in row.get("confirmed_consumer_ops", {}).items()
                        if re.fullmatch(r"(?:s[34]|request2)_[a-z0-9_]+", name)}
                if summary.get("request2_coverage_verified") and summary.get("device_coverage_verified"):
                    req = row["request2"]
                    item["request2"] = select(req, "seconds rings")
                    item["request2"]["stage_seconds"] = select(
                        req["stage_seconds"], "dirty_drain exact_union publish_and_clean reserve_retry agreement")
                rows[str(int(rank))] = item
            yield result


def show_pressure(name, sample):
    for item in pressure_summaries(sample["candidate_xplane_profile"]):
        print(name, "trace coverage", bool(item.get("device_coverage_verified")),
              "request2", bool(item.get("request2_coverage_verified")),
              "compile events", len(item["sampled_backend_compile_seconds"]))
        for rank, row in item["ranks"].items():
            if "request2" not in row:
                continue
            req = row["request2"]
            print(name, "pressure rank", rank, "rings", req["rings"],
                  "producer, consumer, union ms", [round(row[phase + "_module_union_seconds"] * 1e3, 3)
                  for phase in ("producer", "consumer", "candidate")],
                  "request2 ms", round(1e3 * req["seconds"], 3),
                  {k: round(v * 1e3, 3) for k, v in req["stage_seconds"].items()})
            print(name, "observed rank", rank, "consumer ops ms",
                  {k: round(v["clipped_union_seconds"] * 1e3, 3) for k, v in row["consumer_ops"].items()})


def materialize_summaries(profile):
    """Select numeric module evidence only. Inner operations may overlap."""
    trace = profile.get("final_xplane_profile", {})
    for summary in trace.get("device_summaries", []):
        record = select(summary, """expected_ranks native_rank_coverage_verified
            materialize_module_coverage_verified inner_event_coverage_verified""")
        record["sampled_backend_compile_seconds"] = trace["sampled_backend_compile_seconds"]
        rows = record["ranks"] = {}
        for rank, data in summary.get("device_ranks", {}).items():
            fields = "event_count clipped_union_seconds"
            item = {"module": select(data["materialize"], "event_count union_seconds span_seconds"),
                    "observed_ops": select(data["observed_materialize_ops"], fields)}
            item["scopes"] = {
                name: select(stats, fields) for name, stats in data["recognized_scopes"].items()
                if name in ("paged_final_deficit_locals", "paged_final_balance_exchange",
                            "paged_final_surplus_locals", "paged_final_deferred_append")}
            rows[str(int(rank))] = item
        yield record


def show_materialize(name, profile):
    for item in materialize_summaries(profile):
        print(name, "apply module coverage", bool(item.get("materialize_module_coverage_verified")),
              "compile events", len(item["sampled_backend_compile_seconds"]))
        for rank, row in item["ranks"].items():
            def ms(seconds):
                return None if seconds is None else round(seconds * 1e3, 3)
            print(name, "apply rank", rank, "module ms", ms(row["module"]["union_seconds"]),
                  "observed ops ms", ms(row["observed_ops"]["clipped_union_seconds"]),
                  {k: ms(v["clipped_union_seconds"]) for k, v in row["scopes"].items()})


def arm_metrics(raw, name, *, launch=NAME, revision=SHA):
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
            if "final_xplane_profile" in sample["paged_phase_profile"]:
                layer["apply_timelines"] = list(materialize_summaries(sample["paged_phase_profile"]))
        if "candidate_xplane_profile" in sample:
            layer["candidate_timelines"] = list(pressure_summaries(sample["candidate_xplane_profile"]))
        out["layers"].append(layer)
    out["source"] = revision
    out["run"] = launch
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


def show_root(receipt):
    """Report only public puzzle diagnostics, also during delayed VM teardown."""
    root = receipt.get("root", {})
    if root:
        for key in ("phase", "stage_words", "words", "expected_routes", "parents",
                    "decoded", "matching_children", "observed", "error_type", "locations"):
            if key in root and re.fullmatch(r"[a-zA-Z0-9_, '()<>\[\]\-]{1,650}", str(root[key])):
                print("Root", key, root[key])


def show_outcome(name, raw):
    """Keep non-exception driver exits distinct from process failures."""
    fields = ("status", "stage", "search_status", "consecutive_full_layers",
              "failure_kind", "rejected_at", "warm_full_layers", "verified_solution_count")
    for key in fields:
        value = raw.get(key)
        if value is not None and re.fullmatch(r"[-a-zA-Z0-9_]{1,64}", str(value)):
            print(name, key, value)
    for layer in raw.get("layers", []):
        print(name, "step", int(layer["attempted_depth"]), "counts",
              int(layer["input_count"]), int(layer["published_count"]),
              "committed", layer["status"] == "published", "wall ms",
              round(float(layer["seconds"]) * 1000, 3))
    missing = raw.get("rejected_balance", {})
    for key in ("target", "missing_history", "excess_history", "missing_row",
                "row_without_history", "history_without_row"):
        if key in missing:
            print(name, "rejected", key, list(map(int, missing[key])))
    controls = raw.get("terminal_controls", {})
    for key in ("round_error_by_rank", "round_stop_by_rank"):
        if key in controls:
            print(name, key, list(map(int, controls[key])))
    for rank, shards in enumerate(controls.get("stream_controls_lane0_by_rank_shard", [])):
        if shards:
            columns = list(zip(*shards, strict=True))
            print(name, "controls", rank, "min/max",
                  [(int(min(v)), int(max(v))) for v in columns])


def show_timings(receipt):
    """Print numeric stage timings only. The paired check still decides publication."""
    if "search" in receipt:
        raw = receipt["search"]
        dims = ("beam_width", "rank_count", "shard_count", "bank_capacity", "resident_reserve",
                "parents_per_slot", "rings_per_consume", "candidate_capacity", "final_chunk_width")
        dims += ("clean_bucket_bound", "reserve_certified")
        print("Physical layout", {k: int(v) for k, v in raw.get("geometry", {}).items()
                                  if k in dims and v is not None})
        for case in raw.get("searches", ()):
            for layer in case.get("layers", ()):
                status = layer.get("status")
                if status not in {"published", "error", "solved_overflow", "stop", "exhausted"}:
                    status = "other"
                print("Search attempt", int(layer["depth"]), status, "input",
                      list(map(int, layer["input_counts"])), "output", list(map(int, layer["counts"])),
                      "epochs", int(layer.get("consumed_rings", -1)), "seconds", float(layer["seconds"]),
                      "backend events", int(layer["events"].get("backend_events", 0)))
                if "failure_controls" in layer:
                    safe = ("rank", "shard", "clean_a", "clean_b", "dirty_a", "dirty_b", "busy_a",
                            "busy_b", "dirty_sum", "sticky_flags", "cutoff", "materialization_error",
                            "response_error", "history_error", "selection_error", "delivery_error",
                            "prior_error", "flush_error")
                    print("Failure controls", {k: int(v) for k, v in layer["failure_controls"].items()
                                               if k in safe})
        return
    phases = ("driver_entry", "reset_round", "candidate_s1_s5", "candidate_exit",
              "final_freeze_and_retire_banks", "final_compaction_and_routing_dispatch",
              "final_selection_and_routing", "final_birth_plan", "final_materialize_and_ready",
              "final_publish_history", "driver_tail", "sync_frontier", "history_wait")
    for name in ("control", "candidate"):
        raw = receipt.get("arms", {}).get(name, {})
        show_outcome(name, raw)
        if raw.get("status") != "passed":
            continue
        model = raw.get("model_contract", {})
        if "useful_dense_scorer_flops_per_parent" in model:
            print(name, "dense FLOP per live parent", int(model["useful_dense_scorer_flops_per_parent"]))
        for layer in raw.get("layers", ()):
            depth = layer["published_depth"]
            if not layer.get("full") and depth != 1:
                continue
            profile = layer.get("paged_phase_profile", {}).get("seconds", {})
            timed = depth in raw["warm_full_layer_sample_depths"]
            print(name, "depth", int(depth), "timed", timed,
                  "ms", round(float(layer["seconds"]) * 1e3, 3),
                  "history wait ms", round(float(layer["history_wait_seconds"]) * 1e3, 3))
            if "candidate_xplane_profile" in layer:
                show_pressure(name, layer)
            if profile:
                show_materialize(name, layer["paged_phase_profile"])
                # All counts are from the already captured owner -> birth
                # intervals. The second table covers only outgoing surplus
                # when the plan has independent balance intervals.
                schedules = layer["paged_phase_profile"].get("request_schedule", {})
                for channel in ("full", "apply"):
                    if channel not in schedules:
                        continue
                    entry = schedules[channel]
                    matrix = entry["counts_by_owner_and_birth"]
                    by_birth = [sum(int(n) for n in col) for col in zip(*matrix, strict=True)]
                    print(name, "request rows", channel, "epochs", int(entry["epochs"]),
                          "per birth", by_birth, "max interval",
                          max((int(n) for row in matrix for n in row), default=0),
                          "remote request bytes logical, tiled",
                          int(entry["logical_remote_payload_bytes"]),
                          int(entry["tile_rounded_remote_payload_bytes"]))
                print(name, "phase ms",
                      {key: round(float(profile[key]) * 1e3, 3) for key in phases if key in profile})


def public_metrics(receipt, destination):
    if receipt.get("sha") != SHA or receipt.get("launch") != NAME:
        raise ValueError("Unexpected run")
    show_root(receipt)
    show_timings(receipt)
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
        for side in [control.get("layers", [{}])[0] if control.get("layers") else {},
                     last.get("in_flight_layer", {})]:
            routes = side.get("root_routes")
            if isinstance(routes, list) and len(routes) <= 256 and all(type(v) is int for v in routes):
                print("Observed root routes", routes)
        if control.get("status") == "passed":
            write_metrics(arm_metrics(control, "control"), destination)
            with open(os.environ["GITHUB_OUTPUT"], "a") as out:
                print("partial=true", file=out)
            print("Saved completed control only. No paired speed claim.")
        raise RuntimeError("TPU worker did not finish both searches")

    arms = {name: arm_metrics(receipt["arms"][name], name) for name in ("control", "candidate")}
    control, candidate = arms.values()
    comparison = json.loads((BASE / "request.json").read_text()).get("comparison", "combined")
    if comparison == "history":
        widths = [a["geometry"]["history_transport_bytes_per_state"] for a in arms.values()]
        if widths != [12, 4] or any(a["configuration"]["tune_paged_gather"] for a in arms.values()):
            raise ValueError("Expected a wide/compact pair with the same fixed reader")
    if comparison == "line_moves":
        fused = [a["geometry"]["fused_line_moves"] for a in arms.values()]
        if fused != [False, True]:
            raise ValueError("Expected separate and fused reads on the same blocked writer")
        print("Fused parent line", fused)
    if comparison == "score_cdf":
        if control["geometry"]["fused_line_moves"] != candidate["geometry"]["fused_line_moves"]:
            raise ValueError("The retirement reader changed during the pressure comparison")
        print("Fused parent line for both searches", control["geometry"]["fused_line_moves"])
    if comparison in ("retirement", "pressure", "line_moves", "score_cdf"):
        rows = [a["geometry"]["retirement_block_rows"] for a in arms.values()]
        if (rows[0] != (0 if comparison == "retirement" else rows[1]) or rows[1] <= 0
                or any(a["geometry"]["history_transport_bytes_per_state"] != 4
                       or a["configuration"]["tune_paged_gather"] for a in arms.values())):
            raise ValueError("Wrong retirement blocks, history layout or gather policy for " + comparison)
        print("Observed retirement block rows", rows)
    for arm in arms.values():
        arm["comparison"] = comparison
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


def archive_control():
    """Keep one verified control. The original comparison remains failed."""
    request = json.loads((BASE / "request.json").read_text())
    run, revision = request["run_id"], request["source"]
    if (request["mode"] != "archive" or type(run) is not int or run <= 0
            or not re.fullmatch(r"[a-f0-9]{40}", revision)):
        raise ValueError("Expected the original run ID and source revision")
    launch = f"tpubs-gh-{run}-1"
    receipt = fetch("result", launch=launch, revision=revision)
    if (not receipt or receipt["launch"] != launch or receipt["ok"]
            or receipt.get("stage") != "candidate"):
        raise ValueError("Expected a stopped comparison with a completed control")
    control = receipt["arms"]["control"]
    if control.get("status") != "passed":
        raise ValueError("Control did not pass")
    out = arm_metrics(control, "control", launch=launch, revision=revision)
    out["comparison"] = "unpaired_control_candidate_incomplete"
    destination = WORK / "public"
    destination.mkdir()
    write_metrics(out, destination)
    other = receipt["arms"].get("candidate", {})
    show_outcome("candidate", other)
    inflight = other.get("in_flight_layer", {})
    trial = {s["attempted_depth"]: s for s in other.get("layers", [])}
    if "attempted_depth" in inflight:
        trial[inflight["attempted_depth"]] = inflight
    for layer in out["layers"]:
        depth = layer["published_depth"]
        item = trial.get(depth, {})
        same = lambda key: None if key not in item else item[key] == layer.get(key)
        print("depth", depth, "seconds", layer["seconds"], "equal history", same("history_sha256"),
              "equal counts", same("published_counts"), "history captured", "history_sha256" in item)
        if "paired_input" in item:
            print("ordered input match", item["paired_input"]["frontier_sha256"]
                  == layer["paired_input"]["frontier_sha256"])
        if "paged_phase_profile" in layer:
            print("control phases", layer["paged_phase_profile"]["seconds"])
    print("control warm seconds", out["warm_full_layer_median_seconds"],
          "compile", out["observed_layer_backend_compile_seconds"],
          "peak", out["allocator_peak_bytes_by_rank"])
    print("history mismatch raised by comparator",
          str(other.get("error_message", "")).startswith("ordered parent or route mismatch"))
    print("candidate selected aligned reader", other.get("gather_tuning", {}).get("selected") == "aligned")
    print("candidate history word bytes", int(other.get("geometry", {}).get("history_transport_bytes_per_state", 0)))


ARCHIVE = "tpubeamsearch-xla-cache.zip"


def retrieve_seed(receipt, result, destination):
    """Only transport the exact compiler archive installed by the replay process."""
    import hashlib
    import subprocess
    import zipfile
    from controller import BUCKET

    info = receipt.get("cache_archive", {})
    warm = receipt.get("cache_replay", {}).get("result", {})
    stats = result.get("stats", {})
    installed = warm.get("cache_seed", {})
    if not info:
        print("Release seed skipped", installed.get("status", "unavailable"),
              result.get("reason", "not all executable keys hit"))
        for line in receipt.get("cache_diagnosis", "").splitlines():
            frame = re.search(r'/([a-zA-Z0-9_]+\.py)", line (\d+), in ([a-zA-Z0-9_<>]+)', line)
            if frame:
                print("Notebook frame", *frame.groups())
        return None
    if not (result.get("path_verified") and installed.get("status") == "installed"
            and info["entries"] == installed["entries"] == result["entries"]
            and info["target"] == receipt["search"]["cache_target"] == warm["cache_target"]
            and re.fullmatch(r"[a-f0-9]{64}", info["target"])
            and stats["used_keys"] == stats["hit_keys"] > 0 and not stats["missed_keys"]):
        raise ValueError("Unverified compiler cache")
    path = WORK / ARCHIVE
    subprocess.run(["gcloud", "storage", "cp", f"gs://{BUCKET}/actions/{NAME}/{ARCHIVE}",
                    str(path), "--quiet"], check=True, timeout=600)
    with path.open("rb") as stream:
        if (path.stat().st_size != info["bytes"] or
                hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"]):
            raise ValueError("Corrupt compiler cache in transfer")
    with zipfile.ZipFile(path) as seed:
        if (len(seed.infolist()) != len(set(seed.namelist())) or
                len(seed.infolist()) != info["entries"] or
                any(not re.fullmatch(r"[A-Za-z0-9_.$-]+-[0-9a-f]{64}-cache", name)
                    for name in seed.namelist())):
            raise ValueError("The release may only contain distinct compiler files")
    path.rename(destination / ARCHIVE)
    public = select(info, "bytes entries seed_bytes sha256 target")
    public.update(install_seconds=installed["seconds"])
    print("Release cache", json.dumps(public))
    return public


def public_boundary(receipt, requested, out, moves):
    # Export only integer keys, source ordinals and non-reversible comparisons.
    ref = requested["score_boundary"]
    boundary = receipt.get("score_boundary", {})
    if "keys" in boundary:
        data = select(boundary, "hidden scores input history keys winners")
        for field in ("hidden", "scores", "input", "history"):
            if not re.fullmatch(r"[a-f0-9]{64}", data[field]):
                raise ValueError("Malformed boundary digest")
        if (len(data["keys"]) != moves**2 or len(data["winners"]) != ref["unique"]
                or any(type(x) is not int or not 0 <= x <= 307200 for x in data["keys"])
                or any(type(x) is not int or not 0 <= x < moves**2 for x in data["winners"])):
            raise ValueError("Unexpected one-ring score evidence")
        data.update(layout=select(ref, "parents window shards first"),
                    matches=[tag for tag, digest in ref["reference"].items() if digest == data["history"]])
        out["score_boundary"] = data
        print("Score boundary", json.dumps(data))
    else:
        print("Score boundary unavailable", boundary.get("reason", "missing"))
        for line in receipt.get("score_diagnosis", "").splitlines():
            frame = re.search(r'/([a-zA-Z0-9_]+\.py)", line (\d+), in ([a-zA-Z0-9_<>]+)', line)
            if frame:
                print("Boundary frame", *frame.groups())
            if re.fullmatch(r"[A-Za-z0-9_.]+(?:Error|Exception):.*", line):
                print("Boundary failure", line.split(":", 1)[0])


def portable_result(receipt, destination, launch_request):
    """Publish only aggregate measurements, names of replayed moves and numeric profiler summaries."""
    from controller import TYPE, ZONE, CHIPS
    if (receipt.get("launch"), receipt.get("sha")) != (NAME, SHA):
        raise ValueError("Portable result identity mismatch")
    requested = launch_request["case"]
    if not receipt.get("ok"):
        print("Stopped at", receipt.get("stage"), receipt.get("error"), receipt.get("exit"))
        # Logs and tracebacks remain in the private bucket. Only show source
        # locations, compiler error categories and the shape of the last depth.
        lines = receipt.get("diagnosis", "").splitlines()
        for line in lines:
            frame = re.search(r'/([a-zA-Z0-9_]+\.py)", line (\d+), in ([a-zA-Z0-9_<>]+)', line)
            if frame:
                print("Frame", *frame.groups())
            if re.search(r'(?:Error|Exception): ', line):
                kind = line.split(":", 1)[0].rsplit(".", 1)[-1]
                if re.fullmatch(r'[A-Za-z]+(?:Error|Exception)', kind):
                    print("Failure class", kind)
            if line.startswith('{"task":'):
                data = json.loads(line).get("layer", {})
                if data:
                    print("Observed attempt", data["depth"], data["status"], data["counts"])
        for flag in ("RESOURCE_EXHAUSTED", "E0100", "out of memory", "VMEM", "BlockSpec",
                     "verification failed", "layout", "libtpu", "Backend.max_conn", "timeout"):
            if flag in receipt.get("diagnosis", ""):
                print("Diagnostic", flag)
        if "search" in receipt:
            show_timings(receipt)
        raise RuntimeError("Installed entry did not complete")
    if requested.get("score_only"):
        boundary = receipt["score_boundary"]
        out = select(boundary, "versions checkpoint device")
        public_boundary(receipt, requested, out, boundary.get("moves", 0))
        if (CHIPS != 1 or boundary.get("ranks") != 1 or not out.get("score_boundary")
                or receipt["stage"] != "score_only"):
            raise ValueError("Missing single-device score replay")
        out.update(status="passed", variant="score-boundary", run=NAME, source=SHA,
                   accelerator=TYPE, zone=ZONE, chips=CHIPS,
                   provisioning=launch_request.get("provisioning", "flex-start"),
                   elapsed_seconds=receipt["elapsed_seconds"])
        return out
    raw = receipt["search"]
    geometry = raw["geometry"]
    k = requested["beam"]
    # Accelerator names can count cores or chips. Count logical ranks
    # from the installed mesh and compare unique chip coordinates to the
    # requested physical footprint before reporting throughput.
    ranks = len(raw["devices"])
    def addresses(devices):
        return [(d["kind"], d.get("slice_index"), tuple(d["coords"]), d.get("core_on_chip"))
                for d in devices]

    ranks_on_mesh = addresses(raw["devices"])
    coords = {(sl, xyz) for _, sl, xyz, _ in ranks_on_mesh if xyz}
    if (raw["status"] != "complete" or raw["requested_beam"] != k or
            raw["max_steps"] != requested["depth"] or geometry["beam_width"] != k or
            geometry["rank_count"] != ranks or len(coords) != CHIPS or
            len(set(ranks_on_mesh)) != ranks or any(not a[2] for a in ranks_on_mesh) or
            any(d["platform"] != "tpu" for d in raw["devices"])):
        raise ValueError("Requested TPU or problem size differs from installed execution")
    if "prefix_tree" in requested:
        b, d = requested["prefix_tree"]
        row, = raw["searches"]
        verify = row["verification"]
        origin = requested.get('first', 0) if requested.get('implicit') else 0
        first = origin + (k - 1) // (b - 1) + k
        prefix = requested.get("parallel_prefix", 0)
        expected = [b - 1] * (d - 1) + [b - 2, prefix + 1 + (k - 2) % (b - 2), prefix]
        root_prefix = requested.get("root_prefix", 0)
        # Prefix arcs repeat the first child, shifting every later root ordinal.
        if expected[0] != 0:
            expected[0] += root_prefix
        sizes = [b**i for i in range(1, d + 1)] + [k]
        # All K distinct IDs in this K-wide interval prove exact set
        # equality. History replay checks the original per-parent ordinals.
        if (b**d != k or row["status"] != "stop" or row["depth"] != d + 1
                or row["paths"] != [expected] or row["replayed"] != 1
                or verify["vertex_range"] != [first, first + k - 1]
                or verify["distinct_vertices"] != k or verify["checked_links"] != sum(sizes)
                or [v["count"] for v in verify["layers"]] != sizes):
            raise ValueError("Directed graph cutoff, route or replay differs from the prefix construction")
        if (requested.get("check_compact_csr") and
                not (geometry.get("logical_parents_per_slot") or 0) > geometry["parents_per_slot"]):
            raise ValueError("Requested compact CSR branch was not exercised")
        layer = row["layers"][d]
        if (layer["status"] != "published" or sum(layer["input_counts"]) != k
                or sum(layer["counts"]) != k):
            raise ValueError("Missing complete directed transition")
        q, r = divmod(k, b - 2)
        edges = k + q * ((b - 2) * (b - 1) // 2) + r * (r + 1) // 2 + prefix * (k // b)
        epochs = layer["consumed_rings"]
        slots = epochs * geometry["candidate_capacity"] * ranks
        if not epochs or edges > slots:
            raise ValueError("Consumed S3 rings could not hold every live edge")
        if requested.get("implicit"):
            actions = b + max(prefix, root_prefix)
            lanes = geometry["max_live_candidates"]
            # This provider enumerates every ordinal, including absent arcs.
            # A count of accepted edges alone cannot detect missing tail rings.
            rectangular = max(layer["input_counts"]) * actions
            if (raw["graph"]["action_images"] != actions or lanes <= 0
                    or epochs != (rectangular + lanes - 1) // lanes):
                raise ValueError("Implicit action domain or full ring traversal differs from input")
            if (raw["graph"]["edge_count"] is not None or raw["graph"]["layout"] != "implicit"
                    or raw["graph"]["vertex_count"] != first + 2 * k + 1
                    or row["vertices"][0][0] != origin or row["vertices"][0][-1] != first + 2 * k):
                raise ValueError("Missing implicit expansion or incorrect vertex domain")
        elif raw["graph"]["edge_count"] != b * ((k - 1) // (b - 1)) + edges + 1 + prefix + root_prefix:
            raise ValueError("Edge stream size differs from the original adjacency construction")
        out = select(raw, "requested_beam max_steps versions scorer score_classes geometry devices "
                          "tensorcores graph peer_wave setup_seconds")
        out.update(status="passed", variant="search", run=NAME, source=SHA,
                   accelerator=TYPE, zone=ZONE, chips=CHIPS, prefix_tree=[b, d], parallel_prefix=prefix,
                   root_prefix=root_prefix, first=origin,
                   provisioning=launch_request.get("provisioning", "flex-start"),
                   elapsed_seconds=receipt["elapsed_seconds"],
                   full_layer=dict(ready=not (layer["events"].get("backend_events") or layer["traced"]),
                                   seconds=layer["seconds"], live_edges=edges,
                                   rectangular_slots=k * raw["graph"]["action_images"],
                                   consumed_s3_slots=slots, consumed_rings=epochs,
                                   producer_pitch_slots=((epochs + geometry["rings_per_consume"] - 1) //
                                                       geometry["rings_per_consume"] *
                                                       geometry["rings_per_consume"] *
                                                       geometry["candidate_capacity"] * ranks),
                                   moved_records=verify["layers"][d]["moved"]),
                   search=select(row, "status depth counts seconds paths vertices replayed layers verification"))
        print("Verified search", TYPE, "directed", row["paths"], "search s", row["seconds"])
        print("Geometry", json.dumps(geometry))
        print("Directed graph", json.dumps(out["graph"]))
        print("Verified frontier", json.dumps(verify))
        print("Full directed layer", json.dumps(out["full_layer"]))
        print("Directed timings", json.dumps(row["layers"]))
        return out
    if "star_positions" in requested:
        row, = raw["searches"]
        n = requested["star_positions"]
        copies = requested.get("star_copies", 1)
        m = n - 1
        # Equal transpositions cancel, distinct ordered pairs are distinct
        # 3-cycles. Three changed leaves need at least three swaps.
        bound = 1 + m * (m - 1)
        verify = row["verification"]
        expected = [["swap-1", f"swap-{n // 2}", f"swap-{m}"]]
        if (k != bound or row["status"] != "stop" or row["depth"] != 2
                or row["paths"] != expected or row["replayed"] != 1
                or verify["logical_bytes_per_row"] != n * copies or verify["final_rows"] != k
                or [v["count"] for v in verify["layers"]] != [m, bound]
                or verify["checked_links"] != m + bound):
            raise ValueError("Star transpositions differ from the two complete layers or shortest word")
        out = select(raw, "requested_beam max_steps versions scorer geometry devices tensorcores "
                          "scorer_work graph peer_wave")
        out.update(status="passed", variant="search", run=NAME, source=SHA,
                   accelerator=TYPE, zone=ZONE, chips=CHIPS, star_positions=n, star_copies=copies,
                   provisioning=launch_request.get("provisioning", "flex-start"),
                   elapsed_seconds=receipt["elapsed_seconds"],
                   search=select(row, "status depth counts seconds paths replayed layers verification"))
        representation = select(raw["graph"], "logical_width physical_coordinates projected")
        print("Verified search", TYPE, "star", n, row["paths"], "search s", row["seconds"],
              "representation", representation)
        print("Geometry", json.dumps(geometry))
        print("TensorCores", json.dumps(raw["tensorcores"]), "work", json.dumps(raw["scorer_work"]))
        print("Verified frontier", json.dumps(verify))
        return out
    row, sample = raw["searches"]
    if (row["task"] != f"row-{requested['row']}" or not row["replayed"] or
            len(row["paths"]) != row["replayed"] or row["status"] != "stop"):
        raise ValueError("No replayed solution from the requested competition row")
    print("Verified search", TYPE, row["task"], row["paths"], "search s", row["seconds"])
    print("Geometry", json.dumps(geometry), "peer wave", raw["peer_wave"])
    print("Graph", json.dumps(raw["graph"]))
    print("Frontier reader", raw.get("frontier_reader"), raw.get("reader_intermediate_bytes_per_rank"))
    print("TensorCores", json.dumps(raw.get("tensorcores")), "work", json.dumps(raw.get("scorer_work")))
    if sample["task"] != f"scramble-{requested['scramble']}-seed-{requested['seed']}":
        raise ValueError("Unexpected saturation input")
    steps = []
    previous = [1] + [0] * (ranks - 1)
    for layer in sample["layers"]:
        if layer["input_counts"] != previous:
            raise ValueError("Discontinuous publication")
        previous = layer["counts"]
        if len(previous) != ranks or sum(previous) > k or max(previous) - min(previous) > 1:
            raise ValueError("Invalid balance")
        print("Layer", layer["depth"], sum(layer["input_counts"]), sum(previous),
              "ms", layer["seconds"]*1000, "events", layer["events"], "trace", layer["traced"])
        if (sum(layer["input_counts"]) == sum(previous) == k and layer["status"] == "published"
                and not layer["traced"] and not layer["events"].get("backend_events")):
            steps.append(layer)
    if not steps:
        raise ValueError("No ready full untraced layer without a backend compilation or load")
    out = select(raw, "requested_beam max_steps versions checkpoint scorer geometry devices "
                      "graph peer_wave setup_seconds prepare_events seconds delivery_selection "
                      "tensorcores scorer_work frontier_reader reader_intermediate_bytes_per_rank")
    out.update(status="passed", variant="search", run=NAME, source=SHA, accelerator=TYPE, chips=len(coords),
               zone=ZONE, provisioning=launch_request.get("provisioning", "flex-start"),
               warm_full_layer_sample_depths=[v["depth"] for v in steps],
               warm_full_layer_median_seconds=median(v["seconds"] for v in steps),
               environment_seconds=receipt["prepare_seconds"], llo_flag=receipt.get("llo_flag", False))
    if out.get("scorer_work"):
        # Normalize by the complete synchronized layer, never by a kernel
        # union. This is useful logical work, not a hardware counter.
        useful = k * out["scorer_work"]["dense_flop_per_parent"] / out["warm_full_layer_median_seconds"]
        out["useful_dense_flop_per_layer_second"] = useful
        spec = out.get("tensorcores")
        if spec and spec["cores_per_device"] and spec["per_tensorcore"]["bf16_ops_per_second"]:
            peak = ranks * spec["cores_per_device"] * spec["per_tensorcore"]["bf16_ops_per_second"]
            if peak > 0:
                out["useful_dense_fraction_of_peak"] = useful / peak
    out["searches"] = [select(case, "task status counts depth seconds layers paths replayed events")
                       for case in (row, sample)]
    if requested.get("measure_full_layer"):
        forecast = sample["forecast"]
        if (len(steps) != 1 or sample["status"] != "sample_limit" or
                forecast.get("missing_depths") != requested["depth"] - sample["depth"]
                or forecast.get("sample_seconds") != steps[0]["seconds"]
                or steps[0]["depth"] != sample["depth"]):
            raise ValueError("Expected a single synchronised full transition at the sampling boundary")
        out["forecast"] = dict(forecast)
        out["forecast"]["worker_through_search_seconds"] = receipt["worker_through_search_seconds"]
        out["forecast"]["from_worker_start_seconds"] = (
            receipt["worker_through_search_seconds"] + forecast["missing_depths"] * forecast["sample_seconds"])
        print("Full input projection", json.dumps(out["forecast"]))
    if requested.get("verify_frontier"):
        verified = sample["verification"]
        if (verified["final_rows"] != k or verified["logical_bytes_per_row"] != 150 or
                len(verified["layers"]) != sample["depth"] or
                verified["checked_links"] != sum(sum(layer["counts"]) for layer in sample["layers"]
                                                   if layer["status"] == "published")):
            raise ValueError("Missing accepted history or incomplete final frontier replay")
        out["verification"] = select(verified, "final_rows logical_bytes_per_row checked_links seconds")
        out["verification"]["layers"] = [
            select(layer, "depth count moved history_sha256") for layer in verified["layers"]]
        print("Verified frontier", json.dumps(out["verification"]))
    if requested.get("estimate_capacity"):
        capacity = receipt.get("capacity", {})
        if (capacity.get("status") == "estimated" and capacity.get("requested_beam") == "max"
                and capacity.get("hardware_verified") is False and capacity.get("searches") == []
                and capacity.get("geometry", {}).get("rank_count") == ranks
                and capacity.get("max_steps") == requested["depth"]
                and capacity.get("checkpoint") == raw.get("checkpoint")):
            out["capacity"] = select(capacity, "status requested_beam hardware_verified capacity_scope "
                                    "geometry full_input_layers_upper_bound history_budget observed_capacity")
        else:
            out["capacity"] = {"status": "unavailable", "reason": capacity.get("reason", "shape")}
        print("Capacity estimate", json.dumps(out["capacity"]))
    if requested.get("cache_replay"):
        replay = receipt.get("cache_replay", {})
        warm = replay.get("result", {})
        stats = warm.get("cache_stats", {})
        cold_shape = ("beam_width", "shard_count", "bank_capacity", "parents_per_slot",
                      "rings_per_consume", "final_chunk_width", "frontier_arena_count")
        if warm:
            if (warm.get("status") != "complete" or len(warm["searches"]) != 1
                    or warm["checkpoint"] != raw["checkpoint"] or warm["versions"] != raw["versions"]
                    or addresses(warm["devices"]) != ranks_on_mesh
                    or any(warm["geometry"][k] != geometry[k] for k in cold_shape)):
                raise ValueError("Fresh-process target or geometry changed")
            trial, = warm["searches"]
            if any(trial[k] != row[k] for k in ("status", "depth", "paths", "replayed", "counts", "task")):
                raise ValueError("Precompiled replay differed from the initial solution")
            result = select(replay, "entries seed_bytes process_seconds")
            result.update(status="measured", search_seconds=trial["seconds"], path_verified=True,
                          stats=stats, backend_events=trial.get("events", {}).get("backend_events", 0))
        else:
            result = dict(status="unavailable", reason=replay.get("reason", "missing"))
        out["cache_replay"] = result
        print("Cache replay", json.dumps(result))
        if requested.get("export_cache"):
            out["cache_archive"] = retrieve_seed(receipt, result, destination)
    if requested.get("score_boundary"):
        public_boundary(receipt, requested, out, raw["graph"]["actions"])
    if requested.get("tune_gather"):
        data = raw.get("gather_choice", {})
        reader = select(data, "selected baseline reason input_depth checked_rows tuning_seconds build_seconds "
                              "gain_per_window gross_payback_windows")
        timing = data.get("timing", {})
        if reader.get("selected") in ("words", "aligned"):
            reader["order"] = timing["execution_order"]
            reader["samples_ms"] = {k: timing["cases"][k]["samples_ms"] for k in ("words", "aligned")}
        print("Gather", json.dumps(reader))
        out["gather_choice"] = reader
    profile = receipt.get("profile", {})
    out["profile"] = select(profile, "status xplane_bytes ranks llo reason timeline_error matched_votes")
    if profile:
        # Count every dispatch in the measured full input. If a device
        # timeline is truncated, retain the intervals without claiming
        # complete coverage of the layer.
        windows = geometry["work"]["windows"]
        trace = profile.get("ranks", {})
        modules = ("jit_gather_window_local", "jit_prefix_local", "jit_head_local",
                   "jit_assemble_window_local", "jit_call_owned")
        covered = (len(trace) == ranks and len([v for v in sample["layers"] if v["traced"] and
                    sum(v["input_counts"]) == sum(v["counts"]) == k]) == 1 and
                   all(all(item["modules"].get(name, {}).get("count") == windows for name in modules)
                       and item["modules"].get("paged", {}).get("count", 0) >= 2
                       for item in trace.values()))
        out["profile"]["matched_window_and_paged_counts"] = covered
        print("Matched profile dispatch counts", covered, windows)
        print("XPlane bytes", profile.get("xplane_bytes"), "matched votes", profile.get("matched_votes"))
        print("Profile", profile.get("status"), profile.get("llo"), profile.get("timeline_error"))
        for rank, summary in profile.get("ranks", {}).items():
            print("Device", rank, json.dumps(summary))
    peaks = [d["allocator"].get("peak_bytes_in_use") for d in out["devices"]]
    print("Portable ready median seconds", out["warm_full_layer_median_seconds"],
          "depths", out["warm_full_layer_sample_depths"], "allocator peaks", peaks)
    return out


def portable_series(request, final, destination):
    """Check each search independently. Only the projected fields reach the Hub."""
    from worker import continuation, planned_cases

    planned = planned_cases(request)
    last = final.get("case_index", 0) if final is not None else None
    if final is not None and (type(last) is not int or last < 0):
        raise ValueError("Invalid final TPU case index")
    accepted = []
    index = 0
    try:
        while True:
            receipt = final if index == last else fetch(f"case-{index}")
            if receipt is None:
                raise RuntimeError(f"Missing result of portable case {index}")
            if receipt.get("case_index", 0) != index:
                raise ValueError("Out-of-order TPU case")
            if index < len(planned):
                spec = planned[index]
                if receipt.get("case", spec) != spec:
                    raise ValueError("Different case in the pinned request")
            else:
                # The worker checked launch and revision on the queue
                # envelope. Check its concrete request and actual result.
                spec = continuation(receipt["case"])
            report = portable_result(receipt, destination, dict(request, case=spec))
            revision = receipt.get("case_source", SHA)
            if (not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision)
                    or (index < len(planned) and revision != SHA)):
                raise ValueError("Unexpected installed revision")
            report["source"] = revision
            report["case_index"] = index
            report["environment_reused"] = index > 0
            report["session_offset_seconds"] = receipt.get("session_offset_seconds", 0)
            report["elapsed_seconds"] = receipt["elapsed_seconds"]
            report["environment_seconds"] = receipt["prepare_seconds"]
            if index:
                report["cache_stats"] = select(receipt["search"].get("cache_stats") or {},
                                               "used_keys hit_keys missed_keys")
            accepted.append(report)
            if index == last:
                if len(accepted) < len(planned):
                    raise RuntimeError("The lease ended before all planned searches")
                if receipt.get("queue_end") == "rejected":
                    raise ValueError("Rejected continuation for this lease")
                break
            index += 1
    finally:
        if accepted:
            primary = accepted[0]
            if len(accepted) > 1:
                primary["followups"] = accepted[1:]
            complete = (last is not None and len(accepted) == last + 1
                        and len(accepted) >= len(planned) and final.get("queue_end") != "rejected")
            primary["session_complete"] = complete
            lease = final.get("lease", {}) if final else {}
            if lease:
                fields = ("action stop_available idle_seconds reason samples no_return "
                          "probability_by_wake expected_paid_seconds_saved expected_wall_seconds_saved "
                          "conditional_return_seconds break_even_idle_if_certain "
                          "evaluated_idle_seconds outcomes_by_wake "
                          "expected_paid_seconds_bounds expected_wall_seconds_bounds")
                primary["lease"] = dict(idle_seconds=lease["idle_seconds"],
                                        submission_to_worker_seconds=lease["queue"],
                                        reusable_setup_seconds=lease["setup"],
                                        decisions=[select(d, fields) for gap in lease["empty"]
                                                   for d in gap["decisions"]])
            if complete:
                primary["session_seconds"] = (accepted[-1]["session_offset_seconds"] +
                                              accepted[-1]["elapsed_seconds"])
            if final and final.get("queue_end") in ("empty", "unavailable", "rejected", "deadline"):
                primary["queue_end"] = final["queue_end"]
            write_metrics(primary, destination)
            print("Checked searches on one allocation", len(accepted), "complete", complete)
            if not complete:
                with open(os.environ["GITHUB_OUTPUT"], "a") as out:
                    print("partial=true", file=out)


def main():
    destination = WORK / "public"
    destination.mkdir()
    request = json.loads((BASE / "request.json").read_text())
    if request.get("workload") == "portable":
        final = json.loads(RESULT.read_text()) if RESULT.exists() else None
        return portable_series(request, final, destination)
    if not RESULT.exists():
        raise RuntimeError("No measurement received from Google")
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
    if sys.argv[1:] == ["archive"]:
        archive_control()
    else:
        main()
