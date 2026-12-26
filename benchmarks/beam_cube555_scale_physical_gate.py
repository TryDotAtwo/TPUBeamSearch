"""Measure consecutive full Cube555 layers on the public TPU search path."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from math import ceil, isfinite
import os
from pathlib import Path
import re
import signal
from statistics import median
import subprocess
import sys
from tempfile import mkdtemp
from threading import Thread
from time import perf_counter
from traceback import format_exc
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks.beam_candidate_xplane_summary import (
    summarize_candidate_xplane, summarize_paged_apply_xplane,
)
from benchmarks.beam_cube555_model_search_physical_gate import (
    _device_memory_stats,
    _prepare_cube555_scorer,
    _versions,
    compact_published_history_sample,
    compact_terminal_error_control_summary,
    load_competition_task,
    make_scrambled_task,
    paired_history_sha256,
    sha256_file,
)
from benchmarks.layernorm_quality import load_puzzle


_VERIFY_ROWS = 32_768
_LABEL_START_BITS = np.arange(150, dtype=np.uint16) * 5
_LABEL_BYTE_INDICES = _LABEL_START_BITS // 8
_LABEL_BYTE_SHIFTS = _LABEL_START_BITS % 8
_SCALE_REPORT = "beam_cube555_scale_physical_gate.json"
_CAPACITY_MODULE = "benchmarks.beam_cube555_scale_physical_gate"
_CAPACITY_RETENTION = 0.8
_CAPACITY_HALVINGS = 3
_CAPACITY_PROFILE = {
    "parents_per_slot": "--parents", "shard_count": "--shards",
    "rings_per_consume": "--rings", "final_chunk_width": "--final-chunk",
    "device_memory_budget_bytes": "--hbm-budget-bytes",
}


def _snapshot_paged_rank(storage, rank):
    from tpu_beam_search.beam_paged_publication import _rank_shard

    arena, locator, _ = storage
    capacity = locator.shape[1]
    packed = np.array(_rank_shard(arena, rank), copy=True)
    indices = np.array(_rank_shard(locator, rank), copy=True).reshape(capacity)
    return packed.view(np.uint8).reshape(capacity, 96), indices


def _snapshot_paged_frontier(published):
    """Keep an independent copy of packed rows and locators across donation."""
    return tuple(_snapshot_paged_rank(published.storage, rank) for rank in range(len(published.counts)))


def _logical_packed_rows(storage, counts):
    rows = []
    for rank, count in enumerate(counts):
        arena, locator = _snapshot_paged_rank(storage, rank)
        slots = locator[:count]
        if np.any((slots < 0) | (slots >= len(arena))):
            raise ValueError(f'published rank {rank} has an invalid live locator')
        rows.append(arena[slots])
    return tuple(rows)


def _history_bytes(published):
    published.history.wait_for_transfers()
    return tuple(tuple((bytes(parents), bytes(routes)) for parents, routes in layers)
                 for layers in published.history._layers)


def _latest_history_words(published):
    result = []
    for layers in _history_bytes(published):
        parents, routes = layers[-1]
        parents = np.frombuffer(parents, dtype=np.uint64)
        result.append(np.stack((parents.astype(np.uint32), (parents >> 32).astype(np.uint32),
                                np.frombuffer(routes, dtype=np.uint32))))
    return tuple(result)


def _fail_after_paged_apply(apply, witness):
    """Inject a common failure only after the actual donated writer succeeds."""
    import jax
    import jax.numpy as jnp
    from tpu_beam_search.beam_history import COMPACT_HISTORY_VALID, unpack_final_history_word

    def apply_then_fail(storage, plan, prepared, targets, old_counts, generators):
        if witness:
            raise ValueError('the depth-2 apply failure must be injected exactly once')
        new_storage, history, failed = jax.block_until_ready(
            apply(storage, plan, prepared, targets, old_counts, generators))
        ranks = storage.arena.shape[0]
        if not storage.arena.is_deleted() or new_storage.arena.is_deleted():
            raise ValueError('production apply did not consume the old arena and return a live replacement')
        if failed.shape != (ranks,) or failed.dtype != np.bool_ or np.any(jax.device_get(failed)):
            raise ValueError('production apply failed before the diagnostic failure was injected')
        counts = tuple(map(int, jax.device_get(targets[0, :ranks])))
        if not any(counts):
            raise ValueError('production apply did not write any live children')
        raw_history = np.asarray(jax.device_get(history))
        canonical = []
        for rank, count in enumerate(counts):
            if raw_history.shape[1] == 1:
                words = raw_history[rank, 0]
                written = (words & np.uint32(COMPACT_HISTORY_VALID)) != 0
                if np.any(words[count:]):
                    raise ValueError(f'nonzero compact history padding on rank {rank}')
                low, route = unpack_final_history_word(words[:count], world_size=ranks)
                canonical.append(np.stack((low, np.zeros_like(low), route)))
            else:
                written = raw_history[rank, 2] != np.uint32(0xffffffff)
                canonical.append(raw_history[rank, :, :count].copy())
            if not np.array_equal(written, np.arange(written.size) < count):
                raise ValueError(f'production apply did not write exactly its target history on rank {rank}')
        witness.update(counts=counts, packed=_logical_packed_rows(new_storage, counts),
                       history=tuple(canonical))
        return new_storage, history, jnp.ones_like(failed)

    return apply_then_fail


def _initial_scale_depth(session, start, history_directory=None):
    if history_directory is None:
        return session._initial_depth(start)
    from tpu_beam_search.beam_history import RankHistoryStore

    history = RankHistoryStore(world_size=session.calls.frontier_calls.world_size,
                               directory=history_directory)
    return session._initial_depth(start, history=history)


def _run_paged_rollback_gate(session, task, puzzle, report, target, *, history_directory=None):
    import jax
    import jax.numpy as jnp
    from tpu_beam_search.beam_depth_driver import (
        BeamSearchResult, extract_solved_records, replay_sharded_search_result,
    )

    def checkout(stage):
        report['stage'] = stage
        save_report(report, target)
        print(stage, flush=True)

    def check_pool():
        pool = session.pool.snapshot()
        if any(state != 'Free' for _, state in pool):
            raise ValueError('candidate pool retained an occupied slot')
        return pool

    def solved_bytes(round_state):
        return tuple(np.asarray(value).tobytes() for value in
                     jax.device_get((round_state.solved, round_state.solved_control)))

    checkout('rollback_first_publication')
    first = session.run_depth(_initial_scale_depth(session, task.initial_state, history_directory),
                              session._initialize_round_state(), capture_jobs=False)
    previous = first.published
    if first.status != 'published' or previous.depth != 1 or sum(previous.counts) != 30:
        raise ValueError('row 40 did not publish its 30 expected depth-1 children')
    old_packed = _logical_packed_rows(previous.storage, previous.counts)
    old_history = _history_bytes(previous)
    old_solved = solved_bytes(first.round_state)
    old_hits = extract_solved_records(first.round_state, max_solution_depth=1,
                                      move_count=len(puzzle.moves))
    report['depth1_counts'] = previous.counts
    report['depth1_pool_slots'] = check_pool()

    final = session.calls.final_depth_call
    witness = {}
    injected = session.calls._replace(final_depth_call=SimpleNamespace(
        prepare_paged=final.prepare_paged, stage_paged=final.stage_paged,
        apply_paged=_fail_after_paged_apply(final.apply_paged, witness)))
    checkout('rollback_real_apply_then_injected_failure')
    with patch.object(session, 'calls', injected):
        rejected = session.run_depth(previous, first.round_state, capture_jobs=False)
    recovered, retry_state = rejected.published, rejected.round_state
    if not witness or sum(witness['counts']) != 736 or rejected.status != 'error':
        raise ValueError('depth 2 did not write all 736 expected rows before the injected error')
    report['failed_apply_witness'] = {'donated_input_arena': True, 'writer_completed_with_no_error': True,
                                      'private_counts': witness['counts']}
    checkout('rollback_validate_recovered_depth')
    if (recovered.depth != 1 or recovered.counts != previous.counts
            or recovered.history is not previous.history or _history_bytes(recovered) != old_history
            or recovered.storage.arena.is_deleted()):
        raise ValueError('late apply failure did not retain the accepted depth-1 publication')
    for found, expected in zip(_logical_packed_rows(recovered.storage, recovered.counts),
                              old_packed, strict=True):
        np.testing.assert_array_equal(found, expected)
    if solved_bytes(retry_state) != old_solved:
        raise ValueError('late apply failure changed the accepted solved arena or controls')
    terminal = jax.device_get((retry_state.error[:, 0, 0], retry_state.stop[:, 0, 0]))
    if any(not np.all(flag == 1) for flag in terminal):
        raise ValueError('late apply did not return common terminal flags')
    report['rollback'] = {'accepted_packed_rows_exact': True, 'history_bytes_exact': True,
                          'solved_arena_and_controls_exact': True, 'prior_hit_count': len(old_hits.hits),
                          'returned_depth': recovered.depth, 'error': np.asarray(terminal[0]).tolist(),
                          'stop': np.asarray(terminal[1]).tolist(), 'pool_slots': check_pool()}

    checkout('rollback_retry_same_session')
    # Clear only this test's deliberate sticky terminal flags. Keep the
    # recovered publication, accepted solved state and monotonic slot pool.
    retry_state = retry_state._replace(error=jnp.zeros_like(retry_state.error),
                                       stop=jnp.zeros_like(retry_state.stop))
    retry = session.run_depth(recovered, retry_state, capture_jobs=False)
    current, state = retry.published, retry.round_state
    if retry.status != 'published' or current.depth != 2 or current.counts != witness['counts']:
        raise ValueError('same-session retry did not publish the discarded depth-2 selection')
    for found, expected in zip(_logical_packed_rows(current.storage, current.counts),
                               witness['packed'], strict=True):
        np.testing.assert_array_equal(found, expected)
    for found, expected in zip(_latest_history_words(current), witness['history'], strict=True):
        np.testing.assert_array_equal(found, expected)
    report['retry'] = {'published_depth': current.depth, 'counts': current.counts,
                       'discarded_frontier_and_history_bytes_exact': True, 'pool_slots': check_pool()}

    checkout('rollback_resume_and_replay')
    third = session.run_depth(current, state, capture_jobs=False)
    if third.status != 'published' or third.published.depth != 3 or sum(third.published.counts) != 1000:
        raise ValueError('resumed row 40 did not publish the expected saturated third depth')
    stopped = session.run_depth(third.published, third.round_state, capture_jobs=False)
    if stopped.status != 'stop' or stopped.published is not third.published:
        raise ValueError('row 40 did not stop on the fourth attempt without further publication')
    solved = extract_solved_records(stopped.round_state, max_solution_depth=4,
                                   move_count=len(puzzle.moves))
    result = BeamSearchResult(stopped.published, stopped.round_state, 'stop', 3, solved)
    replayed = replay_sharded_search_result(result, task.initial_state, puzzle.moves, puzzle.solved)
    if (not replayed or any(solved.overflow_by_rank)
            or any(len(item.path.moves) != 4 or not item.replay.reached_goal for item in replayed)):
        raise ValueError('same-session row 40 retry did not reach the exact labelled goal in four moves')
    if tuple(layers[:1] for layers in _history_bytes(stopped.published)) != old_history:
        raise ValueError('continuing the search changed the initially accepted history')
    report.update(status='passed', search_status='stop', stage='complete',
                  pool_slots=check_pool(), next_epoch=session.pool.next_epoch,
                  replayed_paths=[[puzzle.move_names[move] for move in item.path.moves]
                                  for item in replayed])
    report_history_storage(report, stopped.published.history)


def _decode_check_rows(packed, codec):
    """Decode with an independent byte-window formula, on bounded host rows."""
    low = packed[:, _LABEL_BYTE_INDICES].astype(np.uint16)
    high = packed[:, _LABEL_BYTE_INDICES + 1].astype(np.uint16)
    ordinals = ((low | (high << 8)) >> _LABEL_BYTE_SHIFTS) & 31
    return codec.label_by_orbit_ordinal[codec.orbit_base_by_position + ordinals]


def _check_full_paged_layer(before, before_counts, published, generators, verification):
    """Compare every published labelled child with its recorded parent and move."""
    started = perf_counter()
    verification['output_snapshot_seconds'] = 0.0
    capacities = np.asarray(before_counts, np.uint64)
    generators = np.asarray(generators, dtype=np.intp)
    codec = published.codec

    def reject(rank, offset, bad, reason):
        lane = int(np.flatnonzero(bad)[0])
        verification['first_mismatch'] = {
            'rank': rank, 'target_index': offset + lane, 'reason': reason,
        }
        return lane

    try:
        for rank, count in enumerate(published.counts):
            transfer_started = perf_counter()
            packed, slots = _snapshot_paged_rank(published.storage, rank)
            verification['output_snapshot_seconds'] += perf_counter() - transfer_started
            stored = published.history._layers[rank][-1]
            parent_words, routes = stored
            parent_words = np.frombuffer(parent_words, dtype=np.uint64)
            routes = np.frombuffer(routes, dtype=np.uint32)
            if parent_words.size != count or routes.size != count:
                raise ValueError('published history count differs from the checked frontier')
            for first in range(0, count, _VERIFY_ROWS):
                stop = min(first + _VERIFY_ROWS, count)
                parents = parent_words[first:stop]
                words = routes[first:stop]
                sources, owners, moves = words >> 16, (words >> 8) & 255, words & 255
                bad = ((sources >= len(before)) | (owners >= len(before))
                       | (moves >= len(generators)))
                bad |= parents >= capacities[np.minimum(sources, len(before) - 1)]
                if np.any(bad):
                    reject(rank, first, bad, 'history_route_or_parent')
                    raise ValueError('invalid history in exhaustive frontier verification')

                logical_parents = np.empty((stop - first, 150), dtype=np.uint8)
                for source, (old_packed, old_slots) in enumerate(before):
                    lanes = sources == source
                    parent_slots = old_slots[parents[lanes].astype(np.intp)]
                    invalid = (parent_slots < 0) | (parent_slots >= len(old_packed))
                    if np.any(invalid):
                        bad[lanes] = invalid
                        reject(rank, first, bad, 'parent_locator')
                        raise ValueError('invalid old locator in exhaustive frontier verification')
                    logical_parents[lanes] = _decode_check_rows(old_packed[parent_slots], codec)
                expected = np.take_along_axis(logical_parents, generators[moves], axis=1)

                target_slots = slots[first:stop]
                bad = (target_slots < 0) | (target_slots >= len(packed))
                if np.any(bad):
                    reject(rank, first, bad, 'destination_locator')
                    raise ValueError('invalid published locator in exhaustive frontier verification')
                packed_children = packed[target_slots]
                actual = _decode_check_rows(packed_children, codec)
                unequal = actual != expected
                tail = ((packed_children[:, 93] & 0xc0) != 0) | np.any(packed_children[:, 94:] != 0, axis=1)
                bad = np.any(unequal, axis=1) | tail
                if np.any(bad):
                    lane = reject(rank, first, bad, 'decoded_bytes')
                    verification['verified_rows'] += lane
                    mismatch = verification['first_mismatch']
                    mismatch.update(source_rank=int(sources[lane]), parent_index=int(parents[lane]),
                                    move_id=int(moves[lane]))
                    if np.any(unequal[lane]):
                        byte = int(np.flatnonzero(unequal[lane])[0])
                        mismatch.update(byte=byte, expected=int(expected[lane, byte]), actual=int(actual[lane, byte]))
                    else:
                        mismatch['reason'] = 'nonzero_packed_tail'
                    raise ValueError('packed frontier differs from the exact labelled child')
                verification['verified_rows'] += stop - first
            del packed, slots
        verification['status'] = 'exact'
    except Exception:
        verification['status'] = 'failed'
        raise
    finally:
        verification['compare_seconds'] = perf_counter() - started - verification['output_snapshot_seconds']


def _sample_published(published, *, initial_state, puzzle, target=None):
    if not hasattr(published, 'storage'):
        return compact_published_history_sample(
            published, initial_state=initial_state, puzzle=puzzle, target=target)

    class RankProbe:
        ndim = 2
        dtype = np.dtype(np.uint8)

        def __init__(self, rank, count):
            self.rank = rank
            self.shape = (count, 160)

        def __getitem__(self, indices):
            row, extent = indices
            return published.read_rank(self.rank, row)[extent]

    result = SimpleNamespace(depth=published.depth, counts=published.counts, history=published.history,
                             frontiers=tuple(RankProbe(rank, count) for rank, count in enumerate(published.counts)))
    return compact_published_history_sample(
        result, initial_state=initial_state, puzzle=puzzle, target=target)


def _capture_paired_frontier(published, directory):
    """Export exact logical parents on the VM before the ordinary layer timer."""
    counts = tuple(published.counts)
    if not counts or len(set(counts)) != 1 or not counts[0]:
        raise ValueError("paired participant inputs require equally full rank counts")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"input-depth-{published.depth + 1:02d}.u8"
    if target.exists():
        raise FileExistsError(target)
    pending = target.with_suffix(".pending")
    storage_digest, logical_digest = hashlib.sha256(), hashlib.sha256()
    started = perf_counter()
    try:
        with pending.open("xb") as stream:
            for rank, count in enumerate(counts):
                for start in range(0, count, 16_384):
                    end = min(start + 16_384, count)
                    if hasattr(published, 'storage'):
                        rows = np.asarray(published.read_rank(rank, np.arange(start, end)), np.uint8)
                    else:
                        rows = np.asarray(published.frontiers[rank][start:end], np.uint8)
                    if rows.shape != (end - start, 160) or np.any(rows[:, 150:]):
                        raise ValueError("paired input must be labelled150 bytes and ten zero padding bytes")
                    payload = rows.tobytes(order="C")
                    stream.write(payload)
                    storage_digest.update(payload)
                    logical_digest.update(rows[:, :150].tobytes(order="C"))
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)
    return {
        "path": str(target), "input_depth": published.depth,
        "attempted_depth": published.depth + 1, "counts": list(counts),
        "shape": [len(counts), counts[0], 160], "bytes": target.stat().st_size,
        "frontier_sha256": storage_digest.hexdigest(),
        "logical_frontier_sha256": logical_digest.hexdigest(),
        "capture_seconds": perf_counter() - started,
        "timing_scope": "VM-only snapshot before layer timer; excluded from ready-layer seconds",
    }


def _paired_reference_layers(path):
    """Reuse the accepted scale report, without downloading the full snapshots."""
    if path is None:
        return None
    reference = json.loads(path.read_text(encoding="utf-8"))
    if reference.get("status") != "passed":
        raise ValueError("paired reference must be a successful scale run")
    return {layer["attempted_depth"]: layer for layer in reference["layers"]
            if "history_sha256" in layer or (layer.get("full") and "paired_input" in layer)}


def _check_paired_input(reference, captured):
    depth = captured["attempted_depth"]
    if depth not in reference:
        raise ValueError(f"no paired reference for depth {depth}")
    layer = reference[depth]
    expected = layer["paired_input"]
    for key in ("input_depth", "counts", "shape", "logical_frontier_sha256", "frontier_sha256"):
        if captured[key] != expected[key]:
            raise ValueError(f"paired input mismatch before depth {depth} in {key}")
    return layer


def _paired_history_samples(published, *, initial_state, puzzle):
    """Replay bounded output rows selected from actual cross-rank backpointers."""
    targets = []
    for rank, count in enumerate(published.counts):
        for start in range(0, count, 4096):
            indices = np.arange(start, min(start + 4096, count), dtype=np.int64)
            _, routes = published.history.read_many(rank, published.depth - 1, indices)
            different = np.flatnonzero((routes >> 16) != rank)
            if different.size:
                targets.append((rank, int(indices[different[0]])))
                break
        if len(targets) == 2:
            break
    return {
        "scope": "at most two outputs with source rank different from destination; checks outside layer timer",
        "cross_rank_targets_found": len(targets),
        "samples": [_sample_published(published, initial_state=initial_state, puzzle=puzzle, target=target)
                    for target in targets],
    }


def save_report(report, target):
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(target)


def _export_scale_artifacts(args, target):
    """Export existing results/cache after numerical timing; never run TPU work."""
    started = perf_counter()
    run_dir = args.output.resolve()
    result = {
        "status": "failed", "run_directory": str(run_dir),
        "timeout_seconds": args.artifact_export_timeout_seconds,
        "scope": "terminal reports, native profiles and trusted persistent JAX entries; excludes history, frontier and weights",
        "cache_scope": "experimental snapshot; fresh-process hits and portability are unverified",
    }
    try:
        directory = Path(mkdtemp(prefix="artifact-export-", dir=run_dir))
        archive = directory / "scale-artifacts.tar"
        destination = args.artifact_gcs_prefix.rstrip("/") + "/" + directory.name + "/"
        result.update(archive=str(archive), uri=destination + archive.name,
                      log=str(directory / "export.log"))
        outputs = {target.resolve(), *run_dir.rglob(_SCALE_REPORT),
                   *run_dir.glob("candidate_xplane_details.json")}
        native = list(run_dir.rglob("*.xplane.pb"))
        outputs.update(native)
        outputs.update(path.with_suffix(".summary.json") for path in native)
        outputs = sorted(path for path in outputs if path.is_file() and not path.is_symlink()
                         and path.resolve().is_relative_to(run_dir))
        cache_setting = os.environ.get("JAX_COMPILATION_CACHE_DIR")
        cache_dir = Path(cache_setting).expanduser().resolve() if cache_setting else None
        cache_files = sorted(path for path in cache_dir.glob("*-cache")
                             if path.is_file() and not path.is_symlink()
                             and re.fullmatch(r"[A-Za-z0-9_.$-]+-[0-9a-f]{64}-cache", path.name)) if cache_dir else []
        result.update(output_files=len(outputs), native_profile_files=sum(path in outputs for path in native),
                      cache_directory=str(cache_dir) if cache_dir else None, cache_files=len(cache_files),
                      cache_bytes=sum(path.stat().st_size for path in cache_files))
        output_list = directory / "outputs.list"
        output_list.write_bytes(b"".join(path.relative_to(run_dir).as_posix().encode() + b"\0"
                                         for path in outputs))
        commands = [["tar", "-cf", str(archive), "-C", str(run_dir), "--null", "-T", str(output_list)]]
        if cache_files:
            cache_list = directory / "cache.list"
            cache_list.write_bytes(b"".join(path.relative_to(cache_dir.parent).as_posix().encode() + b"\0"
                                            for path in cache_files))
            commands.append(["tar", "-rf", str(archive), "-C", str(cache_dir.parent),
                             "--null", "-T", str(cache_list)])
        commands.append(["gcloud", "--quiet", "storage", "cp", str(archive), destination])
        with (directory / "export.log").open("w", encoding="utf-8") as log:
            for command in commands:
                remaining = args.artifact_export_timeout_seconds - (perf_counter() - started)
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, args.artifact_export_timeout_seconds)
                subprocess.run(command, check=True, timeout=remaining, stdout=log, stderr=subprocess.STDOUT)
        result.update(status="uploaded", archive_bytes=archive.stat().st_size)
    except Exception as exc:
        result.update(status="timeout" if isinstance(exc, subprocess.TimeoutExpired) else "failed",
                      failure_kind=type(exc).__name__, error_message=str(exc))
    result["seconds"] = perf_counter() - started
    return result


def _ordinary_published_layer(sample, beam):
    return (sample["status"] == "published"
            and 0 < sample["input_count"] <= beam
            and 0 < sample["published_count"] <= beam
            and sample["attempted_depth"] == sample["published_depth"]
            and sample["published_depth"] > 0
            and sample["history_ready"] is True
            and "candidate_xplane_profile" not in sample and "paged_phase_profile" not in sample
            and isfinite(sample["seconds"]) and sample["seconds"] > 0)


def _warm_full_layer(sample, beam):
    return (_ordinary_published_layer(sample, beam) and sample["full"]
            and sample["input_count"] == sample["published_count"] == beam
            and not sample["backend_compile_seconds"])


def _verify_capacity_probe(child, requested_width, warm_layers):
    plan = child["capacity_plan"]["geometry"]
    geometry = child["geometry"]
    width = plan["beam_width"]
    if width != geometry["beam_width"] or (requested_width != "max" and width != requested_width):
        raise ValueError("a capacity probe prepared a different beam width")
    if any(geometry[key] != plan[key] for key in _CAPACITY_PROFILE):
        raise ValueError("a capacity probe prepared a different tuning profile")
    if (child["search_status"] != "passed" or "terminal_controls" in child
            or any(child["solved_overflow_by_rank"])
            or not child["pool_slots"] or len(child["pool_slots"]) != geometry["candidate_pool_slots"]
            or any(slot != "Free" for _, slot in child["pool_slots"])):
        raise ValueError("a capacity probe failed its terminal validation")
    samples = [layer for layer in child["layers"] if _warm_full_layer(layer, width)]
    replay = child["sampled_frontier_replay"]
    if (len(samples) < warm_layers or replay["status"] != "exact"
            or replay["replay_matches_frontier_state"] is not True
            or replay["published_depth"] != samples[-1]["published_depth"]):
        raise ValueError("a capacity probe needs exact replay from a qualifying warm full layer")
    return median(layer["seconds"] for layer in samples)


def _run_capacity_subprocess(command, timeout):
    if timeout <= 0:
        raise subprocess.TimeoutExpired(command, timeout)
    with subprocess.Popen(command, start_new_session=os.name != "nt") as process:
        try:
            return process.wait(timeout=timeout)
        finally:
            if process.poll() is None:
                try:
                    if os.name == "nt":
                        process.terminate()
                    else:
                        os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=3)
                except ProcessLookupError:
                    pass
                except subprocess.TimeoutExpired:
                    if os.name == "nt":
                        process.kill()
                    else:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass


def _run_working_capacity(args, argv, report, target, started):
    """Measure bounded adjacent halvings on this VM, one backend process at a time."""
    directory = Path(mkdtemp(prefix="capacity-probes-", dir=args.output)).resolve()
    report.update(stage="capacity_probes", named_beam_width=None, verified_working_beam_width=None,
                  retention_required=_CAPACITY_RETENTION, probes=[], comparisons=[])
    requested_width = "max"
    fixed_options = []
    comparison_scope = None
    previous = None
    for ordinal in range(_CAPACITY_HALVINGS + 1):
        remaining = args.deadline_seconds - (perf_counter() - started)
        if remaining <= 0:
            report["status"] = "deadline_exceeded"
            return
        output = directory / str(ordinal)
        child_target = output / _SCALE_REPORT
        probe = {"requested_beam_width": requested_width, "report": str(child_target), "status": "running"}
        report["probes"].append(probe)
        save_report(report, target)
        command = [sys.executable, "-m", _CAPACITY_MODULE, *argv, *fixed_options,
                   "--beam", str(requested_width), "--output", str(output),
                   "--deadline-seconds", str(ceil(remaining)), "--_capacity-probe"]
        try:
            code = _run_capacity_subprocess(command, args.deadline_seconds - (perf_counter() - started))
        except subprocess.TimeoutExpired:
            probe["status"] = report["status"] = "deadline_exceeded"
            return
        except KeyboardInterrupt:
            probe["status"] = "interrupted"
            raise
        if not child_target.is_file():
            probe.update(status="missing_probe_report", exit_code=code)
            report["status"] = "capacity_probe_failed"
            return
        child = json.loads(child_target.read_text(encoding="utf-8"))
        probe.update(status=child["status"], exit_code=code)
        plan = (child.get("capacity_plan") or {}).get("geometry")
        if plan is not None:
            probe["beam_width"] = plan["beam_width"]
            if ordinal == 0:
                report.update(named_beam_width=plan["beam_width"], named_geometry=plan)
        if child["status"] == "deadline_exceeded":
            report["status"] = "deadline_exceeded"
            return
        if child["status"] in {"saturation_not_reached", "lost_saturation", "exhausted",
                               "warm_full_layers_not_reached"}:
            report["status"] = child["status"]
            return
        oom = (code == 1 and child["status"] == "failed" and child.get("failure_kind") == "device_hbm_oom")
        if not oom and (code != 0 or child["status"] != "passed"):
            report.update(status="capacity_probe_failed", probe_failure_kind=child.get("failure_kind"))
            return
        if plan is None:
            raise ValueError("a capacity probe exited without a resolved memory plan")
        width = plan["beam_width"]
        profile = {key: plan[key] for key in _CAPACITY_PROFILE}
        scope = {"profile": profile, **{
            key: child[key] for key in ("capacity_source", "input", "model_contract",
                                        "mesh", "devices", "runtime_versions")
        }}
        if comparison_scope is None:
            comparison_scope = scope
            report["comparison_scope"] = scope
            fixed_options = [part for key, option in _CAPACITY_PROFILE.items()
                             for part in (option, str(profile[key]))]
        elif scope != comparison_scope or width != requested_width:
            report["status"] = "capacity_probe_scope_changed"
            return
        if oom:
            probe["status"] = "device_hbm_oom"
            previous = None
        else:
            try:
                seconds = _verify_capacity_probe(child, requested_width, args.full_layers)
            except (KeyError, ValueError):
                probe["status"] = "failed_validation"
                raise
            probe["warm_full_layer_median_seconds"] = seconds
            if previous is not None:
                bigger_width, bigger_seconds = previous
                retention = (bigger_width / bigger_seconds) / (width / seconds)
                report["comparisons"].append({"larger_beam_width": bigger_width, "smaller_beam_width": width,
                                              "throughput_retention": retention})
                if retention >= _CAPACITY_RETENTION:
                    report.update(status="passed", stage="complete", verified_working_beam_width=bigger_width)
                    return
            previous = width, seconds
        requested_width = width // 2
        if requested_width == 0:
            break
    report["status"] = "no_working_beam_verified"


def report_memory(report, devices, name):
    rows = _device_memory_stats(devices)
    report[name] = rows
    previous = report.get("allocator_peak_bytes_by_rank", [None] * len(rows))
    peaks = []
    for row, previous_peak in zip(rows, previous, strict=True):
        reported_peak = (row.get("stats") or {}).get("peak_bytes_in_use")
        known_peaks = [peak for peak in (previous_peak, reported_peak) if isinstance(peak, int)]
        peaks.append(max(known_peaks, default=None))
    report["allocator_peak_bytes_by_rank"] = peaks
    report["allocator_peak_bytes_max_rank"] = (
        max(peaks) if peaks and all(isinstance(peak, int) for peak in peaks) else None)


def report_history_storage(report, history):
    """Count accepted files after the caller's history wait, outside its timer."""
    directory = history.directory
    files = [] if directory is None else [path for path in directory.rglob("*") if path.is_file()]
    report["history_storage"] = {
        "scope": "host_ram" if directory is None else "file_backed",
        "directory": None if directory is None else str(directory),
        "retained_on_disk_bytes": sum(path.stat().st_size for path in files),
        "retained_on_disk_files": len(files),
        "on_disk_byte_scope": "logical file lengths in the accepted search directory, including wide sidecars",
    }


def report_timing(report, full_layers, projection_depth):
    layers = report["layers"]
    beam = report["geometry"]["beam_width"]
    report["first_depth_seconds_including_compilation"] = layers[0]["seconds"] if layers else None
    report["observed_layer_backend_compile_seconds"] = sum(
        sum(sample["backend_compile_seconds"]) for sample in layers)
    ordinary = []
    prefix = []
    last_attempt = 0
    prefix_open = True
    for sample in layers:
        retry = sample["attempted_depth"] <= last_attempt
        last_attempt = max(last_attempt, sample["attempted_depth"])
        accepted = not retry and _ordinary_published_layer(sample, beam)
        if accepted:
            ordinary.append(sample)
        if (prefix_open and accepted and sample["published_depth"] == len(prefix) + 1
                and (not prefix or sample["input_count"] == prefix[-1]["published_count"])):
            prefix.append(sample)
        else:
            prefix_open = False
    # Revalidate the caller's full-layer summary against the ordinary samples.
    full_layers = [sample for sample in ordinary if sample["full"]
                   and sample["input_count"] == sample["published_count"] == beam]
    report["full_layers_seconds"] = sum(sample["seconds"] for sample in full_layers)
    warm_samples = [sample for sample in ordinary if _warm_full_layer(sample, beam)]
    warm = [sample["seconds"] for sample in warm_samples]
    warm_seconds = median(warm) if warm else None
    report["warm_full_layers"] = len(warm)
    report["warm_full_layer_median_seconds"] = warm_seconds
    report["warm_full_layer_sample_depths"] = [sample["published_depth"] for sample in warm_samples]
    report["ordinary_measured_prefix_depth"] = len(prefix)
    first_full = next((i for i, sample in enumerate(prefix)
                       if sample["full"] and sample["input_count"] == sample["published_count"] == beam), None)
    retention_bytes = report["geometry"].get(
        "history_retained_bytes_per_state", report["geometry"]["history_bytes_per_state"])
    storage_scope = report["geometry"].get("history_storage_scope", "host_ram")

    def project(depth):
        measured = prefix[:depth]
        missing = depth - len(measured)
        available = not missing or warm_seconds is not None
        measured_seconds = sum(sample["seconds"] for sample in measured)
        tuning = report.get("gather_tuning")
        tuning_seconds = (tuning["seconds"] if tuning and depth >= tuning["before_depth"] else 0)
        history_bytes = ((sum(sample["published_count"] for sample in measured) + missing * beam)
                         * retention_bytes) if available else None
        return {
            "status": ("measured" if not missing else "projected" if available
                       else "insufficient_warm_full_layers"),
            "total_search_depth": depth,
            "ramp_layers": first_full,
            "saturated_layers": max(0, depth - first_full) if first_full is not None else None,
            "measured_ordinary_depths": len(measured),
            "measured_ordinary_seconds": measured_seconds,
            "extrapolated_full_layers": missing,
            "wall_seconds": (report["setup_seconds"] + tuning_seconds + measured_seconds
                             + missing * (warm_seconds or 0)) if available else None,
            "history_storage_scope": storage_scope,
            "retained_history_bytes_per_state": retention_bytes,
            "retained_history_payload_bytes": history_bytes,
            "retained_host_history_payload_bytes": history_bytes if storage_scope == "host_ram" else 0,
            "retained_file_history_payload_bytes": history_bytes if storage_scope == "file_backed" else 0,
        }

    report["projection"] = project(projection_depth)
    report["projected_seconds_for_100_full_layers"] = (
        project(first_full + 100)["wall_seconds"] if first_full is not None and warm else None)


def _request_profile(tables, final_chunk):
    profile = {}
    for channel, table in tables.items():
        counts = np.asarray(table, dtype=np.uint64)[:, 1, :len(table)]
        remote = counts.copy()
        np.fill_diagonal(remote, 0)
        profile[channel] = {
            "counts_by_owner_and_birth": counts.tolist(),
            "epochs": (int(counts.max()) + final_chunk - 1) // final_chunk,
            "logical_remote_payload_bytes": 16 * int(remote.sum()),
            "tile_rounded_remote_payload_bytes": 16 * 128 * int(((remote + 127) // 128).sum()),
        }
    return profile


class _ProfiledFinalDepthCall:
    def __init__(self, original):
        self._original = original

    def __getattr__(self, name):
        return getattr(self._original, name)

    def __call__(self, *args, **kwargs):
        return self._original(*args, **kwargs)


def _profile_paged_depth(session, current, state, profile, request_tables, *,
                         final_trace=None, compile_events=()):
    from tpu_beam_search import beam_depth_driver, beam_paged_publication

    candidate_call = beam_depth_driver.run_sharded_frontier_depth
    reset_call = beam_depth_driver.reset_candidate_round_depth
    final_call = session.calls.final_depth_call
    boundaries = []
    devices = tuple(session.calls.frontier_calls.mesh.devices.flat)
    allocator_by_rank = profile.setdefault("allocator_by_rank", {})
    seconds = profile["seconds"]
    profile["phase_scope"] = {
        "driver_entry": "session entry, published counts and terminal flag checks",
        "reset_round": "per-depth buffers and controls until candidate entry, dispatch only",
        "candidate_exit": "candidate memory sample, solved controls, stop and checks until final entry",
        "final_freeze_and_retire_banks": "freeze dispatch, existing readiness wait, and bank retirement",
        "final_compaction_and_routing_dispatch": "compaction and its existing wait, then route dispatch",
        "final_selection_and_routing": "legacy dispatch, including any existing bank-release wait",
        "final_birth_plan": "stage dispatch and completion checks, including routed-input dependencies",
        "final_materialize_and_ready": "apply dispatch and existing output readiness and error checks",
        "final_publish_history": "publication checks and any synchronous file-backed transfer, packing and writes",
        "history_wait": "residual history readiness wait after publication",
    }
    trace_active = False
    trace_compile_index = None
    profiler = None
    if final_trace is not None:
        final_trace.update(requested=True, entered=False, complete=False,
                           ready_boundary_reached=False, device_coverage_verified=False,
                           inserted_waits=False, status="requested")
        final_trace["scope"] = ("native XPlane from apply entry to publication entry after the driver's "
                                "existing readiness and error checks; complete describes this host "
                                "interval and artifact export, not verified per-rank device coverage")
        profile["phase_scope"].update(
            final_xplane_start="profiler initialization before apply dispatch",
            final_xplane_export="profiler stop and native artifact export after the existing wait")

    def start_final_trace():
        nonlocal trace_active, trace_compile_index, profiler
        import jax

        directory = Path(final_trace["directory"])
        directory.mkdir(parents=True, exist_ok=False)
        profiler = jax.profiler
        options = profiler.ProfileOptions()
        options.python_tracer_level = 0
        trace_compile_index = len(compile_events)
        profiler.start_trace(str(directory), profiler_options=options)
        trace_active = True
        final_trace.update(entered=True, status="capturing")

    def stop_final_trace(*, ready):
        nonlocal trace_active
        if not trace_active:
            return
        trace_active = False
        final_trace["ready_boundary_reached"] = ready
        sampled_compiles = list(compile_events[trace_compile_index:])
        final_trace["sampled_backend_compile_seconds"] = sampled_compiles
        final_trace["timing_class"] = "cold" if sampled_compiles else "no_backend_compilation_observed"
        try:
            profiler.stop_trace()
        except Exception as exc:
            final_trace.update(status="stop_failed", error_message=str(exc))
            raise
        traces = sorted(path for path in Path(final_trace["directory"]).rglob("*.xplane.pb")
                        if path.stat().st_size)
        final_trace["native_xplanes"] = [str(path) for path in traces]
        final_trace["complete"] = bool(ready and traces)
        final_trace["status"] = ("native_xplane_missing" if not traces else
                                 "host_interval_complete" if ready else "interrupted")

    def sample_memory(phase):
        # Snapshot allocator scalars at the same host boundaries, without
        # synchronizing execution or resetting the allocator's lifetime peak.
        for rank, device in enumerate(devices):
            stats = device.memory_stats() or {}
            snapshot = {name: int(stats[name]) for name in (
                "bytes_in_use", "peak_bytes_in_use", "bytes_reservable_limit") if name in stats}
            allocator_by_rank.setdefault(str(rank), {})[phase] = snapshot
            if rank == 0:
                profile["allocator_rank0"][phase] = snapshot

    def reset_round(*args, **kwargs):
        boundaries.append(("reset_round", perf_counter()))
        return reset_call(*args, **kwargs)

    def run_candidates(*args, **kwargs):
        profile["last_entered"] = "candidate_s1_s5"
        boundaries.append(("candidate_s1_s5", perf_counter()))
        try:
            result = candidate_call(*args, **kwargs)
        finally:
            boundaries.append(("candidate_exit", perf_counter()))
        sample_memory("candidate_drained")
        return result

    def mark_entry(phase, call, *, stop_at_return=False):
        def timed(*args, **kwargs):
            profile["last_entered"] = phase
            if final_trace is not None and phase == "final_materialize_and_ready":
                boundaries.append(("final_xplane_start", perf_counter()))
                start_final_trace()
            elif final_trace is not None and phase == "final_publish_history":
                boundaries.append(("final_xplane_export", perf_counter()))
                stop_final_trace(ready=True)
            boundaries.append((phase, perf_counter()))
            sample_memory(phase)
            if phase == "final_birth_plan":
                prepared = args[1]
                request_tables["full"] = prepared[1]
                request_tables["apply"] = prepared[5] if len(prepared) == 6 else prepared[1]
            try:
                return call(*args, **kwargs)
            finally:
                if stop_at_return:
                    boundaries.append(("driver_tail", perf_counter()))
        return timed

    # Keep the split-selection predicate and every unwrapped callable visible
    # to the driver. Timings follow its existing readiness checks.
    profiled_final = _ProfiledFinalDepthCall(final_call)
    for method, phase in (
        ("freeze_paged_resident", "final_freeze_and_retire_banks"),
        ("prepare_frozen_paged", "final_compaction_and_routing_dispatch"),
        ("prepare_paged", "final_selection_and_routing"),
        ("stage_paged", "final_birth_plan"),
        ("apply_paged", "final_materialize_and_ready"),
    ):
        call = getattr(final_call, method, None)
        if call is not None:
            setattr(profiled_final, method, mark_entry(phase, call))
    profiled_calls = session.calls._replace(final_depth_call=profiled_final)
    publish = mark_entry("final_publish_history", beam_paged_publication.publish_paged_depth,
                         stop_at_return=True)
    try:
        with (patch.object(beam_depth_driver, "reset_candidate_round_depth", reset_round),
              patch.object(beam_depth_driver, "run_sharded_frontier_depth", run_candidates),
              patch.object(beam_paged_publication, "publish_paged_depth", publish),
              patch.object(session, "calls", profiled_calls)):
            boundaries.append(("driver_entry", perf_counter()))
            return session.run_depth(current, state, capture_jobs=False)
    finally:
        failed = sys.exc_info()[0] is not None
        try:
            if trace_active:
                boundaries.append(("final_xplane_export", perf_counter()))
                stop_final_trace(ready=False)
        except Exception:
            if not failed:
                raise
        finally:
            boundaries.append(("driver_exit", perf_counter()))
            for (phase, phase_start), (_, phase_end) in zip(boundaries, boundaries[1:]):
                seconds[phase] = phase_end - phase_start


def _candidate_trace_plan(session, current, args):
    calls = session.calls.frontier_calls
    block = calls.consumer_block
    if block is None or calls.producer is not block.producer or calls.consumer is not block.consumer:
        raise ValueError('candidate XPlane sampling requires the ordinary blocked scheduler')
    parents = calls.parents_per_slot * calls.slot_count
    ring_count = (max(current.counts) + parents - 1) // parents
    total = (ring_count + block.width - 1) // block.width
    length = args.candidate_trace_windows
    starts = sorted(args.candidate_trace_start_window or [max(0, (total - length) // 2)])
    captures = []
    for first in starts:
        if first + length > total:
            raise ValueError(f'candidate XPlane window range [{first}, {first + length}) exceeds {total} windows')
        lead = max(0, first - 1)
        if captures and lead < captures[-1]['requested_window_range'][1]:
            raise ValueError('candidate XPlane captures must also leave room for their preceding window')
        directory = args.output / 'candidate-xplane' / f'depth-{current.depth + 1:02d}' / f'window-{first:05d}'
        captures.append({
            'directory': str(directory), 'status': 'pending', 'rings_per_window': block.width,
            'requested_window_range': [first, first + length], 'trace_start_window': lead, 'windows': [],
        })
    return {
        'captures': captures, 'total_windows': total, 'rings_per_window': block.width,
        'expected_device_ranks': len(current.counts),
        'inserted_waits': False, 'exclude_from_untraced_projection': True,
        'scope': 'native XPlane across the existing consumer completion boundary; one leading window '
                 'captures prefetched S1/S2, and the final lookahead producer may be partial',
    }


class _CandidateWindowTrace:
    def __init__(self, profiler, profile, compile_events, *, total_windows, expected_device_ranks):
        self.profiler = profiler
        self.profile = profile
        self.compile_events = compile_events
        self.first, self.stop = profile['requested_window_range']
        self.width = profile['rings_per_window']
        self.directory = Path(profile['directory'])
        self.compile_index = None
        self.row = None
        self.annotation = None
        self.total_windows = total_windows
        self.expected_device_ranks = expected_device_ranks
        self.summary_task = None
        self.summaries = []

    def begin(self, first_ring, count, epoch):
        ordinal = first_ring // self.width
        if ordinal == self.profile['trace_start_window']:
            self.directory.mkdir(parents=True, exist_ok=False)
            options = self.profiler.ProfileOptions()
            options.python_tracer_level = 0
            self.profiler.start_trace(str(self.directory), profiler_options=options)
            self.compile_index = len(self.compile_events)
            self.profile['status'] = 'started'
        if self.compile_index is not None and ordinal < self.stop:
            sampled = ordinal >= self.first
            self.row = {'ordinal': ordinal, 'first_ring': first_ring, 'logical_ring_count': count,
                        'pool_epoch': epoch, 'sampled': sampled}
            self.profile['windows'].append(self.row)
            name = 'candidate_trace_window' if sampled else 'candidate_trace_lookahead_lead'
            self.annotation = self.profiler.TraceAnnotation(name, window=ordinal, first_ring=first_ring,
                                                             rings=count, pool_epoch=epoch)
            self.annotation.__enter__()

    def finish(self, completed, stopped):
        if self.row is None:
            return
        self.row.update(completed_rings=completed, stopped=stopped)
        self.annotation.__exit__(None, None, None)
        self.annotation = None
        if self.row['ordinal'] == self.stop - 1:
            self.close()
        self.row = None

    def close(self):
        if self.compile_index is None:
            return
        if self.annotation is not None:
            self.annotation.__exit__(None, None, None)
            self.annotation = None
        self.profile['sampled_backend_compile_seconds'] = self.compile_events[self.compile_index:]
        self.compile_index = None
        self.profiler.stop_trace()
        traces = sorted(p for p in self.directory.rglob('*.xplane.pb') if p.stat().st_size)
        self.profile['native_xplanes'] = [str(p) for p in traces]
        measured = [row for row in self.profile['windows'] if row['sampled']]
        if not traces:
            self.profile['status'] = 'native_xplane_missing'
        elif (len(measured) != self.stop - self.first
              or any(row.get('completed_rings') != row['logical_ring_count'] for row in measured)):
            self.profile['status'] = 'partial'
        else:
            self.profile['status'] = 'host_windows_complete'
        if traces:
            self.summary_task = Thread(target=self._summarize, args=(traces,), name='candidate-xplane-summary')
            self.summary_task.start()

    def _summarize(self, traces):
        windows = [(row['first_ring'], row['logical_ring_count']) for row in self.profile['windows']
                   if row['sampled'] and 'first_ring' in row]
        for path in traces:
            output = path.with_suffix('.summary.json')
            try:
                summary = summarize_candidate_xplane(
                    path, first=self.first, stop=self.stop, trace_start=self.profile['trace_start_window'],
                    total_windows=self.total_windows, expected_ranks=self.expected_device_ranks,
                    windows=windows if len(windows) == self.stop - self.first else None)
            except (OSError, ValueError) as error:
                summary = {'device_coverage_verified': False, 'coverage_errors': {'input': str(error)}}
            try:
                save_report(summary, output)
            except OSError as error:
                summary['summary_write_error'] = str(error)
            self.summaries.append({'path': str(output), 'summary': summary})

    def collect_summary(self):
        if self.summary_task is not None:
            self.summary_task.join()
        self.profile['device_summaries'] = self.summaries


def _trace_candidate_depth(run_depth, profile, compile_events):
    import jax
    from tpu_beam_search.beam_frontier_scheduler import _consumer_window_observer

    traces = [_CandidateWindowTrace(jax.profiler, capture, compile_events,
                                    total_windows=profile['total_windows'],
                                    expected_device_ranks=profile['expected_device_ranks'])
              for capture in profile['captures']]

    def begin(*args):
        for trace in traces:
            trace.begin(*args)

    def finish(*args):
        for trace in traces:
            trace.finish(*args)

    token = _consumer_window_observer.set(SimpleNamespace(begin=begin, finish=finish))
    try:
        result = run_depth()
    except BaseException as failure:
        for trace in traces:
            try:
                trace.close()
            except Exception as trace_failure:
                failure.add_note(f'could not finish candidate XPlane capture: {trace_failure!r}')
        raise
    else:
        for trace in traces:
            trace.close()
        return result, traces
    finally:
        _consumer_window_observer.reset(token)


def _resolve_capacity_plan(args, report, puzzle, weights):
    import jax
    import tpu_beam_search
    from tpu_beam_search.beam_search_geometry import plan_permutation_search_geometry

    limits = [(row.get("stats") or {}).get("bytes_limit") for row in report["memory_before_prepare"]]
    limits = [limit for limit in limits if type(limit) is int and limit > 0]
    device_limit = min(limits) if len(limits) == args.chips else None
    budgets = [budget for budget in (device_limit, args.hbm_budget_bytes) if budget is not None]
    if not budgets:
        raise ValueError("a capacity probe requires all TPU HBM limits or --hbm-budget-bytes")
    weights_bytes = sum(getattr(leaf, "nbytes", 0) for leaf in jax.tree.leaves(weights))
    plan = plan_permutation_search_geometry(
        rank_count=args.chips, beam_width=args.beam, move_count=len(puzzle.moves),
        state_width=(len(puzzle.solved) + 4 + 15) // 16 * 16, parents_per_slot=args.parents,
        shard_count=args.shards, rings_per_consume=args.rings, final_chunk_width=args.final_chunk,
        hbm_budget_bytes=min(budgets), weights_bytes=weights_bytes, reuse_frontier=args.reuse_frontier)
    report["capacity_plan"] = {"geometry": asdict(plan), "weights_bytes": weights_bytes,
                               "discovered_hbm_limit_bytes": device_limit}
    package = Path(tpu_beam_search.__file__).resolve().parent
    benchmarks = Path(__file__).resolve().parent
    source = hashlib.sha256()
    for path in [*sorted(package.rglob("*.py")), Path(__file__),
                 benchmarks / "beam_cube555_model_search_physical_gate.py", benchmarks / "layernorm_quality.py"]:
        source.update(path.name.encode("utf-8"))
        source.update(path.read_bytes())
    report["capacity_source"] = source.hexdigest()
    args.beam = plan.beam_width
    args.parents, args.shards = plan.parents_per_slot, plan.shard_count
    args.rings, args.final_chunk = plan.rings_per_consume, plan.final_chunk_width
    args.hbm_budget_bytes = plan.device_memory_budget_bytes


def run_scale(args, report, target, started):
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from tpu_beam_search import prepare_permutation_search
    from tpu_beam_search.beam_depth_driver import (
        BeamSearchResult,
        extract_solved_records,
        replay_sharded_search_result,
    )

    report["stage"] = "paired_reference"
    paired_reference = _paired_reference_layers(args.paired_reference)
    report["stage"] = "tpu_discovery"
    save_report(report, target)
    devices = jax.local_devices(backend="tpu")
    if len(devices) != args.chips or any(device.platform != "tpu" for device in devices):
        raise ValueError(f"expected exactly {args.chips} local physical TPU devices; found {devices}")
    mesh = Mesh(np.asarray(devices), ("core",))
    report["mesh"] = {"axis_names": list(mesh.axis_names), "shape": dict(mesh.shape)}
    report["devices"] = [
        {"rank": rank, "id": device.id, "kind": device.device_kind,
         "coords": list(device.coords), "core_on_chip": device.core_on_chip}
        for rank, device in enumerate(devices)
    ]
    report_memory(report, devices, "memory_before_prepare")
    report["stage"] = "load_input"
    save_report(report, target)
    model = args.dataset / "model"
    checkpoint = args.checkpoint or model / "q555_2k_BEST.pt"
    puzzle = load_puzzle(model / "puzzle_info.json", state_len=150, move_count=30)
    state_sha = None
    if args.verify_paged_rollback:
        task = load_competition_task(args.dataset / 'competition/test.csv', puzzle,
                                     initial_state_id=40, solution_depth=4)
        state_sha = hashlib.sha256(task.initial_state.tobytes()).hexdigest()
        if (state_sha != '9852a9df60062e008fd1f207af0fb662d722f3c6e7f120f582db4e9d41232a34'
                or task.known_solution is None or len(task.known_solution) != 4):
            raise ValueError('paged rollback expects the archived four-move competition row 40')
        report['input_row'] = task.initial_state_id
        report['cpu_shortest_path'] = [puzzle.move_names[move] for move in task.known_solution]
    else:
        task, _ = make_scrambled_task(puzzle, scramble_depth=args.scramble_depth, seed=args.scramble_seed)
    if np.array_equal(task.initial_state, puzzle.solved):
        raise ValueError("the configured scramble returns to the solved state")
    report["input"] = {
        "state_sha256": state_sha or hashlib.sha256(task.initial_state.tobytes()).hexdigest(),
        "puzzle_sha256": puzzle.sha256,
        "checkpoint_sha256": sha256_file(checkpoint),
        "artgor_model_sha256": sha256_file(args.artgor_source / "jax_model.py"),
    }
    report["stage"] = "prepare_scorer"
    save_report(report, target)
    scorer, weights = _prepare_cube555_scorer(
        checkpoint, args.artgor_source, mesh, NamedSharding(mesh, P()), report,
        state_storage_len=150)
    if args._capacity_probe:
        report["stage"] = "capacity_plan"
        _resolve_capacity_plan(args, report, puzzle, weights)
    report["stage"] = "prepare_search"
    save_report(report, target)
    # Allow one full-width compilation attempt before counting warm layers.
    max_steps = args.warmup_limit + args.full_layers + int(args._capacity_probe)
    search = prepare_permutation_search(
        puzzle.moves, puzzle.solved, scorer, weights, mesh=mesh, beam_width=args.beam,
        max_steps=4 if args.verify_paged_rollback else max_steps,
        parents_per_slot=args.parents,
        rings_per_consume=args.rings, shard_count=args.shards, final_chunk_width=args.final_chunk,
        hbm_budget_bytes=args.hbm_budget_bytes, sparse_s2=True, stop_on_found=args.verify_paged_rollback,
        reuse_frontier=args.reuse_frontier, s3_peer_batch_size=args.s3_peer_batch_size,
        packed_frontier_moves=args.packed_frontier_moves)
    session = search._session
    from tpu_beam_search.beam_final_paged_delivery import compact_paged_history_enabled
    from tpu_beam_search.beam_history import packed_disk_history_allowed

    compact_history = (compact_paged_history_enabled(
        search.geometry.rank_count, len(puzzle.moves), search.geometry.frontier_capacity)
        if args.reuse_frontier else session.final_state_template.history.shape[2] == 1)
    if args.reuse_frontier and args.paired_frontier_directory is not None:
        def rejected_balance(quotas, raw, locator):
            # Never save puzzle or model payloads here. The successful path
            # never enters this hook or transfers another array.
            counts = np.asarray(quotas)[:, None]
            words = np.asarray(raw)[:, -1, :]
            written = ((words & np.uint32(1 << 31)) != 0 if compact_history
                       else words != np.uint32(0xffffffff))
            live = np.arange(words.shape[1])[None, :] < counts
            located = np.asarray(locator) >= 0
            report["rejected_balance"] = {
                key: mask.sum(axis=1).tolist() for key, mask in (
                    ("target", live), ("missing_history", live & ~written),
                    ("excess_history", ~live & written), ("missing_row", live & ~located),
                    ("row_without_history", live & located & ~written),
                    ("history_without_row", live & written & ~located))}
        session.calls.final_depth_call.observe_rejected_balance = rejected_balance
    transport_bytes = 4 if compact_history else 12
    retention_bytes = (5 if args.history_directory is not None and transport_bytes == 12
                       and packed_disk_history_allowed(search.geometry.rank_count, len(puzzle.moves),
                                                       search.geometry.frontier_capacity)
                       else transport_bytes)
    report["geometry"] = asdict(search.geometry) | {
        "candidate_pool_slots": len(session.pool.snapshot()),
        "history_bytes_per_state": transport_bytes,
        "history_transport_bytes_per_state": transport_bytes,
        "history_retained_bytes_per_state": retention_bytes,
        "history_storage_scope": "host_ram" if args.history_directory is None else "file_backed",
        "history_retention_plan_scope": "payload per state, conservatively bounded by static frontier capacity; excludes sidecars",
        "frontier_storage_bytes_per_state": 96 if args.reuse_frontier else 160,
        "frontier_arenas": 1 if args.reuse_frontier else 2,
    }
    if args.verify_paged_rollback:
        _run_paged_rollback_gate(session, task, puzzle, report, target,
                                 history_directory=args.history_directory)
        report_memory(report, devices, 'memory_after_search')
        return
    report["stage"] = "initialize_search"
    save_report(report, target)
    current = _initial_scale_depth(session, task.initial_state, args.history_directory)
    if args.reuse_frontier and args.paired_frontier_directory is not None:
        apply_paged = session.calls.final_depth_call.apply_paged
        choose = getattr(apply_paged, "retirement_block_rows", None)
        arena = current.storage.arena
        local_shape = jax.ShapeDtypeStruct(arena.shape[1:], arena.dtype)
        rows = choose(local_shape) if choose else 0
        report["geometry"].update(retirement_block_rows=rows,
                                  fused_line_moves=bool(rows and getattr(apply_paged, "line_moves", False)))
    state = session._initialize_round_state()
    def frontier_buffers(depth):
        return depth.storage if args.reuse_frontier else depth.frontiers

    jax.block_until_ready((frontier_buffers(current), state, session.weights, session.zobrist))
    report["setup_seconds"] = perf_counter() - started
    report_memory(report, devices, "memory_before_search")
    report["stage"] = "search"
    save_report(report, target)
    print(json.dumps({"stage": "search", "geometry": report["geometry"],
                      "setup_seconds": report["setup_seconds"]}), flush=True)
    compile_events = []

    def record_compile(event, duration, **metadata):
        if event == "/jax/core/compile/backend_compile_duration":
            compile_events.append(duration)

    status = "saturation_not_reached"
    full_layers = []
    qualifying_layers = 0
    snapshot = None
    snapshot_counts = None
    profiled_paged = False
    traced_candidates = False
    jax.monitoring.register_event_duration_secs_listener(record_compile)
    try:
        for _ in range(max_steps):
            if perf_counter() - started >= args.deadline_seconds:
                status = "deadline_exceeded"
                break
            if current.depth >= args.warmup_limit and sum(current.counts) != args.beam:
                break
            previous = current
            input_count = sum(previous.counts)
            if (args.tune_paged_gather and input_count == args.beam
                    and "gather_tuning" not in report):
                report["stage"] = "gather_tuning"
                save_report(report, target)
                compile_events.clear()
                before = perf_counter()
                choice = search.tune_paged_gather(current)
                report["gather_tuning"] = dict(choice, seconds=perf_counter() - before,
                    before_depth=current.depth + 1, backend_compile_seconds=list(compile_events))
                if perf_counter() - started >= args.deadline_seconds:
                    status = "deadline_exceeded"
                    break
            report["stage"] = "full_layer" if input_count == args.beam else "grow_frontier"
            report["in_flight_layer"] = {
                "attempted_depth": previous.depth + 1,
                "input_counts": list(previous.counts),
                "input_count": input_count,
                "elapsed_before_seconds": perf_counter() - started,
            }
            if args.verify_all_frontier_bytes and input_count == args.beam and snapshot is None:
                report["stage"] = "snapshot_old_frontier"
                save_report(report, target)
                snapshot_started = perf_counter()
                snapshot = _snapshot_paged_frontier(previous)
                snapshot_counts = previous.counts
                report["full_frontier_verification"] = {
                    "status": "pending", "verified_rows": 0, "logical_bytes_per_row": 150,
                    "input_snapshot_seconds": perf_counter() - snapshot_started,
                    "scope": "labelled bytes of every published child, against its checked history",
                }
                report["stage"] = "full_layer"
            phase_profile = None
            candidate_profile = None
            if (args.profile_paged_phases and input_count == args.beam and not profiled_paged
                    and (args.paired_frontier_directory is None or len(full_layers) == args.full_layers - 1)):
                profiled_paged = True
                request_tables = {}
                phase_profile = {
                    "scope": "host wall at existing driver completion boundaries, including dispatch and any compilation",
                    "inserted_waits": False,
                    "allocator_rank0": {},
                    "seconds": {},
                }
                if args.paged_final_trace:
                    phase_profile["final_xplane_profile"] = {
                        "directory": str(args.output / "paged-final-xplane" / f"depth-{current.depth + 1:02d}"),
                        "requested": True, "entered": False, "complete": False,
                        "status": "requested", "expected_device_ranks": len(current.counts),
                        "device_coverage_verified": False,
                    }
                report["in_flight_layer"]["paged_phase_profile"] = phase_profile
            if (args.candidate_trace_windows is not None and not traced_candidates
                    and input_count == args.beam and len(full_layers) >= args.candidate_trace_after_full_layers):
                candidate_profile = _candidate_trace_plan(session, current, args)
                report["in_flight_layer"]["candidate_xplane_profile"] = candidate_profile
                traced_candidates = True
            paired_input = None
            reference_layer = (None if paired_reference is None else paired_reference.get(previous.depth + 1))
            # Capture before starting any trace. The diagnostic last layer gets
            # the same input, history and replay checks but never enters timing.
            if args.paired_frontier_directory is not None and input_count == args.beam:
                paired_input = _capture_paired_frontier(previous, args.paired_frontier_directory)
                if paired_reference is not None:
                    report["stage"] = "compare_paired_input"
                    report["in_flight_layer"]["paired_input"] = paired_input
                    reference_layer = _check_paired_input(paired_reference, paired_input)
                    report["stage"] = "full_layer"
            save_report(report, target)
            compile_events.clear()
            layer_started = perf_counter()
            def run_depth():
                if phase_profile is None:
                    return session.run_depth(current, state, capture_jobs=not args.reuse_frontier)
                return _profile_paged_depth(
                    session, current, state, phase_profile, request_tables,
                    final_trace=phase_profile.get("final_xplane_profile"), compile_events=compile_events)

            if candidate_profile is None:
                result = run_depth()
            else:
                result, candidate_traces = _trace_candidate_depth(run_depth, candidate_profile, compile_events)
                statuses = [capture['status'] for capture in candidate_profile['captures']]
                if result.status == 'published' and any(status != 'host_windows_complete' for status in statuses):
                    raise ValueError(f'candidate XPlane capture failed: {statuses}')
            current, state = result.published, result.round_state
            report["stage"] = "sync_frontier"
            if phase_profile is not None:
                phase_profile["last_entered"] = "sync_frontier"
            sync_started = perf_counter() if phase_profile is not None else None
            jax.block_until_ready((frontier_buffers(current), state))
            history_started = perf_counter()
            report["stage"] = "sync_history"
            if phase_profile is not None:
                phase_profile["last_entered"] = "history_wait"
            current.history.wait_for_transfers()
            layer_finished = perf_counter()
            report_history_storage(report, current.history)
            published_count = sum(current.counts)
            full = (result.status == "published" and current.depth == previous.depth + 1
                    and input_count == published_count == args.beam)
            sample = {
                "attempted_depth": previous.depth + 1,
                "published_depth": current.depth,
                "status": result.status,
                "input_counts": list(previous.counts),
                "published_counts": list(current.counts),
                "input_count": input_count,
                "published_count": published_count,
                "full": full,
                "seconds": layer_finished - layer_started,
                "history_wait_seconds": layer_finished - history_started,
                "history_ready": True,
                "backend_compile_seconds": list(compile_events),
            }
            if args.paired_frontier_directory is not None and result.status == "published":
                # The transfer wait and the ready-layer clock both ended above.
                report["stage"] = "compare_paired_history"
                sample["history_sha256"] = paired_history_sha256(current)
                if current.depth == 1:
                    # The tiny root stays in the private report for a first-difference diagnosis.
                    sample["root_routes"] = [int(route) for rank, n in enumerate(current.counts)
                                             for route in current.history.read_many(
                                                 rank, 0, np.arange(n, dtype=np.intp))[1]]
                if (reference_layer is not None and "history_sha256" in reference_layer
                        and sample["history_sha256"] != reference_layer["history_sha256"]):
                    report["in_flight_layer"]["history_sha256"] = sample["history_sha256"]
                    if "root_routes" in sample:
                        report["in_flight_layer"]["root_routes"] = sample["root_routes"]
                    raise ValueError(f"ordered parent or route mismatch after depth {current.depth}")
            if paired_input is not None:
                sample["paired_input"] = paired_input
                if full:
                    sample["paired_replay"] = _paired_history_samples(
                        current, initial_state=task.initial_state, puzzle=puzzle)
                    if reference_layer is not None:
                        report["stage"] = "compare_paired_replay"
                        if reference_layer["paired_replay"] != sample["paired_replay"]:
                            report["in_flight_layer"]["paired_replay"] = sample["paired_replay"]
                            raise ValueError(f"paired replay mismatch after depth {current.depth}")
                        sample["paired_reference_matched"] = True
            if candidate_profile is not None:
                # Close schedules the CPU-only summary. Its join and the small
                # terminal-report copy are outside the layer timing above.
                for trace in candidate_traces:
                    trace.collect_summary()
                sample["candidate_xplane_profile"] = candidate_profile
            if phase_profile is not None:
                phase_profile["last_entered"] = "complete"
                phase_profile["seconds"]["sync_frontier"] = history_started - sync_started
                phase_profile["seconds"]["history_wait"] = sample["history_wait_seconds"]
                # The driver is already synchronized and the layer timer has stopped.
                phase_profile["request_schedule"] = _request_profile(request_tables, args.final_chunk)
                # Process native data after readiness, outside the depth timer.
                # The final trace can only run after all ordinary paired samples.
                final_trace = phase_profile.get("final_xplane_profile")
                if final_trace and final_trace["complete"]:
                    summaries = []
                    for path in final_trace["native_xplanes"]:
                        try:
                            summaries.append(summarize_paged_apply_xplane(
                                path, expected_ranks=final_trace["expected_device_ranks"]))
                        except (OSError, ValueError, TypeError) as exc:
                            summaries.append({"materialize_module_coverage_verified": False,
                                              "failure_kind": type(exc).__name__})
                    final_trace["device_summaries"] = summaries
                sample["paged_phase_profile"] = phase_profile
            report["layers"].append(sample)
            if full:
                full_layers.append(sample)
                if len(full_layers) == 1:
                    report_memory(report, devices, "memory_first_full_layer")
                if args._capacity_probe:
                    qualifying_layers += _warm_full_layer(sample, args.beam)
            report["consecutive_full_layers"] = len(full_layers)
            report["elapsed_seconds"] = layer_finished - started
            del report["in_flight_layer"]
            report["stage"] = "search"
            report_timing(report, full_layers, args.projection_depth)
            save_report(report, target)
            print(json.dumps(sample | {"consecutive_full_layers": len(full_layers)}), flush=True)
            if result.status != "published":
                if result.status == "error" and args.reuse_frontier:
                    # Cold diagnostic on failure only. Before apply the original
                    # arena is untouched. Failed apply returns a recovered depth.
                    final = result.final_outputs
                    if final is None:
                        report["rejected_at"] = "candidate"
                    else:
                        for key in ("prior_error", "flush_error", "selection_error", "delivery_error"):
                            value = getattr(final, key, None)
                            if value is not None and np.any(jax.device_get(value)):
                                report["rejected_at"] = key
                                break
                        else:
                            report["rejected_at"] = ("apply" if previous.storage.arena.is_deleted()
                                                     else "stage")
                status = result.status
                break
            if input_count == args.beam and not full:
                status = "lost_saturation"
                break
            measured_layers = qualifying_layers if args._capacity_probe else len(full_layers)
            if measured_layers == args.full_layers:
                status = "passed" if layer_finished - started <= args.deadline_seconds else "deadline_exceeded"
                break
            # Avoid retaining a prior frontier across the next device call.
            del previous, result
    finally:
        jax.monitoring.unregister_event_duration_listener(record_compile)
        report_memory(report, devices, "memory_after_search")

    if args._capacity_probe and status == "saturation_not_reached" and full_layers:
        status = "warm_full_layers_not_reached"
    report["search_status"] = status
    report["stage"] = "verify"
    report_timing(report, full_layers, args.projection_depth)
    report["pool_slots"] = session.pool.snapshot()
    save_report(report, target)

    if status == "error":
        report["terminal_controls"] = compact_terminal_error_control_summary(
            round_error=np.asarray(jax.device_get(state.error), np.uint32),
            round_stop=np.asarray(jax.device_get(state.stop), np.uint32),
            stream_controls=np.asarray(jax.device_get(state.streams.controls), np.uint32))
    solved = extract_solved_records(state, max_solution_depth=current.depth + 1,
                                    move_count=len(puzzle.moves))
    report["solved_attempts_by_rank"] = solved.attempted_by_rank
    report["solved_overflow_by_rank"] = solved.overflow_by_rank
    if solved.hits and status != "error":
        result = BeamSearchResult(current, state, status, current.depth, solved)
        solutions = replay_sharded_search_result(result, task.initial_state, puzzle.moves, puzzle.solved)
        if not all(item.replay.reached_goal for item in solutions):
            raise ValueError("a solved candidate did not replay to the Cube555 goal")
        report["verified_solution_count"] = len(solutions)
        report["shortest_solution_move_ids"] = list(min(
            (item.path.moves for item in solutions), key=len))
    if status == "passed":
        if any(slot != "Free" for _, slot in report["pool_slots"]):
            raise ValueError("candidate pool retained an occupied slot after the last layer")
        if args.verify_all_frontier_bytes:
            report["stage"] = "verify_all_frontier_bytes"
            save_report(report, target)
            _check_full_paged_layer(snapshot, snapshot_counts, current, puzzle.moves,
                                    report["full_frontier_verification"])
        report["sampled_frontier_replay"] = _sample_published(
            current, initial_state=task.initial_state, puzzle=puzzle)
        if any(solved.overflow_by_rank):
            status = "solved_overflow"
    report["status"] = status
    report["stage"] = "complete"
    report_history_storage(report, current.history)


def positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def _failure_kind(exc, stage, capacity_probe):
    reason = str(exc).lower()
    if isinstance(exc, MemoryError):
        return "host_memory_error"
    if capacity_probe:
        hbm_allocation = ("hbm" in reason
                          and ("out of memory" in reason or "allocat" in reason))
        program_allocation = ("e0101" in reason and "runtimeprogramallocationfailure" in reason
                              and "memory" in reason and "reserv" in reason)
        if (stage in {"prepare_search", "initialize_search", "grow_frontier", "full_layer",
                      "sync_frontier", "sync_history"}
                and "resource_exhausted" in reason and (hbm_allocation or program_allocation)):
            from jax.errors import JaxRuntimeError

            if isinstance(exc, JaxRuntimeError):
                return "device_hbm_oom"
        return type(exc).__name__
    if any(marker in reason for marker in ("resource_exhausted", "out of memory", "ran out of memory")):
        return "resource_exhausted"
    return type(exc).__name__


def _interrupt_capacity(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    started = perf_counter()
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--artgor-source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--history-directory", type=Path,
                        help="retain accepted history in unique file-backed storage beneath this directory")
    parser.add_argument("--paired-frontier-directory", type=Path,
                        help="save each full-depth input before timing and before any profiler startup")
    parser.add_argument("--paired-reference", type=Path,
                        help="compare captured inputs and sampled output paths to an earlier scale JSON")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifact-gcs-prefix",
                        help="after numerical timing, export reports/native profiles and the configured trusted JAX cache to gs://bucket/prefix")
    parser.add_argument("--artifact-export-timeout-seconds", type=positive_int, default=180,
                        help="combined packing/upload timeout; delivery failure does not change the search verdict")
    parser.add_argument("--chips", type=positive_int, default=8)
    parser.add_argument("--beam", type=lambda value: "max" if value == "max" else positive_int(value),
                        default=8_388_608, help="numeric width or max to measure working capacity")
    parser.add_argument("--_capacity-probe", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--full-layers", type=positive_int, default=1)
    parser.add_argument("--warmup-limit", type=positive_int, default=32)
    parser.add_argument("--deadline-seconds", type=positive_int, default=12 * 3600)
    parser.add_argument("--projection-depth", type=positive_int, default=120,
                        help="total depth for the elapsed-time and retained-history projection")
    parser.add_argument("--scramble-seed", type=int, default=20261204)
    parser.add_argument("--scramble-depth", type=positive_int, default=4096)
    parser.add_argument("--parents", type=positive_int)
    parser.add_argument("--rings", type=positive_int)
    parser.add_argument("--s3-peer-batch-size", type=positive_int,
                        help="override remote peers per S3 wave")
    parser.add_argument("--shards", type=positive_int)
    parser.add_argument("--final-chunk", type=positive_int)
    parser.add_argument("--hbm-budget-bytes", type=positive_int)
    parser.add_argument("--reuse-frontier", action="store_true",
                        help="store the accepted frontier in one 96-byte paged arena")
    parser.add_argument("--tune-paged-gather", action="store_true",
                        help="compare exact reads on the first full input and reuse the winning JIT")
    parser.add_argument("--packed-frontier-moves", action="store_true",
                        help="apply moves directly to packed words during paged finalization")
    parser.add_argument("--profile-paged-phases", action="store_true",
                        help="report wall time at existing phase boundaries on the last full attempt in paired mode, first otherwise")
    parser.add_argument("--paged-final-trace", action="store_true",
                        help="capture native XPlane from paged apply through its existing ready boundary; requires --profile-paged-phases")
    parser.add_argument("--candidate-trace-windows", type=positive_int, metavar="N",
                        help="capture native XPlane for 16–64 consumer windows per sample on one full-width attempt")
    parser.add_argument("--candidate-trace-start-window", type=int, action="append", metavar="ORDINAL",
                        help="zero-based first sampled window, optional up to twice; default samples the middle")
    parser.add_argument("--candidate-trace-after-full-layers", type=int, default=0, metavar="N",
                        help="start sampling after this many complete full-width layers")
    parser.add_argument("--verify-all-frontier-bytes", action="store_true",
                        help="verify one complete K-to-K paged transition on the host outside its timer")
    parser.add_argument("--verify-paged-rollback", action="store_true",
                        help="on Cube555 row 40, reject a completed donated depth and verify recovery/retry")
    args = parser.parse_args(argv)
    if args.rings is not None:
        from tpu_beam_search.beam_frontier_ring import validate_rings_per_consume
        try:
            validate_rings_per_consume(args.rings)
        except ValueError as exc:
            parser.error(f"--rings: {exc}")
    if args.artifact_gcs_prefix and not re.fullmatch(r"gs://[^/?#\s]+(?:/[^?#]*)?", args.artifact_gcs_prefix):
        parser.error("--artifact-gcs-prefix must be a gs://bucket/prefix URI")
    if args.scramble_seed < 0:
        parser.error("--scramble-seed must be nonnegative")
    if args.s3_peer_batch_size is not None and args.s3_peer_batch_size >= args.chips:
        parser.error("--s3-peer-batch-size must be smaller than --chips")
    if args.tune_paged_gather and (not args.reuse_frontier or args.verify_paged_rollback):
        parser.error("--tune-paged-gather requires an ordinary --reuse-frontier search")
    if args.packed_frontier_moves and not args.reuse_frontier:
        parser.error("--packed-frontier-moves requires --reuse-frontier")
    if args.profile_paged_phases and not args.reuse_frontier:
        parser.error("--profile-paged-phases requires --reuse-frontier")
    if args.paged_final_trace and not args.profile_paged_phases:
        parser.error("--paged-final-trace requires --profile-paged-phases")
    if args.paged_final_trace and args.candidate_trace_windows is not None:
        parser.error("--paged-final-trace cannot run with --candidate-trace-windows")
    starts = args.candidate_trace_start_window or []
    if args.candidate_trace_windows is not None:
        if not 16 <= args.candidate_trace_windows <= 64:
            parser.error("--candidate-trace-windows must be in [16, 64]")
        if len(starts) > 2 or any(first < 0 for first in starts):
            parser.error("provide at most two nonnegative --candidate-trace-start-window ordinals")
        if not 0 <= args.candidate_trace_after_full_layers < args.full_layers:
            parser.error("--candidate-trace-after-full-layers must be nonnegative and smaller than --full-layers")
    elif starts or args.candidate_trace_after_full_layers:
        parser.error("candidate trace range requires --candidate-trace-windows")
    if args.verify_all_frontier_bytes and (not args.reuse_frontier or args.full_layers != 1):
        parser.error("--verify-all-frontier-bytes requires --reuse-frontier and one full layer")
    if args.verify_paged_rollback and (not args.reuse_frontier or args.beam != 1000 or args.chips != 8
                                      or args.profile_paged_phases or args.verify_all_frontier_bytes
                                      or args.candidate_trace_windows is not None):
        parser.error("--verify-paged-rollback requires --reuse-frontier --beam 1000 --chips 8 and runs separately from width checks")
    if args.paired_reference is not None:
        if args.paired_frontier_directory is None:
            parser.error("--paired-reference requires --paired-frontier-directory")
        if args.paired_reference.resolve() == (args.output / _SCALE_REPORT).resolve():
            parser.error("paired reference must be separate from the new output")
    if args.paired_frontier_directory is not None:
        if args.beam == "max" or args.verify_paged_rollback:
            parser.error("paired frontier capture requires ordinary numeric layers")
        if args.profile_paged_phases and (args.full_layers < 2 or args.candidate_trace_windows is not None):
            parser.error("paired phase timing needs its own last layer after ordinary samples")
        # A separate last layer can use the loaded executable for XPlane.
        # Only untraced samples before profiler startup enter the paired median.
        if args.candidate_trace_windows is not None and not (
                0 < args.candidate_trace_after_full_layers == args.full_layers - 1):
            parser.error("paired frontier capture allows a candidate trace only on a separate last layer")
    capacity = args.beam == "max" and not args._capacity_probe
    if (capacity or args._capacity_probe) and (args.profile_paged_phases or args.verify_all_frontier_bytes
                                            or args.candidate_trace_windows is not None):
        parser.error("working capacity requires uninstrumented full-layer timing")
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / ("beam_cube555_paged_rollback_physical_gate.json" if args.verify_paged_rollback
                            else _SCALE_REPORT)
    report = {
        "entry": "prepare_permutation_search",
        "stage": "startup",
        "status": "running",
        "configuration": {key: str(value) if isinstance(value, Path) else value
                          for key, value in vars(args).items()},
        "runtime_versions": _versions(("jax", "jaxlib", "libtpu", "torch", "numpy")),
        "layers": [],
        "consecutive_full_layers": 0,
    }
    save_report(report, target)
    previous_sigterm = signal.signal(signal.SIGTERM, _interrupt_capacity) if capacity else None
    try:
        if capacity:
            _run_working_capacity(args, argv, report, target, started)
        else:
            run_scale(args, report, target, started)
    except KeyboardInterrupt:
        if not capacity:
            raise
        report["status"] = "interrupted"
    except Exception as exc:
        kind = _failure_kind(exc, report["stage"], args._capacity_probe)
        report.update(status="failed", failure_stage=report["stage"], failure_kind=kind,
                      error_message=str(exc), traceback=format_exc())
    finally:
        if capacity:
            signal.signal(signal.SIGTERM, previous_sigterm)
    report["wall_seconds"] = perf_counter() - started
    if report["wall_seconds"] > args.deadline_seconds and report["status"] == "passed":
        report["status"] = "deadline_exceeded"
        if capacity:
            report["verified_working_beam_width"] = None
    save_report(report, target)
    if args.artifact_gcs_prefix and not args._capacity_probe:
        report["artifact_export"] = _export_scale_artifacts(args, target)
        try:
            save_report(report, target)
        except OSError as exc:
            # The pre-export terminal report remains valid if a full disk prevents this annotation.
            report["artifact_export"]["report_write_error"] = str(exc)
    print(json.dumps({"status": report["status"], "report": str(target),
                      "run_directory": str(args.output.resolve()),
                      **({"artifact_export": report["artifact_export"]} if "artifact_export" in report else {})}), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
