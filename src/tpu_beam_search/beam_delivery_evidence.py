"""Private, passive evidence for the installed search.

Price complete implementations of S2, exchange and final delivery.
Keep observations of the packed reader separate. A change of S1 batch or
S3 ownership could change rounding or ties. This cache cannot authorize one.
No links, states, logs or executable objects are written here.
"""
from collections import defaultdict
from contextlib import closing, contextmanager
from dataclasses import asdict
import hashlib
from importlib.metadata import PackageNotFoundError, files
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
import sqlite3
import sys

import numpy as np

from .beam_decision import expected_product_range, next_paired_probe, paired_posterior
from .beam_final_exchange import MAX_VARIABLE_CHUNK


def _key(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def installed_code():
    """Identity of installed package code and packaged loader resources."""
    try:
        records = files("tpu-beam-search")
    except (PackageNotFoundError, OSError):
        return None
    code = sorted((str(entry), str(entry.hash.value)) for entry in records or ()
                  if entry.parts and entry.parts[0] == "tpu_beam_search" and entry.hash is not None
                  and entry.suffix in (".py", ".gz"))
    if not any(name.endswith("/cli.py") for name, _ in code):
        return None
    return code


def installed_target(versions, mesh, generators, goal, scorer, checkpoint, *, timed, storage):
    """Match tuning evidence to both the installed program and the host."""
    code = installed_code()
    if not code:
        return None
    from .beam_hardware import location
    hardware = [(d.platform, d.device_kind, location(d)) for d in mesh.devices.flat]
    if any(platform == "tpu" and not address[1] for platform, _, address in hardware):
        return None
    # Match the execution host too. Distinct CPU targets may share the
    # same colliding JAX device_kind ("cpu") and number of devices.
    try:
        info = Path("/proc/cpuinfo").read_text().split("\n\n", 1)[0]
        host = [line for line in info.splitlines() if line.startswith(
            ("model name", "vendor_id", "flags", "Features", "CPU part"))]
        quota = Path("/sys/fs/cgroup/cpu.max")
        cpu = (host, len(os.sched_getaffinity(0)), quota.read_text() if quota.is_file() else None)
    except (AttributeError, OSError, UnicodeError):
        return None
    if not host:
        return None
    flags = {k: v for k, v in os.environ.items() if
             k.startswith(("TPUBS_EXPERIMENTAL_", "JAX_", "XLA_")) or k == "LIBTPU_INIT_ARGS"}
    from .beam_adjacency import AdjacencyGraph
    if isinstance(generators, AdjacencyGraph):
        actions = generators.identity()
        if actions is None:
            return None  # Unidentified callbacks cannot share timing or capacity records.
        target = int(goal)
    else:
        actions, target = generators.tolist(), goal.tolist()
    return _key([code, versions, sys.version_info[:2], hardware, cpu, flags,
                 actions, target, scorer, checkpoint, timed, storage])


_FIRST_READY = "first_ready_transition:"


def delivery_target(program, *, timed, tasks, release_seed=None, measure_full_layer=False):
    """Separate stopping rules even when their maximum depth and timers match.

    A sample stops on the first *ready* full transition. A compile/load can
    postpone it, so neither the long-run horizon nor a fixed transition count
    prices that request. Hardware capacity still uses the common program key.
    """
    if not program:
        return None
    scope = [program, timed, "ram", tasks, release_seed]
    # Keep the stopping rule visible at ingestion too. An ordinary request
    # must never train on a truncated prefix, even with the same task list.
    return (_FIRST_READY if measure_full_layer else "") + _key(scope)


def capacity_failure_kind(exc):
    """Only label HBM when XLA identifies an actual device allocation failure."""
    if isinstance(exc, MemoryError):
        return "host_memory_error"
    reason = str(exc).lower()
    hbm = "hbm" in reason and ("out of memory" in reason or "allocat" in reason)
    program = ("e0101" in reason and "runtimeprogramallocationfailure" in reason
               and "memory" in reason and "reserv" in reason)
    if "resource_exhausted" in reason and (hbm or program):
        from jax.errors import JaxRuntimeError

        if isinstance(exc, JaxRuntimeError):
            return "device_hbm_oom"
    return type(exc).__name__


def _terminal_signature(searches):
    """Comparable outcomes, including committed work but no timings or paths on disk."""
    rows = [(s["status"], s["paths"], s["counts"], s.get("depth"),
             s.get("replayed"), s.get("attempted_by_rank"),
             s.get("first_full_depth"), s.get("full_transitions"),
             [(layer.get("status"), layer.get("counts"), layer.get("consumed_rings"))
              for layer in s.get("layers", ())]) for s in searches]
    return _key(rows)


def _producer(plan):
    # Equal physical score rows may consume different CSR parent intervals.
    cache = getattr(plan, "collector_cache", None)
    return dict(logical_parents_per_slot=plan.logical_parents_per_slot,
                projected_coordinates=plan.projected_coordinates,
                collector_cache=None if cache is None else asdict(cache))


def ready_transition(layer, beam):
    """Synchronised publication with both endpoints full and no compile/load."""
    return (layer["status"] == "published" and not layer["traced"]
            and not layer["events"].get("backend_events")
            and sum(layer["input_counts"]) == sum(layer["counts"]) == beam
            and isfinite(layer["seconds"]) and layer["seconds"] > 0)


def _sample_layer(search, beam):
    if search["status"] == "sample_limit" and search.get("layers"):
        last = search["layers"][-1]
        if last["depth"] == search["depth"] and ready_transition(last, beam):
            return last
    return None


def project_remaining(search, *, beam, horizon, elapsed, budget=None):
    """Extend this invocation only, with the most recent ready K -> K.

    The prefix is a single clock interval from CLI startup after imports.
    It already includes startup, previous tasks, loads and the sample. The
    estimate assumes this task stays saturated with no early solution.
    """
    out = dict(horizon=horizon, measured_depth=search["depth"], elapsed_seconds=elapsed,
               budget_seconds=budget, status="no_ready_transition")
    if search["status"] in ("stop", "already_at_goal", "exhausted"):
        out["status"] = "early_terminal"
        return out
    last = _sample_layer(search, beam)
    if last is None:
        return out
    remaining = horizon - search["depth"]
    if remaining < 0:
        raise ValueError("measured depth exceeds the requested horizon")
    projected = elapsed + remaining * last["seconds"]
    out.update(status="projected" if remaining else "measured", missing_depths=remaining,
               sample_seconds=last["seconds"], total_seconds=projected)
    if budget is not None:
        out.update(margin_seconds=budget - projected,
                   remaining_seconds_per_depth=(budget - elapsed) / remaining if remaining else None)
    return out


class FullInputEvidence:
    """Retain previously attained widths separately from projected capacity.

    A completed K to K transition is evidence for one workload and layout.
    It cannot prove a bound for untested widths, inputs or runtime variants.
    A full history and frontier replay is recorded at a separate strength.
    Only host counts and existing measurements are accessed here.
    """

    def __init__(self, directory, program, *, packed_frontier_moves=None, forecast_request=None):
        self.path = Path(directory).absolute() / "delivery.sqlite"
        self.program = program
        self.packed_frontier_moves = packed_frontier_moves
        self.pricing = None if not program or forecast_request is None else _key([program, forecast_request])
        self.horizon = None if forecast_request is None else forecast_request["horizon"]

    def _layout(self, plan, history_mode, reader):
        # Persist the actual executable shape, excluding the current free
        # budget and cost predictions. Reader selection can change at K.
        layout = dict(beam=plan.beam_width, ranks=plan.rank_count, shards=plan.shard_count,
                      bank_capacity=plan.bank_capacity, parents_per_slot=plan.parents_per_slot,
                      rings_per_consume=plan.rings_per_consume, final_chunk=plan.final_chunk_width,
                      arenas=plan.frontier_arena_count, peer_override=plan.s3_peer_batch_size or 0,
                      resident_reserve=plan.resident_reserve, deferred_response_rows=plan.deferred_response_rows,
                      sparse_s2=plan.work.sparse_s2 if plan.work else None,
                      packed_frontier_moves=self.packed_frontier_moves, reader=reader,
                      history_mode=history_mode, **_producer(plan))
        return json.dumps(layout, sort_keys=True, separators=(",", ":"))

    @contextmanager
    def track(self, plan, *, history_mode, reader, timed=False, trace=False, on_device_oom=None):
        """Keep terminal outcomes separate from historical successes.

        Starting a request, or being interrupted, does not imply a failed
        allocation. Never persist an exception message, path, or initial state.
        """
        state = dict(stage="history_open", reader=reader, timed=timed, trace=trace,
                     history_mode=history_mode, depth=None, status=None)
        if self.pricing:
            state["forecast_request"] = self.pricing
        try:
            yield state
        except Exception as exc:
            state.update(status="exception", failure=capacity_failure_kind(exc))
            if (on_device_oom and state["failure"] == "device_hbm_oom"
                    and history_mode == "ram" and not trace
                    and state["stage"] in ("search", "sync_history")):
                on_device_oom()
            raise
        finally:
            if self.program and state["status"] is not None:
                try:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    with closing(sqlite3.connect(self.path, timeout=0)) as db, db:
                        db.execute("""CREATE TABLE IF NOT EXISTS last_attempt (
                            program TEXT, layout TEXT, outcome TEXT,
                            PRIMARY KEY (program, layout))""")
                        layout = self._layout(plan, history_mode, state["reader"])
                        db.execute("INSERT OR REPLACE INTO last_attempt VALUES (?,?,?)",
                                   (self.program, layout, json.dumps(state)))
                        if self.pricing and not trace and plan.device_memory_budget_bytes is not None:
                            self._update_capacity(db, layout, state, plan.device_memory_budget_bytes)
                except (OSError, sqlite3.Error, TypeError, ValueError):
                    pass  # Evidence cannot mask the search result.

    def _update_capacity(self, db, layout, state, allowance):
        """An observed later OOM censors a prefix at that allowance or below.

        Another start or a repeat stopping at the first K -> K cannot
        demonstrate that the failed request now completes. Preserve the
        original timing observations separately from this constraint.
        """
        if (state.get("failure") == "device_hbm_oom"
                and state["stage"] in ("search", "sync_history")):
            db.execute("""CREATE TABLE IF NOT EXISTS capacity_oom (
                scope TEXT, layout TEXT, task INTEGER, budget INTEGER,
                PRIMARY KEY (scope, layout, task))""")
            db.execute("""INSERT INTO capacity_oom VALUES (?,?,?,?)
                ON CONFLICT DO UPDATE SET budget=MAX(budget,excluded.budget)""",
                       (self.pricing, layout, state.get("task_index", 0), allowance))
        elif (state["status"] in ("stop", "depth_limit", "exhausted")
              and state.get("full_transition") and state.get("verified")
              and db.execute("PRAGMA table_info(capacity_oom)").fetchone()):
            db.execute("DELETE FROM capacity_oom WHERE scope=? AND layout=? AND task=? AND budget>=?",
                       (self.pricing, layout, state.get("task_index", 0), allowance))

    def observe(self, plan, searches, devices, *, events=None):
        if not self.program or not searches:
            return False
        peaks = [d["allocator"].get("peak_bytes_in_use") for d in devices]
        peak = (max(peaks) if len(peaks) == plan.rank_count and
                all(type(p) is int and p > 0 for p in peaks) else None)
        k = plan.beam_width
        # One entry per physical shape and verification strength. A request
        # with several starts contributes only its saturated starts.
        observations = []
        for search in searches:
            if (not search.get("full_transition") or search.get("status")
                    not in ("depth_limit", "stop", "exhausted", "sample_limit")):
                continue
            replay = search.get("verification", {}).get("final_rows") == k
            seconds = [layer["seconds"] for layer in search.get("layers", ())
                       if ready_transition(layer, k)]
            layout = self._layout(plan, search["history_mode"], search.get("reader"))
            observations.append((self.program, layout, k, int(replay), peak,
                                 median(seconds) if seconds else None, len(seconds)))
        if not observations:
            return False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=0)) as db, db:
                db.execute("""CREATE TABLE IF NOT EXISTS committed_layouts (
                    program TEXT, layout TEXT, beam INTEGER, replayed INTEGER, peak_bytes INTEGER,
                    ready_median_seconds REAL, ready_layers INTEGER,
                    PRIMARY KEY (program, layout, replayed))""")
                # Preserve the entire timed observation, including its own peak.
                # A newer untimed completion still updates last_attempt separately.
                db.executemany("""INSERT INTO committed_layouts VALUES (?,?,?,?,?,?,?)
                    ON CONFLICT DO UPDATE SET peak_bytes=excluded.peak_bytes,
                    ready_median_seconds=excluded.ready_median_seconds, ready_layers=excluded.ready_layers
                    WHERE excluded.ready_layers > 0 OR committed_layouts.ready_layers = 0""", observations)
                if self.pricing and peak and events is not None:
                    self._save_sample(db, plan, searches, peak, events)
            return True
        except (OSError, sqlite3.Error):
            return False

    def _save_sample(self, db, plan, searches, peak, events):
        # Only the last task may be truncated. Otherwise a previous
        # unmeasured suffix would be missing from the end-to-end estimate.
        if any(s.get("status") not in ("stop", "already_at_goal", "exhausted", "depth_limit")
               for s in searches[:-1]):
            return
        run = searches[-1]
        sample = _sample_layer(run, plan.beam_width)
        forecast = run.get("forecast", {})
        elapsed = forecast.get("elapsed_seconds")
        if (sample is None or forecast.get("horizon") != self.horizon
                or elapsed is None or not isfinite(elapsed) or elapsed < sample["seconds"]
                or not 0 < run["depth"] <= self.horizon):
            return
        layout = self._layout(plan, run["history_mode"], run.get("reader"))
        replayed = run.get("verification", {}).get("final_rows") == plan.beam_width
        hits = events.get("cache_hits", 0)
        requests = events.get("compile_requests_use_cache", 0)
        cache = ("unclassified" if not requests else "no_hits" if not hits else
                 "all_hits" if hits == requests else "mixed")
        db.execute("""CREATE TABLE IF NOT EXISTS priced_prefixes (
            scope TEXT, layout TEXT, beam INTEGER, capacity INTEGER, peak INTEGER,
            named INTEGER, replayed INTEGER, cache TEXT, depth INTEGER,
            prefix REAL, layer REAL)""")
        db.execute("INSERT INTO priced_prefixes VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                   (self.pricing, layout, plan.beam_width, plan.frontier_capacity, peak,
                    plan.estimated_device_peak_bytes_per_rank, int(replayed),
                    cache, run["depth"], elapsed, sample["seconds"]))

    def timed_capacity(self, plan, seconds, *, history_for, exact=False):
        """Largest measured K with a compatible projection inside a time budget.

        Preserve cache variability and the pairing between each real prefix
        and its own completed transition. There is no assumed distribution
        of cache hits, no interpolation in K and no change to the request.
        """
        result = dict(status="no_matching_sample", budget_seconds=seconds,
                      largest_projected=None, largest_replayed=None, matching_layouts=0)
        budget = plan.device_memory_budget_bytes
        if not self.pricing or budget is None:
            result["status"] = "missing_identity_or_memory"
            return result
        try:
            if not self.path.is_file():
                return result
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=0)) as db:
                tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "priced_prefixes" not in tables:
                    return result
                # Counts and times are scalar receipts. A smaller beam with
                # a different layout can be slower than a larger one.
                rows = db.execute("""
                    SELECT layout, beam, capacity, MAX(peak), MAX(named), MAX(replayed),
                           GROUP_CONCAT(DISTINCT cache), COUNT(*),
                           MIN(prefix + (? - depth) * layer), MAX(prefix + (? - depth) * layer) AS worst
                    FROM priced_prefixes WHERE scope=? AND beam BETWEEN ? AND ?
                    GROUP BY layout, beam, capacity ORDER BY beam DESC, worst ASC
                    """, (self.horizon, self.horizon, self.pricing,
                          plan.beam_width if exact else 1, plan.beam_width))
                for layout, beam, cap, peak, named, replay, regimes, n, best, worst in rows:
                    result["matching_layouts"] += 1
                    if max(peak, named) > budget or not 0 < best <= worst <= seconds:
                        continue
                    if "capacity_oom" in tables and db.execute(
                            "SELECT 1 FROM capacity_oom WHERE scope=? AND layout=? AND budget>=?",
                            (self.pricing, layout, budget)).fetchone():
                        continue
                    if "last_attempt" in tables:
                        latest = db.execute("SELECT outcome FROM last_attempt WHERE program=? AND layout=?",
                                            (self.program, layout)).fetchone()
                        last = json.loads(latest[0]) if latest else {}
                        if (last.get("forecast_request") == self.pricing and
                                last.get("status") in ("exception", "error", "solved_overflow") and
                                not (last.get("failure") == "device_hbm_oom" and
                                     last.get("stage") in ("search", "sync_history") and
                                     "capacity_oom" in tables)):
                            continue
                    spec = json.loads(layout)
                    history = history_for(beam, cap, spec["arenas"])
                    if history.mode != spec["history_mode"] or history.full_horizon_payload_fits is not True:
                        continue
                    item = dict(beam=beam, projected_seconds_range=[best, worst],
                                observed_peak_bytes=peak, samples=n,
                                cache_regimes=sorted(regimes.split(",")),
                                replayed=bool(replay), layout=spec)
                    if result["largest_projected"] is None:
                        result["largest_projected"] = item
                    if replay and result["largest_replayed"] is None:
                        result["largest_replayed"] = item
                if result["matching_layouts"]:
                    result["status"] = ("projected" if result["largest_projected"] is not None
                                        else "no_supported_fit")
        except (OSError, TypeError, KeyError, ValueError, sqlite3.Error):
            result.update(status="unavailable", largest_projected=None, largest_replayed=None)
        return result

    def report(self, plan, *, history_mode="ram", reader=None):
        """Historical maxima. Never choose a different K from this result."""
        result = dict(largest_committed=None, largest_replayed=None, latest_for_layout=None)
        if not self.program:
            return result
        try:
            if not self.path.is_file():
                return result
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=0)) as db:
                db.row_factory = sqlite3.Row

                def latest(layout):
                    try:
                        row = db.execute("SELECT outcome FROM last_attempt WHERE program=? AND layout=?",
                                         (self.program, layout)).fetchone()
                        if row is not None:
                            data = json.loads(row[0])
                            return data if isinstance(data, dict) else None
                    except (ValueError, TypeError, sqlite3.Error):
                        pass  # Older caches only have the committed table.
                    return None

                requested = self._layout(plan, history_mode, reader)
                result["latest_for_layout"] = latest(requested)
                tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                # Keep older maxima visible. Their missing dimensions cannot be
                # recovered from the current plan or from a later failure.
                for field, require_replay in (("largest_committed", 0), ("largest_replayed", 1)):
                    candidates = []
                    for table in ("committed_layouts", "committed_transfers"):
                        if table not in tables:
                            continue
                        # At an equal strength and width prefer the requested
                        # executable over a newer, unrelated success.
                        match = "layout" if table == "committed_layouts" else "NULL"
                        row = db.execute(f"""
                            SELECT * FROM {table} WHERE program=? AND replayed>=?
                            ORDER BY beam DESC, replayed DESC, ({match} = ?) DESC, rowid DESC LIMIT 1
                        """, (self.program, require_replay, requested)).fetchone()
                        if row is not None:
                            candidates.append(dict(row))
                    if candidates:
                        entry = max(candidates, key=lambda r: (r["beam"], r["replayed"]))
                        del entry["program"]
                        layout = entry.pop("layout", None)
                        if layout is not None:
                            entry.update(json.loads(layout))
                        entry["matches_layout"] = layout == requested
                        entry["latest_for_layout"] = latest(layout) if layout is not None else None
                        budget = plan.device_memory_budget_bytes
                        entry["replayed"] = bool(entry["replayed"])
                        entry["observed_peak_within_budget"] = (
                            None if budget is None or entry["peak_bytes"] is None
                            else entry["peak_bytes"] <= budget)
                        result[field] = entry
        except (OSError, TypeError, ValueError, sqlite3.Error):
            # A stale private cache must not prevent planning.
            pass
        return result


def _valid_width(width, limit):
    return type(width) is int and 128 <= width <= limit and not (width & (width - 1))


def _choose(rows, baseline, budget, limit, ranks, *, failed=(), implementation=(),
            admit=None, problem=None):
    """Pair by pre-existing inputs and cache regime before any statistics.

    Give each observed request one vote, not one vote per invocation. Repeated
    executions on the same input average within that input. A missing control,
    different terminal result or different accepted link invalidates a pair.
    Cache hits can differ between programs on the next invocation. For
    each input compare the cheapest observed reference regime to the
    dearest trial regime. Require positive mean gain even under this
    coupling, as well as under each matched regime. This only bounds
    choices on observed support.
    """
    # Compare whole schedules. Zero denotes the mesh default, including
    # the implicit serial handshake on an unknown chip grid.
    by_plan = defaultdict(dict)
    control = (baseline, 0, *implementation)
    inconsistent = set()
    memory_veto = set(failed)
    # Condition only on the starts supplied before preparation. Even
    # one-sided evidence precludes borrowing a different start's win.
    known = problem is not None and any(row[2] == problem for row in rows)
    outcomes = {}
    for width, peer, case, regime, lo, hi, cost, low_peak, peak, *variant in rows:
        mode = (width, peer, *variant)
        if not _valid_width(width, limit) or type(peer) is not int or not 0 <= peer < ranks:
            continue
        if (not lo or lo != hi or not isfinite(cost) or cost <= 0 or
                (known and outcomes.setdefault((mode, case), lo) != lo)):
            inconsistent.add(mode)
            continue
        # A change in headroom can rule out a launch. It cannot erase
        # verified links used to check a different executable. Only a
        # matching device OOM licenses a slower recovery in preference
        # to the structural control. High-water marks alone are not OOMs.
        if budget is not None and (low_peak <= 0 or peak > budget):
            memory_veto.add(mode)
        by_plan[mode][case, regime] = (lo, cost)
    reference = by_plan.get(control)
    decision = dict(method="structural", baseline=baseline, selected=baseline,
                    comparable_alternatives=0, observed_reference_cases=len(reference or ()))
    if problem is not None:
        decision["conditioning"] = "ordered_starts" if known else "all_observed"
    if failed:
        decision["prior_hbm_failures"] = sorted(failed)
    if not reference or control in inconsistent:
        return decision
    # A device allocation failure censors feasibility. It supplies no
    # timing sample. If it hit the control, an equally verified transfer
    # can be preferable even when the older control was faster.
    recovery = control in failed
    ranked = []
    for mode in sorted(by_plan):
        if mode == control or mode in inconsistent or mode in memory_veto:
            continue
        trial = by_plan[mode]
        if known:
            # Ignore unrelated one-sided starts. For all shared inputs
            # preserve cache coverage and still check every outcome.
            shared = {k[0] for k in reference} & {k[0] for k in trial}
            unmatched = reference.keys() ^ trial.keys()
            if problem not in shared or any(case in shared for case, _ in unmatched):
                continue
        elif trial.keys() != reference.keys():
            continue
        gains = defaultdict(list)
        outcome, cheapest, dearest = {}, {}, {}
        for key, (links, cost) in reference.items():
            case, regime = key
            if key not in trial:
                continue
            other_links, other_cost = trial[key]
            if links != other_links or outcome.setdefault(case, links) != links:
                break
            if known and case != problem:
                continue
            cheapest[case] = min(cost, cheapest.get(case, cost))
            dearest[case] = max(other_cost, dearest.get(case, other_cost))
            gains[regime].append(cost - other_cost)
        else:
            results = {k: paired_posterior(v) for k, v in gains.items()}
            decision["comparable_alternatives"] += 1
            results["unknown_cache_pairing"] = paired_posterior(
                cheapest[c] - dearest[c] for c in cheapest)
            gain = min(v.expected_gain_seconds for v in results.values())
            if recovery or gain > 0:
                ranked.append((gain, mode, results))
    # Only reconstruct a competitive, measured schedule. A fresh allocation
    # limit can veto the fastest one without hiding the next.
    for _, mode, results in sorted(ranked, key=lambda item: -item[0]):
        if admit is not None and not admit(mode):
            continue
        decision.update(method="paired_hbm_recovery" if recovery else "paired_ready_requests",
                        selected=mode[0], s3_peer_batch_size=mode[1] or None,
                        implementation=mode[2:],
                        estimates={k: asdict(v) for k, v in results.items()})
        break
    return decision


class DeliveryEvidence:
    """A local cache on the execution host. A cache failure is not a search failure."""

    def __init__(self, directory, target, *, storage_eligible=None, tasks=None, verify_frontier=False):
        self.path = Path(directory).absolute() / "delivery.sqlite"
        self.target = target
        self.problem = None if tasks is None or target is None else self._problem(tasks)
        self.verify_frontier = verify_frontier
        self.storage_eligible = storage_eligible
        self.scope = None
        self.implementation = None
        self.decision = dict(method="structural")
        self._schedule_costs = ()
        self._schedule_failed = False
        self._coordinate_comparison = None

    @staticmethod
    def _problem(tasks):
        return _key([np.asarray(start).tolist() for _, start in tasks])

    @staticmethod
    def _checked_scope(scope):
        return _key(["verify_frontier", scope])

    def select(self, plan, max_steps, *, pinned, structure=None, scoring=None,
               implementation=None, alternatives=(), admit=None, windows=(), coordinate_reference=None):
        baseline = plan.final_chunk_width
        self._schedule_costs = ()
        self._schedule_failed = False
        self._coordinate_comparison = None
        self.scope = None
        # Direct callers without table identities stay in a separate scope.
        self.implementation = implementation or (
            plan.frontier_arena_count, plan.work.sparse_s2 if plan.work else None, None)
        if self.target is None:
            self.decision = dict(method="uncached_install", selected=baseline)
            return baseline
        if self.storage_eligible is not None and not self.storage_eligible(plan, structure):
            self.decision = dict(method="unmatched_storage", selected=baseline)
            return baseline

        # Keep the execution window in each identity, including on failure.
        # Only the caller can certify interchangeable scorer shapes.
        def scope_for(mode):
            return _key([self.target, max_steps, plan.beam_width, plan.rank_count,
                         plan.shard_count, plan.bank_capacity, plan.parents_per_slot,
                         mode[-1], _producer(plan), scoring, mode[:-1]])

        # Measuring a compiled full layer changes termination with cache
        # state. Keep that stopping rule outside whole-request adaptation.
        if isinstance(self.target, str) and self.target.startswith(_FIRST_READY):
            windows = ()
        baseline_mode = (*self.implementation, plan.rings_per_consume)
        self.scope = scope_for(baseline_mode)
        self.decision = dict(method="pinned" if pinned else "structural",
                             baseline=baseline, selected=baseline)
        try:
            if not self.path.is_file():
                return baseline
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=0)) as db:
                variants = {self.scope: baseline_mode}
                if not pinned and admit is not None:
                    for v in alternatives:
                        for window in windows or (plan.rings_per_consume,):
                            mode = (*v, window)
                            variants[scope_for(mode)] = mode
                marks = ",".join("?" for _ in variants)
                costs = ({self._checked_scope(k): v for k, v in variants.items()}
                         if self.verify_frontier else variants)
                # A first allocation failure creates transfer_oom before
                # there is any priced result. It still constrains a retry.
                tables = {t for t, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                rows = [(*row, *costs[scope]) for scope, *row in db.execute(f"""
                    SELECT scope, width, peer_override, problem, regime, MIN(outcome), MAX(outcome),
                           AVG(seconds), MIN(peak), MAX(peak)
                    FROM transfer_trials WHERE scope IN ({marks})
                    GROUP BY scope, width, peer_override, problem, regime
                """, tuple(costs))] if "transfer_trials" in tables else []
                # Search allocation failures constrain both purposes.
                failed = set()
                if plan.device_memory_budget_bytes is not None and "transfer_oom" in tables:
                    failures = db.execute(f"""
                        SELECT scope, width, peer_override FROM transfer_oom
                        WHERE scope IN ({marks}) AND budget >= ?
                          AND (? IS NULL OR problem = ?)
                    """, (*variants, plan.device_memory_budget_bytes, self.problem, self.problem))
                    failed.update((width, peer, *variants[scope]) for scope, width, peer in failures)
            # Pinning a transport parameter leaves the exact coordinate
            # representation free. Read prices only for that pinned schedule.
            if pinned:
                self.decision["s3_peer_batch_size"] = plan.s3_peer_batch_size
            elif (coordinate_reference is not None and coordinate_reference[1] is not None
                  and coordinate_reference[1]._schedule_costs):
                # Compare every admissible projected schedule directly to
                # the chosen full schedule. Requiring observations of an
                # intermediate "projected + default window" would discard
                # valid paired evidence. The two-column control has no
                # variant suffix. All projected variants have a suffix.
                wide, reference = coordinate_reference
                base = wide.final_chunk_width
                control = [(base, 0, *row) for row in reference._schedule_costs]
                veto = failed | ({(base, 0)} if reference._schedule_failed else set())
                paired = _choose(control + rows, base, plan.device_memory_budget_bytes,
                                 MAX_VARIABLE_CHUNK, plan.rank_count, failed=veto,
                                 admit=admit, problem=self.problem)
                self._coordinate_comparison = paired
                if "implementation" in paired:
                    self.decision = dict(paired, matched_full_layout=True)
            else:
                self.decision = _choose(rows, baseline, plan.device_memory_budget_bytes,
                                        MAX_VARIABLE_CHUNK, plan.rank_count, failed=failed,
                                        implementation=baseline_mode, admit=admit, problem=self.problem)
            self.decision["includes_verification"] = self.verify_frontier
            # Charge successes and OOMs to the actual executable.
            if "implementation" in self.decision:
                selected = self.decision["implementation"]
                self.scope = scope_for(selected)
                self.implementation = selected[:-1]
                self.decision.update(implementation=self.implementation, rings_per_consume=selected[-1])
            # Retain just the prices for this entire schedule. A coordinate
            # comparison may use two different delivery optima, never a
            # synthetic combination of the cheapest parts of each.
            active = (self.decision["selected"], self.decision.get("s3_peer_batch_size") or 0,
                      *self.implementation, self.decision.get("rings_per_consume", plan.rings_per_consume))
            self._schedule_costs = tuple(row[2:9] for row in rows if (*row[:2], *row[9:]) == active)
            self._schedule_failed = active in failed
        except (OSError, ValueError, TypeError, sqlite3.Error):
            self.decision["cache_unavailable"] = True
            return baseline
        return self.decision["selected"]

    def choose_coordinates(self, wide, projected, small, prefer):
        """Rank comparable complete deployments under the same logical schedule."""
        evidence = dict(method="structural", prefers_reduction=prefer)
        if projected._schedule_failed:
            prefer = False
            evidence["method"] = "projected_hbm_failure"
        elif not self._schedule_costs:
            # The first full allocation can fail before any reference
            # exists. A successful projection must remain eligible on the
            # same footing as an unpriced exact projection, even if both
            # rows share a padded pitch. No speed comparison is possible.
            seen = {}
            budget = small.device_memory_budget_bytes
            for case, _, lo, hi, _, low_peak, peak in projected._schedule_costs:
                if not lo or lo != hi or seen.setdefault(case, lo) != lo:
                    prefer = False
                    evidence["method"] = "conflicting_projected_history"
                    break
                if budget is not None and (low_peak <= 0 or peak > budget):
                    prefer = False
                    evidence["method"] = "projected_hbm_headroom"
                    break
            else:
                if self._schedule_failed:
                    prefer = True
                    evidence["method"] = "full_hbm_failure"
        elif projected._coordinate_comparison is not None:
            paired = projected._coordinate_comparison
            prefer = "implementation" in paired
            evidence.update(method=(paired["method"] if prefer else "retain_full"),
                            comparable=paired["comparable_alternatives"],
                            estimates=paired.get("estimates"))
            if (not prefer and self._schedule_failed and not projected._schedule_costs
                    and not paired["comparable_alternatives"]):
                # A prior OOM does not require a paid timing of a legal
                # unobserved projection before it can serve as fallback.
                prefer = True
                evidence["method"] = "full_hbm_failure"
        elif self._schedule_failed and not projected._schedule_costs:
            # Both alternatives have passed the same logical geometry
            # and exact reconstruction checks. The full layout actually
            # failed. An unpriced projection is a recovery, not a timing win.
            prefer = True
            evidence["method"] = "full_hbm_failure"
        else:
            # Each ID denotes a fully specified, already admitted plan,
            # including the selected peer wave and any packing strategy.
            # Do not treat an unmatched or inconsistent history as support.
            rows = [(plan.final_chunk_width, 0, *row, label)
                    for label, plan, source in (("full", wide, self), ("projected", small, projected))
                    for row in source._schedule_costs]
            control = (wide.final_chunk_width, 0, "full")
            paired = _choose(rows, control[0], wide.device_memory_budget_bytes, MAX_VARIABLE_CHUNK,
                             wide.rank_count, implementation=("full",), problem=self.problem,
                             failed=(control,) if self._schedule_failed else ())
            prefer = paired.get("implementation") == ("projected",)
            evidence.update(method=(paired["method"] if prefer else "retain_full"),
                            comparable=paired["comparable_alternatives"],
                            estimates=paired.get("estimates"))
        if prefer:
            self.scope, self.implementation = projected.scope, projected.implementation
            self.decision = projected.decision
        self.decision["coordinates"] = dict(evidence, selected="projected" if prefer else "full")
        return prefer

    @staticmethod
    def _has_failures(db):
        return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='transfer_oom'").fetchone()

    def _attempt(self, plan, tasks):
        return (self.scope, plan.final_chunk_width, plan.s3_peer_batch_size or 0, self._problem(tasks))

    def device_oom(self, plan, tasks):
        """Remember the most permissive budget that failed on this workload.

        An observed failure only affects rankings within this program and
        transfer geometry. A relaxed budget, an explicit pin or lack of a
        paired alternative still allows a fresh attempt. No K is blacklisted.
        """
        budget = plan.device_memory_budget_bytes
        if self.scope is None or budget is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=0)) as db, db:
                db.execute("""CREATE TABLE IF NOT EXISTS transfer_oom (
                    scope TEXT, width INTEGER, peer_override INTEGER, problem TEXT, budget INTEGER,
                    PRIMARY KEY (scope, width, peer_override, problem))""")
                db.execute("""INSERT INTO transfer_oom VALUES (?,?,?,?,?)
                    ON CONFLICT DO UPDATE SET budget = MAX(budget, excluded.budget)""",
                           (*self._attempt(plan, tasks), budget))
        except (OSError, ValueError, TypeError, sqlite3.Error):
            pass  # Preserve the original device error.

    def _price_repeat(self, identity, regime, signature, seconds, peak):
        """Reuse the unique checked outcome for the same executable and inputs."""
        try:
            if not self.path.is_file() or not peak:
                return False
            with closing(sqlite3.connect(self.path, timeout=0)) as db, db:
                # Only the full verifier originates a summary linked to an
                # ordered digest. A repeat can refer to it but cannot make
                # its own. Keep older cache files usable by either version.
                db.execute("BEGIN IMMEDIATE")
                low, high = db.execute("""
                    SELECT MIN(outcome),MAX(outcome) FROM transfer_trials
                    WHERE scope=? AND width=? AND peer_override=? AND problem=?""",
                                       identity).fetchone()
                if not low or low != high or ":" not in low:
                    return False
                first, _ = low.split(":", 1)
                # A different terminal result makes this option ineligible.
                # An empty outcome is never accepted as matching history.
                db.execute("""INSERT INTO transfer_trials
                    (scope,width,peer_override,problem,regime,outcome,seconds,peak)
                    VALUES (?,?,?,?,?,?,?,?)""",
                           (*identity, regime, low if signature == first else "", seconds, peak))
                return signature == first
        except (OSError, sqlite3.Error):
            return False

    def observe(self, plan, tasks, searches, seconds, devices, events, *,
                verification_devices=None, verification_events=None):
        # A repeated normal search can update elapsed time for an already
        # audited executable. It cannot establish its ordered links or
        # repair an allocation failure. A sampled prefix needs its own audit.
        checked = all("verification" in s for s in searches)
        if not checked and (self.verify_frontier or any("verification" in s for s in searches)
                            or any(s.get("replayed") != len(s["paths"]) for s in searches)):
            return False

        def complete(search):
            if search["history_mode"] != "ram":
                return False
            if search["status"] != "sample_limit":
                return search["status"] in ("depth_limit", "stop", "already_at_goal", "exhausted")
            # Price the measured prefix through publication, never the extrapolation.
            return (checked and isinstance(self.target, str) and self.target.startswith(_FIRST_READY)
                    and search["verification"].get("final_rows") == plan.beam_width
                    and _sample_layer(search, plan.beam_width) is not None)

        if (self.scope is None or not searches or len(tasks) != len(searches) or
                not isfinite(seconds) or seconds <= 0 or not all(map(complete, searches))):
            return False
        # Compare like requests without storing their inputs or links.
        identity = self._attempt(plan, tasks)
        # On a stop the accepted history can be empty. Include the actual
        # rank counts of hits and, when timed, the completed logical rings.
        signature = _terminal_signature(searches)
        if checked:
            links = _key([s["verification"]["layers"] for s in searches])
            outcome = f"{signature}:{links}"

        def regime(counters):
            hits = counters.get("cache_hits", 0)
            requests = counters.get("compile_requests_use_cache", 0)
            return "no_hits" if not hits else ("hits" if hits == requests else "mixed")

        def peak(snapshots):
            peaks = [d["allocator"].get("peak_bytes_in_use", 0) for d in snapshots]
            return max(peaks) if len(peaks) == plan.rank_count and all(peaks) else 0

        # One verified execution reveals both the search prefix and the
        # additional price of explicitly requested chunked readback/replay.
        cache = regime(events)
        search_peak = peak(devices)
        if not checked:
            return self._price_repeat(identity, cache, signature, seconds, search_peak)
        rows = [(*identity, cache, outcome, seconds, search_peak)]
        if self.verify_frontier:
            checks = [s["verification"].get("seconds") for s in searches]
            if (verification_devices is None or verification_events is None
                    or any(t is None or not isfinite(t) or t < 0 for t in checks)):
                return False
            checked_peak = peak(verification_devices)
            rows.append((self._checked_scope(self.scope), *identity[1:],
                         cache + "/verify_" + regime(verification_events), outcome,
                         seconds + sum(checks),
                         max(search_peak, checked_peak) if search_peak and checked_peak else 0))
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=0)) as db, db:
                db.execute("""CREATE TABLE IF NOT EXISTS transfer_trials
                    (scope TEXT, width INTEGER, peer_override INTEGER, problem TEXT,
                     regime TEXT, outcome TEXT, seconds REAL, peak INTEGER)""")
                db.executemany("INSERT INTO transfer_trials VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
                # Only a complete, verified repeat on the original starts
                # at no larger allowance resolves this allocation failure.
                if plan.device_memory_budget_bytes is not None and self._has_failures(db):
                    db.execute("""DELETE FROM transfer_oom WHERE scope=? AND width=?
                        AND peer_override=? AND problem=? AND budget>=?""",
                        (*identity, plan.device_memory_budget_bytes))
            return True
        except (OSError, sqlite3.Error):
            return False


class GatherEvidence:
    """Use labelled observations to price one optional reader probe at saturation.

    The original reader already serves the ramp. Charge the full measured
    additional build or load of the alternative once. Count only complete
    windows on accepted K -> K transitions, including zero for an early stop.
    Extrapolating the first such window is a prediction of reader time only.
    Automatic comparison needs measured costs, measured remaining work,
    compatible memory and positive net value across cache regimes.
    """

    def __init__(self, directory, target, plan, horizon, *, baseline="words", implementation=None):
        self.path = Path(directory).absolute() / "readers.sqlite"
        self.work_path = Path(directory).absolute() / "delivery.sqlite"
        self.horizon = horizon
        self.key = None
        self.plan = plan
        self.baseline = baseline
        self.alternative = "words" if baseline == "aligned" else "aligned"
        self.decision = dict(method="configured", selected=baseline)
        self._forecast = self._measured = None
        self.sample = isinstance(target, str) and target.startswith(_FIRST_READY)
        if (target and baseline in ("aligned", "words") and plan.frontier_arena_count == 1
                and plan.rings_per_consume > 1):
            self.key = (target, baseline, plan.beam_width, plan.rank_count, plan.shard_count,
                        plan.bank_capacity, plan.parents_per_slot, plan.rings_per_consume,
                        plan.frontier_capacity, plan.final_chunk_width, plan.s3_peer_batch_size,
                        _producer(plan), implementation)

    def available(self):
        try:
            return self.key is not None and self.path.is_file()
        except OSError:
            return False

    def _scope(self, task, depth):
        # The horizon affects termination and peak history, never the read kernel.
        # Keep the original full-request identity for older caches.
        request = (*self.key[:2], self.horizon, *self.key[2:])
        return _key([request, task, depth])

    def _kernel(self, task, depth):
        return _key([self.key, task, depth])

    def remember_work(self, task, start, search):
        """Count terminal work conditional on reaching the first full input.

        Stops on that input earn zero. A last-output fill without another
        launch, a failed search or a different storage mode earns no sample.
        """
        depth = search.get("first_full_depth")
        full = search.get("full_transitions")
        if (not self.key or search.get("history_mode") != "ram"
                or search.get("status") not in ("depth_limit", "stop", "exhausted")
                or type(depth) is not int or not 0 <= depth < self.horizon
                or type(full) is not int or not 0 <= full <= self.horizon - depth):
            return False
        problem = _key(np.asarray(start).tolist())
        signature = (_terminal_signature([search])
                     if search.get("paths") is not None and "counts" in search
                     and search.get("replayed") == len(search["paths"]) else "")
        try:
            self.work_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.work_path, timeout=0)) as db, db:
                db.execute("""CREATE TABLE IF NOT EXISTS full_work (
                    scope TEXT, problem TEXT, calls INTEGER, transitions INTEGER,
                    PRIMARY KEY (scope, problem))""")
                if not any(c[1] == "signature" for c in db.execute("PRAGMA table_info(full_work)")):
                    db.execute("ALTER TABLE full_work ADD COLUMN signature TEXT")
                db.execute("""INSERT INTO full_work(scope, problem, calls, transitions, signature)
                              VALUES (?,?,1,?,?)
                              ON CONFLICT(scope,problem) DO UPDATE SET
                              calls=calls+1, transitions=transitions+excluded.transitions,
                              signature=CASE WHEN signature=excluded.signature THEN signature ELSE '' END""",
                           (self._scope(task, depth), problem, full, signature))
            return True
        except (OSError, sqlite3.Error):
            return False

    def _exposures(self, scope, depth, requested):
        if not self.work_path.is_file():
            return {}, None
        with closing(sqlite3.connect(self.work_path.as_uri() + "?mode=ro", uri=True, timeout=0)) as db:
            fields = {c[1] for c in db.execute("PRAGMA table_info(full_work)")}
            if not fields:
                return {}, None
            sig = "signature" if "signature" in fields else "NULL"
            rows = db.execute(f"SELECT problem, calls, transitions, {sig} FROM full_work WHERE scope=?",
                              (scope,)).fetchall()
        plan = self.plan
        windows = plan.beam_width // (plan.rank_count * plan.parents_per_slot * plan.rings_per_consume)
        by_start = {}
        previous = None
        for problem, calls, transitions, signature in rows:
            if problem == requested:
                previous = signature
            if (type(calls) is not int or calls < 1 or type(transitions) is not int
                    or not 0 <= transitions <= calls * (self.horizon - depth)):
                raise ValueError("invalid terminal work history")
            by_start[problem] = windows * transitions / calls
        return by_start, previous

    def _record_limit(self, task, depth, kind, problem="", budget=0):
        if not self.key:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=0)) as db, db:
                db.execute("""CREATE TABLE IF NOT EXISTS reader_limits (
                    scope TEXT, kind TEXT, problem TEXT, budget INTEGER,
                    PRIMARY KEY(scope,kind,problem))""")
                db.execute("""INSERT INTO reader_limits VALUES (?,?,?,?)
                    ON CONFLICT DO UPDATE SET budget=MAX(budget,excluded.budget)""",
                    (self._kernel(task, depth) if kind == "measured" else self._scope(task, depth),
                     kind, problem, budget))
        except (OSError, sqlite3.Error):
            self.decision["cache_unavailable"] = True

    def device_oom(self, task, depth, *, probing):
        """Constrain only the affected reader operation at this budget or below."""
        budget = self.plan.device_memory_budget_bytes
        if budget is not None:
            self._record_limit(task, depth, "probe_oom" if probing else "switch_oom",
                               budget=budget)

    def select(self, task, depth, *, start=None):
        """Price a repeat from its own completed searches before pooling different inputs.

        Use only previous searches. If a start has any paired measurements,
        require its own pair in every observed cache regime. Otherwise price
        the available window timings on that start's recorded work, using
        the cross-start projection only when that work is unknown.
        """
        self._forecast = self._measured = None
        if not self.key:
            return False
        budget = self.plan.device_memory_budget_bytes
        self.decision = dict(method="no_match", selected=self.baseline, input_depth=depth)
        try:
            if not self.path.is_file():
                return False
            requested = None if start is None else _key(np.asarray(start).tolist())
            scope = self._scope(task, depth)
            work, terminal = self._exposures(scope, depth, requested)
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=0)) as db:
                veto = set()
                if db.execute("PRAGMA table_info(reader_limits)").fetchone():
                    veto.update(key for key, in db.execute(
                        """SELECT kind FROM reader_limits WHERE scope=? AND
                        (problem='' OR problem=?) AND (budget=0 OR budget>=?)""",
                        (scope, requested, budget or 0)))
                    # A change in the caller's depth cap is not a new input
                    # to the same measurement on the first complete window.
                    if requested is not None and db.execute(
                            "SELECT 1 FROM reader_limits WHERE scope=? AND kind='measured' AND problem=?",
                            (self._kernel(task, depth), requested)).fetchone():
                        veto.add("measured")
                if "switch_oom" in veto or "disagreement" in veto:
                    self.decision["method"] = "reader_rejected"
                    return False
                # Older records priced activation only. They still support
                # direct use, never a purchase of missing information.
                fields = {r[1] for r in db.execute("PRAGMA table_info(priced_windows)")}
                paid = ("CASE WHEN COUNT(paid)=COUNT(*) THEN AVG(paid) END"
                        if "paid" in fields else "NULL")
                query = f"""SELECT regime, problem, AVG(net), AVG(gain), AVG(build),
                                  MIN(peak), MAX(peak), {paid} FROM priced_windows WHERE """
                group = " GROUP BY regime, problem"
                condition, params = "scope=?", (scope,)
                # Pool per-window costs across horizons only when we can
                # replace their net gains with this request's terminal work.
                # Repeated cases still have one vote per cache regime.
                if "kernel" in fields and requested in work and budget is not None and not self.sample:
                    condition += " OR kernel=?"
                    params += (self._kernel(task, depth),)
                rows = db.execute(query + condition + group, params).fetchall()
                matched = [row for row in rows if row[1] == requested]
                if rows and not matched and terminal and "measured" in veto:
                    # A device-checked window can update its own start after
                    # an identical ordinary completion. It never trains a
                    # different input or supplies the first calibration.
                    private = _key([scope, requested, terminal])
                    extra = db.execute(query + "scope=? AND problem=?" + group,
                                       (private, requested)).fetchall()
                    if extra:
                        self.decision["same_input_window"] = True
                        rows.extend(extra)
            if matched:
                self.decision["conditioned_on_start"] = True
                if {r[0] for r in matched} != {r[0] for r in rows}:
                    self.decision["method"] = "incomplete_regime_coverage"
                    return False
                rows = matched
                work = {requested: work[requested]} if requested in work else {}
            elif requested in work:
                # Only terminal exposure is known for this input. It
                # cannot inherit long searches from the calibrated subset.
                self.decision["work_conditioned_on_start"] = True
                work = {requested: work[requested]}
            gains = defaultdict(list)
            costs = defaultdict(dict)
            comparisons = defaultdict(list)
            for regime, problem, gain, per_window, build, low, high, paid in rows:
                if (not all(map(isfinite, (gain, per_window, build))) or build < 0
                        or low <= 0 or (budget is not None and high > budget)):
                    return False
                # A priced window on a short calibration task does not
                # cap the benefit on a different known long request. Use
                # its own previous terminal exposure in both directions.
                projected = (work[requested] * per_window - build
                             if requested in work else gain)
                gains[regime].append(projected)
                costs[regime][problem] = (per_window, build)
                comparisons[regime].append((per_window, build, paid))
            if not gains:
                return False
            estimates = {k: paired_posterior(v) for k, v in gains.items()}
            adopt = all(v.expected_gain_seconds > 0 for v in estimates.values())
            if work:
                # The calibrated inputs can overrepresent long searches.
                # Preserve known pairing. With different empirical supports
                # require the gain to survive even adverse dependence.
                bounds = {}
                for regime, measured in costs.items():
                    if measured.keys() == work.keys():
                        net = paired_posterior(work[key] * gain - build
                                               for key, (gain, build) in measured.items())
                        low = high = net.expected_gain_seconds
                    else:
                        low, high = expected_product_range(
                            (gain for gain, _ in measured.values()), work.values())
                        build_cost = sum(v[1] for v in measured.values()) / len(measured)
                        low, high = low - build_cost, high - build_cost
                    bounds[regime] = [low, high]
                    adopt = adopt and low > 0
                self.decision.update(terminal_cases=len(work), net_gain_range_seconds=bounds)
            self.decision.update(method="verified_window_projection",
                                 selected=self.alternative if adopt else self.baseline,
                                 estimates={k: asdict(v) for k, v in estimates.items()})
            # The remaining workload must come from a prior terminal run
            # of these ordered starts. Only a previously unmeasured start
            # can supply a new draw. Never buy a pilot to time a pilot.
            if (not self.sample and not matched and not veto and budget is not None
                    and requested in work and work[requested] > 0 and "cold" in comparisons
                    and all(paid is not None for *_, paid in rows)):
                forecast = next_paired_probe(comparisons, work[requested])
                self.decision["probe_forecast"] = {k: asdict(v) for k, v in forecast.items()}
                if all(x.net_value > 0 for x in forecast.values()):
                    self._forecast = (task, depth, requested, forecast, terminal)
            return adopt
        except (OSError, ValueError, TypeError, sqlite3.Error):
            self.decision["cache_unavailable"] = True
            return False

    @property
    def probe_due(self):
        return self._forecast is not None

    def measure(self, compare):
        """Consume a profitable comparison once, before the next donation."""
        from .beam_decision import ReaderMismatch
        if self._forecast is None:
            raise ValueError("no priced reader comparison")
        task, depth, requested, forecast, terminal = self._forecast
        self._forecast = None
        try:
            result = compare()
        except ReaderMismatch:
            # The comparison touched only reads. Keep the original reader.
            self._record_limit(task, depth, "disagreement")
            self.decision.update(method="reader_disagreement", selected=self.baseline)
            return False, None
        if result.get("selected") == "configured":
            self.decision.update(method="reader_unavailable", selected=self.baseline)
            return False, None
        if (result.get("baseline") != self.baseline or
                result.get("checked_rows") != self.plan.rank_count * self.plan.parents_per_slot
                * self.plan.rings_per_consume):
            raise ValueError("incompatible reader observation")
        gain = result["gain_per_window"]["expected_gain_seconds"]
        if self.baseline == "aligned":
            gain = -gain
        updated = {key: pred.updated_mean(gain) for key, pred in forecast.items()}
        adopt = all(value > 0 for value in updated.values())
        self.decision.update(method="one_step_probe", selected=self.alternative if adopt else self.baseline,
                             updated_gain_per_window=updated, paid_seconds=result["tuning_seconds"])
        # Do not pay twice. Only an audited request can train another
        # input. A local update also needs a prior matching terminal.
        self._record_limit(task, depth, "measured", requested)
        if terminal:
            self._measured = (task, depth, requested, terminal)
        return adopt, dict(result, input_depth=depth, selected=self.decision["selected"])

    def observe(self, task, start, search, choice, devices):
        plan = self.plan
        rows = plan.rank_count * plan.parents_per_slot * plan.rings_per_consume
        if (not self.key or choice.get("selected") not in ("aligned", "words")
                or choice.get("checked_rows") != rows or rows > plan.beam_width
                or search.get("status") not in ("depth_limit", "stop", "exhausted")
                or search.get("history_mode") != "ram"):
            return False
        depth = choice["input_depth"]
        problem = _key(np.asarray(start).tolist())
        scope = self._scope(task, depth)
        verified = "verification" in search
        if verified:
            self._measured = None
            sizes = [1] + [layer["count"] for layer in search["verification"]["layers"]]
            if not 0 <= depth < len(sizes) or sizes[depth] != plan.beam_width:
                return False
            full = sum(a == b == plan.beam_width for a, b in zip(sizes[depth:], sizes[depth+1:]))
        else:
            pending, self._measured = self._measured, None
            if (pending is None or pending[:3] != (task, depth, problem)
                    or search.get("first_full_depth") != depth or "counts" not in search
                    or "paths" not in search or search.get("replayed") != len(search["paths"])):
                return False
            if _terminal_signature([search]) != pending[3]:
                self._record_limit(task, depth, "disagreement", problem)
                return False
            full = search["full_transitions"]
            scope = _key([scope, problem, pending[3]])
        windows = full * (plan.beam_width // rows)
        if choice.get("baseline", "words") != self.baseline:
            return False
        build = choice["build_seconds"][self.alternative]
        gain = choice["gain_per_window"]["expected_gain_seconds"]
        if self.baseline == "aligned":
            gain = -gain
        net = windows * gain - build
        peaks = [d["allocator"].get("peak_bytes_in_use") for d in devices]
        if (not isfinite(net) or build < 0 or len(peaks) != plan.rank_count
                or any(not p or p < 0 for p in peaks)):
            return False
        events = choice["events"]
        hits = events.get("cache_hits", 0)
        regime = "cold" if not hits else (
            "hits" if hits == events.get("compile_requests_use_cache") else "mixed")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=0)) as db, db:
                db.execute("""CREATE TABLE IF NOT EXISTS priced_windows
                    (scope TEXT, problem TEXT, regime TEXT, net REAL, gain REAL, build REAL, peak INTEGER)""")
                fields = {c[1] for c in db.execute("PRAGMA table_info(priced_windows)")}
                if "paid" not in fields:
                    db.execute("ALTER TABLE priced_windows ADD COLUMN paid REAL")
                if "kernel" not in fields:
                    db.execute("ALTER TABLE priced_windows ADD COLUMN kernel TEXT")
                paid = choice.get("tuning_seconds")
                if paid is not None and (not isfinite(paid) or paid <= 0 or paid < build):
                    return False
                kernel = self._kernel(task, depth) if verified and not self.sample else None
                db.execute("""INSERT INTO priced_windows
                    (scope, problem, regime, net, gain, build, peak, paid, kernel) VALUES (?,?,?,?,?,?,?,?,?)""",
                    (scope, problem, regime, net, gain, build, max(peaks), paid, kernel))
                if (verified and plan.device_memory_budget_bytes is not None and
                        db.execute("PRAGMA table_info(reader_limits)").fetchone()):
                    if choice["selected"] == self.alternative:
                        db.execute("""DELETE FROM reader_limits WHERE scope=? AND
                             kind IN ('switch_oom','probe_oom') AND budget>=?""",
                             (scope, plan.device_memory_budget_bytes))
                    else:
                        db.execute("""DELETE FROM reader_limits WHERE scope=? AND
                             kind='probe_oom' AND budget>=?""", (scope, plan.device_memory_budget_bytes))
            return True
        except (OSError, sqlite3.Error):
            return False
