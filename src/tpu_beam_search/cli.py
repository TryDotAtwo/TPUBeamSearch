"""Installed public search. No checkout or benchmark imports required."""
import argparse
from contextlib import contextmanager, nullcontext
from tempfile import TemporaryDirectory
from collections import Counter
from dataclasses import asdict, replace
from importlib.metadata import PackageNotFoundError, version
import json
import logging
import os
from pathlib import Path
import sys
from time import perf_counter

import jax
import numpy as np

from .beam_adjacency import AdjacencyGraph
from .beam_permutation_search import (
    _byte_state, _validated_start, estimate_permutation_capacity, local_tpu_mesh, prepare_graph_search,
)
from .beam_depth_driver import _SAMPLE_READY
from .beam_hamming import hamming_targets as _hamming_targets, hamming_q as _hamming_q
from .beam_remote_exchange import packed_peer_wave
from .beam_history_budget import plan_history
from .beam_delivery_evidence import (
    DeliveryEvidence, FullInputEvidence, GatherEvidence, delivery_target, installed_target,
    project_remaining, ready_transition,
)


def _release(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


class Events:
    """JAX elapsed events include cache loads. They need not be disjoint."""
    def __init__(self):
        self.counters = Counter()

    def duration(self, name, seconds, **kw):
        if name.startswith("/jax/core/compile/"):
            self.counters[name.rsplit("/", 1)[1]] += seconds
            if name.endswith("/backend_compile_duration"):
                self.counters["backend_events"] += 1

    def event(self, name, **kw):
        if name in ("/jax/compilation_cache/cache_hits",
                    "/jax/compilation_cache/compile_requests_use_cache"):
            self.counters[name.rsplit("/", 1)[1]] += 1

    def __enter__(self):
        jax.monitoring.register_event_duration_secs_listener(self.duration)
        jax.monitoring.register_event_listener(self.event)
        return self

    def __exit__(self, *args):
        jax.monitoring.unregister_event_duration_listener(self.duration)
        jax.monitoring.unregister_event_listener(self.event)


@contextmanager
def _compilation_cache_stats():
    """Count distinct keys touched in this process, including any first miss.

    Read only JAX's cache decisions. A later hit cannot erase a miss. This
    diagnostic is opt-in and neither accesses executable bytes nor changes
    the cache policy. Absent logging support must not imply a warm launch.
    """
    hits, misses = set(), set()

    class EventsHandler(logging.Handler):
        def emit(self, record):
            if (not isinstance(record.msg, str) or not isinstance(record.args, tuple)
                    or len(record.args) < 2 or not isinstance(record.args[1], str)):
                return
            if record.msg.startswith("Persistent compilation cache hit for"):
                hits.add(record.args[1])
            elif record.msg.startswith("PERSISTENT COMPILATION CACHE MISS for"):
                misses.add(record.args[1])

    logger = logging.getLogger("jax._src.compiler")
    level, propagate = logger.level, logger.propagate
    handler = EventsHandler()
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    report = {}
    try:
        yield report
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
        logger.propagate = propagate
        report.update(hit_keys=len(hits), missed_keys=len(misses),
                      both_hit_and_miss=len(hits & misses), used_keys=len(hits | misses))
        # Module names suffice to identify the hot programs. Do not emit
        # executable keys, files, paths or a potentially sensitive HLO.
        tracked = ("jit_gather_window_local", "jit_prefix_local", "jit_head_local",
                   "jit_assemble_window_local", "jit_call_owned", "jit_local")
        def groups(keys):
            return {name: sum(key.startswith(name + "-") for key in keys) for name in tracked}
        report.update(hits=groups(hits), misses=groups(misses))


def _devices(mesh):
    from .beam_hardware import location

    result = []
    for d in mesh.devices.flat:
        stats = d.memory_stats() or {}
        sl, coords, unit = location(d)
        result.append(dict(id=d.id, kind=d.device_kind, platform=d.platform,
                           coords=list(coords), slice_index=sl, core_on_chip=unit,
                           allocator={k: int(stats[k]) for k in (
                               "peak_bytes_in_use", "bytes_in_use", "bytes_limit") if k in stats}))
    return result


def _tensorcore_info(mesh):
    from .beam_hardware import tensorcore_info
    return tensorcore_info(mesh)


def _graph(path):
    if path.suffix.lower() == ".npz":
        # Load integer arrays directly for large CSR inputs. No pickle
        # and no expansion to millions of Python integers.
        with np.load(path, allow_pickle=False) as archive:
            if "indptr" not in archive or not set(archive.files) <= {
                    "indptr", "targets", "start", "goal", "scores"}:
                raise ValueError("NPZ input requires a single directed CSR graph")
            data = {field: archive[field] for field in archive.files}
        for field in ("goal", "start"):
            if field not in data or data[field].ndim != 0:
                raise ValueError(f"{field} must be a scalar vertex ID")
            data[field] = data[field].item()
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
    formats = {"generators", "adjacency", "indptr"}.intersection(data)
    if len(formats) != 1 or ("targets" in data) != ("indptr" in data):
        raise ValueError("specify one of generators, adjacency or CSR indptr/targets")
    if "generators" not in data:
        graph = AdjacencyGraph(data.get("adjacency"), indptr=data.get("indptr"),
                               targets=data.get("targets"), scores=data.get("scores"))
        graph.encode(data["start"])
        graph.encode(data["goal"])
        return range(len(graph)), graph, data["goal"], [("start", data["start"])]
    moves = data["generators"]
    if not isinstance(moves, dict) or not moves or not all(moves):
        raise ValueError("generators must map nonempty action names to permutations")
    goal = np.asarray(data["goal"])
    generators = np.asarray(list(moves.values()))
    if (goal.ndim != 1 or generators.shape != (len(moves), goal.size)
            or not np.issubdtype(generators.dtype, np.integer)
            or not np.all(np.sort(generators, axis=1) == np.arange(goal.size))):
        raise ValueError("each generator must permute all goal positions")
    return tuple(moves), generators, goal, [("start", data["start"])]


def _parser(*, in_memory=False):
    parser = argparse.ArgumentParser(prog="tpubeam",
        description="Search one single-host TPU mesh with exact solution replay.")
    sub = parser.add_subparsers(dest="task", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--beam", required=True, type=lambda s: s if s == "max" else int(s),
                        help="global width, or max with --plan for a buffer estimate only")
    common.add_argument("--hbm-budget-bytes", type=int,
                        help="per-rank ceiling including weights, capped by available device memory")
    common.add_argument("--max-steps", required=True, type=int, help="total depth limit")
    common.add_argument("--measure-full-layer", action="store_true",
                        help="stop each search at the first ready K to K without a compile/load "
                             "and project the remaining steps, or report an earlier terminal outcome")
    common.add_argument("--forecast-budget-seconds", type=float,
                        help="price one full layer or look up matching widths with --plan, without a timeout")
    common.add_argument("--cache-dir", type=Path, help="private persistent inputs and JAX cache")
    common.add_argument("--cache-stats", action="store_true",
                        help="report persistent JAX key hits and misses separately from backend loads")
    common.add_argument("--history-dir", type=Path, help="write accepted history to disk")
    common.add_argument("--s3-peers", type=int,
                        help="pin the number of concurrent S3 peers for a controlled comparison")
    common.add_argument("--final-chunk", type=int,
                        help="pin the final delivery width for a controlled comparison")
    common.add_argument("--timings", action="store_true", help="time each depth through history readiness")
    common.add_argument("--tune-paged-gather", action="store_true",
                        help="time and verify two readers on the first full input before its layer")
    common.add_argument("--verify-frontier", action="store_true",
                        help="audit all backpointers and replay every accepted final row")
    common.add_argument("--trace-depth", type=int, help="trace this one attempted depth of the last task")
    common.add_argument("--trace-dir", type=Path, help="private XProf output for --trace-depth")
    common.add_argument("--output", type=Path, help="also save the JSON result")
    common.add_argument("--plan", action="store_true", help="prepare on this target without searching")
    solve = sub.add_parser("solve", parents=[common], help="ordered directed edges or labelled permutations")
    if not in_memory:
        solve.add_argument("graph", type=Path,
                           help="JSON start, goal and generators or adjacency, or JSON/NPZ CSR indptr/targets")
    solve.add_argument("--cpu", action="store_true", help="single CPU Pallas interpreter for small tasks")
    solve.add_argument("--coordinates", choices=("auto", "full", "projected"), default="auto",
                       help="pin a permutation representation for comparison, default auto")
    solve.add_argument("--rings-per-consume", type=int,
                       help="pin a physical window for comparison, preserving logical ring boundaries")
    cube = sub.add_parser("cube555", parents=[common], help="released ResMLPQ and competition inputs")
    cube.add_argument("--row", action="append", type=int, default=[], help="initial_state_id, repeatable")
    cube.add_argument("--scramble", type=int, help="also solve a reproducible generated scramble")
    cube.add_argument("--seed", type=int)
    cube.add_argument("--release", type=Path, help="offline copy of the pinned cube555-inputs.zip")
    cube.add_argument("--cache-seed", nargs=3, metavar=("ZIP_OR_HTTPS", "SHA256", "TARGET"),
                      help="trusted precompiled release, pinned digest and target signature")
    cube.add_argument("--check-inputs", action="store_true", help="load and verify the model and rows on CPU")
    return parser


def _run(args, events):
    started = perf_counter()
    root = args.cache_dir or (Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "tpubeam")
    cache = os.environ.get("JAX_COMPILATION_CACHE_DIR") or str(root / "xla")
    jax.config.update("jax_compilation_cache_dir", cache)
    cpu = getattr(args, "cpu", False)
    checking = getattr(args, "check_inputs", False)
    if checking or cpu:
        jax.config.update("jax_platforms", "cpu")
        mesh = jax.sharding.Mesh(np.asarray(jax.devices("cpu")[:1]), ("core",))
    else:
        mesh = local_tpu_mesh()
    result = dict(task=args.task, requested_beam=args.beam, max_steps=args.max_steps,
                  versions={p: _release(p) for p in ("tpu-beam-search", "jax", "jaxlib", "libtpu", "zstandard")},
                  devices=_devices(mesh), tensorcores=_tensorcore_info(mesh), searches=[])
    if args.task == "cube555":
        from .cube555_inputs import CHECKPOINT_SHA, cube_problem, load_model, prepare_inputs
        from .artgor_exact_inference import ArtgorExactConfig, prepare_artgor_exact_inference
        from .beam_cache_seed import runtime_key, install
        result.update(checkpoint=CHECKPOINT_SHA)
        result["cache_target"] = runtime_key(result)
        if args.cache_seed:
            begin = perf_counter()
            result["cache_seed"] = install(cache, *args.cache_seed, current=result["cache_target"])
            result["cache_seed"]["seconds"] = perf_counter() - begin
        payload = prepare_inputs(root / "cube555", release=args.release)
        names, moves, goal, tasks = cube_problem(payload, args.row, scramble=args.scramble, seed=args.seed)
        params = load_model(payload)
        result.update(scorer="resmlpq_bf16", tasks=[t[0] for t in tasks])
        # Use the same validated row tile for prefix and head. The two
        # dispatches preserve the rounding boundary of this checkpoint.
        config = ArtgorExactConfig(precision="bf16", prefix_bm=ArtgorExactConfig().head_bm)
        scorer, weights, arch = prepare_artgor_exact_inference(
            params, mesh=mesh, config=config, state_storage_len=len(goal), interpret=checking)
        if (arch.STATE_LEN, arch.MOVE_COUNT) != (len(goal), len(names)):
            raise ValueError("released model disagrees with the puzzle")
        # Count the logical embedding projection, both dense layers of
        # each residual block and the action head (one MAC = two FLOP).
        # Lookup, normalization, activation, padding and S2-S5 are excluded.
        macs = (arch.STATE_LEN * arch.EMBED_DIM * arch.HIDDEN1
                + 2 * arch.RESIDUAL_COUNT * arch.HIDDEN2 ** 2
                + arch.HIDDEN2 * arch.MOVE_COUNT)
        result["scorer_work"] = dict(dense_flop_per_parent=2 * macs,
                                     prefix_rows=config.prefix_bm, head_rows=config.head_bm,
                                     head_k=config.head_bk, head_columns=config.head_bn)
        del params
        if checking:
            jax.block_until_ready(weights)
            result.update(status="inputs_verified", seconds=perf_counter() - started)
            return result
        # Keep one frontier. Let the planner admit the register move
        # table only on supported hardware with room under the live peak.
        options = dict(reuse_frontier=True)
    else:
        if hasattr(args, "directed_input"):
            moves, start, goal = args.directed_input
            moves.encode(start)
            moves.encode(goal)
            names, tasks = range(len(moves)), [("start", int(start))]
            goal = int(goal)
        else:
            names, moves, goal, tasks = _graph(args.graph)
        if isinstance(moves, AdjacencyGraph):
            scorer = weights = None
            options = dict(interpret=cpu)
            result.update(scorer="vertex_priority", score_classes=moves.priority_limit + 1)
        else:
            # Let the public planner derive the physical coordinates before
            # building inverse targets, including when estimating capacity.
            scorer = weights = None
            options = dict(interpret=cpu)
            result["scorer"] = "hamming_q"
        options["rings_per_consume"] = args.rings_per_consume
        options["coordinate_layout"] = args.coordinates
    program = installed_target(result["versions"], mesh, moves, goal, result["scorer"],
                               result.get("checkpoint"), timed=None, storage=None)
    target = None
    if args.trace_depth is None and args.history_dir is None:
        seeded = result.get("cache_seed", {}).get("status") in ("present", "installed")
        target = delivery_target(program, timed=args.timings, tasks=len(tasks),
                                 measure_full_layer=args.measure_full_layer,
                                 release_seed=args.cache_seed[1] if seeded else None)
    evidence = DeliveryEvidence(
        root, None if args.tune_paged_gather else target, tasks=tasks,
        verify_frontier=args.verify_frontier,
        storage_eligible=lambda plan, graph: plan_history(
            plan, actions=len(names), depth=args.max_steps, cache_dir=root,
            history_directory=args.history_dir, structure=graph).mode == "ram")
    started_program = perf_counter()
    before_program = events.counters.copy()
    estimate = args.beam == "max"
    if estimate and not args.plan:
        raise ValueError("--beam max requires --plan")
    prepare = estimate_permutation_capacity if estimate else prepare_graph_search
    if not estimate:
        options.update(beam_width=args.beam, _delivery_evidence=evidence)
    session = prepare(
        moves, goal, scorer, weights, mesh=mesh,
        max_steps=args.max_steps, solution_mode="first", final_chunk_width=args.final_chunk,
        hbm_budget_bytes=args.hbm_budget_bytes, s3_peer_batch_size=args.s3_peers, **options)
    program_seconds = perf_counter() - started_program
    program_events = events.counters - before_program
    verification_events = Counter()
    result["delivery_selection"] = evidence.decision
    plan, structure = session.geometry, session.structure
    projection = session.coordinate_projection
    if session.hamming_work is not None:
        result.update(distinct_hamming_targets=session.hamming_work["targets"],
                      scorer_work=session.hamming_work)
    ring_capacity = plan.parents_per_slot * plan.rank_count
    full_rings = (plan.beam_width + ring_capacity - 1) // ring_capacity
    input_rings = plan.work.rings if args.max_steps else 0
    if getattr(scorer, "score_layout", None) is not None:
        retained = plan.retained_label_bytes_per_parent
        result["scorer_work"]["per_rank"] = scorer.score_layout.report(plan, retained_width=retained)
        result["scorer_work"]["input_bound_per_rank"] = scorer.score_layout.report(
            plan, rings=input_rings, retained_width=retained)
    result.update(geometry=asdict(plan), setup_seconds=perf_counter() - started,
                  prepare_events=dict(events.counters),
                  peer_wave=(plan.s3_peer_batch_size or packed_peer_wave(mesh)) if mesh.size > 1 else 0)
    if isinstance(moves, AdjacencyGraph):
        result["graph"] = asdict(structure)
    else:
        physical = len(goal) if projection is None else len(projection.goal)
        decoded = 160 if plan.frontier_arena_count == 1 else (physical + 4 + 15) // 16 * 16
        result["graph"] = dict(logical_width=len(goal), physical_coordinates=physical,
                             projected=projection is not None, orbit_sizes=list(map(len, structure.orbits)),
                             support=list(structure.supports), actions=len(names),
                             distinct_action_bound=structure.action_images,
                             commuting_on_quotient=structure.commuting,
                             s2_corrections=structure.effective_actions if session.sparse_s2 else None,
                             fixed_orbit_positions=len(structure.fixed_positions),
                             coupled_positions=sum(len(g) - 1 for g in structure.equal_positions),
                             aligned_orbit_copies=len(structure.aligned_orbits),
                             s2_shared_orbits=bool(session.sparse_s2 and structure.fold_aligned),
                             s2_folded=bool(session.sparse_s2 and structure.correction_classes),
                             s2_reference_move=structure.reference_move if session.sparse_s2 else None,
                             s2_high_xor=structure.s2_high_xor if session.sparse_s2 else None,
                             s2_basis=(None if not session.sparse_s2 else
                                       "assignment" if structure.reference_permutation else
                                       "action" if structure.reference_move is not None else "identity"),
                             s2_delta_positions=structure.delta_positions if session.sparse_s2 else None,
                             s2_position_work=structure.s2_positions(
                                 decoded, plan.parents_per_slot, plan.rings_per_consume),
                             s2_full_input_positions_per_rank=structure.s2_positions(
                                 decoded, plan.parents_per_slot, plan.rings_per_consume, rings=full_rings),
                             s2_input_bound_positions_per_rank=structure.s2_positions(
                                 decoded, plan.parents_per_slot, plan.rings_per_consume, rings=input_rings),
                             state_upper_bound=str(structure.state_upper_bound),
                             layer_upper_bound=str(structure.max_layer_states),
                             s2="delta" if session.sparse_s2 else "dense")
    # Already loaded weights and runtime allocations affect host availability.
    def history_budget():
        return plan_history(plan, actions=len(names), depth=args.max_steps,
                            cache_dir=root, history_directory=args.history_dir, structure=structure)

    result["history_budget"] = asdict(history_budget())
    # An estimate has no prepared executable. Show historical widths,
    # without borrowing an attempt from a particular reader or mover.
    request = None
    # A full search may reach a device allocation that a prefix did
    # not. Associate either outcome with the same ordered request.
    if (program and not args.trace_dir and not args.tune_paged_gather
            and (not args.plan or args.forecast_budget_seconds is not None)):
        seed = getattr(args, "cache_seed", None)
        request = dict(horizon=args.max_steps, starts=evidence.problem or DeliveryEvidence._problem(tasks),
                       seed=seed[1] if seed else None,
                       coordinates=getattr(args, "coordinates", None),
                       rings=getattr(args, "rings_per_consume", None),
                       peers=args.s3_peers, chunk=args.final_chunk,
                       persistent_history=args.history_dir is not None)
    capacity = FullInputEvidence(root, program, forecast_request=request, packed_frontier_moves=(
        None if evidence.implementation is None else evidence.implementation[2]))
    if args.plan:
        result["observed_capacity"] = capacity.report(
            plan, history_mode=result["history_budget"]["mode"],
            reader=None if estimate else session.frontier_reader)
        if args.forecast_budget_seconds is not None:
            def history_for(k, cap, arenas):
                shape = replace(plan, beam_width=k, frontier_capacity=cap, frontier_arena_count=arenas)
                return plan_history(shape, actions=len(names), depth=args.max_steps, cache_dir=root,
                                    history_directory=args.history_dir, structure=structure)

            result["observed_capacity"]["time_budget"] = capacity.timed_capacity(
                plan, args.forecast_budget_seconds, history_for=history_for, exact=not estimate)
        if not isinstance(moves, AdjacencyGraph):
            for _, start in tasks:
                if projection is not None:
                    projection.encode(_byte_state(start, "start"))
                else:
                    _validated_start(start, goal, structure)
    if estimate:
        result.update(status="estimated", hardware_verified=False,
                      full_input_layers_upper_bound=session.full_input_layers_upper_bound,
                      capacity_scope="device arrays by phase, excluding compiler scratch and runtime peaks")
        return result
    result["frontier_reader"] = session.frontier_reader
    result["reader_intermediate_bytes_per_rank"] = session.reader_intermediate_bytes_per_rank
    readers = GatherEvidence(
        root, target if session.reader_intermediate_bytes_per_rank else None,
        plan, args.max_steps, baseline=session.frontier_reader, implementation=evidence.implementation)
    used_prior = False
    if args.plan:
        result.update(status="prepared")
        return result
    for index, (name, start) in enumerate(tasks):
        layers = []
        target = args.trace_depth if index == len(tasks) - 1 else None
        tracing = False

        def start_trace():
            nonlocal tracing
            jax.profiler.start_trace(str(args.trace_dir))
            tracing = True
        before = events.counters.copy()
        last = before

        def observe(row):
            nonlocal last, tracing
            row["traced"] = tracing
            if tracing:
                tracing = False
                jax.profiler.stop_trace()
            row["events"] = dict(events.counters - last)
            last = events.counters.copy()
            # Only emit scalar progress. Do not retain a JAX buffer.
            print(json.dumps(dict(task=name, layer=row)), file=sys.stderr, flush=True)
            layers.append(row)
            if row["status"] == "published":
                attempt["depth"] = len(layers)
            if args.measure_full_layer and ready_transition(row, args.beam):
                return _SAMPLE_READY
            pending_reader = (args.tune_paged_gather and "gather_choice" not in result
                              and sum(row["counts"]) == args.beam)
            if target == len(layers) + 1 and row["status"] == "published" and not pending_reader:
                start_trace()

        def note_reader(data):
            nonlocal last
            # The request includes calibration. The next ready-layer interval
            # excludes calibration and all compilation events it generated.
            result["gather_choice"] = dict(data, task=name, task_index=index, events=dict(events.counters - last))
            if data["selected"] != "configured":
                attempt["reader"] = data["selected"]
            last = events.counters.copy()
            if target == len(layers) + 1:
                start_trace()

        budget = history_budget()
        prior = None
        reading_depth = None
        auto_measurement = None
        probing = False
        if (not args.tune_paged_gather and budget.mode == "ram"
                and readers.available()):
            def prior(depth):
                nonlocal used_prior, reading_depth
                reading_depth = depth
                adopt = readers.select(index, depth, start=start)
                used_prior |= adopt or readers.probe_due

                def record():
                    attempt["reader"] = readers.decision["selected"]
                    result.setdefault("gather_selections", []).append(dict(readers.decision, task=name))

                if not readers.probe_due:
                    record()
                    return adopt

                def compare(run_pair):
                    nonlocal probing, auto_measurement, last
                    probing = True
                    offered = events.counters.copy()
                    selected, data = readers.measure(run_pair)
                    probing = False
                    if data is not None:
                        auto_measurement = dict(data, events=dict(events.counters - offered))
                    last = events.counters.copy()
                    record()
                    return selected

                return compare

        if budget.full_horizon_payload_fits is False:
            print("The complete history payload could exceed available storage. "
                  "An earlier solution may still fit.", file=sys.stderr)
        if budget.mode == "temporary":
            root.mkdir(parents=True, exist_ok=True)
            directory = TemporaryDirectory(prefix="history-", dir=root)
        else:
            directory = nullcontext(args.history_dir)
        baseline = result.get("gather_choice", {}).get("selected", session.frontier_reader)
        if baseline == "configured":
            baseline = session.frontier_reader
        def record_delivery_oom():
            if reading_depth is not None and (probing or attempt["reader"] == readers.alternative):
                readers.device_oom(index, reading_depth, probing=probing)
            elif not used_prior:
                evidence.device_oom(plan, tasks)

        with capacity.track(plan, history_mode=budget.mode, reader=baseline,
                            timed=args.timings, trace=target is not None,
                            on_device_oom=record_delivery_oom) as attempt, directory as storage:
            attempt.update(stage="search", task_index=index)
            if target == 1 and not (args.tune_paged_gather and "gather_choice" not in result
                                    and args.beam == 1):
                start_trace()
            began = perf_counter()
            try:
                outcome, solutions = session.search(
                    start, history_directory=storage, on_depth=observe if args.timings else None,
                    _gather_prior=prior, _packed_ram=budget.mode == "packed_ram",
                    on_gather_choice=(note_reader if args.tune_paged_gather
                                      and "gather_choice" not in result else None))
            finally:
                if tracing:
                    jax.profiler.stop_trace()
            attempt.update(stage="sync_history", depth=int(outcome.published.depth))
            outcome.published.history.wait_for_transfers()
            elapsed = perf_counter() - began
            paths = [[names[int(i)] for i in s.path.moves] for s in solutions]
            if outcome.status == "already_at_goal":
                paths = [[]]
            first_full, transitions = outcome.published.history.full_input_work(args.beam)
            result["searches"].append(dict(
                task=name, status=outcome.status, counts=list(map(int, outcome.published.counts)),
                depth=int(outcome.published.depth), seconds=elapsed, layers=layers, paths=paths,
                full_transition=transitions > 0, first_full_depth=first_full,
                full_transitions=transitions,
                replayed=len(paths), events=dict(events.counters - before),
                attempted_by_rank=list(map(int, getattr(outcome.solved, "attempted_by_rank", ())))))
            if isinstance(moves, AdjacencyGraph):
                result["searches"][-1]["vertices"] = [moves.vertex_path(start, path) for path in paths]
            result["devices"] = _devices(mesh)
            program_seconds += elapsed
            program_events.update(events.counters - before)
            if args.verify_frontier and outcome.status not in ("error", "solved_overflow"):
                attempt["stage"] = "verify_frontier"
                before_check = events.counters.copy()
                check_started = perf_counter()
                verified = session.verify_frontier(start, outcome.published)
                verified["seconds"] = perf_counter() - check_started
                verification_events.update(events.counters - before_check)
                result["searches"][-1]["verification"] = verified
            if args.measure_full_layer:
                result["searches"][-1]["forecast"] = project_remaining(
                    result["searches"][-1], beam=args.beam, horizon=args.max_steps,
                    elapsed=perf_counter() - started, budget=args.forecast_budget_seconds)
            # Never hold the previous arena during another independent start.
            attempt.update(stage="terminal", status=outcome.status, full_transition=transitions > 0,
                           verified="verification" in result["searches"][-1])
            del outcome, solutions
            result["searches"][-1].update(history_mode=budget.mode, reader=attempt["reader"])
        if auto_measurement is not None:
            result["gather_selections"][-1]["observation_saved"] = readers.observe(
                index, start, result["searches"][-1], auto_measurement, result["devices"])
        if result["searches"][-1]["status"] in ("error", "solved_overflow"):
            result.update(status="failed", seconds=perf_counter() - started)
            return result
    if "gather_choice" in result:
        choice = result["gather_choice"]
        index = choice["task_index"]
        result["gather_observation_saved"] = readers.observe(
            index, tasks[index][1], result["searches"][index], choice, result["devices"])
    # The current request cannot train its own admission decision.
    for index, ((_, start), search) in enumerate(zip(tasks, result["searches"], strict=True)):
        readers.remember_work(index, start, search)
    result["capacity_observation_saved"] = capacity.observe(
        plan, result["searches"], result["devices"], events=program_events)
    result["delivery_observation_saved"] = not used_prior and evidence.observe(
        plan, tasks, result["searches"], program_seconds, result["devices"], program_events,
        verification_events=verification_events,
        verification_devices=_devices(mesh) if args.verify_frontier else None)
    result.update(status="complete", seconds=perf_counter() - started)
    return result


def run_graph_cli(graph, start, goal, argv=None):
    """Run the installed solve command on a directed graph defined by trusted Python.

    Pass ordinary solve options in argv, or use the calling script's
    command line. No callback, pickle or module is loaded from a data file.
    """
    if not isinstance(graph, AdjacencyGraph):
        raise TypeError("expected an AdjacencyGraph or ImplicitGraph")
    options = sys.argv[1:] if argv is None else argv
    return _main(["solve", *options], directed_input=(graph, start, goal))


def main():
    return _main()


def _main(argv=None, *, directed_input=None):
    parser = _parser(in_memory=directed_input is not None)
    args = parser.parse_args(argv)
    if directed_input is not None:
        args.directed_input = directed_input
    if args.beam == "max" and not args.plan:
        parser.error("--beam max requires --plan. Use a numeric width for execution")
    if args.hbm_budget_bytes is not None and args.hbm_budget_bytes <= 0:
        parser.error("--hbm-budget-bytes must be positive")
    if args.beam == "max" and getattr(args, "cpu", False) and args.hbm_budget_bytes is None:
        parser.error("--cpu requires --hbm-budget-bytes for capacity estimation")
    if (args.beam != "max" and args.beam <= 0) or args.max_steps < 0:
        parser.error("--beam must be positive and --max-steps nonnegative")
    if args.forecast_budget_seconds is not None and (
            not (args.measure_full_layer or args.plan) or not np.isfinite(args.forecast_budget_seconds)
            or args.forecast_budget_seconds <= 0):
        parser.error("--forecast-budget-seconds requires --measure-full-layer or --plan and a positive duration")
    if args.measure_full_layer:
        if (args.plan or getattr(args, "check_inputs", False)
                or args.trace_dir or args.tune_paged_gather):
            parser.error("--measure-full-layer requires an ordinary search without tracing or calibration")
        args.timings = True
    if bool(args.trace_dir) != (args.trace_depth is not None):
        parser.error("use --trace-dir with --trace-depth")
    if args.trace_dir:
        if args.plan or not 1 <= args.trace_depth <= args.max_steps:
            parser.error("--trace-depth must be within the search horizon")
        args.timings = True
    if args.tune_paged_gather and (args.plan or getattr(args, "check_inputs", False)):
        parser.error("--tune-paged-gather requires an actual search")
    if args.verify_frontier and (args.plan or getattr(args, "check_inputs", False)):
        parser.error("--verify-frontier requires an actual search")
    if args.task == "cube555":
        if not args.row and args.scramble is None:
            parser.error("supply --row or --scramble")
        if len(set(args.row)) != len(args.row):
            parser.error("--row values must be distinct")
        if args.scramble is not None and (args.scramble < 1 or args.seed is None or args.seed < 0):
            parser.error("--scramble requires a positive length and a nonnegative --seed")
        if args.check_inputs and args.plan:
            parser.error("--check-inputs and --plan are separate modes")
    stats = _compilation_cache_stats() if args.cache_stats else nullcontext()
    with Events() as events, stats as counters:
        result = _run(args, events)
    if counters is not None:
        result["cache_stats"] = counters
    text = json.dumps(result, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return int(result["status"] == "failed")
