import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest

import benchmarks.beam_cube555_model_search_physical_gate as model_gate
from benchmarks.beam_cube555_model_search_physical_gate import (
    compare_score_rankings,
    find_solution_within_depth,
    load_competition_task,
    make_scrambled_task,
    make_zobrist_table,
    numpy_score_keys,
)
from benchmarks.layernorm_quality import Puzzle
from tpu_beam_search.beam_history import HistoryEntry, RankHistoryStore
from tpu_beam_search.beam_solution import replay_move_sequence


@pytest.mark.parametrize(('split', 'trace_mode'), [
    (True, 'off'), (False, 'off'), (True, 'complete'), (True, 'exception'),
])
def test_scale_paged_profile_preserves_final_path_and_times_history(tmp_path, monkeypatch, split, trace_mode):
    import jax
    from benchmarks import beam_cube555_scale_physical_gate as scale
    from tpu_beam_search import beam_depth_driver, beam_paged_publication

    class Calls(NamedTuple):
        frontier_calls: object
        final_depth_call: object

    clock = 0
    observed = []
    compile_events = [99]
    trace_directory = tmp_path / 'paged-final-xplane' / 'depth-08'
    full, balance = object(), object()
    prepared = (None, full, None, None, None, balance)
    published = object()

    def advance(stage, seconds):
        nonlocal clock
        observed.append(stage)
        clock += seconds

    class FinalCall:
        owned_paged_routing = object()

        def __call__(self):
            return self.owned_paged_routing

        def uses_split_paged_selection(self, state):
            assert state == 'resident banks'
            return split

        def freeze_paged_resident(self):
            advance('freeze', 2)
            return 'frozen data'

        def prepare_frozen_paged(self, frozen):
            assert frozen == 'frozen data'
            advance('compaction and route dispatch', 4)
            return prepared

        def prepare_paged(self):
            assert not split, 'profiling must preserve the split paged path'
            advance('legacy prepare', 6)
            return prepared

        def stage_paged(self, current, routed):
            assert current == 'frontier' and routed is prepared
            advance('birth plan', 4)
            return 'plan'

        def apply_paged(self, plan):
            assert plan == 'plan'
            advance('materialize', 3)
            compile_events.append(0.5)
            if trace_mode == 'exception':
                raise RuntimeError('apply failed')
            return 'device history'

    def publish_history(history):
        assert history == 'device history'
        advance('synchronous history publication', 7)
        return published

    rank0_stats = {'bytes_in_use': 100, 'peak_bytes_in_use': 13600008192}
    rank1_stats = {'bytes_in_use': 200, 'peak_bytes_in_use': 14638934528,
                   'bytes_reservable_limit': 16 << 30}
    mesh = SimpleNamespace(devices=np.asarray([
        SimpleNamespace(memory_stats=lambda: rank0_stats),
        SimpleNamespace(memory_stats=lambda: rank1_stats),
    ]))
    final = FinalCall()
    calls = Calls(SimpleNamespace(mesh=mesh), final)

    def run_depth(current, state, *, capture_jobs):
        assert not capture_jobs
        beam_depth_driver.run_sharded_frontier_depth()
        profile_final = session.calls.final_depth_call
        assert profile_final() is profile_final.owned_paged_routing is final.owned_paged_routing
        if profile_final.uses_split_paged_selection(state):
            frozen = profile_final.freeze_paged_resident()
            advance('driver waits and retires banks', 5)
            routed = profile_final.prepare_frozen_paged(frozen)
        else:
            routed = profile_final.prepare_paged()
        plan = profile_final.stage_paged(current, routed)
        advance('driver waits on plan', 2)
        history = profile_final.apply_paged(plan)
        advance('driver waits on apply outputs', 9)
        result = beam_paged_publication.publish_paged_depth(history)
        advance('driver returns', 1)
        return result

    session = SimpleNamespace(calls=calls, run_depth=run_depth)
    monkeypatch.setattr(beam_depth_driver, 'run_sharded_frontier_depth',
                        lambda: advance('candidates', 11))
    monkeypatch.setattr(beam_paged_publication, 'publish_paged_depth', publish_history)
    monkeypatch.setattr(scale, 'perf_counter', lambda: clock)

    def start_trace(directory, *, profiler_options):
        assert trace_mode != 'off', 'default path must not initialize a profiler'
        assert Path(directory) == trace_directory and profiler_options.python_tracer_level == 0
        assert observed[-1] == 'driver waits on plan'
        advance('trace start', 2)

    def stop_trace():
        assert trace_mode != 'off', 'default path must not stop a profiler'
        # Completion is the driver's existing wait, not apply's asynchronous return.
        assert observed[-1] == ('materialize' if trace_mode == 'exception'
                                else 'driver waits on apply outputs')
        advance('trace stop', 4)
        (trace_directory / 'device.xplane.pb').write_bytes(b'native profile')

    monkeypatch.setattr(jax.profiler, 'ProfileOptions', SimpleNamespace)
    monkeypatch.setattr(jax.profiler, 'start_trace', start_trace)
    monkeypatch.setattr(jax.profiler, 'stop_trace', stop_trace)
    profile, tables = {'seconds': {}, 'allocator_rank0': {}}, {}
    trace = None if trace_mode == 'off' else {'directory': str(trace_directory)}
    if trace_mode == 'exception':
        with pytest.raises(RuntimeError, match='apply failed'):
            scale._profile_paged_depth(session, 'frontier', 'resident banks', profile, tables,
                                       final_trace=trace, compile_events=compile_events)
    else:
        assert scale._profile_paged_depth(
            session, 'frontier', 'resident banks', profile, tables,
            final_trace=trace, compile_events=compile_events) is published
    assert session.calls is calls
    assert beam_paged_publication.publish_paged_depth is publish_history
    assert tables == {'full': full, 'apply': balance}
    memory = profile['allocator_by_rank']
    assert set(memory) == {'0', '1'}
    assert memory['0'] == profile['allocator_rank0']
    assert set(memory['0']) == set(memory['1'])
    assert 'final_materialize_and_ready' in memory['1']
    assert all(snapshot == rank0_stats for snapshot in memory['0'].values())
    assert all(snapshot == rank1_stats for snapshot in memory['1'].values())
    if trace is not None:
        assert trace['requested'] and trace['entered']
        assert trace['complete'] == trace['ready_boundary_reached'] == (trace_mode == 'complete')
        assert not trace['device_coverage_verified'] and not trace['inserted_waits']
        assert trace['sampled_backend_compile_seconds'] == [0.5]
        assert trace['timing_class'] == 'cold'
        assert trace['native_xplanes'] == [str(trace_directory / 'device.xplane.pb')]
    if trace_mode == 'exception':
        assert trace['status'] == 'interrupted'
        assert observed[-2:] == ['materialize', 'trace stop']
        assert profile['seconds']['final_materialize_and_ready'] == 3
        return
    expected = {'candidate_s1_s5': 11, 'final_birth_plan': 6, 'final_materialize_and_ready': 12,
                'final_publish_history': 7, 'driver_tail': 1}
    if split:
        assert observed[1:4] == ['freeze', 'driver waits and retires banks', 'compaction and route dispatch']
        expected.update(final_freeze_and_retire_banks=7, final_compaction_and_routing_dispatch=4)
    else:
        assert observed[1] == 'legacy prepare'
        expected.update(final_selection_and_routing=6)
    if trace_mode == 'complete':
        assert trace['status'] == 'host_interval_complete'
        expected.update(final_xplane_start=2, final_xplane_export=4)
    assert profile['seconds'] == expected


@pytest.mark.parametrize("mode", ["uploaded", "failed", "timeout", "numeric_failure", "unset", "trailing"])
def test_scale_cli_exports_terminal_artifacts(tmp_path, monkeypatch, capsys, mode):
    import subprocess
    import tarfile
    from benchmarks import beam_cube555_scale_physical_gate as scale

    output = tmp_path / "o"
    cache = tmp_path / "c"
    cache.mkdir()
    entry = cache / ("jit_call_owned-" + "a" * 64 + "-cache")
    entry.write_bytes(b"trusted executable")
    (cache / "credentials.json").write_text("not a JAX cache entry")
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(cache))
    clock = [0.0]
    monkeypatch.setattr(scale, "perf_counter", lambda: clock[0])

    def search(args, report, target, started):
        assert args.paged_final_trace == (mode == 'unset')
        if mode == 'trailing':
            assert args.paired_frontier_directory == tmp_path / "inputs"
            assert args.candidate_trace_after_full_layers == 3 and args.full_layers == 4
        report["stage"] = "full_layer"
        profile = output / "candidate-xplane" / "sample"
        profile.mkdir(parents=True)
        (profile / "device.xplane.pb").write_bytes(b"raw profile")
        (profile / "device.xplane.summary.json").write_text('{"device_coverage_verified":true}')
        (output / "history").mkdir()
        (output / "history" / "depth.bin").write_bytes(b"private retained history")
        (output / "model.pt").write_bytes(b"model weights")
        clock[0] = 7.0
        if mode == "numeric_failure":
            raise ValueError("original numerical failure")
        report.update(status="passed", stage="complete")

    monkeypatch.setattr(scale, "run_scale", search)
    real_run = subprocess.run
    commands = []

    def transport(command, **kwargs):
        commands.append(command)
        if command[0] == "tar":
            return real_run(command, **kwargs)
        assert command[:4] == ["gcloud", "--quiet", "storage", "cp"]
        assert command[-1].startswith("gs://existing-bucket/scale/artifact-export-")
        assert 0 < kwargs["timeout"] <= 180
        terminal = json.loads((output / scale._SCALE_REPORT).read_text())
        assert terminal["wall_seconds"] == 7.0
        assert terminal["status"] == ("failed" if mode == "numeric_failure" else "passed")
        with tarfile.open(command[-2]) as archive:
            names = archive.getnames()
            assert sorted(names) == sorted([
                scale._SCALE_REPORT, "candidate-xplane/sample/device.xplane.pb",
                "candidate-xplane/sample/device.xplane.summary.json", "c/" + entry.name])
            assert archive.extractfile("c/" + entry.name).read() == entry.read_bytes()
        # Delivery time must not turn a successful timed search into deadline_exceeded.
        clock[0] += 100
        if mode == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        if mode in ("failed", "numeric_failure"):
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(scale.subprocess, "run", transport)
    argv = ["--dataset", "fixture", "--artgor-source", "fixture", "--output", str(output),
            "--deadline-seconds", "20"]
    if mode == "trailing":
        argv += ["--beam", "1048576", "--full-layers", "4", "--reuse-frontier",
                 "--paired-frontier-directory", str(tmp_path / "inputs"),
                 "--candidate-trace-windows", "32"]
        with pytest.raises(SystemExit) as mixed:
            scale.main(argv + ["--candidate-trace-after-full-layers", "2"])
        assert mixed.value.code == 2 and "separate last layer" in capsys.readouterr().err
        assert not output.exists()
        argv += ["--candidate-trace-after-full-layers", "3"]
    elif mode != "unset":
        argv += ["--artifact-gcs-prefix", "gs://existing-bucket/scale"]
    else:
        with pytest.raises(SystemExit) as missing_profile:
            scale.main(argv + ["--paged-final-trace"])
        assert missing_profile.value.code == 2
        assert "--paged-final-trace requires --profile-paged-phases" in capsys.readouterr().err
        argv += ["--reuse-frontier", "--profile-paged-phases", "--paged-final-trace"]
        with pytest.raises(SystemExit) as concurrent_profiler:
            scale.main(argv + ["--candidate-trace-windows", "16"])
        assert concurrent_profiler.value.code == 2
        assert "cannot run with --candidate-trace-windows" in capsys.readouterr().err
        assert not output.exists(), 'invalid trace configuration must fail before runtime setup'
    assert scale.main(argv) == (1 if mode == "numeric_failure" else 0)
    report = json.loads((output / scale._SCALE_REPORT).read_text())
    assert report["wall_seconds"] == 7.0
    assert report["status"] == ("failed" if mode == "numeric_failure" else "passed")
    if mode in ("unset", "trailing"):
        assert commands == [] and "artifact_export" not in report
    else:
        assert [command[0] for command in commands] == ["tar", "tar", "gcloud"]
        export = report["artifact_export"]
        assert export["status"] == ("failed" if mode == "numeric_failure" else mode)
        assert export["cache_files"] == 1 and export["cache_bytes"] == len(entry.read_bytes())
        assert export["native_profile_files"] == 1 and export["seconds"] == 100
        assert export["run_directory"] == str(output.resolve())
    if mode == "numeric_failure":
        assert report["error_message"] == "original numerical failure"
        assert report["failure_kind"] == "ValueError"
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["run_directory"] == str(output.resolve())


def test_candidate_pressure_votes_are_anchored_to_each_exchange():
    from benchmarks.beam_candidate_xplane_summary import _pressure_profile

    # One ordinary ring, then a pressure retry before the next exchange.
    bounds = [(7, 1), (8, 1)], [(0, 8), (9, 40)], [(2, 3), (30, 31)]
    votes = [(t, t+1) for t in (0, 4, 6, 10, 12, 15, 19, 24, 32, 35)]
    profile = _pressure_profile(*bounds, votes)
    assert profile['rings'] == [8]
    assert profile['seconds'] == 14e-12
    assert profile['stage_seconds'] == dict(dirty_drain=1e-12, exact_union=2e-12,
                                            publish_and_clean=3e-12, reserve_retry=4e-12,
                                            agreement=4e-12)
    with pytest.raises(ValueError, match='ring 8'):
        _pressure_profile(*bounds, votes[:4] + votes[5:])


def test_scale_candidate_trace_close_saves_device_summary(tmp_path):
    from benchmarks import beam_cube555_scale_physical_gate as scale

    def varint(value):
        parts = bytearray()
        while value >= 128:
            parts.append((value & 127) | 128)
            value >>= 7
        return bytes(parts) + bytes([value])

    def field(number, value):
        if isinstance(value, int):
            return varint(number * 8) + varint(value)
        if isinstance(value, str):
            value = value.encode()
        return varint(number * 8 + 2) + varint(len(value)) + value

    bitonic = 'beam_external_bitonic_tile_s1048576'
    bitonic_call = 'jit(call_owned)/jit(consume_local)/shard_map/s4_wide_provenance'
    wire_call = 'jit(call_owned)/jit(consume_local)/shard_map/s3_wire_ordinals'
    native_call = 'jit(call_owned)/jit(consume_local)/shard_map/while/body'
    stat_names = ('hlo_category', 'source', 'tf_op', 'shape_with_layout')
    op_metadata = {
        'native-single': ('single', 'single', {'tf_op': f'{native_call}/s4_single_native_16k/sort:'}),
        'native-pair': ('pair', 'pair', {'tf_op': f'{native_call}/s4_native_merge_2/sort:'}),
        'native-four': ('four', 'four', {'tf_op': f'{native_call}/s4_native_merge_4/sort:'}),
        'native-other': ('other', 'other', {'tf_op': f'{native_call}/s4_native_merge_24/sort:'}),
        'ordinary-s4': ('while.5 = (u32[64,8,1048576]) while(...)', 'while.5', {
            'hlo_category': 'while', 'source': 'beam_s4_s5_service.py:240',
            'tf_op': 'jit(call_owned)/jit(consume_local)/shard_map/while:'}),
        'bitonic-7': (f'{bitonic}.1 = u32[7,1048576] custom-call(...)', bitonic, {'tf_op': bitonic_call}),
        'bitonic-9': (f'{bitonic}.2 = custom-call(...)', bitonic, {'shape_with_layout': 'u32[9,1048576]{1,0}'}),
        'unknown-bitonic': (f'{bitonic}.3', bitonic, {}),
        'wire-fusion': ('fusion.47 = u32[8,8192] fusion(...)', 'fusion.47', {
            'tf_op': f'{wire_call}/gather:'}),
        'response.1': ('response.1', 'response.1', {'tf_op': f'{wire_call}_preview/gather:'}),
        'apply-deficit': ('fusion.90 = u32[96,128] fusion(...)', 'apply_fusion.90', {
            'tf_op': 'jit(materialize)/shard_map/paged_final_deficit_locals/gather:'}),
        'apply-balance': ('fusion.91 = fusion(...)', 'apply_balance.91', {
            'tf_op': 'jit(materialize)/shard_map/paged_final_balance_exchange/while/body:',
            'shape_with_layout': 'u32[128,32]{1,0}'}),
        'apply-surplus-empty': ('fusion.92 = u32[96,128] fusion(...)', 'apply_surplus.92', {
            'tf_op': 'jit(materialize)/shard_map/paged_final_surplus_locals/gather:'}),
        'apply-preview': ('fusion.93', 'apply_preview.93', {
            'tf_op': 'jit(materialize)/shard_map/paged_final_deficit_locals_preview/gather:'}),
    }
    ici = 'beam_stream3_variable_count_exchange.3'
    validate = 'beam_collector_validate_shard_spans.2'
    scatter = 'beam_collector_coalesced_round_scatter.8'
    merge = 'beam_s4_coranked_merge_tiles_sentinel.9'
    writeback = 'beam_s4_shard_writeback.4'
    names = ('jit_gather_window_local', 'jit_prefix_local', 'jit_head_local',
             'jit_assemble_window_local', 'jit_call_owned', 'gather.1',
             'sort.1', 'sort.2', 'outside-capture', *op_metadata,
             ici, validate, scatter, merge, writeback, 'jit_materialize', 'apply-no-metadata')

    def timeline(name, events):
        result = field(2, name) + field(3, 100)
        for operation, first, last in events:
            result += field(4, field(1, names.index(operation) + 1)
                            + field(2, first * 10**9) + field(3, (last - first) * 10**9))
        return field(3, result)

    def plane(name, *, detail=False):
        modules = [(names[4], 0, 10), (names[4], 20, 30), (names[4], 31, 40)]
        modules += [(operation, first, last) for operation, first, last in
                    zip(names[:4], [10, 12, 14, 16], [12, 14, 16, 18], strict=True)]
        modules += [(operation, first, last) for operation, first, last in
                    zip(names[:4], [22, 24, 26, 28], [24, 26, 28, 31], strict=True)]
        modules.append((names[0], 40, 42))
        modules += [('jit_materialize', 50, 60), ('jit_materialize', 65, 75)]
        ops = [('gather.1', 10, 18), ('sort.1', 20, 30), ('sort.2', 22, 27),
               ('response.1', 31, 40), ('outside-capture', 1, 8), ('outside-capture', 40, 42),
               ('ordinary-s4', 20, 30), ('bitonic-7', 21, 24), ('bitonic-9', 23, 26),
               ('bitonic-9', 1, 8), ('unknown-bitonic', 32, 33),
               ('wire-fusion', 16, 22), ('wire-fusion', 21, 24),
               (ici, 33, 36), (validate, 34, 36), (scatter, 35, 37),
               (merge, 37, 39), (writeback, 39, 40),
               ('native-single', 39, 41), ('native-pair', 21, 25), ('native-other', 26, 29),
               ('native-four', 32, 35), ('native-four', 34, 38),
               ('apply-deficit', 48, 56), ('apply-deficit', 54, 59),
               ('apply-balance', 58, 70), ('apply-balance', 58, 69),
               ('apply-preview', 66, 67), ('apply-no-metadata', 73, 79)]
        result = field(2, name) + timeline('XLA Modules', modules) + timeline('XLA Ops', ops)
        for metadata_id, name in enumerate(names, 1):
            instruction, display, stats = op_metadata.get(name, (name, name, {}))
            if detail and name == 'apply-balance':
                display = 'apply_fusion.91'
            metadata = field(2, instruction) + field(4, display)
            for key, value in stats.items():
                metadata += field(5, field(1, stat_names.index(key) + 1) + field(5, value))
            result += field(4, field(1, metadata_id) + field(2, metadata))
        for stat_id, name in enumerate(stat_names, 1):
            result += field(5, field(1, stat_id) + field(2, field(2, name)))
        return field(1, result)

    host = plane('/host:metadata')
    complete = tmp_path / 'complete.xplane.pb'
    complete.write_bytes(host + plane('/device:TPU:0') + plane('/device:TPU:1'))
    truncated = tmp_path / 'truncated.xplane.pb'
    truncated.write_bytes(host[:-1])
    metadata_only = tmp_path / 'metadata-only.xplane.pb'
    metadata_only.write_bytes(host + field(1, field(2, '/device:TPU:0')))
    profile = {'directory': str(tmp_path), 'trace_start_window': 0, 'requested_window_range': [1, 3],
               'rings_per_window': 16, 'status': 'started', 'windows': [
                   {'sampled': index > 0, 'completed_rings': 16, 'logical_ring_count': 16}
                   for index in range(3)]}
    trace = scale._CandidateWindowTrace(SimpleNamespace(stop_trace=lambda: None), profile, [],
                                       total_windows=4, expected_device_ranks=2)
    trace.compile_index = 0
    trace.close()
    trace.collect_summary()

    assert profile['status'] == 'host_windows_complete'
    by_name = {item['summary']['trace']: item for item in profile['device_summaries']}
    for item in by_name.values():
        # The same small JSON can be fetched on its own or via the terminal report.
        assert json.loads(Path(item['path']).read_text()) == json.loads(
            json.dumps(item['summary']))
    verified = by_name[complete.name]['summary']
    assert verified['device_coverage_verified'] is True
    assert set(verified['device_ranks']) == {0, 1}
    for rank in verified['device_ranks'].values():
        assert rank['sampled_consumer_windows_with_device_ops'] == 2
        assert rank['producer_module_union_seconds'] == pytest.approx(0.017)
        assert rank['consumer_module_union_seconds'] == pytest.approx(0.019)
        assert rank['candidate_module_union_seconds'] == pytest.approx(0.028)
        assert rank['device_ops_union_seconds'] == pytest.approx(0.027)
        assert rank['top_device_ops'][0] == {'name': 'sort', 'count': 2, 'clipped_event_sum_seconds': 0.015}
        assert rank['observed_bitonic_comparator_shapes'] == [
            {'scope': 'ordinary_s4', 'planes': 7, 'width': 1048576, 'event_count': 1,
             'clipped_union_seconds': 0.003},
            {'scope': 'ordinary_s4', 'planes': 9, 'width': 1048576, 'event_count': 1,
             'clipped_union_seconds': 0.003},
            {'scope': 'unattributed', 'planes': None, 'width': None, 'event_count': 1,
             'clipped_union_seconds': 0.001},
        ]
        assert rank['confirmed_consumer_ops'] == {
            's4_bitonic': {'event_count': 2, 'clipped_union_seconds': 0.005},
            's4_single_native_16k': {'event_count': 1, 'clipped_union_seconds': 0.001},
            's4_native_merge_2': {'event_count': 1, 'clipped_union_seconds': 0.004},
            's4_native_merge_4': {'event_count': 2, 'clipped_union_seconds': 0.006},
            's4_merge': {'event_count': 1, 'clipped_union_seconds': 0.002},
            's4_writeback': {'event_count': 1, 'clipped_union_seconds': 0.001},
            's3_ici_exchange': {'event_count': 1, 'clipped_union_seconds': 0.003},
            's3_collector': {'event_count': 2, 'clipped_union_seconds': 0.003},
            's3_wire_ordinals': {'event_count': 2, 'clipped_union_seconds': 0.004},
        }
    cut = by_name[truncated.name]['summary']
    assert cut['device_coverage_verified'] is False
    assert cut['device_ranks'] == {} and 'truncated' in cut['coverage_errors']['input']
    partial = by_name[metadata_only.name]['summary']
    assert partial['device_coverage_verified'] is False
    assert set(partial['coverage_errors']) == {'/device:TPU:0', 'ranks'}
    assert truncated.read_bytes() == host[:-1]

    # Reuse the same native wire fixture: apply attribution clips across two
    # module intervals, and module presence must not certify inner completeness.
    from benchmarks.beam_candidate_xplane_summary import summarize_paged_apply_xplane

    apply = summarize_paged_apply_xplane(complete, expected_ranks=2)
    assert apply['native_rank_coverage_verified'] is True
    assert apply['materialize_module_coverage_verified'] is True
    assert apply['inner_event_coverage_verified'] is None
    assert apply['overall_coverage_verified'] is None
    for rank in apply['device_ranks'].values():
        assert rank['materialize'] == {'event_count': 2, 'union_seconds': 0.020,
                                       'span_seconds': 0.025, 'module_windows_with_observed_ops': 2}
        assert rank['observed_materialize_ops'] == {'event_count': 6,
            'clipped_event_sum_seconds': 0.027, 'clipped_union_seconds': 0.017}
        deficit = rank['recognized_scopes']['paged_final_deficit_locals']
        assert deficit == {'status': 'observed', 'metadata_entry_count': 1, 'event_count': 2,
                           'clipped_event_sum_seconds': 0.011, 'clipped_union_seconds': 0.009}
        balance = rank['recognized_scopes']['paged_final_balance_exchange']
        assert balance['event_count'] == 2 and balance['clipped_union_seconds'] == 0.007
        surplus = rank['recognized_scopes']['paged_final_surplus_locals']
        assert surplus == {'status': 'not_observed', 'metadata_entry_count': 1, 'event_count': 0,
                           'clipped_event_sum_seconds': None, 'clipped_union_seconds': None}
        top = rank['top_device_ops_by_clipped_sum']
        assert top[0]['name'] == 'apply_balance' and top[0]['event_count'] == 2
        assert top[0]['observed_shape_metadata'] == ['u32[128,32]{1,0}']
        assert top[1]['observed_shape_metadata'] == ['u32[96,128]']
        assert next(row for row in top if row['name'] == 'apply-no-metadata')['observed_shape_metadata'] is None
        assert rank['top_device_ops_by_clipped_union'][0]['name'] == 'apply_fusion'
        assert rank['top_device_ops_by_clipped_union'][0]['clipped_union_seconds'] == 0.009
    missing = summarize_paged_apply_xplane(metadata_only, expected_ranks=2)
    assert missing['native_rank_coverage_verified'] is False
    assert missing['materialize_module_coverage_verified'] is False
    assert missing['device_ranks'][0]['materialize']['union_seconds'] is None
    assert missing['device_ranks'][0]['observed_materialize_ops']['clipped_union_seconds'] is None
    assert summarize_paged_apply_xplane(truncated, expected_ranks=2)['overall_coverage_verified'] is None

    from benchmarks.beam_candidate_xplane_summary import _device_apply_profile, _fields

    wire = plane('/device:TPU:1', detail=True)
    extent = next(value for tag, value in _fields(wire, (0, len(wire))) if tag == 1)
    detail = _device_apply_profile(wire, extent, detail=True)
    raw = [row for row in detail['raw_device_ops'] if row['op_category'] == 'apply_fusion']
    assert {row['hlo_name'] for row in raw} == {'fusion.90', 'fusion.91'}
    assert len({row['metadata_id'] for row in raw}) == 2
    assert raw[0]['exact_tf_op'].endswith('/paged_final_balance_exchange/while/body:')
    paths = [row for row in detail['device_ops_by_exact_tf_op'] if row['op_category'] == 'apply_fusion']
    assert [(row['clipped_event_sum_seconds'], row['clipped_union_seconds']) for row in paths] == [
        (0.013, 0.007), (0.011, 0.009)]
    assert len({row['exact_tf_op'] for row in paths}) == 2


@pytest.mark.parametrize("mode, status, widths, selected", [
    ("slow", "passed", ["max", 4096, 2048], 4096),
    ("oom", "passed", ["max", 4096, 2048], 4096),
    ("invalid", "capacity_probe_failed", ["max"], None),
    ("underfill", "saturation_not_reached", ["max"], None),
    ("cold", "failed", ["max"], None),
    ("slow_everywhere", "no_working_beam_verified", ["max", 4096, 2048, 1024], None),
])
def test_scale_working_capacity_cli_runs_bounded_numeric_probes(tmp_path, monkeypatch, mode, status, widths, selected):
    from benchmarks import beam_cube555_scale_physical_gate as scale

    (tmp_path / "capacity_worker.py").write_text('''
import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--_capacity-probe", action="store_true", required=True)
parser.add_argument("--beam", required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--parents", type=int)
parser.add_argument("--shards", type=int)
parser.add_argument("--rings", type=int)
parser.add_argument("--final-chunk", type=int)
parser.add_argument("--hbm-budget-bytes", type=int)
parser.add_argument("--history-directory", type=Path)
parser.add_argument("--deadline-seconds", type=int, required=True)
args, rest = parser.parse_known_args()
assert "--dataset" in rest and "--artgor-source" in rest and 0 < args.deadline_seconds <= 30
named = args.beam == "max"
width = 8192 if named else int(args.beam)
profile = (64, 4, 16, 512, 10**9)
if not named:
    assert (args.parents, args.shards, args.rings, args.final_chunk, args.hbm_budget_bytes) == profile
geometry = dict(zip(("parents_per_slot", "shard_count", "rings_per_consume", "final_chunk_width",
                     "device_memory_budget_bytes"), profile, strict=True))
geometry.update(beam_width=width, candidate_pool_slots=2)
mode = os.environ["TPUBS_TEST_CAPACITY_MODE"]
if mode == "slow":
    assert args.history_directory == Path(os.environ["TPUBS_TEST_HISTORY_DIRECTORY"])
report = dict(status="passed", search_status="passed", capacity_plan={"geometry": geometry},
              geometry=geometry, capacity_source="test", input={"state_sha256": "test"},
              model_contract={}, mesh={}, devices=[], runtime_versions={}, solved_overflow_by_rank=[0],
              pool_slots=[[0, "Free"], [None, "Free"]], sampled_frontier_replay={
                  "status": "exact", "replay_matches_frontier_state": True, "published_depth": 8})
layer = dict(full=True, status="published", input_count=width, published_count=width, history_ready=True)
cold = layer | dict(attempted_depth=7, published_depth=7, backend_compile_seconds=[0.1], seconds=90)
warm = layer | dict(attempted_depth=8, published_depth=8, backend_compile_seconds=[],
                    seconds=(width / 1024) ** 2 if mode == "slow_everywhere" else {8192: 4, 4096: 1, 2048: .5}[width])
report["layers"] = [cold] if mode == "cold" else [cold, warm]
if named and mode in ("invalid", "oom", "underfill"):
    report.update(status={"invalid": "failed", "oom": "failed", "underfill": "saturation_not_reached"}[mode],
                  failure_kind="device_hbm_oom" if mode == "oom" else "ValueError")
args.output.mkdir(parents=True)
(args.output / "beam_cube555_scale_physical_gate.json").write_text(json.dumps(report), encoding="utf-8")
raise SystemExit(report["status"] != "passed")
''', encoding="utf-8")
    monkeypatch.setattr(scale, "_CAPACITY_MODULE", "capacity_worker")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.setenv("TPUBS_TEST_CAPACITY_MODE", mode)
    output = tmp_path / "run"

    argv = ["--beam", "max", "--output", str(output), "--dataset", "fixture",
            "--artgor-source", "fixture", "--deadline-seconds", "30"]
    if mode == "slow":
        directory = tmp_path / "history files"
        monkeypatch.setenv("TPUBS_TEST_HISTORY_DIRECTORY", str(directory))
        argv.extend(("--history-directory", str(directory)))
    code = scale.main(argv)

    report = json.loads((output / scale._SCALE_REPORT).read_text(encoding="utf-8"))
    assert code == (0 if status == "passed" else 1)
    assert report["status"] == status
    assert [row["requested_beam_width"] for row in report["probes"]] == widths
    assert report["verified_working_beam_width"] == selected
    assert report["named_beam_width"] == 8192
    if mode == "slow":
        assert [row["throughput_retention"] for row in report["comparisons"]] == [0.5, 1]
    if mode == "cold":
        assert "qualifying warm full layer" in report["error_message"]


def test_scale_capacity_only_classifies_typed_hbm_allocation_failure():
    from jax.errors import JaxRuntimeError

    from benchmarks.beam_cube555_scale_physical_gate import _failure_kind

    message = "RESOURCE_EXHAUSTED: Ran out of memory on HBM, required temporaries exceed available HBM."
    assert _failure_kind(JaxRuntimeError(message), "full_layer", True) == "device_hbm_oom"
    assert _failure_kind(JaxRuntimeError(message), "prepare_scorer", True) == "JaxRuntimeError"
    assert _failure_kind(JaxRuntimeError("RESOURCE_EXHAUSTED: call rate limit"), "full_layer", True) == "JaxRuntimeError"
    assert _failure_kind(ValueError(message), "full_layer", True) == "ValueError"
    # Actual v5e-8 program-load failure: libtpu does not spell out "HBM".
    program_message = (
        "RESOURCE_EXHAUSTED: E0101: RuntimeProgramAllocationFailure:\n"
        "Error loading program 'jit_select_paged_local': Attempting to reserve 4.01G "
        "at the bottom of memory. That was not possible. There are 3.25G free, "
        "0B reserved, and 3.25G reservable.")
    assert _failure_kind(JaxRuntimeError(program_message), "grow_frontier", True) == "device_hbm_oom"
    assert _failure_kind(JaxRuntimeError(program_message), "prepare_scorer", True) == "JaxRuntimeError"
    assert _failure_kind(ValueError(program_message), "grow_frontier", True) == "ValueError"
    assert _failure_kind(MemoryError(program_message), "grow_frontier", True) == "host_memory_error"
    assert _failure_kind(JaxRuntimeError(program_message), "grow_frontier", False) == "resource_exhausted"


def test_scale_capacity_plans_against_actual_prepared_weights_and_smallest_device_limit():
    from benchmarks.beam_cube555_scale_physical_gate import _resolve_capacity_plan
    from tpu_beam_search.beam_search_geometry import plan_permutation_search_geometry

    weights = {"one": np.zeros(128, dtype=np.uint8)}
    expected = plan_permutation_search_geometry(
        rank_count=4, beam_width=8192, move_count=30, state_width=160,
        parents_per_slot=64, shard_count=1, weights_bytes=weights["one"].nbytes)
    limit = expected.known_device_bytes_per_rank
    report = {"memory_before_prepare": [{"stats": {"bytes_limit": value}}
                                       for value in (limit + 200, limit, limit + 100, limit + 100)]}
    args = SimpleNamespace(chips=4, beam="max", parents=64, rings=None, shards=1, final_chunk=None,
                           hbm_budget_bytes=limit + 1000, reuse_frontier=False)
    puzzle = SimpleNamespace(solved=range(150), moves=range(30))

    _resolve_capacity_plan(args, report, puzzle, weights)

    assert (args.beam, args.hbm_budget_bytes, report["capacity_plan"]["weights_bytes"]) == (8192, limit, 128)


def test_scale_capacity_timeout_reaps_live_probe(monkeypatch):
    import subprocess
    import sys

    from benchmarks.beam_cube555_scale_physical_gate import _run_capacity_subprocess

    popen = subprocess.Popen
    children = []

    def remember_probe(*args, **kwargs):
        child = popen(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", remember_probe)
    command = [sys.executable, "-c", "import time; time.sleep(60)"]
    with pytest.raises(subprocess.TimeoutExpired):
        _run_capacity_subprocess(command, 0.1)
    assert len(children) == 1 and children[0].poll() is not None


def test_scale_timing_preserves_cold_prefix_and_extrapolates_only_missing_depths():
    from benchmarks.beam_cube555_scale_physical_gate import report_timing

    def layer(depth, seconds, *, input_count=8, published_count=8, **changes):
        return dict(attempted_depth=depth, published_depth=depth, status="published",
                    input_count=input_count, published_count=published_count, full=True,
                    history_ready=True, backend_compile_seconds=[], seconds=seconds) | changes

    layers = [
        layer(1, 10, input_count=1, published_count=4, full=False, backend_compile_seconds=[8]),
        layer(2, 20, input_count=4, full=False),
        layer(3, 100, backend_compile_seconds=[80]),
        layer(4, 4), layer(5, 6),
        layer(6, 1, paged_phase_profile={}),
        layer(7, 1, candidate_xplane_profile={}),
        layer(8, 1, input_count=4),  # Output-full alone is not a full K -> K layer.
        layer(9, 1, status="error", published_depth=8),
        layer(9, 1),  # A successful retry must not become an ordinary timing sample.
    ]
    report = {"layers": layers, "setup_seconds": 7,
              "geometry": {"beam_width": 8, "history_bytes_per_state": 12}}
    full_layers = [sample for sample in layers if sample["full"]]

    report_timing(report, full_layers, 8)

    assert report["first_depth_seconds_including_compilation"] == 10
    assert report["observed_layer_backend_compile_seconds"] == 88
    assert report["full_layers_seconds"] == 110
    assert report["warm_full_layers"] == 2
    assert report["warm_full_layer_sample_depths"] == [4, 5]
    assert report["warm_full_layer_median_seconds"] == 5
    assert report["ordinary_measured_prefix_depth"] == 5
    assert report["projection"] == {
        "status": "projected", "total_search_depth": 8,
        "ramp_layers": 2, "saturated_layers": 6,
        "measured_ordinary_depths": 5, "measured_ordinary_seconds": 140,
        "extrapolated_full_layers": 3, "wall_seconds": 162,
        "history_storage_scope": "host_ram", "retained_history_bytes_per_state": 12,
        "retained_history_payload_bytes": 720, "retained_file_history_payload_bytes": 0,
        "retained_host_history_payload_bytes": 720,
    }
    assert report["projected_seconds_for_100_full_layers"] == 632

    report_timing(report, full_layers, 4)
    assert report["projection"]["status"] == "measured"
    assert report["projection"]["wall_seconds"] == 141
    assert report["projection"]["extrapolated_full_layers"] == 0
    assert report["projection"]["retained_host_history_payload_bytes"] == 336

    # Tuning occurs before the full attempt. Include it once in wall time,
    # never in synchronized layer samples or a shorter projected prefix.
    report["gather_tuning"] = {"before_depth": 3, "seconds": 17}
    report_timing(report, full_layers, 8)
    assert report["projection"]["wall_seconds"] == 179
    assert report["warm_full_layer_median_seconds"] == 5
    report_timing(report, full_layers, 2)
    assert report["projection"]["wall_seconds"] == 37
    report.pop("gather_tuning")

    # Cold full coverage is still measured, but cannot predict a missing layer.
    report["layers"] = layers[:3]
    report_timing(report, [layers[2]], 3)
    assert report["projection"]["wall_seconds"] == 137
    assert report["warm_full_layer_median_seconds"] is None
    assert report["projected_seconds_for_100_full_layers"] is None
    report_timing(report, [layers[2]], 4)
    assert report["projection"]["status"] == "insufficient_warm_full_layers"
    assert report["projection"]["wall_seconds"] is None
    assert report["projection"]["retained_host_history_payload_bytes"] is None


@pytest.mark.parametrize(("file_backed", "compact"), [
    pytest.param(False, False, id="ram"), pytest.param(True, False, id="disk"),
    pytest.param(True, True, id="compact-disk"),
])
def test_scale_cli_forwards_history_store_and_separates_retention(tmp_path, monkeypatch, file_backed, compact):
    import jax
    import jax.sharding
    import tpu_beam_search
    from benchmarks import beam_cube555_scale_physical_gate as scale
    from tpu_beam_search.beam_history import pack_final_history_word
    from tpu_beam_search.beam_search_geometry import plan_permutation_search_geometry

    monkeypatch.setenv("TPUBS_EXPERIMENTAL_R8_HISTORY", "1" if compact else "0")
    if os.name == "nt":
        tmp_path = type(tmp_path)("\\\\?\\" + str(tmp_path))
    puzzle = SimpleNamespace(solved=np.arange(150, dtype=np.uint8), sha256="fixture",
                             moves=np.tile(np.arange(160, dtype=np.int32), (30, 1)))
    initial = puzzle.solved.copy()
    initial[[0, 1]] = initial[[1, 0]]
    geometry = plan_permutation_search_geometry(
        rank_count=1, beam_width=8, move_count=30, state_width=160,
        parents_per_slot=64, shard_count=1, reuse_frontier=True)
    calls = []

    def initial_depth(start, **kwargs):
        np.testing.assert_array_equal(start, initial)
        calls.append(kwargs)
        raise RuntimeError("initial depth received")

    session = SimpleNamespace(
        _initial_depth=initial_depth, calls=SimpleNamespace(frontier_calls=SimpleNamespace(world_size=1)),
        pool=SimpleNamespace(snapshot=lambda: ((None, "Free"),)),
        final_state_template=SimpleNamespace(history=np.empty((1, 1, 3, 0), np.uint32)))
    device = SimpleNamespace(platform="tpu", id=0, device_kind="CPU CLI spy", coords=(0, 0, 0), core_on_chip=0)
    output = tmp_path / "output"
    history_base = tmp_path / "history files"
    argv = ["--dataset", str(tmp_path), "--artgor-source", str(tmp_path), "--output", str(output),
            "--chips", "1", "--beam", "8", "--reuse-frontier"]
    if file_backed:
        argv.extend(("--history-directory", str(history_base)))

    with monkeypatch.context() as patch:
        patch.setattr(jax, "local_devices", lambda **_: [device])
        patch.setattr(jax.sharding, "Mesh", lambda *_: SimpleNamespace(axis_names=("core",), shape={"core": 1}))
        patch.setattr(jax.sharding, "NamedSharding", lambda *_: None)
        patch.setattr(scale, "report_memory", lambda *_: None)
        patch.setattr(scale, "load_puzzle", lambda *_args, **_kwargs: puzzle)
        patch.setattr(scale, "make_scrambled_task", lambda *_args, **_kwargs: (SimpleNamespace(initial_state=initial), None))
        patch.setattr(scale, "sha256_file", lambda *_: "fixture")
        patch.setattr(scale, "_prepare_cube555_scorer", lambda *_args, **_kwargs: (None, {}))
        patch.setattr(tpu_beam_search, "prepare_permutation_search",
                      lambda *_args, **_kwargs: SimpleNamespace(_session=session, geometry=geometry))
        assert scale.main(argv) == 1  # Stop after the actual initial-publication consumer.

    report = json.loads((output / scale._SCALE_REPORT).read_text(encoding="utf-8"))
    assert report["error_message"] == "initial depth received"
    assert report["failure_stage"] == "initialize_search"
    assert len(calls) == 1
    if file_backed:
        history = calls[0]["history"]
        assert history.directory.parent == history_base.resolve()
        assert history.directory != history_base.resolve()
    else:
        assert calls == [{}]
        history = RankHistoryStore(world_size=1)

    transport = 4 if compact else 12
    retained = 4 if compact else (5 if file_backed else 12)
    assert report["geometry"]["history_bytes_per_state"] == transport
    assert report["geometry"]["history_transport_bytes_per_state"] == transport
    assert report["geometry"]["history_retained_bytes_per_state"] == retained
    report.update(setup_seconds=7, layers=[dict(
        attempted_depth=1, published_depth=1, status="published", full=True,
        input_count=8, published_count=8, history_ready=True, backend_compile_seconds=[], seconds=3)])
    scale.report_timing(report, report["layers"], 2)
    assert report["projection"]["wall_seconds"] == 13
    assert report["projection"]["retained_history_payload_bytes"] == 16 * retained
    assert report["projection"]["retained_host_history_payload_bytes"] == (0 if file_backed else 16 * retained)
    assert report["projection"]["retained_file_history_payload_bytes"] == (16 * retained if file_backed else 0)

    records = np.asarray([[0, 1], [0, 0], [0, 0]], np.uint32)
    if compact:
        records = pack_final_history_word(records[0], records[2], world_size=1)[None, :]
    records = jax.device_put(records, jax.devices("cpu")[0])
    accepted = history._stage_checked_device_layer(
        (records,), target_counts=(2,), depth=0, previous_counts=(2,), move_count=30)
    accepted.wait_for_transfers()
    scale.report_history_storage(report, accepted)
    assert report["history_storage"]["retained_on_disk_bytes"] == (2 * retained if file_backed else 0)
    if file_backed:
        # A later canonical read can create a wide sidecar; actual accounting includes it.
        accepted._layers[0][0].resolve()
        (history_base / "other-search-file").write_bytes(b"not this accepted store")
        scale.report_history_storage(report, accepted)
        assert report["history_storage"]["retained_on_disk_bytes"] == 2 * (retained + 12)
        assert report["history_storage"]["retained_on_disk_files"] == 2


def _three_cycle_puzzle():
    return Puzzle(
        move_names=("f0", "-f0"),
        solved=np.asarray([0, 1, 2], dtype=np.uint8),
        moves=np.asarray([[1, 2, 0], [2, 0, 1]], dtype=np.int32),
        inverse=np.asarray([1, 0], dtype=np.int32),
        sha256="0" * 64,
    )


def test_find_solution_within_depth_returns_shortest_forward_moves():
    puzzle = _three_cycle_puzzle()
    initial = puzzle.solved[puzzle.moves[0]]

    moves = find_solution_within_depth(puzzle, initial, max_depth=2)

    assert moves == (1,)
    replay = replay_move_sequence(initial, puzzle.moves, moves, puzzle.solved)
    assert replay.reached_goal


def test_find_solution_within_depth_returns_empty_path_for_goal():
    puzzle = _three_cycle_puzzle()

    assert find_solution_within_depth(
        puzzle, puzzle.solved, max_depth=2
    ) == ()


def test_find_solution_within_depth_respects_depth_limit():
    puzzle = _three_cycle_puzzle()
    initial = puzzle.solved[puzzle.moves[0]]

    assert find_solution_within_depth(
        puzzle, initial, max_depth=0
    ) is None


def test_load_competition_task_reads_state_and_recovers_shallow_solution(tmp_path):
    puzzle = _three_cycle_puzzle()
    initial = puzzle.solved[puzzle.moves[0]]
    test_csv = tmp_path / "test.csv"
    test_csv.write_text(
        "initial_state_id,initial_state\n"
        + "7,\"" + ",".join(map(str, initial.tolist())) + "\"\n",
        encoding="utf-8",
    )

    task = load_competition_task(
        test_csv, puzzle, initial_state_id=7, solution_depth=2
    )

    assert task.initial_state_id == 7
    assert np.array_equal(task.initial_state, initial)
    assert task.known_solution == (1,)


def test_make_scrambled_task_builds_deterministic_replayable_reverse_path():
    puzzle = _three_cycle_puzzle()

    task_a, scramble_a = make_scrambled_task(
        puzzle, scramble_depth=7, seed=23)
    task_b, scramble_b = make_scrambled_task(
        puzzle, scramble_depth=7, seed=23)

    assert task_a.initial_state_id == -1
    assert np.array_equal(task_a.initial_state, task_b.initial_state)
    assert scramble_a == scramble_b
    assert len(scramble_a) == len(task_a.known_solution) == 7
    assert task_a.known_solution == tuple(
        int(puzzle.inverse[move]) for move in reversed(scramble_a))
    replay = replay_move_sequence(
        task_a.initial_state, puzzle.moves, task_a.known_solution, puzzle.solved)
    assert replay.reached_goal


def test_numpy_score_keys_match_donor_round_to_nearest_even_contract():
    scores = np.asarray([[-0.25, 0.5 / 1024, 1.5 / 1024, 300.25]], np.float32)

    assert numpy_score_keys(scores).tolist() == [[0, 0, 2, 307200]]


@pytest.mark.parametrize(
    "beam_count,frontier_capacity,resident_reserve,parents_per_slot,s4_readiness",
    [
        (4097, 8192, 128, 128, (32693, 1024)),
        (4097, 8192, 128, 192, (32655, 2048)),
        (16384, 8192, 128, 192, (32655, 2048)),
        (1_000_000, 262144, 4096, 192, (32655, 4096)),
    ],
)
def test_scale_geometry_uses_rank_and_owner_shard_reserves(
    beam_count, frontier_capacity, resident_reserve, parents_per_slot, s4_readiness
):
    import benchmarks.beam_candidate_donor_default_physical_gate as donor_gate

    geometry = model_gate.resolve_search_geometry(
        donor_gate,
        beam_count=beam_count,
        parents_per_slot=parents_per_slot,
    )

    assert geometry.frontier_capacity == frontier_capacity
    assert geometry.resident_reserve == resident_reserve
    assert geometry.max_live_candidates == parents_per_slot * 30
    assert geometry.receive_capacity == 3 * geometry.max_live_candidates
    assert geometry.required_capacity == 4 * geometry.max_live_candidates
    assert geometry.bank_capacity == 32768
    assert (geometry.s4_clean_ready_threshold, geometry.s4_dirty_trigger) == s4_readiness
    assert geometry.free_after_resident_reserve == (
        32768 - geometry.required_capacity - resident_reserve
    )
    assert geometry.stream3_call_kwargs() == {
        "candidate_capacity": 8192,
        "receive_capacity": 3 * geometry.max_live_candidates,
        "bank_capacity": 32768,
        "resident_reserve": resident_reserve,
    }


def test_working_model_gate_uses_donor_periodic_threshold_cadence():
    import benchmarks.beam_candidate_donor_default_physical_gate as donor_gate

    geometry = model_gate.resolve_search_geometry(
        donor_gate, beam_count=4097, parents_per_slot=192)
    assert model_gate.resolve_stream3_period(donor_gate, geometry) == 128

    pressure_only_period = model_gate.resolve_stream3_period(
        donor_gate, geometry, pressure_only=True)
    ring_epochs = (
        geometry.frontier_capacity
        + geometry.parents_per_slot * geometry.slot_count - 1
    ) // (geometry.parents_per_slot * geometry.slot_count)
    assert pressure_only_period == ring_epochs * donor_gate.SHARD_COUNT + 1


def test_k1m_wide_ring_keeps_full_receive_reservation():
    from dataclasses import replace

    import benchmarks.beam_candidate_donor_default_physical_gate as donor_gate
    from tpu_beam_search.beam_stream3_capacity import make_stream3_capacity_plan

    geometry = model_gate.resolve_search_geometry(
        donor_gate, beam_count=1_048_576, parents_per_slot=512)
    assert model_gate.ring_count_for_frontier((262144,) * 4, geometry) == 512
    assert geometry.max_live_candidates == 15360
    assert geometry.stream3_call_kwargs() == {
        'candidate_capacity': 16384,
        'receive_capacity': 46080,
        'bank_capacity': 65536,
        'resident_reserve': 4096,
    }
    assert geometry.free_after_resident_reserve == 0
    limits = replace(geometry, resident_reserve=geometry.resident_reserve + 1)
    with pytest.raises(ValueError, match='resident reserve'):
        make_stream3_capacity_plan(
            rank_count=limits.rank_count, max_live_candidates=limits.max_live_candidates,
            **limits.stream3_call_kwargs())


def test_stream3_reservation_report_uses_owner_shard_reserve():
    import benchmarks.beam_candidate_donor_default_physical_gate as donor_gate

    geometry = model_gate.resolve_search_geometry(
        donor_gate, beam_count=4097, parents_per_slot=192)
    report = model_gate.stream3_reservation_report(geometry)

    assert report['resident_reserve'] == geometry.resident_reserve == 128
    assert report['resident_reserve'] != 4097
    assert report['bank_capacity'] == geometry.bank_capacity


def test_ring_count_uses_the_configured_parent_window():
    geometry = SimpleNamespace(parents_per_slot=192, slot_count=1)

    assert model_gate.ring_count_for_frontier((768, 0, 0, 0), geometry) == 4
    assert model_gate.ring_count_for_frontier((769, 0, 0, 0), geometry) == 5


def test_resmlpq_dense_work_counts_live_parents_only_after_depth_publication():
    def dense(input_width, output_width):
        return SimpleNamespace(weight=SimpleNamespace(shape=(input_width, output_width)))

    hidden = SimpleNamespace(dense=dense(1024, 1024))
    weights = SimpleNamespace(
        input=SimpleNamespace(dense=dense(3600, 1024)),
        residuals=(SimpleNamespace(first=hidden, second=hidden),) * 10,
        output=dense(1024, 30),
    )
    per_parent = model_gate.resmlpq_dense_flops_per_parent(weights)
    assert per_parent == 49_377_280
    inputs = dict(live_parents=1_048_576, flops_per_parent=per_parent, elapsed_seconds=0.8)
    result = model_gate.completed_layer_dense_metrics(status="published", **inputs)
    assert result["useful_dense_scorer_flops"] == 51_775_830_753_280
    assert result["whole_layer_equivalent_useful_dense_tflops"] == pytest.approx(64.71978844)
    assert model_gate.completed_layer_dense_metrics(status="stop", **inputs) == {
        "useful_dense_scorer_flops": None,
        "whole_layer_equivalent_useful_dense_tflops": None,
    }


def test_isolated_scorer_times_completion_and_excludes_first_call(monkeypatch, tmp_path):
    import jax

    states = np.zeros((8, 150), np.uint8)
    weights = object()
    scores = np.zeros((8, 30), np.float32)
    keys = (np.arange(scores.size, dtype=np.uint32) + 65536).reshape(scores.shape)
    dump = tmp_path / "scorer_keys.u32le"
    keyed_output = keys, np.asarray([[0, 0xffffffff]], dtype=np.uint32)
    now, waits = 0.0, []
    elapsed = iter([7.0, 6.0, 4.0, 1.0, 2.0, 3.0, 8.0, 7.0, 5.0, 4.0, 5.0, 6.0])

    def engine(actual_states, actual_weights):
        assert actual_states is states and actual_weights is weights
        assert waits[0] == "inputs"
        return scores

    def quantize(actual_scores):
        assert actual_scores is scores
        return keyed_output

    def block(value):
        nonlocal now
        if value is scores:
            waits.append("scores")
            now += next(elapsed)
        elif value is keyed_output:
            waits.append("keys_and_status")
            now += next(elapsed)
        else:
            assert value[0] is states and value[1] is weights
            waits.append("inputs")
            now += 10.0
        return value

    monkeypatch.setattr(jax, "block_until_ready", block)
    monkeypatch.setattr(model_gate.time, "perf_counter", lambda: now)

    def compare_after_timing(reference, candidate, *, top_k):
        assert waits == ["inputs"] + ["scores"] * 6 + ["keys_and_status"] * 6
        return compare_score_rankings(reference, candidate, top_k=top_k)

    monkeypatch.setattr(model_gate, "compare_score_rankings", compare_after_timing)
    metrics = model_gate.measure_resident_scorer(
        engine, states, weights, flops_per_parent=25, nominal_dense_peak_tflops=10,
        warmups=2, samples=3, score_key_call=quantize, score_key_dump=dump,
        native_reference_keys=keys.copy(), diagnostic_top_k=4)

    assert waits == ["inputs"] + ["scores"] * 6 + ["keys_and_status"] * 6
    assert metrics["first_call_synchronized_seconds"] == 7.0
    assert metrics["synchronized_sample_seconds"] == [1.0, 2.0, 3.0]
    assert metrics["median_synchronized_seconds"] == 2.0
    assert metrics["useful_dense_flops_per_call"] == 200
    assert metrics["useful_dense_tflops"] == pytest.approx(1e-10, rel=1e-12)
    assert metrics["fraction_of_nominal_dense_peak"] == pytest.approx(1e-11, rel=1e-12)
    keyed = metrics["with_score_keys"]
    assert keyed["first_call_scorer_prewarmed"] is True
    assert keyed["first_call_synchronized_seconds"] == 8.0
    assert keyed["synchronized_sample_seconds"] == [4.0, 5.0, 6.0]
    assert keyed["median_synchronized_seconds"] == 5.0
    assert keyed["output_dtype"] == "uint32"
    assert keyed["useful_dense_tflops"] == pytest.approx(4e-11, rel=1e-12)
    assert dump.read_bytes()[:8] == b"\x00\x00\x01\x00\x01\x00\x01\x00"
    np.testing.assert_array_equal(np.fromfile(dump, dtype="<u4").reshape(keys.shape), keys)
    assert keyed["key_dump"]["sha256"] == model_gate.sha256_file(dump)
    assert keyed["native_cuda_comparison"]["top_k_overlap_count"] == 4


def test_isolated_scorer_keys_use_production_rounding_padding_and_local_status():
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    devices = jax.devices("cpu")[:4]
    mesh = Mesh(np.asarray(devices), ("core",))
    sharding = NamedSharding(mesh, P("core", None))
    scores = np.zeros((3 * len(devices), 30), dtype=np.float32)
    scores[:, :4] = [-1.0, 0.5 / 1024, 1.5 / 1024, 301.0]
    scores[:, 4] = np.arange(1, len(scores) + 1, dtype=np.float32)
    scores[-1, 5] = np.nan

    quantize = model_gate.make_resident_score_key_call(
        mesh, score_scale=1024, score_max_q=300.0, score_bins=307201, interpret=True)
    keys, status = quantize(jax.device_put(scores, sharding))

    expected_keys = np.zeros_like(scores, dtype=np.uint32)
    expected_keys[:, :4] = [0, 0, 2, 307200]
    expected_keys[:, 4] = np.arange(1, len(scores) + 1, dtype=np.uint32) * 1024
    expected_keys[-1, 5] = 307200
    expected_status = np.tile(np.asarray([0, 0xffffffff], np.uint32), (len(devices), 1))
    expected_status[-1] = [1, 65]
    np.testing.assert_array_equal(keys, expected_keys)
    np.testing.assert_array_equal(status, expected_status)


@pytest.mark.parametrize("precision", [None, "cuda_fp16_reference"])
def test_scorer_only_cli_uses_a_standalone_entry_without_donor_sources(monkeypatch, capsys, precision):
    def profile(**kwargs):
        assert kwargs["parents"] == 65536
        assert kwargs["seed"] == 17
        assert kwargs["scorer_frontier"].name == "frontier.bin"
        assert kwargs["dump_scorer_keys"]
        assert kwargs["native_scorer_keys"].name == "cuda.u32"
        assert kwargs["native_scorer_probe_receipt"].name == "receipt.json"
        assert kwargs["cuda_driver_max_sm_clock_mhz"] == 2100
        assert kwargs["diagnostic_top_k"] == 20
        assert kwargs["scorer_precision"] == (precision or "bf16")
        return {"status": "isolated_tpu_scorer_complete", "isolated_tpu_scorer": {}}

    monkeypatch.setattr(model_gate, "run_isolated_scorer_profile", profile)
    args = [
        "--scorer-only", "--dataset", "data", "--artgor-source", "artgor",
        "--checkpoint", "checkpoint.pt", "--output", "run", "--diagnostic-parents", "65536",
        "--seed", "17", "--scorer-frontier", "frontier.bin", "--dump-scorer-keys",
        "--native-scorer-keys", "cuda.u32", "--native-scorer-probe-receipt", "receipt.json",
        "--native-cuda-driver-max-sm-clock-mhz", "2100",
        "--diagnostic-top-k", "20",
    ]
    if precision is not None:
        args += ["--scorer-precision", precision]
    model_gate.main(args)
    assert "isolated_tpu_scorer_complete" in capsys.readouterr().out


def test_scorer_profile_reads_native_calibration_rows_in_order(tmp_path):
    import hashlib

    path = tmp_path / "frontier.bin"
    packed = np.zeros((4, 160), np.uint8)
    packed[:, :150] = np.arange(600, dtype=np.uint8).reshape(4, 150)
    packed.tofile(path)
    logical, padded_sha256 = model_gate.load_native_scorer_frontier(path, 4)
    np.testing.assert_array_equal(logical, packed[:, :150])
    assert logical.flags.c_contiguous
    assert padded_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()

    with pytest.raises(ValueError, match="160-byte row"):
        model_gate.load_native_scorer_frontier(path, 8)
    packed[2, 158] = 3
    packed.tofile(path)
    with pytest.raises(ValueError, match="padding must be zero"):
        model_gate.load_native_scorer_frontier(path, 4)


def test_native_cuda_scorer_keys_check_payload_corpus_and_probe(tmp_path):
    import json

    path = tmp_path / "native.u32"
    sidecar = path.with_suffix(".json")
    receipt = tmp_path / "receipt.json"
    keys = np.asarray([[12, 10, 10], [10, 20, 10]], dtype="<u4")
    keys.tofile(path)
    padded_sha256, checkpoint_sha256, manifest_sha256 = "a" * 64, "b" * 64, "c" * 64
    metadata = {
        "backend": "libtorch", "shape": [2, 3], "dtype": "<u4", "numeric_error": 0,
        "layout": "parent-major, manifest move order", "corpus_sha256": padded_sha256,
        "probe_manifest_sha256": manifest_sha256, "key_bytes": keys.nbytes,
        "keys_sha256": model_gate.sha256_file(path),
    }
    move_names = ("f0", "-f0", "d0")
    probe = {
        "probe_manifest_sha256": manifest_sha256,
        "corpus_sha256": padded_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "action_names": list(move_names),
    }
    receipt.write_text(json.dumps(probe), encoding="utf-8")
    sidecar.write_text(json.dumps(metadata), encoding="utf-8")
    args = {
        "parents": 2, "move_names": move_names, "padded_corpus_sha256": padded_sha256,
        "checkpoint_sha256": checkpoint_sha256,
    }

    actual, reference = model_gate.load_native_scorer_keys(path, **args)
    np.testing.assert_array_equal(actual, keys)
    assert reference["verified_checkpoint_sha256"] is None
    actual, reference = model_gate.load_native_scorer_keys(
        path, **args, prepared_probe_receipt=receipt)
    np.testing.assert_array_equal(actual, keys)
    assert reference["verified_checkpoint_sha256"] == checkpoint_sha256

    with pytest.raises(ValueError, match="different padded calibration corpus"):
        model_gate.load_native_scorer_keys(
            path, **(args | {"padded_corpus_sha256": "d" * 64}))
    with pytest.raises(ValueError, match="different checkpoint"):
        model_gate.load_native_scorer_keys(
            path, **(args | {"checkpoint_sha256": "e" * 64}), prepared_probe_receipt=receipt)
    with pytest.raises(ValueError, match="different move order"):
        model_gate.load_native_scorer_keys(
            path, **(args | {"move_names": move_names[::-1]}), prepared_probe_receipt=receipt)

    for update, message in (
        ({"shape": [3, 2]}, "expected shape"),
        ({"dtype": ">u4"}, "little-endian"),
        ({"numeric_error": 1}, "numeric guard"),
        ({"move_names": list(reversed(move_names))}, "different move order"),
        ({"keys_sha256": "f" * 64}, "metadata digest"),
    ):
        sidecar.write_text(json.dumps(metadata | update), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            model_gate.load_native_scorer_keys(path, **args)


def test_native_scorer_timing_uses_matched_host_scope_and_clock_reference(tmp_path):
    import json

    # Identity, precision and samples from the retained 131072-parent CUDA
    # capture. The all-zero keys below stand in for its file payload in CI.
    parents, dense_flops_per_parent = 131072, 49377280
    move_names = [name for face in "frd" for i in range(5)
                  for name in (f"{face}{i}", f"-{face}{i}")]
    path = tmp_path / "timed.u32"
    keys = np.zeros((parents, 30), dtype="<u4")
    keys.tofile(path)
    metadata = {
        "backend": "libtorch",
        "dtype": "<u4",
        "layout": "parent-major, manifest move order",
        "shape": [parents, 30],
        "key_bytes": keys.nbytes,
        "keys_sha256": model_gate.sha256_file(path),
        "numeric_error": 0,
        "checkpoint_sha256": "2b540c3e396f7fb5710ccc44201a698740df1761495ee4059be706374e8e5ac2",
        "corpus_sha256": "7031492ef2623496d7a38136444dedb62cacd88486647fe92b86dd4ede84a43a",
        "model_manifest_sha256": "671bcb5b0a1425c77d0f76140044418a94c98833d3f424aff1714a64d17a1118",
        "puzzle_info_sha256": "01c616cb943d574d1b63109f350b30c7710656e53e2a5eaebb5d50ed0e495ff0",
        "move_names": move_names,
        "device": {
            "chip_count": 1, "compute_capability": [8, 6], "sm_count": 40,
            "max_sm_clock_khz": 1290000,
        },
        "precision": {"feature_body": "fp16", "head_operand_dtype": "float32"},
        "timing": {
            "endpoint": "device-resident full-corpus score keys and numeric guard",
            "warmup_count": 5,
            "synchronized_sample_seconds": [
                0.391052, 0.3973035, 0.3822703, 0.3630476, 0.365206, 0.3677039,
                0.3695534, 0.3722308, 0.3639632, 0.3587926, 0.3553893, 0.3506854,
            ],
            "cuda_event_sample_seconds": [0.397259765625, 0.36516250610351564, 0.3506431884765625],
        },
    }
    path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8-sig")
    _, reference = model_gate.load_native_scorer_keys(
        path, padded_corpus_sha256=metadata["corpus_sha256"],
        checkpoint_sha256=metadata["checkpoint_sha256"], parents=parents, move_names=move_names)

    tpu = {
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "puzzle_info_sha256": metadata["puzzle_info_sha256"],
        "move_names": move_names,
        "devices": [{"id": i, "kind": "TPU v5 lite"} for i in range(4)],
        "input": {"padded_file_sha256": metadata["corpus_sha256"], "live_parents": parents},
        "model_contract": {"useful_dense_scorer_flops_per_parent": dense_flops_per_parent},
        "isolated_tpu_scorer": {
            "dense_operand_dtype": "bfloat16",
            "nominal_dense_peak_source": "https://docs.cloud.google.com/tpu/docs/v5e",
            "with_score_keys": {
                "timing_endpoint": "device-resident full-corpus score keys and rank-local numeric status",
                "output_shape": [parents, 30], "output_dtype": "uint32",
                "warmup_count": 5, "synchronized_sample_seconds": [0.06, 0.05, 0.04],
                "useful_dense_flops_per_call": 6471978844160,
                "nominal_dense_peak_tflops": 788,
            },
        },
    }
    measured = model_gate.compare_native_scorer_timings(tpu, reference, cuda_driver_max_sm_clock_mhz=2100)
    assert measured["status"] == "comparable"
    assert measured["cuda"]["median_synchronized_seconds"] == pytest.approx(0.36645495)
    assert measured["cuda"]["useful_dense_tflops"] == pytest.approx(17.6610490)
    assert measured["cuda"]["dense_reference_peak_tflops"] == pytest.approx(43.008)
    assert measured["cuda"]["fraction_of_dense_reference_peak"] == pytest.approx(0.41064567)
    assert measured["cuda"]["sampled_sm_clock_mhz"] is None
    assert measured["tpu"]["chip_count"] == 4
    assert measured["tpu"]["useful_dense_tflops"] == pytest.approx(129.4395768832)
    assert measured["tpu"]["fraction_of_dense_reference_peak"] == pytest.approx(0.1642634237)
    assert measured["tpu_over_cuda_useful_dense_throughput"] == pytest.approx(7.329099)

    missing_clock = model_gate.compare_native_scorer_timings(tpu, reference)
    assert missing_clock["cuda"]["dense_reference_peak_tflops"] is None
    assert missing_clock["tpu_over_cuda_fraction_of_dense_reference_peak"] is None

    boards = [{"ordinal": rank, "uuid": f"fixture-gpu-{rank}", "name": "NVIDIA A100-SXM4-40GB",
               "compute_capability": [8, 0], "sm_count": 108} for rank in range(4)]
    device_group = dict(reference, device={"chip_count": 4, "boards": boards})
    group = model_gate.compare_native_scorer_timings(tpu, device_group)
    assert group["cuda"]["dense_reference_peak_tflops"] == 1248
    assert group["cuda"]["fraction_of_dense_reference_peak"] == pytest.approx(17.6610490 / 1248)
    boards[2]["sm_count"] = 14
    assert model_gate.compare_native_scorer_timings(tpu, device_group)["failed_conditions"] == ["cuda_dense_peak"]

    bf16 = dict(reference, precision={
        "feature_body": "bf16",
        "body_cublas_allows_reduced_bf16_accumulation": False,
        "head_operand_dtype": "float32",
        "head_cublas_allows_tf32": False,
        "head_output_dtype_before_key": "bfloat16",
    })
    measured_bf16 = model_gate.compare_native_scorer_timings(tpu, bf16, cuda_driver_max_sm_clock_mhz=2100)
    assert measured_bf16["status"] == "comparable"
    assert measured_bf16["cuda"]["dense_reference_peak_tflops"] == measured["cuda"]["dense_reference_peak_tflops"]
    assert "BF16" in measured_bf16["cuda"]["dense_reference_peak_basis"]
    bf16["precision"]["head_output_dtype_before_key"] = "float32"
    assert model_gate.compare_native_scorer_timings(tpu, bf16)["failed_conditions"] == ["precision"]

    bad = dict(reference, timing={"endpoint": "CUDA event only"}, shape=[parents - 1, 30])
    mismatch = model_gate.compare_native_scorer_timings(tpu, bad, cuda_driver_max_sm_clock_mhz=2100)
    assert mismatch == {
        "status": "incomparable",
        "failed_conditions": [
            "resident_key_endpoints", "useful_dense_workload", "cuda_synchronized_samples",
        ],
    }


def test_score_ranking_diagnostics_report_key_and_topk_changes():
    reference = np.asarray([[12, 10, 10], [10, 20, 10]], np.uint32)
    candidate = np.asarray([[8, 10, 12], [10, 20, 10]], np.uint32)

    report = compare_score_rankings(reference, candidate, top_k=2)

    assert report["score_key_mismatches"] == 2
    assert report["max_abs_score_key_delta"] == 4
    assert report["abs_score_key_delta_percentiles"]["p50"] == 0
    assert report["best_move_agreement_count"] == 1
    assert report["top_k_overlap_count"] == 1
    assert report["top_k_order_agreement_count"] == 0
    assert report["reference_cutoff"] == {
        "kth": {"score_key": 10, "candidate_ordinal": 2},
        "k_plus_one": {"score_key": 10, "candidate_ordinal": 3},
        "score_key_gap": 0,
    }
    assert report["candidate_cutoff"]["kth"] == {"score_key": 10, "candidate_ordinal": 1}
    assert compare_score_rankings(reference, reference, top_k=100)["candidate_cutoff"] == {
        "kth": {"score_key": 20, "candidate_ordinal": 4},
        "k_plus_one": None,
        "score_key_gap": None,
    }


def test_profile_settings_separate_xplane_and_frontier_artifact_capture():
    resolve = model_gate.resolve_profile_capture_settings

    assert resolve(None) == (False, False, True)
    assert resolve("profile", capture_xplane=False) == (True, False, False)
    assert resolve(
        "profile", capture_xplane=True,
        dump_full_frontier_history=True,
    ) == (True, True, True)
    with pytest.raises(ValueError, match="requires profile_dir"):
        resolve(None, capture_xplane=True)


def test_warm_profile_keeps_only_untraced_layers_with_full_input_and_output():
    def depth(index, *, trace=False, status="published", input_count=16, output_count=16):
        return dict(attempted_depth=index, trace_captured=trace, status=status,
                    input_frontier_count=input_count, total_count=output_count)

    records = [depth(1, input_count=4), depth(2), depth(3, trace=True),
               depth(4, output_count=15), depth(5), depth(6, status="error")]

    samples = model_gate.saturated_untraced_profile_records(records, 16)

    assert [sample["attempted_depth"] for sample in samples] == [2, 5]


def test_compact_failure_controls_keep_ring_epoch_rank_and_shard_identity():
    live = np.zeros((4, 1, 128), dtype=np.uint32)
    live[:, 0, 0] = [3, 0, 2, 1]
    ring_error = np.zeros((4, 2, 128), dtype=np.uint32)
    batch_error = np.zeros((4, 2, 128), dtype=np.uint32)
    ring_error[2, 0, 0] = 1
    batch_error[1, 1, 0] = 23

    ring_summary = model_gate.compact_candidate_ring_control_summary(
        ring_index=23,
        live_count=live,
        ring_error=ring_error,
        batch_error=batch_error,
    )

    assert ring_summary["ring_index"] == 23
    assert ring_summary["rank_live_candidates"] == [3, 0, 2, 1]
    assert ring_summary["rank_error"][2] == [1, 0]
    assert ring_summary["rank_batch_error"][1] == [0, 23]
    with pytest.raises(ValueError, match="invalid rank-local ABI"):
        model_gate.compact_candidate_ring_control_summary(
            ring_index=23, live_count=live[:, 0, :1],
            ring_error=ring_error, batch_error=batch_error,
        )

    round_error = np.zeros((4, 1, 128), dtype=np.uint32)
    round_stop = np.zeros_like(round_error)
    controls = np.zeros((4, 64, 8, 128), dtype=np.uint32)
    round_error[2, 0, 0] = 1
    controls[2, 17, 7, 0] = 1
    terminal = model_gate.compact_terminal_error_control_summary(
        round_error=round_error,
        round_stop=round_stop,
        stream_controls=controls,
    )

    assert terminal["round_error_by_rank"] == [0, 0, 1, 0]
    assert terminal["stream_controls_lane0_by_rank_shard"][2][17][7] == 1
    with pytest.raises(ValueError, match="invalid rank-local ABI"):
        model_gate.compact_terminal_error_control_summary(
            round_error=np.zeros((4, 2, 128), dtype=np.uint32),
            round_stop=np.zeros((4, 2, 128), dtype=np.uint32),
            stream_controls=controls,
        )


def test_search_session_run_depth_uses_the_wrapped_producer_callable(monkeypatch):
    from tpu_beam_search import beam_depth_driver

    class FrontierCalls(NamedTuple):
        producer: object

    class Calls(NamedTuple):
        frontier_calls: FrontierCalls
        final_depth_call: object

    original = lambda: "original"
    wrapped = lambda: "wrapped"
    session = beam_depth_driver.ShardedSearchSession(
        calls=Calls(FrontierCalls(original), object()),
        pool=object(),
        round_state_template=object(),
        final_state_template=object(),
        weights=object(),
        generators=object(),
        central=object(),
        zobrist=object(),
        beam=object(),
        force=object(),
        neutral=object(),
        parents_per_slot=192,
        slot_count=1,
    )

    updated_calls = model_gate.bind_search_session_producer(session, wrapped)
    received = {}

    def record_run_depth(*args, **kwargs):
        received["frontier_calls"] = args[1]
        return "result"

    monkeypatch.setattr(beam_depth_driver, "run_sharded_beam_depth", record_run_depth)
    assert session.run_depth("frontier", "round-state") == "result"

    assert session.calls is updated_calls
    assert received["frontier_calls"] is session.calls.frontier_calls
    assert received["frontier_calls"].producer is wrapped


def test_make_zobrist_table_is_full_width_deterministic_uint32():
    first = make_zobrist_table(state_width=150, seed=41)
    second = make_zobrist_table(state_width=150, seed=41)
    other = make_zobrist_table(state_width=150, seed=42)

    assert first.shape == (4, 150 * 150)
    assert first.dtype == np.uint32
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)

    padded = make_zobrist_table(
        state_width=160, class_count=150, active_positions=150, seed=41)
    assert padded.shape == (4, 160 * 150)
    assert not padded.reshape(4, 160, 150)[:, 150:, :].any()


def test_published_frontier_audit_checks_every_history_row_and_depth_one_set():
    puzzle = _three_cycle_puzzle()
    initial = puzzle.solved.copy()
    children = np.stack((initial[puzzle.moves[0]], initial[puzzle.moves[1]]))
    history = RankHistoryStore(world_size=2)
    history.append_all_rank_layer(
        (
            ((0, HistoryEntry(0, 0x100)), (1, HistoryEntry(0, 0x101))),
            (),
        ),
        target_counts=(2, 0),
        depth=0,
    )
    published = SimpleNamespace(
        depth=1,
        frontiers=(children, np.zeros((1, 3), dtype=np.uint8)),
        counts=(2, 0),
        history=history,
    )

    summary, artifact = model_gate.audit_published_frontier_history(
        published, initial_state=initial, puzzle=puzzle)

    assert summary["history_replay_exact"]
    assert summary["history_replay_count"] == 2
    assert summary["first_depth_cpu_set_exact"]
    assert summary["frontier_unique_state_count"] == 2
    assert artifact["frontier_states"].shape == (2, 3)
    assert artifact["history_parent_indices"].tolist() == [0, 0]
    # The route carries the S3 owner (rank 1), while final balancing published
    # both records on rank 0. History replay follows source rank and move only.
    assert artifact["history_route_packed"].tolist() == [0x100, 0x101]


def test_published_frontier_audit_replays_parent_chain_at_depth_two():
    puzzle = _three_cycle_puzzle()
    initial = puzzle.solved.copy()
    first = initial[puzzle.moves[0]]
    second = first[puzzle.moves[0]]
    history = RankHistoryStore(world_size=1)
    history.append_rank_layer(0, ((0, HistoryEntry(0, 0)),), target_count=1)
    history.append_rank_layer(0, ((0, HistoryEntry(0, 0)),), target_count=1)
    published = SimpleNamespace(
        depth=2,
        frontiers=(second[None, :],),
        counts=(1,),
        history=history,
    )

    summary, artifact = model_gate.audit_published_frontier_history(
        published, initial_state=initial, puzzle=puzzle)

    assert summary["history_replay_exact"]
    assert summary["history_replay_count"] == 1
    assert summary["first_depth_cpu_set_exact"] is None
    assert artifact["frontier_states"].tolist() == [second.tolist()]


def test_compact_profile_sample_replays_published_route_without_frontier_dump():
    puzzle = _three_cycle_puzzle()
    initial = puzzle.solved.copy()
    child = initial[puzzle.moves[0]]
    history = RankHistoryStore(world_size=2)
    history.append_all_rank_layer(
        ((), ((0, HistoryEntry(0, 0)),)),
        target_counts=(0, 1),
        depth=0,
    )
    published = SimpleNamespace(
        depth=1,
        frontiers=(np.zeros((1, 3), np.uint8), child[None, :]),
        counts=(0, 1),
        history=history,
    )

    sample = model_gate.compact_published_history_sample(
        published, initial_state=initial, puzzle=puzzle)

    assert sample["rank"] == 1
    assert sample["index"] == 0
    assert sample["moves"] == [0]
    assert sample["route_chain"] == [{
        "layer": 1,
        "target_rank": 1,
        "target_index": 0,
        "source_rank": 0,
        "s3_owner": 0,
        "parent_index": 0,
        "move_id": 0,
    }]
    assert sample["replay_matches_frontier_state"]


def test_published_frontier_audit_rejects_history_that_generates_another_state():
    puzzle = _three_cycle_puzzle()
    initial = puzzle.solved.copy()
    children = np.stack((initial[puzzle.moves[0]], initial[puzzle.moves[1]]))
    history = RankHistoryStore(world_size=1)
    history.append_rank_layer(
        0,
        ((0, HistoryEntry(0, 1)), (1, HistoryEntry(0, 1))),
        target_count=2,
    )
    published = SimpleNamespace(
        depth=1,
        frontiers=(children,),
        counts=(2,),
        history=history,
    )

    with pytest.raises(AssertionError, match="history replay"):
        model_gate.audit_published_frontier_history(
            published, initial_state=initial, puzzle=puzzle)


def test_paired_depth_reuses_input_and_keeps_compile_out_of_warm_median(monkeypatch):
    import jax

    current = SimpleNamespace(depth=0, counts=(3, 3))
    state = object()
    next_state = object()
    ready, history_ready = [], []
    history = SimpleNamespace(wait_for_transfers=lambda: history_ready.append(len(ready)))
    output = SimpleNamespace(depth=1, counts=(3, 3), frontiers=("frontier",), history=history)
    clock = iter((0, 11, 12, 13, 15, 16, 17, 18, 19, 20, 22, 24))

    def run_depth(previous, initial_state):
        assert previous is current and initial_state is state
        if not ready:
            jax.monitoring.record_event_duration_secs(
                "/jax/core/compile/backend_compile_duration", 9.0)
        return SimpleNamespace(status="published", published=output, round_state=next_state)

    monkeypatch.setattr(jax, "block_until_ready", ready.append)
    monkeypatch.setattr(model_gate, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    report, published = model_gate.measure_full_frontier_depth(
        SimpleNamespace(run_depth=run_depth), current, state, repetitions=2)

    assert published is output
    assert ready == [(output.frontiers, next_state)] * 4
    assert history_ready == [1, 2, 3, 4]
    assert report["first_synchronized_call_including_compile_seconds"] == 12
    assert report["backend_compile_events_seconds_by_call"] == [[9.0], [], [], []]
    assert report["warmup_synchronized_seconds"] == 3
    assert report["warm_synchronized_seconds"] == [2, 4]
    assert report["warm_median_seconds"] == 3
    assert report["warm_history_wait_seconds"] == [1, 2]
    assert report["warm_history_wait_median_seconds"] == 1.5
    assert "compiled_memory" not in report


def test_paired_compiled_memory_reads_ordinary_jit_without_extra_depth_calls():
    import jax
    import jax.numpy as jnp

    @jax.jit
    def loaded_before_measurement(value):
        return value * 3

    @jax.jit
    def loaded_during_depth(value):
        return value + 7

    device = jax.devices("cpu")[0]
    state = jax.device_put(np.arange(128, dtype=np.uint32), device)
    loaded_before_measurement(state).block_until_ready()
    current = SimpleNamespace(depth=0, counts=(128,))
    history = SimpleNamespace(wait_for_transfers=lambda: None)
    calls = []

    def run_depth(previous, initial_state):
        assert previous is current and initial_state is state
        calls.append(previous)
        result = loaded_during_depth(initial_state)
        published = SimpleNamespace(
            depth=1, counts=current.counts, frontiers=(result,), history=history)
        return SimpleNamespace(status="published", published=published, round_state=result)

    report, published = model_gate.measure_full_frontier_depth(
        SimpleNamespace(run_depth=run_depth), current, state, repetitions=2,
        memory_analysis_device=device)
    assert len(calls) == 4
    assert report["warm_calls_without_backend_compile_events"]
    memory = report["compiled_memory"]
    assert memory["status"] == "available"
    assert memory["program_count"] == 1
    executable, = memory["largest_programs"]
    assert executable["hlo_modules"] == ["jit_loaded_during_depth"]
    assert executable["argument_size_in_bytes"] == state.nbytes
    assert executable["output_size_in_bytes"] == published.frontiers[0].nbytes


def test_paired_depth_rejects_published_underfill():
    current = SimpleNamespace(depth=0, counts=(3, 3))
    output = SimpleNamespace(depth=1, counts=(3, 2), frontiers=(np.zeros(1),))
    result = SimpleNamespace(status="published", published=output, round_state=None)

    with pytest.raises(RuntimeError, match="did not publish the full frontier"):
        model_gate.measure_full_frontier_depth(
            SimpleNamespace(run_depth=lambda *_: result), current, None, repetitions=1)


def test_k1m_comparison_checks_2x_at_saturated_host_ready_endpoint():
    from benchmarks.beam_cube555_kaggle_depth import STEP_TIMING_ENDPOINT

    counts = [262144] * 4
    kinds = ["TPU v5 lite"] * 4
    common = {
        "frontier_sha256": "frontier", "puzzle_info_sha256": "puzzle",
        "checkpoint_sha256": "weights", "model_source_sha256": "model",
        "initial_history": "empty", "incoming_moves": "unknown_minus_one",
    }
    tpu = {
        "status": "paired_full_depth_complete",
        "task": common.copy(),
        "artifacts": common | {"artgor_jax_model_sha256": common["model_source_sha256"]},
        "devices": [{"kind": kind} for kind in kinds],
        "paired_full_depth": {
            "scorer_dtype": "bfloat16", "host_backpointer_bytes_per_survivor": 12,
            "step_timing_endpoint": model_gate._TPU_STEP_TIMING_ENDPOINT,
            "selection": "global", "input_frontier_counts": counts,
            "published_frontier_counts": counts, "warm_synchronized_seconds": [0.81, 0.82, 0.83],
            "warm_calls_without_backend_compile_events": True,
            "replayed_history_links": 8,
            "final_birth_placement": True,
            "logical_child_movement": {"moved_children": 13, "minimum_required_moves": 13},
        },
    }
    kaggle = common | {
        "status": "measured", "devices": kinds, "scorer_dtype": "bfloat16",
        "engine_sha256": model_gate._KAGGLE_REFERENCE_ENGINE_SHA256,
        "ranks": 4, "b_local": 262144, "global_input_parents": 1048576,
        "host_backpointer_bytes_per_survivor": 4,
        "step_timing_endpoint": STEP_TIMING_ENDPOINT, "selection": "owner-local",
        "samples": [
            {"step_s": seconds, "device_s": seconds - 0.03, "copy_s": 0.02,
             "control_copy_s": 0.01, "sampled_backpointer_replays": 4,
             "output_nonpadding_by_rank": counts, "output_unique_hashes_by_rank": counts}
            for seconds in (1.63, 1.64, 1.65)],
    }

    result = model_gate.compare_k1m_depth_reports(tpu, kaggle)
    assert result["status"] == "measured"
    assert result["passes_2x_target"] is True
    assert result["speedup"] == 2.0
    assert result["maximum_tpu_seconds_for_2x"] == 0.82
    assert result["history_and_selection"]["tpu"]["host_bytes_per_survivor"] == 12
    assert result["history_and_selection"]["kaggle"]["host_bytes_per_survivor"] == 4

    packed = tpu["paired_full_depth"] | {
        "host_backpointer_bytes_per_survivor": 4,
        "step_timing_endpoint": model_gate._TPU_COMPACT_STEP_TIMING_ENDPOINT,
    }
    packed_result = model_gate.compare_k1m_depth_reports(
        tpu | {"paired_full_depth": packed}, kaggle)
    assert packed_result["passes_2x_target"] is True
    assert packed_result["history_and_selection"]["tpu"]["host_bytes_per_survivor"] == 4

    for change in (
        {"final_birth_placement": False},
        {"logical_child_movement": {}},
        {"logical_child_movement": {"moved_children": 14, "minimum_required_moves": 13}},
    ):
        depth = tpu["paired_full_depth"] | change
        rejected = model_gate.compare_k1m_depth_reports(tpu | {"paired_full_depth": depth}, kaggle)
        assert rejected["passes_2x_target"] is None
        assert rejected["missing_conditions"] == ["tpu_final_moves_only_balance_surplus"]

    custom_engine = model_gate.compare_k1m_depth_reports(tpu, kaggle | {"engine_sha256": "0" * 64})
    assert custom_engine["status"] == "incomparable"
    assert custom_engine["passes_2x_target"] is None
    assert custom_engine["missing_conditions"] == ["archived_kaggle_reference_engine"]

    for tpu_depth_change, kaggle_change, first_sample_change in (
        ({"step_timing_endpoint": "device frontier ready"}, {}, {}),
        ({}, {"step_timing_endpoint": "device frontier ready"}, {}),
        ({"replayed_history_links": None}, {}, {}),
        ({}, {}, {"sampled_backpointer_replays": None}),
        ({}, {}, {"step_s": kaggle["samples"][0]["device_s"]}),
    ):
        tpu_depth = tpu["paired_full_depth"] | tpu_depth_change
        kaggle_samples = [kaggle["samples"][0] | first_sample_change, *kaggle["samples"][1:]]
        rejected = model_gate.compare_k1m_depth_reports(
            tpu | {"paired_full_depth": tpu_depth},
            kaggle | kaggle_change | {"samples": kaggle_samples})
        assert rejected["status"] == "incomparable"
        assert rejected["passes_2x_target"] is None
        assert rejected["missing_conditions"] == ["host_ready_timing_endpoints_and_backpointer_replay"]

    tpu["paired_full_depth"]["warm_synchronized_seconds"] = [0.81, 0.821, 0.83]
    assert model_gate.compare_k1m_depth_reports(tpu, kaggle)["passes_2x_target"] is False

    kaggle["frontier_sha256"] = "reordered_frontier"
    kaggle["samples"][1]["output_unique_hashes_by_rank"] = [262143, *counts[1:]]
    tpu["paired_full_depth"]["warm_calls_without_backend_compile_events"] = False
    result = model_gate.compare_k1m_depth_reports(tpu, kaggle)
    assert result["status"] == "incomparable"
    assert result["passes_2x_target"] is None
    assert "speedup" not in result
    assert result["missing_conditions"] == [
        "same_frontier_puzzle_checkpoint_and_model", "saturated_input_and_output",
        "three_warm_samples_through_host_backpointer_publication",
    ]


def test_paired_frontier_rejects_a_padding_parent_with_zero_byte_padding(tmp_path):
    path = tmp_path / "frontier.u8"
    rows = np.zeros((4, 160), dtype=np.uint8)
    rows[:, 149] = np.arange(1, 5, dtype=np.uint8)
    rows.tofile(path)
    np.testing.assert_array_equal(
        model_gate._read_padded_cube555_frontier(path, 4, require_live_parents=True), rows)

    rows[2, 149] = 0
    rows.tofile(path)
    with pytest.raises(ValueError, match="all-zero parent"):
        model_gate._read_padded_cube555_frontier(path, 4, require_live_parents=True)


def test_torch_tpu_comparison_uses_warm_samples_on_matching_inputs():
    counts = [262144] * 4
    keys = {"score_bins": 307201, "score_scale": 1024, "score_max_q": 300.0}
    pallas = {
        "status": "paired_full_depth_complete",
        "devices": [{"kind": "TPU v5 lite"}] * 4,
        "configuration": keys | {"zobrist_seed": 0, "final_birth_placement": True},
        "task": {"frontier_sha256": "frontier"},
        "artifacts": {"puzzle_info_sha256": "puzzle", "checkpoint_sha256": "weights"},
        "paired_full_depth": {
            "input_frontier_counts": counts,
            "published_frontier_counts": counts,
            "scorer_dtype": "bfloat16",
            "step_timing_endpoint": model_gate._TPU_STEP_TIMING_ENDPOINT,
            "replayed_history_links": 8,
            "warm_synchronized_seconds": [1.9, 2.0, 2.1],
            "warm_calls_without_backend_compile_events": True,
        },
    }
    torch_tpu = {
        "status": "published", "device": "tpu", "native_runtime": "0.3.0", "ranks": 4,
        "config": keys, "zobrist_seed": 0,
        "input_sha256": "frontier", "puzzle_sha256": "puzzle", "checkpoint_sha256": "weights",
        "precision": "bf16", "input_parents": sum(counts), "output_counts": counts,
        "scope": model_gate.TORCH_TPU_DEPTH_SCOPE, "history_links_replayed": 8,
        "warm_depth_seconds": [29.0, 30.0, 31.0], "cold_compile_and_first_depth_seconds": 105.0,
    }
    measured = model_gate.compare_torch_tpu_depth_reports(pallas, torch_tpu)
    assert measured["pallas_throughput_over_torch_tpu"] == 15.0
    rejected = model_gate.compare_torch_tpu_depth_reports(pallas, torch_tpu | {"input_sha256": "different"})
    assert rejected == {"status": "incomparable", "missing_conditions": ["same_input_puzzle_and_checkpoint"]}
    for changed in ({"zobrist_seed": 1}, {"config": keys | {"score_bins": 307202}},
                    {"config": keys | {"score_scale": 512}},
                    {"config": keys | {"score_max_q": 250.0}}):
        rejected = model_gate.compare_torch_tpu_depth_reports(pallas, torch_tpu | changed)
        assert rejected["missing_conditions"] == ["same_key_quantization_and_hash_seed"]
    unbalanced = pallas | {"configuration": pallas["configuration"] | {"final_birth_placement": False}}
    rejected = model_gate.compare_torch_tpu_depth_reports(unbalanced, torch_tpu)
    assert rejected["missing_conditions"] == ["balance_only_state_delivery"]


@pytest.mark.parametrize("explicit_placement,paired_kaggle,compiled_memory,sparse_s2",
                         [(None, False, False, False), (True, False, True, False),
                          (None, True, False, True), (False, False, False, False)])
def test_paired_cli_uses_full_depth_path_without_donor_diagnostic(
        monkeypatch, tmp_path, explicit_placement, paired_kaggle, compiled_memory, sparse_s2):
    calls = []

    def run_gate(**kwargs):
        calls.append(kwargs)
        return {"status": "paired_full_depth_complete", "exact_replay": False}

    monkeypatch.setattr(model_gate, "run_gate", run_gate)
    frontier = tmp_path / "frontier.u8"
    args = [
        "--dataset", str(tmp_path), "--artgor-source", str(tmp_path),
        "--checkpoint", str(tmp_path / "checkpoint.pt"),
        "--paired-frontier", str(frontier), "--paired-repetitions", "4",
        "--beam-count", "1048576", "--output", str(tmp_path / "report.json"),
    ]
    if explicit_placement is not None:
        args.append("--final-birth-placement" if explicit_placement else "--no-final-birth-placement")
    if paired_kaggle:
        args.extend(("--paired-kaggle-report", str(tmp_path / "kaggle.json"),
                     "--paired-torch-tpu-report", str(tmp_path / "torch-tpu.json")))
    if compiled_memory:
        args.append("--paired-compiled-memory")
    if sparse_s2:
        args.append("--sparse-s2")
    model_gate.main(args)

    assert len(calls) == 1
    assert calls[0]["donor_source"] is None
    assert calls[0]["paired_frontier"] == frontier
    assert calls[0]["paired_repetitions"] == 4
    assert calls[0]["paired_compiled_memory"] is compiled_memory
    assert calls[0]["sparse_s2"] is sparse_s2
    assert calls[0]["paired_kaggle_report"] == (tmp_path / "kaggle.json" if paired_kaggle else None)
    assert calls[0]["paired_torch_tpu_report"] == (tmp_path / "torch-tpu.json" if paired_kaggle else None)
    assert calls[0]["beam_count"] == 1048576
    assert calls[0]["final_birth_placement"] is (explicit_placement is not False)


def test_paired_frontier_history_replays_parent_from_original_rank():
    rows = np.arange(4 * 160, dtype=np.uint16).astype(np.uint8).reshape(2, 2, 160)
    rows[:, :, 150:] = 0
    move = np.arange(160)
    move[[0, 1]] = move[[1, 0]]
    history = RankHistoryStore(world_size=2)
    history.append_all_rank_layer(
        (((0, HistoryEntry(1, 1 << 16)), (1, HistoryEntry(0, 0))),
         ((0, HistoryEntry(0, 0)), (1, HistoryEntry(0, 1 << 16)))),
        target_counts=(2, 2), depth=0,
    )
    published = SimpleNamespace(
        depth=1, counts=(2, 2), history=history,
        frontiers=(np.stack((rows[1, 1, move], rows[0, 0, move])),
                   np.stack((rows[0, 0, move], rows[1, 0, move]))),
    )

    assert model_gate.audit_paired_frontier_links(published, rows, move[None]) == 4
    digests = model_gate.paired_publication_digests(published)
    import hashlib
    expected = hashlib.sha256(np.array([1, 2, 2], dtype="<u8").tobytes())
    for parents, routes in [([1, 0], [65536, 0]), ([0, 0], [0, 65536])]:
        expected.update(np.array(parents, dtype="<u8"))
        expected.update(np.array(routes, dtype="<u4"))
    assert digests["history_sha256"] == expected.hexdigest()
    assert model_gate.audit_paired_final_movement(published, birth_placement=False) == {
        "birth_to_target": [[1, 1], [1, 1]],
        "moved_children": 2, "minimum_required_moves": 0,
    }
    with pytest.raises(AssertionError, match="moved 2 children for surplus 0"):
        model_gate.audit_paired_final_movement(published, birth_placement=True)
    history = RankHistoryStore(world_size=2)
    history.append_all_rank_layer(
        (((0, HistoryEntry(0, 0)), (1, HistoryEntry(1, 0))),
         ((0, HistoryEntry(1, 0)), (1, HistoryEntry(0, 1 << 16)))),
        target_counts=(2, 2), depth=0,
    )
    assert model_gate.audit_paired_final_movement(
        SimpleNamespace(depth=1, counts=(2, 2), history=history), birth_placement=True
    ) == {"birth_to_target": [[2, 1], [0, 1]],
          "moved_children": 1, "minimum_required_moves": 1}
    changed_history = SimpleNamespace(depth=published.depth, counts=published.counts,
                                      frontiers=published.frontiers, history=history)
    changed_history_digests = model_gate.paired_publication_digests(changed_history)
    assert changed_history_digests["frontier_sha256"] == digests["frontier_sha256"]
    assert changed_history_digests["history_sha256"] != digests["history_sha256"]
    published.frontiers[1][1, 2] ^= 1
    changed_digests = model_gate.paired_publication_digests(published)
    assert changed_digests["frontier_sha256"] != digests["frontier_sha256"]
    assert changed_digests["history_sha256"] == digests["history_sha256"]
    with pytest.raises(AssertionError):
        model_gate.audit_paired_frontier_links(published, rows, move[None])


def test_paired_scale_capture_feeds_eight_rank_participant_preflight(tmp_path, monkeypatch):
    import hashlib
    import jax
    from benchmarks import beam_cube555_kaggle_depth as participant
    from benchmarks import beam_cube555_scale_physical_gate as scale

    rows = np.zeros((8, 4, 160), np.uint8)
    rows[:, :, :150] = np.arange(150, dtype=np.uint8)
    for rank in range(8):
        rows[rank, 0, :3] = [rank + 1, 21, 33]
        rows[rank, 1, :3] = [rank + 1, 45, 67]
    seen = []

    def read_rank(rank, indices):
        seen.append((rank, indices.tolist()))
        return rows[rank, indices]

    published = SimpleNamespace(depth=7, counts=(4,) * 8, storage=object(), read_rank=read_rank)
    captured = scale._capture_paired_frontier(published, tmp_path)
    assert captured['attempted_depth'] == 8
    assert captured['shape'] == [8, 4, 160]
    assert captured['frontier_sha256'] == hashlib.sha256(rows.tobytes()).hexdigest()
    assert captured['logical_frontier_sha256'] == hashlib.sha256(rows[:, :, :150].tobytes()).hexdigest()
    assert seen == [(rank, [0, 1, 2, 3]) for rank in range(8)]
    reference_file = tmp_path / 'reference.json'
    reference_file.write_text(json.dumps({
        'status': 'passed',
        'layers': [{'attempted_depth': 8, 'full': True, 'paired_input': captured}],
    }))
    reference = scale._paired_reference_layers(reference_file)
    assert scale._check_paired_input(reference, captured)['attempted_depth'] == 8
    # Counts and early sampled rows are unchanged when a later rank repeats a parent.
    repeated = rows.copy()
    repeated[-1, 1] = repeated[-1, 0]
    bad = SimpleNamespace(depth=7, counts=(4,) * 8, frontiers=repeated)
    with pytest.raises(ValueError, match='before depth 8 in logical_frontier_sha256'):
        scale._check_paired_input(reference, scale._capture_paired_frontier(bad, tmp_path / 'bad'))
    args = SimpleNamespace(ranks=8, b_local=4, internal_bs=4, frontier=Path(captured['path']),
                           history=None, incoming_moves=None)
    states, history, incoming = participant.prepare_inputs(args)
    np.testing.assert_array_equal(states, rows[:, :, :150])
    assert history.shape == (8, 4, 4) and np.all(history == -1)
    assert incoming.shape == (8, 4) and np.all(incoming == -1)
    # Exercise the actual runtime admission up to the first model load. The
    # previous hardcoded four-device guard failed before reaching this point.
    args.backend, args.model_source = 'tpu', Path('fixture-model.py')
    monkeypatch.setattr(jax, 'devices', lambda *_: [SimpleNamespace(device_kind='TPU v5 lite')] * 8)
    def reached_model(name, path):
        raise RuntimeError('eight-rank runtime reached model load')
    monkeypatch.setattr(participant, 'load_source', reached_model)
    with pytest.raises(RuntimeError, match='eight-rank runtime reached model load'):
        participant.measure(args, None, (states, history, incoming), {})
    with pytest.raises(FileExistsError):
        scale._capture_paired_frontier(published, tmp_path)
