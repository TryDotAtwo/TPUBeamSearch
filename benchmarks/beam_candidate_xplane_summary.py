"""Compact device timing from bounded candidate XPlane captures.

Only the XSpace plane envelope and the XPlane timeline fields are needed here.
Skip unknown fields so large host metadata is never decoded or copied.
"""

from bisect import bisect_right
from collections import Counter, defaultdict
from mmap import ACCESS_READ, mmap
from pathlib import Path
import re


_PRODUCER = ('jit_gather_window_local', 'jit_prefix_local', 'jit_head_local',
             'jit_assemble_window_local')
_CONSUMER = 'jit_call_owned'
_TPU = re.compile(r'/device:TPU:(\d+)')
_OP_INSTANCE = re.compile(r'(?:\.\d+)+$')
_BITONIC = 'beam_external_bitonic_'
_COMPARATOR_SHAPE = re.compile(r'\bu32\[([79]),\s*(\d+)\]')
_S3_WIRE_ORDINALS = re.compile(r'(?:^|/)s3_wire_ordinals(?:/|$)')
_S4_NATIVE_SCOPE = re.compile(
    r'(?:^|/)(s4_single_native_[1-9][0-9]*k|s4_drain_native_[1-9][0-9]*k|s4_dirty_native_16k|s4_native_merge_2|s4_native_merge_4|s4_fresh_batch)(?:/|$)')
_OP_PHASES = {
    'orbit_word_decode': ('beam_cube555_word_features',),
    's1_embedding': ('stream1_flat_embedding_banked',),
    's1_readout': ('stream1_dense_linear', 'stream1_layernorm_dense'),
    's1_quantize': ('beam_stream1_score_keys',),
    's2_base': ('beam_s2_parent_hash',),
    's2_actions': ('beam_s2_move_delta',),
    'round_agreement': ('beam_candidate_round_common_fatal', 'beam_candidate_round_sticky_decision'),
    's4_merge': ('beam_s4_coranked_merge_tiles_sentinel', 'beam_s4_coranked_merge_batch'),
    's4_writeback': ('beam_s4_shard_writeback', 'beam_s4_records_hist_release'),
    's3_ici_exchange': ('beam_stream3_variable_count_exchange',),
    's3_collector': ('beam_collector_validate_shard_spans', 'beam_collector_coalesced_round_scatter',
                     'beam_collector_partition_scatter'),
}
_OP_STATS = frozenset(('tf_op', 'source', 'source_stack', 'hlo_category', 'shape_with_layout'))
_PAGED_APPLY_SCOPES = ('paged_final_deficit_locals', 'paged_final_balance_exchange',
                       'paged_final_surplus_locals', 'paged_final_deferred_append')
_RESULT_SHAPE = re.compile(r'\b[a-z][a-z0-9]*\[[^\]]*\](?:\{[^}]*\})?')


def _varint(data, position, stop):
    value = 0
    for shift in range(0, 64, 7):
        if position == stop:
            raise ValueError('truncated XPlane varint')
        byte = data[position]
        position += 1
        value |= (byte & 127) << shift
        if byte < 128:
            if value >= 1 << 64:
                break
            return value, position
    raise ValueError('invalid XPlane varint')


def _fields(data, extent):
    position, stop = extent
    while position < stop:
        tag, position = _varint(data, position, stop)
        field, wire = divmod(tag, 8)
        if field == 0:
            raise ValueError('invalid XPlane field number')
        if wire == 0:
            value, position = _varint(data, position, stop)
            yield field, value
            continue
        if wire == 2:
            length, position = _varint(data, position, stop)
        elif wire in (1, 5):
            length = 8 if wire == 1 else 4
        else:
            raise ValueError(f'unsupported XPlane wire type {wire}')
        end = position + length
        if end > stop:
            raise ValueError(f'truncated XPlane field {field}')
        if wire == 2:
            yield field, (position, end)
        position = end


def _text(data, extent):
    return data[slice(*extent)].decode('utf-8', errors='replace')


def _signed(value):
    return value - (1 << 64) if value >= 1 << 63 else value


def _events(data, line, names):
    timestamp = _signed(next((value for field, value in _fields(data, line) if field == 3), 0))
    for field, event in _fields(data, line):
        if field != 4:
            continue
        timing = {field: value for field, value in _fields(data, event) if field in (1, 2, 3, 5)}
        metadata_id = timing.get(1, 0)
        name = names.get(metadata_id)
        duration = _signed(timing.get(3, 0))
        if name and duration > 0 and 5 not in timing:
            start = timestamp * 1000 + _signed(timing.get(2, 0))
            yield metadata_id, name, start, start + duration


def _op_metadata(data, metadata, stat_names):
    fields = list(_fields(data, metadata))
    strings = {tag: _text(data, value) for tag, value in fields if tag in (2, 4)}
    instruction = strings.get(2, '')
    display = strings.get(4) or instruction
    opcode = instruction.partition(' = ')[0] + ' ' + display
    details = _BITONIC in opcode or display.startswith('while') or 'custom-call' in opcode
    stats = {}
    for tag, part in fields:
        if tag != 5:
            continue
        stat = dict(_fields(data, part))
        key = stat_names.get(stat.get(1))
        if key == 'tf_op' or (details and key in _OP_STATS):
            stats[key] = _text(data, stat[5]) if 5 in stat else stat_names.get(stat.get(7), '')
    call = stats.get('tf_op', '').rstrip(':')
    opcode += ' ' + call
    source = stats.get('source', '') + '\n' + stats.get('source_stack', '')
    if (stats.get('hlo_category') == 'while' and 'beam_s4_s5_service.py:' in source
            and call.endswith('/jit(consume_local)/shard_map/while')):
        return display, 'ordinary_s4_parent', None
    if _BITONIC in opcode:
        shape = _COMPARATOR_SHAPE.search(instruction) or _COMPARATOR_SHAPE.search(
            stats.get('shape_with_layout', ''))
        planes, width = map(int, shape.groups()) if shape else (None, None)
        if 'request2_dirty_s4_' in call or 'beam_stream3_preflight.py:' in source:
            scope = 'request2'
        elif 's4_wide_provenance' in call or 's4_single_prepare' in call:
            scope = 'ordinary_s4'
        elif 'pallas_external_stream4_dedup' in call:
            scope = 's4'
        else:
            scope = 'unattributed'
        return display, 'bitonic', (scope, planes, width)
    # Keep the same names as the dedicated clipped materialisation report.
    # The general timeline below clips these labels to jit_materialize.
    for scope in _PAGED_APPLY_SCOPES:
        if scope in call.split('/'):
            return display, scope, None
    for scope in ("orbit_aligned_read", "orbit_scalar_read",
                  "s3_sorted_route_ends", "s3_checked_rank11", "s3_checked_hash_prefix",
                  "s3_checked_projection",
                  "bounded_winner_ordinals", "s4_packed_provenance", "s4_wide_provenance",
                  "request2_r8_union_scores", "request2_r8_union_histogram",
                  "request2_exact_score_cdf"):
        if scope in call.split('/'):
            return display, scope, None
    if _S3_WIRE_ORDINALS.search(call):
        return display, 's3_wire_ordinals', None
    # The native S4 path has no external bitonic marker. Use its exact
    # named scope, including the compactor and any full-hash retry. A pair
    # and a group of four both use four physical sort rows.
    native = _S4_NATIVE_SCOPE.search(call)
    if native:
        return display, native.group(1), None
    for phase, kernels in _OP_PHASES.items():
        if any(kernel in opcode for kernel in kernels):
            return display, phase, None
    return display, None, None


def _union(spans):
    combined = []
    for start, end in sorted(spans):
        if combined and start <= combined[-1][1]:
            combined[-1] = combined[-1][0], max(end, combined[-1][1])
        else:
            combined.append((start, end))
    return combined


def _seconds(spans):
    return sum(end - start for start, end in spans) / 1e12


def _intersections(start, end, spans, ends):
    index = bisect_right(ends, start)
    while index < len(spans) and spans[index][0] < end:
        yield max(start, spans[index][0]), min(end, spans[index][1])
        index += 1


def _observed_ops(events):
    return {'event_count': len(events),
            'clipped_union_seconds': _seconds(_union(span for event in events for span in event))}


def _selected_modules(modules, sampled, leading, lookahead):
    consumers = modules[_CONSUMER]
    if len(consumers) != sampled + leading or any(
            left[1] > right[0] for left, right in zip(consumers, consumers[1:])):
        raise ValueError(f'expected {sampled + leading} distinct consumer windows, found {len(consumers)}')
    producers, tails = [], []
    for name in _PRODUCER:
        spans = modules[name]
        if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
            raise ValueError(f'overlapping {name} module intervals')
        precursor = leading and bool(spans) and spans[0][1] <= consumers[0][0]
        spans = spans[int(precursor):]
        if not sampled <= len(spans) <= sampled + lookahead:
            raise ValueError(f'expected {sampled} sampled {name} windows, found {len(spans)}')
        producers.append(spans[:sampled])
        tails.append(spans[sampled:])
    consumers = consumers[leading:]
    for chain in zip(*producers, consumers, strict=True):
        if any(left[1] > right[0] for left, right in zip(chain, chain[1:])):
            raise ValueError('producer windows do not match consumer dependency order')
    tail_sizes = [len(tail) for tail in tails]
    trailing = [tail[0] for tail in tails if tail]
    if tail_sizes != sorted(tail_sizes, reverse=True) or any(
            left[1] > right[0] for left, right in zip(trailing, trailing[1:])):
        raise ValueError('trailing lookahead does not follow producer dependency order')
    return [span for stage in producers for span in stage], consumers


def _plane_timelines(data, extent):
    lines, entries, stat_names = defaultdict(list), {}, {}
    for field, value in _fields(data, extent):
        if field == 3:
            name = next((_text(data, part) for tag, part in _fields(data, value) if tag == 2), '')
            if name in ('XLA Modules', 'XLA Ops'):
                lines[name].append(value)
        elif field in (4, 5):
            entry = dict(_fields(data, value))
            if 1 in entry and 2 in entry:
                if field == 4:
                    entries[entry[1]] = entry[2]
                else:
                    stat_names[entry[1]] = next((_text(data, part) for tag, part in _fields(
                        data, entry[2]) if tag == 2), '')
    return lines, entries, stat_names


def _pressure_profile(windows, consumers, exchanges, votes, *, partition=False):
    """Identify the owned consumer's request-2 path by its four extra votes.

    Every ring has a request vote before the exchange and two votes after it.
    Between the request and the exchange, only a pressure retry adds votes
    for dirty drain, exact union, publication/clean drain and re-admission.
    Reject partial or unfamiliar schedules instead of guessing phase times.
    """
    exchanges = sorted(exchanges)
    votes = sorted(votes)
    if any(a[1] > b[0] for a, b in zip(votes, votes[1:])):
        raise ValueError('overlapping consumer votes')
    stages = ('dirty_drain', 'exact_union', 'publish_and_clean', 'reserve_retry')
    elapsed = Counter()
    intervals = Counter()
    rings = []
    exchange_idx = vote_idx = 0
    for (first, count), (start, end) in zip(windows, consumers, strict=True):
        for ring in range(first, first + count):
            if exchange_idx >= len(exchanges):
                raise ValueError(f'missing S3 exchange for ring {ring}')
            a, b = exchanges[exchange_idx]
            exchange_idx += 1
            before = vote_idx
            while vote_idx < len(votes) and votes[vote_idx][1] <= a:
                vote_idx += 1
            if (vote_idx - before not in (1, 5) or vote_idx + 2 > len(votes)
                    or not start <= votes[before][0] < a < b <= votes[vote_idx][0]
                    or votes[vote_idx + 1][1] > end):
                raise ValueError(f'incomplete or unexpected vote sequence for ring {ring}')
            if partition:
                # Disjoint intervals on this device clock. Waiting for a peer
                # is included in the duration of the corresponding vote.
                intervals['prefix_to_request'] += votes[before][0] - start
                intervals['request_vote'] += votes[before][1] - votes[before][0]
                intervals['admission_to_exchange'] += a - votes[vote_idx - 1][1]
                intervals['exchange'] += b - a
                intervals['exchange_to_vote'] += votes[vote_idx][0] - b
                intervals['first_return_vote'] += votes[vote_idx][1] - votes[vote_idx][0]
                intervals['between_return_votes'] += votes[vote_idx + 1][0] - votes[vote_idx][1]
                intervals['second_return_vote'] += votes[vote_idx + 1][1] - votes[vote_idx + 1][0]
            if vote_idx - before == 5:
                rings.append(ring)
                for i, stage in enumerate(stages, before):
                    elapsed[stage] += votes[i + 1][0] - votes[i][1]
                    elapsed['agreement'] += votes[i + 1][1] - votes[i + 1][0]
            start = votes[vote_idx + 1][1]
            vote_idx += 2
        if partition:
            intervals['window_tail'] += end - start
    if vote_idx != len(votes) or exchange_idx != len(exchanges):
        raise ValueError('unmatched consumer votes or S3 exchanges')
    result = {'rings': rings, 'seconds': sum(elapsed.values()) / 1e12,
              'stage_seconds': {k: v / 1e12 for k, v in elapsed.items()}}
    if partition:
        intervals['pressure_refresh'] = sum(elapsed.values())
        if (any(t < 0 for t in intervals.values())
                or sum(intervals.values()) != sum(b - a for a, b in consumers)):
            raise ValueError('consumer intervals do not partition the named modules')
        result['consumer_ms'] = {k: v / 1e9 for k, v in intervals.items()}
    return result


def _device_profile(data, extent, sampled, leading, lookahead, windows=None):
    lines, entries, stat_names = _plane_timelines(data, extent)
    if len(lines['XLA Modules']) != 1 or not lines['XLA Ops']:
        raise ValueError('missing or ambiguous XLA Modules/Ops device timelines')
    names, phases = {}, {}
    for metadata_id, metadata in entries.items():
        name, phase, bitonic = _op_metadata(data, metadata, stat_names)
        names[metadata_id] = name
        if phase:
            phases[metadata_id] = phase, bitonic
    modules = defaultdict(list)
    for _, name, start, end in _events(data, lines['XLA Modules'][0], names):
        modules[name.split('(', 1)[0]].append((start, end))
    for spans in modules.values():
        spans.sort()
    producer, consumer = _selected_modules(modules, sampled, leading, lookahead)
    candidate = _union(producer + consumer)
    candidate_ends = [end for _, end in candidate]
    consumer_ends = [end for _, end in consumer]
    ops, operation_time, hits = [], Counter(), Counter()
    votes = []
    phase_events, sort_events, s4_parents = defaultdict(list), [], []
    for line in lines['XLA Ops']:
        for metadata_id, name, start, end in _events(data, line, names):
            elapsed = 0
            for covered in _intersections(start, end, candidate, candidate_ends):
                ops.append(covered)
                elapsed += covered[1] - covered[0]
            if not elapsed:
                continue
            name = _OP_INSTANCE.sub('', name)
            operation_time[name] += elapsed
            hits[name] += 1
            if windows and name == 'pmax' and any(_intersections(start, end, consumer, consumer_ends)):
                votes.append((start, end))
            if metadata_id not in phases:
                continue
            clipped = list(_intersections(start, end, consumer, consumer_ends))
            if not clipped:
                continue
            phase, bitonic = phases[metadata_id]
            if phase == 'ordinary_s4_parent':
                s4_parents.extend(clipped)
            elif phase == 'bitonic':
                sort_events.append((bitonic, start, end, clipped))
            else:
                phase_events[phase].append(clipped)
    shapes = defaultdict(list)
    s4_parents = _union(s4_parents)
    s4_starts = [start for start, _ in s4_parents]
    for (scope, planes, width), start, end, clipped in sort_events:
        parent = bisect_right(s4_starts, start) - 1
        if scope in ('unattributed', 's4') and parent >= 0 and end <= s4_parents[parent][1]:
            scope = 'ordinary_s4'
        shapes[scope, planes, width].append(clipped)
        if scope != 'unattributed':
            phase_events['request2_s4_bitonic' if scope == 'request2' else 's4_bitonic'].append(clipped)
    ops = _union(ops)
    op_ends = [end for _, end in ops]
    observed_windows = 0
    for start, end in consumer:
        index = bisect_right(op_ends, start)
        observed_windows += index < len(ops) and ops[index][0] < end
    if observed_windows != len(consumer):
        raise ValueError(f'XLA operations cover only {observed_windows}/{len(consumer)} sampled consumer windows')
    details = {}
    if windows:
        exchanges = [span for event in phase_events.get('s3_ici_exchange', ()) for span in event]
        try:
            details['request2'] = _pressure_profile(windows, consumer, exchanges, votes)
        except ValueError as error:
            # Module coverage can still be complete for another consumer ABI.
            details['request2_error'] = str(error)
    return {
        **details,
        'sampled_consumer_windows': len(consumer),
        'sampled_consumer_windows_with_device_ops': observed_windows,
        'observed_module_counts': {name: len(modules[name]) for name in (*_PRODUCER, _CONSUMER)},
        'producer_module_union_seconds': _seconds(_union(producer)),
        'consumer_module_union_seconds': _seconds(_union(consumer)),
        'candidate_module_union_seconds': _seconds(candidate),
        'device_ops_union_seconds': _seconds(ops),
        'confirmed_consumer_ops': {phase: _observed_ops(events) for phase, events in sorted(phase_events.items())},
        'observed_bitonic_comparator_shapes': [
            {'scope': scope, 'planes': planes, 'width': width, **_observed_ops(events)}
            for (scope, planes, width), events in sorted(shapes.items(), key=lambda item: (
                item[0][0], item[0][1] or 0, item[0][2] or 0))
        ],
        'top_device_ops': [{'name': name, 'count': hits[name], 'clipped_event_sum_seconds': ps / 1e12}
                           for name, ps in operation_time.most_common(8)],
    }


def _apply_metadata(data, metadata, stat_names, *, detail=False):
    fields = list(_fields(data, metadata))
    strings = {tag: _text(data, value) for tag, value in fields if tag in (2, 4)}
    instruction = strings.get(2, '')
    name = strings.get(4) or instruction
    stats = {}
    for tag, part in fields:
        if tag != 5:
            continue
        stat = dict(_fields(data, part))
        key = stat_names.get(stat.get(1))
        if key in ('tf_op', 'shape_with_layout'):
            stats[key] = _text(data, stat[5]) if 5 in stat else stat_names.get(stat.get(7), '')
    call = stats.get('tf_op', '').rstrip(':')
    scopes = [scope for scope in _PAGED_APPLY_SCOPES if scope in call.split('/')]
    shapes = set(_RESULT_SHAPE.findall(instruction.partition(' = ')[2]))
    if stats.get('shape_with_layout'):
        shapes.add(stats['shape_with_layout'])
    result = name, call, scopes, shapes
    if detail:
        return (*result, {'hlo_name': instruction.partition(' = ')[0] or None,
                          'exact_tf_op': stats.get('tf_op') or None})
    return result


def _apply_observed(events):
    if not events:
        return {'event_count': 0, 'clipped_event_sum_seconds': None, 'clipped_union_seconds': None}
    spans = [span for event in events for span in event]
    return {'event_count': len(events), 'clipped_event_sum_seconds': _seconds(spans),
            'clipped_union_seconds': _seconds(_union(spans))}


def _device_apply_profile(data, extent, *, detail=False):
    lines, entries, stat_names = _plane_timelines(data, extent)
    metadata = {metadata_id: _apply_metadata(data, entry, stat_names, detail=detail)
                for metadata_id, entry in entries.items()}
    names = {metadata_id: values[0] for metadata_id, values in metadata.items()}
    modules = defaultdict(list)
    for line in lines['XLA Modules']:
        for _, name, start, end in _events(data, line, names):
            modules[name.split('(', 1)[0].strip()].append((start, end))
    materialize = _union(modules.get('jit_materialize', []))
    ends = [end for _, end in materialize]
    observed, by_op, by_scope = [], defaultdict(list), defaultdict(list)
    by_metadata = defaultdict(list) if detail else None
    shapes, calls, scope_metadata = defaultdict(set), defaultdict(set), Counter()
    for values in metadata.values():
        for scope in values[2]:
            scope_metadata[scope] += 1
    for line in lines['XLA Ops']:
        for metadata_id, name, start, end in _events(data, line, names):
            clipped = list(_intersections(start, end, materialize, ends))
            if not clipped:
                continue
            observed.append(clipped)
            if detail:
                by_metadata[metadata_id].append(clipped)
            name = _OP_INSTANCE.sub('', name)
            by_op[name].append(clipped)
            _, call, scopes, op_shapes = metadata[metadata_id][:4]
            shapes[name].update(op_shapes)
            if call:
                calls[name].add(call)
            for scope in scopes:
                by_scope[scope].append(clipped)
    operations = [dict(name=name, **_apply_observed(events),
                       observed_shape_metadata=sorted(shapes[name]) or None,
                       observed_tf_op_paths=sorted(calls[name]) or None)
                  for name, events in by_op.items()]
    module_rows = [{'name': name, 'event_count': len(spans), 'union_seconds': _seconds(_union(spans))}
                   for name, spans in sorted(modules.items())]
    ops_union = _union(span for event in observed for span in event)
    op_ends = [end for _, end in ops_union]
    windows_with_ops = sum(bool(list(_intersections(start, end, ops_union, op_ends)))
                           for start, end in modules.get('jit_materialize', []))
    result = {
        'xla_module_timeline_count': len(lines['XLA Modules']),
        'xla_modules': module_rows,
        'xla_module_union_seconds': _seconds(_union(span for spans in modules.values() for span in spans))
                                    if modules else None,
        'materialize': {
            'event_count': len(modules.get('jit_materialize', [])),
            'union_seconds': _seconds(materialize) if materialize else None,
            'span_seconds': (materialize[-1][1] - materialize[0][0]) / 1e12 if materialize else None,
            'module_windows_with_observed_ops': windows_with_ops,
        },
        'xla_ops_timeline_count': len(lines['XLA Ops']),
        'observed_materialize_ops': _apply_observed(observed),
        'recognized_scopes': {
            scope: dict(status='observed' if by_scope[scope] else 'not_observed',
                        metadata_entry_count=scope_metadata[scope], **_apply_observed(by_scope[scope]))
            for scope in _PAGED_APPLY_SCOPES
        },
        'top_device_ops_by_clipped_sum': sorted(operations, key=lambda row: (
            -row['clipped_event_sum_seconds'], row['name']))[:8],
        'top_device_ops_by_clipped_union': sorted(operations, key=lambda row: (
            -row['clipped_union_seconds'], row['name']))[:8],
        'inner_event_coverage_verified': None,
    }
    if detail:
        raw_rows, by_path = [], defaultdict(list)
        for metadata_id, events in by_metadata.items():
            name, _, _, op_shapes, raw = metadata[metadata_id]
            category = _OP_INSTANCE.sub('', name)
            raw_rows.append(dict(metadata_id=metadata_id, display_name=name, op_category=category,
                                 **raw, observed_shape_metadata=sorted(op_shapes) or None,
                                 **_apply_observed(events)))
            by_path[category, raw['exact_tf_op']].extend(events)
        result['raw_device_ops'] = sorted(raw_rows, key=lambda row: (
            -row['clipped_event_sum_seconds'], row['metadata_id']))
        result['device_ops_by_exact_tf_op'] = sorted(
            [dict(op_category=category, exact_tf_op=path, **_apply_observed(events))
             for (category, path), events in by_path.items()],
            key=lambda row: (-row['clipped_event_sum_seconds'], row['op_category'], row['exact_tf_op'] or ''))
    return result


def summarize_paged_apply_xplane(path, *, expected_ranks):
    """Attribute observed paged apply operations, without asserting inner trace completeness."""
    if not isinstance(expected_ranks, int) or isinstance(expected_ranks, bool) or expected_ranks <= 0:
        raise ValueError('expected_ranks must be a positive integer')
    path = Path(path)
    rows, errors, seen = {}, {}, set()
    with path.open('rb') as stream:
        size = stream.seek(0, 2)
        try:
            with mmap(stream.fileno(), 0, access=ACCESS_READ) as data:
                for field, plane in _fields(data, (0, size)):
                    if field != 1:
                        continue
                    name = next((_text(data, extent) for tag, extent in _fields(data, plane) if tag == 2), '')
                    match = _TPU.fullmatch(name)
                    if not match:
                        continue
                    rank = int(match[1])
                    if rank in seen:
                        errors[name] = 'duplicate TPU plane'
                        continue
                    seen.add(rank)
                    try:
                        rows[rank] = _device_apply_profile(data, plane)
                    except (TypeError, ValueError) as error:
                        errors[name] = str(error)
        except (OSError, TypeError, ValueError) as error:
            errors['input'] = str(error)
    expected = set(range(expected_ranks))
    if seen != expected:
        errors['ranks'] = f'expected {sorted(expected)}, found {sorted(seen)}'
    return {
        'trace': path.name, 'trace_bytes': size, 'expected_ranks': expected_ranks,
        'observed_native_ranks': sorted(seen),
        'native_rank_coverage_verified': not errors and seen == expected,
        'materialize_module_coverage_verified': not errors and set(rows) == expected and all(
            row['xla_module_timeline_count'] == 1 and row['materialize']['event_count'] > 0
            for row in rows.values()),
        'inner_event_coverage_verified': None,
        'overall_coverage_verified': None,
        'device_ranks': rows, 'coverage_errors': errors,
        'scope': ('Attribution only for observed native TPU jit_materialize modules. Module span includes gaps; '
                  'module unions may include waits. XLA Ops events are clipped to module intervals; event sums '
                  'may overlap and unions are not additive across names or scopes. Missing or empty scope '
                  'events and missing shape metadata are unknown, not zero cost. Expected inner phase/event '
                  'counts are unavailable, so inner/overall completeness and search acceptance are not verified. '
                  'Host events are excluded; decoded timeline intervals use picoseconds.'),
    }


def summarize_candidate_xplane(path, *, first, stop, trace_start, total_windows, expected_ranks,
                               windows=None):
    """Report verified device module coverage independently of the host manifest."""
    if not (trace_start == max(0, first - 1) <= first < stop <= total_windows and expected_ranks > 0):
        raise ValueError('invalid candidate capture bounds')
    path = Path(path)
    rows, errors, seen = {}, {}, set()
    with path.open('rb') as stream:
        size = stream.seek(0, 2)
        try:
            with mmap(stream.fileno(), 0, access=ACCESS_READ) as data:
                for field, plane in _fields(data, (0, size)):
                    if field != 1:
                        continue
                    name = next((_text(data, extent) for tag, extent in _fields(data, plane) if tag == 2), '')
                    match = _TPU.fullmatch(name)
                    if not match:
                        continue
                    rank = int(match[1])
                    if rank in seen:
                        errors[name] = 'duplicate TPU plane'
                        continue
                    seen.add(rank)
                    try:
                        rows[rank] = _device_profile(data, plane, stop - first, first - trace_start,
                                                     int(stop < total_windows), windows)
                    except (TypeError, ValueError) as error:
                        errors[name] = str(error)
        except (OSError, TypeError, ValueError) as error:
            errors['input'] = str(error)
    expected = set(range(expected_ranks))
    if seen != expected:
        errors['ranks'] = f'expected {sorted(expected)}, found {sorted(seen)}'
    phase_check = {}
    if windows:
        paths = {tuple(row['request2']['rings']) for row in rows.values() if 'request2' in row}
        phase_check['request2_coverage_verified'] = (
            not errors and set(rows) == expected and len(paths) == 1
            and all('request2' in row for row in rows.values()))
    return {
        **phase_check,
        'trace': path.name,
        'trace_bytes': size,
        'requested_window_range': [first, stop],
        'trace_start_window': trace_start,
        'expected_ranks': expected_ranks,
        'device_coverage_verified': not errors and set(rows) == expected,
        'device_ranks': rows,
        'coverage_errors': errors,
        'scope': ('Native device timelines for sampled XLA modules and clipped operations. Module unions may include '
                  'device-side waits. Top operation event sums may overlap. Host events are excluded. Consumer '
                  'operation unions use executed XLA Ops events with recognized metadata. S3 wire ordinals '
                  'cover the named packing and materialization scope. Unlisted operations or null comparator '
                  'shapes indicate absent evidence. Native S4 scope times include their compaction and fallback '
                  'operations. Counts are events, not full sort networks or committed jobs.'),
    }
