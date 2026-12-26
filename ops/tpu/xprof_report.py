"""Reduce one private XSpace. No compiler text, source paths, raw states or device IDs leave the VM."""
from collections import defaultdict
import json
from mmap import ACCESS_READ, mmap
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmarks import beam_candidate_xplane_summary as xp


def plugin(root):
    # Isolate XProf from the measured interpreter. Do this after timing.
    target = root / "profile-tools"
    subprocess.run([str(root / "tools/bin/uv"), "pip", "install",
                    "--only-binary", ":all:", "--python", sys.executable,
                    "--target", str(target), "xprof==2.24.4"],
                   env=dict(os.environ, UV_CACHE_DIR=str(root / "uv-cache")),
                   check=True, timeout=120)
    sys.path.insert(0, str(target))
    from xprof.convert import _pywrap_profiler_plugin
    return _pywrap_profiler_plugin


def _hlo_identifier(name):
    """Normalize just the optional HLO '%' prefix. Never use substring matches."""
    return name.partition(' = ')[0].strip().lstrip('%')


def timeline(path, links, *, windows=None):
    ranks = {}
    with path.open("rb") as stream, mmap(stream.fileno(), 0, access=ACCESS_READ) as data:
        for field, plane in xp._fields(data, (0, len(data))):
            if field != 1:
                continue
            device = next((xp._text(data, ext) for k, ext in xp._fields(data, plane) if k == 2), "")
            match = xp._TPU.fullmatch(device)
            if not match:
                continue
            rank = int(match[1])
            if rank in ranks:
                raise ValueError("ambiguous TPU plane")
            lines, entries, stat_names = xp._plane_timelines(data, plane)
            metadata = {i: xp._op_metadata(data, v, stat_names) for i, v in entries.items()}
            names = {i: meta[0] for i, meta in metadata.items()}
            if len(lines["XLA Modules"]) != 1 or not lines["XLA Ops"]:
                raise ValueError("missing XLA timeline")
            groups = defaultdict(list)
            aux = defaultdict(list)
            phases = defaultdict(list)
            sorts = defaultdict(list)
            for _, name, start, end in xp._events(data, lines["XLA Modules"][0], names):
                key = name.split("(", 1)[0]
                if key in (*xp._PRODUCER, xp._CONSUMER):
                    label = key
                elif "paged" in key:
                    label = "paged"
                elif "final" in key:
                    label = "final"
                else:
                    label = "other"
                    # Only fixed public operation names. Preserve the old
                    # aggregate so earlier traces are directly comparable.
                    if key in ("jit_stage", "jit_materialize", "jit_convert_element_type",
                               "jit_reshape", "jit_broadcast_in_dim", "jit__multi_slice",
                               "jit_squeeze", "jit_concatenate", "jit_copy", "jit_dynamic_slice",
                               "jit_slice", "jit_add", "jit_iota"):
                        aux[key].append((start, end))
                groups[label].append((start, end))
            # Disambiguate *before* attributing registers. An unclassified
            # instruction bearing the same identifier vetoes attribution too.
            opnames = {}
            consumers = sorted(groups.get(xp._CONSUMER, ()))
            ends = [b for _, b in consumers]
            apply = xp._union(aux.get("jit_materialize", ()))
            apply_ends = [b for _, b in apply]
            votes = []
            for line in lines["XLA Ops"]:
                for key, name, start, end in xp._events(data, line, names):
                    phase = metadata[key][1]
                    if (windows and name.startswith("pmax") and xp._OP_INSTANCE.sub("", name) == "pmax"
                            and any(xp._intersections(start, end, consumers, ends))):
                        votes.append((start, end))
                    if key not in opnames:
                        insn = next((xp._text(data, val) for tag, val in xp._fields(
                            data, entries[key]) if tag == 2), "")
                        opnames[key] = (_hlo_identifier(insn), _hlo_identifier(name))
                        for ident in opnames[key]:
                            if ident:
                                links[ident].add(phase)
                    if phase in xp._PAGED_APPLY_SCOPES:
                        phases[phase].extend(xp._intersections(start, end, apply, apply_ends))
                    elif phase:
                        phases[phase].append((start, end))
                        if phase == "bitonic" and metadata[key][2] is not None:
                            scope, planes, width = metadata[key][2]
                            sorts[f"{scope}/{planes}x{width}"].append((start, end))

            def summary(by_name):
                return {k: dict(count=len(v), union_ms=xp._seconds(xp._union(v)) * 1000)
                        for k, v in by_name.items()}

            # Measure the intersection on this device's clock. Host
            # lookahead and concurrent dispatch are not evidence of overlap.
            producer = xp._union(span for name in xp._PRODUCER for span in groups.get(name, ()))
            consumer = xp._union(groups.get(xp._CONSUMER, ()))
            both = xp._union(producer + consumer)
            all_spans = xp._union(span for spans in groups.values() for span in spans)
            ranks[rank] = dict(modules=summary(groups), other_modules=summary(aux), ops=summary(phases),
                               bitonic_by_scope_and_shape=summary(sorts),
                               module_union_ms=xp._seconds(all_spans) * 1000)
            if consumers and windows:
                try:
                    exchanges = [span for span in phases.get("s3_ici_exchange", ())
                                 if any(xp._intersections(*span, consumers, ends))]
                    ranks[rank]["rounds"] = xp._pressure_profile(
                        windows, consumers, exchanges, votes, partition=True)
                except ValueError:
                    # Other collective schedules or a truncated timeline.
                    ranks[rank]["rounds"] = None
            if producer and consumer:
                def ticks(spans):
                    return sum(stop - start for start, stop in spans)

                overlap = ticks(producer) + ticks(consumer) - ticks(both)
                ranks[rank]["window_intervals_ms"] = dict(
                    producer=ticks(producer) / 1e9, consumer=ticks(consumer) / 1e9,
                    producer_consumer_overlap=overlap / 1e9,
                    between_first_and_last=(both[-1][1] - both[0][0]) / 1e9,
                    outside_pair=(both[-1][1] - both[0][0] - ticks(both)) / 1e9)

    return ranks


def registers(tool, path, links):
    if not tool.built_with_embedded():
        return dict(status="unsupported_build")
    raw = tool.analyze_llo(str(path))
    if not raw.get("success") or not raw.get("modules"):
        return dict(status="no_llo_data")
    modules = raw["modules"]
    # Only emit numeric compiler fields. Missing fields stay missing.
    measures = defaultdict(list)
    def walk(obj, prefix=""):
        if not isinstance(obj, dict):
            return
        for key, value in obj.items():
            if not re.fullmatch(r"[A-Za-z_]+", key) or key in ("source_map", "instructions"):
                continue
            name = prefix + key
            if isinstance(value, dict):
                walk(value, name + ".")
            elif type(value) in (int, float) and re.search("spill|register|vreg|vmem|mxu|vpu|cycle|bundle|instruction", name, re.I):
                measures[name].append(value)

    by_phase = defaultdict(list)
    static = defaultdict(lambda: defaultdict(int))
    for mod in modules:
        walk(mod)
        phases = set()
        for field in ("hlo_instruction_name", "kernel_name"):
            name = mod.get(field)
            if isinstance(name, str):
                phases.update(links.get(_hlo_identifier(name), ()))
        phase = next(iter(phases)) if len(phases) == 1 else None
        if phase and type(mod.get("unique_registers")) is int:
            by_phase[phase].append(mod["unique_registers"])
            if type(mod.get("total_instructions")) is int:
                static[phase]["instructions"] += mod["total_instructions"]
            for name, count in (mod.get("opcode_histogram") or {}).items():
                if (type(count) is int and re.fullmatch("OPCODE_(DMA_[A-Z_]+|[A-Z_]*SPILL[A-Z_]*)", name)):
                    static[phase][name] += count
            for unit, count in (mod.get("execution_unit_summary") or {}).items():
                if type(count) is int and unit in ("MXU", "VPU", "SCALAR", "VECTOR", "DMA"):
                    static[phase][unit] += count
    # Static counts of distinct register names per program. They are
    # neither simultaneous liveness nor runtime spill counters.
    grouped = {k: dict(modules=len(v), min_unique=min(v), max_unique=max(v))
               for k, v in by_phase.items()}
    return dict(status="analyzed", modules=len(modules), unique_registers_by_phase=grouped,
                static_instruction_counts_by_phase=dict(static),
                fields={k: dict(observations=len(v), maximum=max(v), total=sum(v))
                        for k, v in measures.items()})


def main(root):
    target = root / "profile.json"
    files = list((root / "trace").rglob("*.xplane.pb"))
    if len(files) != 1:
        target.write_text(json.dumps(dict(status="unexpected_xplane_count", files=len(files))))
        return
    path, = files
    report = dict(status="observed", xplane_bytes=path.stat().st_size)
    links = defaultdict(set)
    try:
        windows = None
        source = root / "search.json"
        if source.is_file():
            graph = json.loads(source.read_text())["geometry"]
            count, step = graph["work"]["rings"], graph["rings_per_consume"]
            windows = [(i, min(step, count - i)) for i in range(0, count, step)]
        ranks = timeline(path, links, windows=windows)
        report["ranks"] = ranks
        paths = [row.get("rounds") for row in ranks.values()]
        report["matched_votes"] = bool(
            windows and len(paths) == graph["rank_count"] and all(paths)
            and len({tuple(entry["rings"]) for entry in paths}) == 1)
    except Exception as exc:
        links.clear()
        report["timeline_error"] = type(exc).__name__
    target.write_text(json.dumps(report, allow_nan=False))
    try:
        report["llo"] = registers(plugin(root), path, links)
    except Exception as exc:
        report["llo"] = dict(status="unavailable", reason=type(exc).__name__)
    target.write_text(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sys.argv[2:] == ["--check"]:
        print("XProf embedded:", plugin(root).built_with_embedded())
    else:
        main(root)
