"""Eight-device reserved S4 and ordinary wide resident S4 probes."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time
from unittest.mock import patch
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.beam_external_dedup_probe import digest
from tpu_beam_search import beam_s4_s5_service
from tpu_beam_search.beam_s4_commit import pallas_run_reserved_s4


WIDE_WIDTH, WIDE_LIVE, WIDE_BINS = 1048576, 918528, 307201
WIDE_VARIANTS = (('t128-7', 128, False), ('t512-7', 512, False), ('t128-6', 128, True))


def wide_words(rank):
    rng = np.random.default_rng(20261213 + rank)
    words = np.zeros((8, WIDE_WIDTH), np.uint32)
    words[6] = 0xffffffff
    words[:4, :WIDE_LIVE] = rng.integers(0, 1 << 32, (4, WIDE_LIVE), dtype=np.uint32)
    words[4, :WIDE_LIVE] = rng.integers(0, 58781696, WIDE_LIVE, dtype=np.uint32)
    words[6, :WIDE_LIVE] = rng.integers(0, WIDE_BINS, WIDE_LIVE, dtype=np.uint32)
    sources = rng.integers(0, 8, WIDE_LIVE, dtype=np.uint32)
    moves = rng.integers(0, 30, WIDE_LIVE, dtype=np.uint32)
    words[7, :WIDE_LIVE] = (sources << 16) | (rank << 8) | moves
    duplicate = np.arange(1024, WIDE_LIVE, 16)
    words[:4, duplicate] = words[:4, duplicate - 1]
    words[:, 128] = words[:, 127]
    words[:4, 0] = 0
    words[:4, 1] = 0xffffffff
    return words


def wide_reference(words):
    live = words[:, :WIDE_LIVE]
    order = np.lexsort((np.arange(WIDE_LIVE), *live[[7, 4, 5, 6, 0, 1, 2, 3]]))
    changed = np.any(live[:4, order[1:]] != live[:4, order[:-1]], axis=0)
    selected = order[np.r_[True, changed]]
    count = np.zeros((1, 128), np.uint32)
    count[0, 0] = selected.size
    records = np.zeros_like(words)
    records[6] = 0xffffffff
    records[:, :selected.size] = live[:, selected]
    histogram = np.full((1, WIDE_WIDTH + 128), 0xffffffff, np.uint32)
    histogram[0, :selected.size] = np.sort(records[6, :selected.size])
    histogram[0, WIDE_WIDTH:] = count[0]
    return digest((records, histogram, count)), int(selected.size)


def local_wide(a, b, control):
    slot, count, cutoff = control[0]
    return tuple(value[None] for value in beam_s4_s5_service._prepare_single_resident_s4(
        a[0], b[0], jnp.int32(0), slot.astype(jnp.int32), jnp.uint32(0), count[None], cutoff[None],
        bins=WIDE_BINS, interpret=False))


def run_wide_probe(output, devices):
    report_file = output / 's4_ordinary_wide.json'
    report = dict(status='preparing', selected=None, cases=[], capacity=WIDE_WIDTH,
        dirty_per_rank=WIDE_LIVE, jax=jax.__version__,
        jaxlib=importlib.metadata.version('jaxlib'), libtpu=importlib.metadata.version('libtpu'),
        devices=[dict(id=d.id, kind=d.device_kind) for d in devices],
        scope='ordinary S4 single-sibling prepare, full records/histogram/count; one pair per rank',
        selection_rule='candidate warm median at most 97% of control and p90 below control p10')

    def save():
        report_file.write_text(json.dumps(report, indent=2), encoding='utf-8')

    save()
    mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
    ranked = jax.sharding.PartitionSpec('core')
    sharding = jax.sharding.NamedSharding(mesh, ranked)
    neutral = np.zeros((1, 1, 8, WIDE_WIDTH), np.uint32)
    neutral[:, :, 6] = 0xffffffff
    a, b, expected, winner_counts = [], [], [], []
    for rank, device in enumerate(devices):
        words = wide_words(rank)
        reference, count = wide_reference(words)
        expected.append(reference)
        winner_counts.append(count)
        source = jax.device_put(words[None, None], device)
        empty = jax.device_put(neutral, device)
        first, second = (empty, source) if rank % 2 else (source, empty)
        a.append(first)
        b.append(second)
    bank_shape = (len(devices), 1, 8, WIDE_WIDTH)
    a, b = (jax.make_array_from_single_device_arrays(bank_shape, sharding, rows)
            for rows in (a, b))
    controls = np.asarray([(rank % 2, WIDE_LIVE, 0xffffffff)
                           for rank in range(len(devices))], np.uint32)
    inputs = jax.block_until_ready((a, b, jax.device_put(controls, sharding)))
    report.update(status='running', expected_sha256_by_rank=expected,
                  expected_winners_by_rank=winner_counts)

    for name, tile, direct in WIDE_VARIANTS:
        case = dict(name=name, tile_candidates=tile, direct_packed_reconstruction=direct,
                    status='lowering', exact=False)
        report['cases'].append(case)
        save()
        try:
            fn = jax.jit(jax.shard_map(local_wide, mesh=mesh, in_specs=(ranked,) * 3,
                                      out_specs=(ranked,) * 3, check_vma=False))
            started = time.perf_counter()
            with patch.multiple(beam_s4_s5_service,
                    _ORDINARY_PACKED_S4_SORT_TILE_CANDIDATES=tile,
                    _ORDINARY_PACKED_S4_DIRECT_RECONSTRUCTION=direct):
                lowered = fn.lower(*inputs)
            case.update(lower_s=time.perf_counter() - started, status='compiling')
            save()
            started = time.perf_counter()
            compiled = lowered.compile()
            case.update(compile_s=time.perf_counter() - started, status='executing')
            fields = ('argument_size_in_bytes', 'output_size_in_bytes', 'temp_size_in_bytes',
                      'alias_size_in_bytes')
            analysis = compiled.memory_analysis()
            case['compiled_memory_bytes'] = {field: getattr(analysis, field, None) for field in fields}
            save()
            started = time.perf_counter()
            actual = jax.block_until_ready(compiled(*inputs))
            case['first_execute_s'] = time.perf_counter() - started
            shards = [{shard.device: shard.data for shard in value.addressable_shards}
                      for value in actual]
            actual_sha = [digest(np.asarray(parts[device])[0] for parts in shards)
                          for device in devices]
            del actual, shards
            case.update(exact=actual_sha == expected, output_sha256_by_rank=actual_sha)
            if not case['exact']:
                raise RuntimeError('ordinary S4 record, histogram or count mismatch')
            case.update(status='timing')
            save()
            for _ in range(2):
                jax.block_until_ready(compiled(*inputs))
            samples = []
            for _ in range(7):
                started = time.perf_counter()
                jax.block_until_ready(compiled(*inputs))
                samples.append((time.perf_counter() - started) * 1e3)
            case.update(status='passed', samples_ms=samples, median_ms=float(np.median(samples)),
                        p10_ms=float(np.percentile(samples, 10)), p90_ms=float(np.percentile(samples, 90)),
                        cumulative_allocator_peak_bytes=[
                            (device.memory_stats() or {}).get('peak_bytes_in_use') for device in devices])
            del compiled, lowered, fn
        except Exception as error:
            case.update(failed_stage=case['status'], status='failed',
                        error=f'{type(error).__name__}: {error}')
        save()

    control = report['cases'][0]
    if control['status'] == 'passed':
        eligible = [case for case in report['cases'][1:]
                    if case['status'] == 'passed' and case['p90_ms'] < control['p10_ms']
                    and case['median_ms'] <= 0.97 * control['median_ms']]
        best = min(eligible, key=lambda case: case['median_ms'], default=control)
        report.update(status='passed', selected={key: best[key] for key in
            ('name', 'tile_candidates', 'direct_packed_reconstruction', 'median_ms')})
    else:
        report['status'] = 'failed'
    save()
    print(json.dumps(report, indent=2), flush=True)
    if report['status'] != 'passed':
        raise RuntimeError('ordinary S4 control failed')


def fixtures():
    words = np.zeros((8,8,128),np.uint32)
    a,b = np.full((8,1,128),11,np.uint32),np.full((8,1,128),22,np.uint32)
    control = np.zeros((8,4,128),np.uint32)
    threshold = np.zeros((8,1),np.uint32)
    expected = [words.copy(),a.copy(),b.copy(),control.copy()]
    expected[0][:,6,:] = np.uint32(0xffffffff)
    for rank in range(8):
        words[rank,0,:4] = [1,2,1,3]
        words[rank,6,:4] = [7,5,3,8]
        words[rank,4,:4] = [10,20,30,40]
        # Both active slots, empty results and nonempty results on each slot.
        active = (rank//2)%2
        threshold[rank,0] = 7 if rank%2 == 0 else 0
        control[rank,:,0] = (2,2,1,active)
        hist = np.zeros((1,128),np.uint32)
        count = 0
        if rank%2 == 0:
            expected[0][rank,:,:2] = words[rank][:,[2,1]]
            hist[0,3],hist[0,5] = 1,1
            count = 2
        expected[2 if active == 0 else 1][rank] = hist
        expected[3][rank,:,0] = (count,0,0,active^1)
    return (words,a,b,control,threshold),tuple(expected)


def local_job(*args):
    return tuple(x[None] for x in pallas_run_reserved_s4(*(a[0] for a in args),bins=128))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--wide-sort', action='store_true',
                        help='compare three native full-width ordinary S4 settings')
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True,exist_ok=True)
    devices = jax.devices()
    if len(devices) != 8 or any(d.platform != 'tpu' for d in devices):
        raise RuntimeError('requires eight physical TPU devices')
    if args.wide_sort:
        run_wide_probe(output, devices)
        return
    inputs,expected = fixtures()
    report = dict(source_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        jax=jax.__version__,jaxlib=importlib.metadata.version('jaxlib'),
        libtpu=importlib.metadata.version('libtpu'),
        devices=[dict(id=d.id,kind=d.device_kind) for d in devices],
        scope='reserved128 S4 dedup/histogram/commit; no ready queue, S5, production histogram width or beam throughput',
        input_sha256=digest(inputs),expected_sha256=digest(expected),exact=False)
    def save():
        (output/'s4_reserved.json').write_text(json.dumps(report,indent=2))
    save()
    print(json.dumps(report),flush=True)
    mesh = jax.sharding.Mesh(np.asarray(devices),('core',))
    specs = tuple(jax.sharding.PartitionSpec('core',*(None for _ in x.shape[1:])) for x in inputs)
    out_specs = tuple(jax.sharding.PartitionSpec('core',*(None for _ in x.shape[1:])) for x in expected)
    args = tuple(jax.device_put(x,jax.sharding.NamedSharding(mesh,p)) for x,p in zip(inputs,specs))
    fn = jax.jit(jax.shard_map(local_job,mesh=mesh,in_specs=specs,out_specs=out_specs,check_vma=False))
    start = time.perf_counter()
    exe = fn.lower(*args).compile()
    report['compile_seconds'] = time.perf_counter()-start
    (output/'s4_reserved.hlo.txt').write_text(exe.as_text())
    actual = tuple(np.asarray(x) for x in jax.block_until_ready(exe(*args)))
    mismatch = [int(np.count_nonzero(x != y)) for x,y in zip(actual,expected,strict=True)]
    report.update(exact=not any(mismatch),mismatches=mismatch,output_sha256=digest(actual))
    save()
    if any(mismatch):
        raise RuntimeError('reserved S4 mismatch')
    for _ in range(3):
        jax.block_until_ready(exe(*args))
    samples = []
    for _ in range(21):
        start = time.perf_counter_ns()
        jax.block_until_ready(exe(*args))
        samples.append((time.perf_counter_ns()-start)/1e6)
    report['timing'] = dict(warmup=3,repeats=21,samples_ms=samples,
        median_ms=float(np.median(samples)),p10_ms=float(np.percentile(samples,10)),
        p90_ms=float(np.percentile(samples,90)))
    save()
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
