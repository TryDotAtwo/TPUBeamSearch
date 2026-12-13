"""Physical eight-TPU S3/exchange/collector gate against saved CPU fixtures."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time
import jax
import numpy as np
from benchmarks.build_external_stream3_fixtures import sha
from benchmarks.beam_external_dedup_probe import digest
from tpu_beam_search.beam_remote_exchange import make_stream3_collect_call


def make_local_program(mesh, *, s3_peer_batch_size=None):
    call = make_stream3_collect_call(mesh, s3_peer_batch_size=s3_peer_batch_size)
    def local(*args):
        return tuple(x[None] for x in call(*(a[0] for a in args)))
    return local


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--s3-peer-batch-size',type=int,choices=range(1,8))
    parser.add_argument('--case',choices=('rollback','accept-tail'),default='rollback')
    parser.add_argument('--source-head',help='revision for a source bundle without Git metadata')
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True,exist_ok=True)
    fixture_root = Path(__file__).resolve().parents[1]/'tests/fixtures/stream3_collector'
    manifest = json.loads((fixture_root/'manifest.json').read_text())
    fixture = fixture_root/manifest['file']
    if sha(fixture) != manifest['sha256']:
        raise RuntimeError('fixture SHA mismatch')
    with np.load(fixture,allow_pickle=False) as data:
        inputs = tuple(data[name] for name in ('a','b','controls','words','payload','counts','thresholds','neutral'))
        legacy_fatal = data['expected_3']
        if args.case == 'accept-tail':
            # Saved source 1, lane 97 was independently routed to owner 0,
            # shard 1, bank A. Keep just that offset-7 candidate.
            a, b, controls, words, payload, counts, thresholds, neutral = inputs
            words[1, :, 0] = words[1, :, 97]
            payload[1, :, 0] = payload[1, :, 97]
            counts.fill(0)
            counts[1, 0] = 1
            controls.fill(0)
            accepted_a = a.copy()
            accepted_a[0, 1, :, 0] = data['expected_0'][0, 1, :, 0]
            accepted_controls = controls.copy()
            accepted_controls[0, 1, 2, 0] = 1
            expected = (accepted_a, b, accepted_controls, np.zeros_like(legacy_fatal))
        else:
            # Current admission propagates any rank-local failure across the
            # mesh, preserving both banks and all nonfatal control fields.
            if not legacy_fatal[:, 0, 0].any():
                raise ValueError('collector rollback fixture must contain a failing rank')
            expected_controls = inputs[2].copy()
            expected_controls[:, :, 7, 0] = 1
            expected_fatal = np.zeros_like(legacy_fatal)
            expected_fatal[:, 0, 0] = 1
            expected = (*inputs[:2], expected_controls, expected_fatal)
    devices = jax.devices()
    if len(devices) != 8 or any(d.platform != 'tpu' for d in devices):
        raise RuntimeError('requires eight physical TPU devices')
    source_head = args.source_head or subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    report = dict(source_sha=source_head,s3_peer_batch_size=args.s3_peer_batch_size,case=args.case,
        jax=jax.__version__,jaxlib=importlib.metadata.version('jaxlib'),
        libtpu=importlib.metadata.version('libtpu'),
        devices=[dict(id=d.id,kind=d.device_kind) for d in devices],
        scope='bounded128 S3/snapshot RDMA/collector; not full beam or CUDA parity',
        reference=manifest,input_sha256=digest(inputs),expected_sha256=digest(expected),exact=False)
    def save():
        (output/'stream3_collector.json').write_text(json.dumps(report,indent=2))
    save()
    print(json.dumps(report),flush=True)
    mesh = jax.sharding.Mesh(np.asarray(devices),('core',))
    specs = tuple(jax.sharding.PartitionSpec('core',*(None for _ in x.shape[1:])) for x in inputs)
    out_specs = tuple(jax.sharding.PartitionSpec('core',*(None for _ in x.shape[1:])) for x in expected)
    device_inputs = tuple(jax.device_put(x,jax.sharding.NamedSharding(mesh,p))
                          for x,p in zip(inputs,specs))
    local = make_local_program(mesh, s3_peer_batch_size=args.s3_peer_batch_size)
    fn = jax.jit(jax.shard_map(local,mesh=mesh,
        in_specs=specs,out_specs=out_specs,check_vma=False))
    start = time.perf_counter()
    exe = fn.lower(*device_inputs).compile()
    report['compile_seconds'] = time.perf_counter()-start
    (output/'stream3_collector.hlo.txt').write_text(exe.as_text())
    actual = tuple(np.asarray(x) for x in jax.block_until_ready(exe(*device_inputs)))
    mismatch = [int(np.count_nonzero(x != y)) for x,y in zip(actual,expected,strict=True)]
    report.update(exact=not any(mismatch),mismatches=mismatch,output_sha256=digest(actual),
                  actual_fatal=actual[3][:,0,0].tolist())
    save()
    if any(mismatch):
        raise RuntimeError('S3/exchange/collector mismatch')
    for _ in range(3):
        jax.block_until_ready(exe(*device_inputs))
    samples = []
    for _ in range(21):
        start = time.perf_counter_ns()
        jax.block_until_ready(exe(*device_inputs))
        samples.append((time.perf_counter_ns()-start)/1e6)
    report['timing'] = dict(scope='diagnostic fixture, not beam throughput',
        warmup=3,repeats=21,samples_ms=samples,median_ms=float(np.median(samples)),
        p10_ms=float(np.percentile(samples,10)),p90_ms=float(np.percentile(samples,90)))
    save()
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
