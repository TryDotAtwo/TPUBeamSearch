"""Eight physical TPU response routing gate; no frontier publication/timing."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import jax
import numpy as np
from benchmarks.beam_external_dedup_probe import digest
from benchmarks.beam_response_epoch_fixture import fixtures,expected_epoch
from tpu_beam_search.beam_final_response_routing import pallas_prepare_final_response_exchange
from tpu_beam_search.beam_final_response_chunk import make_final_response_chunk_call
from tpu_beam_search.beam_final_chunk import pallas_pack_final_chunk


def validate_epoch(actual, expected):
    wire, control = map(np.asarray, actual)
    want_wire, want_control = map(np.asarray, expected)
    shape_ok = (wire.shape == want_wire.shape == (8, 1024, 128)
                and control.shape == want_control.shape == (8, 2, 128))
    dtype_ok = (wire.dtype == want_wire.dtype == np.dtype('uint8')
                and control.dtype == want_control.dtype == np.dtype('uint32'))
    hash_ok = digest((wire, control)) == digest((want_wire, want_control))
    mismatches = ([[int(np.count_nonzero(a[rank] != b[rank])) for rank in range(8)]
                   for a, b in ((wire, want_wire), (control, want_control))]
                  if shape_ok else None)
    exact = bool(shape_ok and dtype_ok and hash_ok
                 and all(not any(row) for row in mismatches))
    return dict(exact=exact, shape_ok=shape_ok, dtype_ok=dtype_ok,
                hash_ok=hash_ok, mismatches=mismatches,
                wire_shape=list(wire.shape), control_shape=list(control.shape),
                wire_dtype=str(wire.dtype), control_dtype=str(control.dtype),
                output_sha256=digest((wire, control)))


def diagnose_self_epoch(wire, prepared, actual, expected):
    """Bounded failure evidence for the first nonempty self-routed epoch."""
    grouped, intervals, error = map(np.asarray, prepared)
    got_wire, got_control = map(np.asarray, actual)
    want_wire, want_control = map(np.asarray, expected)
    live = 129
    grouped_mismatches = []
    interval_mismatches = []
    for rank in range(8):
        words = wire[rank, :live].copy().view('<u4').T
        grouped_mismatches.append(int(np.count_nonzero(grouped[rank, :32, :live] != words)))
        want_intervals = np.zeros((3, 128), np.uint32)
        want_intervals[1, rank] = live
        want_intervals[0, rank+1:8] = live
        interval_mismatches.append(int(np.count_nonzero(intervals[rank] != want_intervals)))
    differences = got_wire != want_wire
    positions = np.argwhere(differences)
    samples = [[int(x) for x in (*position, got_wire[tuple(position)], want_wire[tuple(position)])]
               for position in positions[:32]]
    return dict(grouped_live_word_mismatches=grouped_mismatches,
                interval_mismatches=interval_mismatches,
                preparation_error=[int(error[rank, 0, 0]) for rank in range(8)],
                wire_mismatches_by_byte_column=np.count_nonzero(differences, axis=(0, 1)).astype(int).tolist(),
                wire_mismatches_by_row=np.count_nonzero(differences, axis=2).astype(int).tolist(),
                first_wire_mismatches=samples,
                control_mismatches=int(np.count_nonzero(got_control != want_control)))


def diagnose_self_packet(packet, controls, wire):
    packet, controls = map(np.asarray, (packet, controls))
    mismatches = []
    control_mismatches = []
    for rank in range(8):
        expected = np.zeros((8,32,128),np.uint32)
        expected[rank] = wire[rank,:128].copy().view('<u4').T
        expected_control = np.zeros((8,2,128),np.uint32)
        expected_control[rank,0,0] = 128
        mismatches.append(int(np.count_nonzero(packet[rank] != expected)))
        control_mismatches.append(int(np.count_nonzero(controls[rank] != expected_control)))
    return dict(packet_word_mismatches=mismatches,
                packet_control_mismatches=control_mismatches)


def local_pack_probe(mesh):
    spec=jax.sharding.PartitionSpec('core',None,None)
    replicated=jax.sharding.PartitionSpec()
    def call(grouped,intervals,error,index):
        packet,control=pallas_pack_final_chunk(grouped[0,:32],intervals[0],index,
            world_size=mesh.size,prior_error=error[0])
        return packet[None],control[None]
    return jax.jit(jax.shard_map(call,mesh=mesh,
        in_specs=(spec,spec,spec,replicated),out_specs=(spec,spec),check_vma=False))


def local_calls(mesh, *, prepare_interpret=False, epoch_interpret=False):
    def prepare(wire,requests,control,validation):
        return tuple(x[None] for x in pallas_prepare_final_response_exchange(
            wire[0],requests[0],control[0],validation[0],world_size=mesh.size,
            interpret=prepare_interpret))
    call=make_final_response_chunk_call(mesh,wire_width=128,interpret=epoch_interpret)
    def epoch(grouped,intervals,error,index):
        return tuple(x[None] for x in call(grouped[0],intervals[0],error[0],index))
    return prepare,epoch


def sharded_calls(mesh, *, prepare_interpret=False, epoch_interpret=False):
    spec=jax.sharding.PartitionSpec('core',None,None)
    replicated=jax.sharding.PartitionSpec()
    prepare,epoch=local_calls(mesh,prepare_interpret=prepare_interpret,
                              epoch_interpret=epoch_interpret)
    prep=jax.jit(jax.shard_map(prepare,mesh=mesh,in_specs=(spec,)*4,
        out_specs=(spec,)*3,check_vma=False))
    step=jax.jit(jax.shard_map(epoch,mesh=mesh,in_specs=(spec,spec,spec,replicated),
        out_specs=(spec,spec),check_vma=False))
    return prep,step


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    output=parser.parse_args().output
    output.mkdir(parents=True,exist_ok=False)
    devices=jax.devices()
    if len(devices)!=8 or any(d.platform!='tpu' for d in devices):
        raise RuntimeError('requires eight physical TPU devices')
    report=dict(source_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        runtime={k:importlib.metadata.version(k) for k in ('jax','jaxlib','libtpu')},
        devices=[dict(id=d.id,kind=d.device_kind) for d in devices],
        scope='routed response epochs, no materialization/publication or timing',
        exact=False,cases=[])
    def save():
        (output/'response_epoch.json').write_text(json.dumps(report,indent=2))
    save()
    mesh=jax.sharding.Mesh(np.asarray(devices),('core',))
    spec=jax.sharding.PartitionSpec('core',None,None)
    replicated=jax.sharding.PartitionSpec()
    sharding=jax.sharding.NamedSharding(mesh,spec)
    prep,step=sharded_calls(mesh)
    prep_exe=step_exe=None
    for name,inputs in fixtures():
        row=dict(name=name,input_sha256=digest(inputs),epochs=[],exact=False)
        report['cases'].append(row)
        save()
        args=tuple(jax.device_put(x,sharding) for x in inputs)
        if prep_exe is None:
            lowered=prep.lower(*args)
            (output/'prepare.mlir').write_text(lowered.as_text())
            prep_exe=lowered.compile()
            (output/'prepare.hlo.txt').write_text(prep_exe.as_text())
        prepared=jax.block_until_ready(prep_exe(*args))
        for index in range(3):
            wire,requests,control,validation=inputs
            expected=expected_epoch(wire,requests,control[:,0,0],
                (control[:,1,0]!=0)|(validation[:,0,0]!=0),index)
            item=dict(epoch=index,expected_sha256=digest(expected),exact=False)
            row['epochs'].append(item)
            save()
            print(name,index,flush=True)
            number=jax.device_put(np.array([index],np.uint32),
                jax.sharding.NamedSharding(mesh,replicated))
            if step_exe is None:
                lowered=step.lower(*prepared,number)
                (output/'epoch.mlir').write_text(lowered.as_text())
                step_exe=lowered.compile()
                (output/'epoch.hlo.txt').write_text(step_exe.as_text())
            actual=tuple(np.asarray(x) for x in jax.block_until_ready(step_exe(*prepared,number)))
            item.update(validate_epoch(actual,expected))
            if not item['exact'] and name == 'self' and index == 0:
                item['diagnostic'] = diagnose_self_epoch(wire,prepared,actual,expected)
                packet,packet_controls=jax.block_until_ready(local_pack_probe(mesh)(*prepared,number))
                item['diagnostic'].update(diagnose_self_packet(packet,packet_controls,wire))
            save()
            if not item['exact']:
                raise RuntimeError(f'{name} epoch{index}: response mismatch')
        row['exact']=True
        save()
    report['exact']=True
    save()


if __name__=='__main__':
    main()
