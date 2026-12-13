from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.mark.parametrize('rank', range(8))
def test_rank_major_wire_is_projected_without_offset_rotation(rank):
    from tpu_beam_search.beam_final_count_exchange import pallas_rank_order_final_counts
    counts = np.array([[0,1,0x80000000,7,0,9,2,0xffffffff],
                       [3,0,4,0,5,0,6,1]],np.uint32)
    wire = np.full((16,128),123,np.uint32)
    for source in range(8):
        wire[2*source:2*source+2,0] = counts[:,source]
    got = pallas_rank_order_final_counts(jnp.asarray(wire),rank=rank,interpret=True)
    expected = np.zeros((2,128),np.uint32)
    expected[:,:8] = counts
    np.testing.assert_array_equal(got,expected)


def test_four_cpu_ranks_gather_source_counts_and_form_contiguous_exact_indices():
    import os
    from pathlib import Path
    import subprocess
    import sys

    code = r'''
import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P
from tpu_beam_search.beam_final_count_exchange import make_final_count_exchange
from tpu_beam_search.beam_final_indices import pallas_final_indices
from tpu_beam_search.beam_final_prefix import pallas_final_prefixes

devices = jax.devices()
assert len(devices) == 4 and all(d.platform == 'cpu' for d in devices), devices
mesh = Mesh(np.asarray(devices), ('core',))
exchange = make_final_count_exchange(mesh, interpret=True)
less = np.array([3, 1, 4, 2], np.uint32)
equal = np.array([2, 3, 1, 4], np.uint32)
counts = np.zeros((4, 2, 128), np.uint32)
counts[:, 0, 0] = less
counts[:, 1, 0] = equal

def local(local_counts):
    per_rank_counts = local_counts[0]
    global_counts = exchange(per_rank_counts)
    bases, totals = pallas_final_prefixes(global_counts, world_size=4)
    beam = jnp.zeros((2, 128), jnp.uint32).at[0, 0].set(15)
    error = jnp.zeros((1, 128), jnp.uint32)
    slots = jnp.arange(128, dtype=jnp.uint32)
    ordinal = jnp.stack((
        jnp.where(slots < per_rank_counts[0, 0], slots, jnp.uint32(0xffffffff)),
        jnp.where(slots < per_rank_counts[1, 0], slots, jnp.uint32(0xffffffff)),
    ))[:, None, :]
    indices, valid = pallas_final_indices(
        ordinal, bases, beam, error, rank=None, interpret=True)
    return global_counts, bases, totals, indices[None, ...], valid[None, ...]

mapped = jax.shard_map(
    local, mesh=mesh, in_specs=P('core', None, None),
    out_specs=(P(), P(), P(), P('core', None, None, None, None),
               P('core', None, None, None)), check_vma=False)
global_counts, bases, totals, indices, valid = mapped(jnp.asarray(counts))
expected_counts = np.zeros((2, 128), np.uint32)
expected_counts[0, :4] = less
expected_counts[1, :4] = equal
np.testing.assert_array_equal(np.asarray(global_counts), expected_counts)
assert int(totals[0, 0]) == 10 and int(totals[2, 0]) == 10
expected_less_bases = np.array([0, 3, 4, 8], np.uint32)
expected_equal_bases = np.array([10, 12, 15, 16], np.uint32)
np.testing.assert_array_equal(np.asarray(bases[0, :4]), expected_less_bases)
np.testing.assert_array_equal(np.asarray(bases[2, :4]), expected_equal_bases)

indices = np.asarray(indices)
valid = np.asarray(valid)
selected = []
for rank in range(4):
    for phase in range(2):
        for slot in range(128):
            if valid[rank, phase, 0, slot]:
                selected.append(int(indices[rank, phase, 0, 0, slot]))
assert sorted(selected) == list(range(15)), selected
assert len(selected) == len(set(selected)) == 15
'''
    env = os.environ.copy()
    env['XLA_FLAGS'] = '--xla_force_host_platform_device_count=4'
    root = Path(__file__).resolve().parents[1]
    src = str(root / 'src')
    env['PYTHONPATH'] = src + os.pathsep + env.get('PYTHONPATH', '')
    proc = subprocess.run(
        [sys.executable, '-c', code], cwd=root, env=env,
        capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_single_rank_actual_exchange_retains_phase_counts_and_clears_padding():
    from tpu_beam_search.beam_final_count_exchange import make_final_count_exchange
    counts = jnp.full((2,128),99,jnp.uint32).at[:,0].set(jnp.array([7,11],jnp.uint32))
    got = make_final_count_exchange(SimpleNamespace(size=1),interpret=True)(counts)
    expected = np.zeros((2,128),np.uint32)
    expected[:,0] = [7,11]
    np.testing.assert_array_equal(got,expected)


def test_eight_rank_final_count_exchange_traces_global_rank_order_control():
    from tpu_beam_search.beam_final_count_exchange import make_final_count_exchange
    fn = make_final_count_exchange(SimpleNamespace(size=8))
    trace = jax.make_jaxpr(fn,axis_env=[('core',8)])(
        jax.ShapeDtypeStruct((2,128),jnp.uint32))
    assert tuple(a.shape for a in trace.out_avals) == ((2,128),)
