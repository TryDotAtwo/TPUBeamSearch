"""Rank-local publication must not invoke Pallas on replicated shardings."""
import os
from pathlib import Path
import subprocess
import sys


def test_rank_local_states_and_rejected_publication_on_four_devices():
    root = Path(__file__).resolve().parents[1]
    code = r'''
import jax
import jax.numpy as jnp
import numpy as np
from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
from tpu_beam_search.beam_final_publication import (
    PublishedBeamDepth, commit_final_epoch_states, split_sharded_final_epoch_states)
from tpu_beam_search.beam_history import RankHistoryStore

devices = jax.devices('cpu')
assert len(devices) == 4
mesh = jax.sharding.Mesh(np.asarray(devices), ('core',))
sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('core'))
def values(shape, dtype):
    x = np.zeros((4, *shape), dtype)
    for rank in range(4): x[rank] = rank
    return jax.device_put(x, sharding)
state = FinalMaterializationState(values((128,128), np.uint8),
    values((1,5,128), np.uint32), values((1,128), np.uint32),
    values((2,128), np.uint32), values((1,128), np.uint32),
    values((2,128), np.uint32), values((1,128), np.uint32))
local = split_sharded_final_epoch_states(state, world_size=4)
for rank, item in enumerate(local):
    assert item.frontier.devices() == {devices[rank]}
    assert int(np.asarray(item.frontier)[0,0]) == rank
    assert item.history.devices() == {devices[rank]}
    assert int(np.asarray(item.history)[0,0,0]) == rank
old = PublishedBeamDepth(0, tuple(jax.device_put(np.zeros((128,128),np.uint8), d)
    for d in devices), (0,0,0,0), RankHistoryStore(world_size=4))
out = commit_final_epoch_states(old, states_by_rank=local,
    target_counts=jnp.zeros(4,jnp.uint32), move_count=2, interpret=True)
assert out is old and old.depth == 0
print('four-device local split and error rollback passed')
'''
    env = os.environ.copy()
    env['XLA_FLAGS'] = '--xla_force_host_platform_device_count=4'
    env['PYTHONPATH'] = str(root / 'src')
    process = subprocess.run([sys.executable, '-c', code], cwd=root, env=env,
                             capture_output=True, text=True, timeout=120)
    assert process.returncode == 0, process.stdout + process.stderr
    assert 'four-device local split and error rollback passed' in process.stdout
