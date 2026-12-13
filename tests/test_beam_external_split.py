import numpy as np
import jax
import jax.numpy as jnp
import pytest
from tpu_beam_search import beam_external_sort as module


@pytest.mark.parametrize('n,count,mode,rank,world', [
    (256, 0, 'mixed', 3, 8), (256, 256, 'mixed', 3, 8),
    (256, 129, 'local', 3, 8), (256, 255, 'remote', 3, 8),
    (512, 511, 'mixed', 3, 8), (256, 129, 'mixed', 0, 1),
    (512, 483, 'mixed', 255, 256), (8192, 5760, 'mixed', 0, 4),
])
def test_external_split_preserves_records_order_counts_and_neutral_tail(n, count, mode, rank, world):
    # Dropping parent high words, sorting by parent, or including invalid tails
    # must change this independent expected partition.
    assert hasattr(module, 'pallas_external_stream3_split')
    words = np.arange(8*n, dtype=np.uint32).reshape(8, n)
    words[5] += np.uint32(0x80000000)
    owners = np.arange(n, dtype=np.uint32) % world
    if mode == 'local':
        owners[:] = rank
    if mode == 'remote':
        owners[:] = 7
    control = np.zeros((1, 128), np.uint32)
    control[0, 0] = count
    actual = module.pallas_external_stream3_split(
        jnp.asarray(words), jnp.asarray(owners[None]), jnp.asarray(control),
        local_rank=rank, world_size=world, interpret=True)
    records = words.copy()
    records[7] = (rank << 16) | (owners << 8) | (words[7] & 255)
    local_ids = [i for i in range(count) if owners[i] == rank]
    remote_ids = sorted((i for i in range(count) if owners[i] != rank),
                        key=lambda i: (int(owners[i]), i))
    expected = []
    for ids in (local_ids, remote_ids):
        out = np.zeros_like(words)
        out[6] = np.uint32(0xffffffff)
        out[:, :len(ids)] = records[:, ids]
        expected.append(out)
    lc = np.zeros((1, ((world + 128) // 128) * 128), np.uint32)
    lc[0, 0] = len(local_ids)
    counts = np.zeros_like(lc)
    for i in remote_ids:
        counts[0, owners[i]] += 1
    offsets = np.zeros_like(lc)
    offsets[0, 1:world+1] = np.cumsum(counts[0, :world])
    for got, want in zip(actual, (*expected, lc, counts, offsets), strict=True):
        np.testing.assert_array_equal(got, want)


def test_external_split_uses_the_mesh_rank_and_absolute_peer_order():
    owners = np.array([3, 1, 0, 1, 2, 0, 3, 2], np.uint32)
    words = np.arange(4 * 8 * 128, dtype=np.uint32).reshape(4, 8, 128)
    owner_tile = jnp.asarray(np.pad(owners, (0, 120))[None])
    count = jnp.zeros((1, 128), jnp.uint32).at[0, 0].set(len(owners))

    def split(rank_words):
        return module.pallas_external_stream3_split(
            rank_words, owner_tile, count, local_rank=None, world_size=4)

    local, remote, local_count, counts, offsets = jax.jit(jax.vmap(split, axis_name='core'))(
        jnp.asarray(words))
    for rank in range(4):
        own = np.flatnonzero(owners == rank)
        peers = np.argsort(owners, kind='stable')
        peers = peers[owners[peers] != rank]
        np.testing.assert_array_equal(local[rank, :7, :2], words[rank, :7][:, own])
        np.testing.assert_array_equal(remote[rank, :7, :6], words[rank, :7][:, peers])
        np.testing.assert_array_equal(remote[rank, 7, :6],
                                      (rank << 16) | (owners[peers] << 8) | (words[rank, 7, peers] & 255))
        np.testing.assert_array_equal(local_count[rank, 0, :2], [2, 0])
        expected_counts = np.where(np.arange(4) == rank, 0, 2)
        np.testing.assert_array_equal(counts[rank, 0, :4], expected_counts)
        np.testing.assert_array_equal(offsets[rank, 0, 1:5], expected_counts.cumsum())
