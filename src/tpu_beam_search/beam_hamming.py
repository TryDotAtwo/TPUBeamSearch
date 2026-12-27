"""Exact integer Hamming Q for a labelled permutation action."""
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np


class HammingTargets(NamedTuple):
    values: object
    restore: object
    reference: object = None
    columns: object = None

    def work(self, width):
        """Logical byte comparisons per parent, independent of XLA tiling."""
        n, stride = self.values.shape
        return dict(method="column_delta" if self.reference is not None else "dense",
                    comparisons=width + 2 * n * stride if self.reference is not None else n * width,
                    dense_comparisons=n * width, targets=n, positions_per_target=stride)


def hamming_targets(moves, goal):
    """Factor score computation only. S2 still sees every original action.

    For byte labels and at most 256 positions each stored position fits in
    one byte. Per-column modes minimize the total number of changed entries
    before padding. Count the largest support on *every* row before choosing.
    """
    inverse = np.asarray(goal)[np.argsort(moves, axis=1)].astype(np.uint8)
    distinct, restore = np.unique(inverse, axis=0, return_inverse=True)
    if len(distinct) == len(inverse):
        distinct, restore = inverse, None
    else:
        restore = restore.reshape(-1).astype(np.int32)
    n, width = distinct.shape
    if n <= 1 or width > np.iinfo(np.uint8).max + 1:
        return HammingTargets(distinct, restore)
    columns = np.arange(width)
    votes = np.zeros((width, np.iinfo(np.uint8).max + 1), np.int32)
    np.add.at(votes, (columns[None, :], distinct), 1)
    best = np.argmax(votes[columns, distinct], axis=0)
    base = distinct[best, columns]
    mismatch = distinct != base
    stride = int(np.count_nonzero(mismatch, axis=1).max())
    # Each correction needs a column and a new label, and tests the
    # old and new equality. Compare both table bytes and comparisons
    # against the already deduplicated dense implementation.
    if width + 2 * n * stride >= n * width:
        return HammingTargets(distinct, restore)
    indices = np.zeros((n, stride), np.uint8)
    values = np.full(indices.shape, base[0], np.uint8)
    row, col = np.nonzero(mismatch)
    offsets = np.cumsum(mismatch, axis=1)[row, col] - 1
    indices[row, offsets] = col
    values[row, offsets] = distinct[row, col]
    return HammingTargets(values, restore, base, indices)


def hamming_q(states, weights):
    """H(x[g], goal) = H(x, goal[g^-1]). Return keys in original move order."""
    targets, restore, base, columns = weights
    if base is None:
        scores = jnp.sum(states[:, None, :] != targets[None, :, :], axis=-1, dtype=jnp.uint32)
    else:
        common = jnp.sum(states != base, axis=1, dtype=jnp.int32)
        # A padding entry has old == new, even if position zero changes
        # elsewhere in this move. Use signed differences until the end.
        idx = columns.astype(jnp.int32)
        x = jnp.take(states, idx, axis=1, mode="clip")
        old = jnp.take(base, idx, axis=0, mode="clip")
        change = (x == old).astype(jnp.int32) - (x == targets).astype(jnp.int32)
        scores = (common[:, None] + jnp.sum(change, axis=-1, dtype=jnp.int32)).astype(jnp.uint32)
    return scores if restore is None else jnp.take(scores, restore, axis=1, mode="clip")
