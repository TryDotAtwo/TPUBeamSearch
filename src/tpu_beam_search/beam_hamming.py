"""Exact integer Hamming Q for a labelled permutation action."""
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

from jax.tree_util import register_dataclass
import jax.numpy as jnp
import numpy as np


@partial(register_dataclass, data_fields=("delta", "dense"), meta_fields=("dense_first",))
@dataclass(frozen=True)
class _MixedRows:
    delta: object
    dense: object
    dense_first: bool

    def __len__(self):
        return self.delta.shape[0] + self.dense.shape[0]


@partial(register_dataclass, data_fields=("rows", "multiplicities"), meta_fields=())
@dataclass(frozen=True)
class _WeightedRows:
    rows: object
    multiplicities: object

    def __len__(self):
        return len(self.rows)


def _cost(n, width, corrected, stride):
    """Logical comparisons and state operands per parent."""
    direct = (n - corrected) * width + (width if corrected else 0)
    # One indexed state byte serves both comparisons in a correction.
    return direct + 2 * corrected * stride, direct + corrected * stride


class HammingTargets(NamedTuple):
    values: object
    restore: object
    reference: object = None
    columns: object = None

    def work(self, width):
        """Logical byte comparisons per parent, independent of XLA tiling."""
        rows = self.values
        weight_bytes = 0
        if isinstance(rows, _WeightedRows):
            # Report comparisons over the actual columns, even if the
            # caller has the original logical width before compression.
            width = rows.multiplicities.shape[0]
            weight_bytes = rows.multiplicities.nbytes
            rows = rows.rows
        n = len(rows)
        k, stride = self.columns.shape if self.columns is not None else (0, width)
        comparisons, reads = _cost(n, width, k, stride)
        extra = k * stride * (self.columns.dtype.itemsize - 1) if k else 0
        method = "column_delta" if k else "dense"
        if isinstance(rows, _MixedRows):
            method = "mixed"
        restore_bytes = 0 if self.restore is None else self.restore.nbytes
        return dict(method=method, comparisons=comparisons, dense_comparisons=n * width,
                    targets=n, positions_per_target=stride, delta_targets=k, dense_targets=n - k,
                    state_operands=reads,
                    table_bytes=comparisons + extra + weight_bytes + restore_bytes)


def _partition(support, width, restore, index_size):
    """Choose at most one correction shape and one direct shape for a fixed base.

    Keep the previous best single table unless fewer comparisons fit both
    its retained bytes and its logical state operand count. These bounds
    make no claim about XLA fusion, physical traffic or time on a chip.
    """
    n = len(support)
    stride = int(support.max())
    uniform = _cost(n, width, n, stride)
    # One position and one label per correction. Their storage widths
    # can differ although both comparisons are still between byte labels.
    table = uniform[0] + n * stride * (index_size - 1)
    dense = (n * width, n * width)
    if uniform[0] < dense[0] and table <= dense[0]:
        budget, operands = uniform
    else:
        (budget, operands), table = dense, dense[0]
    existing = 0 if restore is None else restore.nbytes
    best = (budget, table + existing)
    split = None

    def offer(k, t, *, dense_first=False, reorder=False):
        nonlocal best, split
        if not k:
            return
        comparisons, reads = _cost(n, width, k, t)
        # Reuse a duplicate-action map by composition. Only a newly
        # introduced gather needs another int32 per original action.
        index_bytes = n * np.dtype(np.int32).itemsize if reorder and restore is None else existing
        stored = comparisons + k * t * (index_size - 1) + index_bytes
        if comparisons >= budget or reads > operands or stored > table + existing:
            return
        if (comparisons, stored) < best:
            best = comparisons, stored
            split = k, t, dense_first, reorder

    # At fixed t with (1+index_size)*t < width, every added correction row reduces
    # comparisons, operands and bytes. Try all such rows together, plus
    # maximal contiguous end groups which need no new restore table.
    for t in map(int, np.unique(support)[:-1]):
        if (1 + index_size) * t >= width:
            break
        direct = support > t
        if restore is None:
            offer(int(direct.argmax()), t)
            offer(int(direct[::-1].argmax()), t, dense_first=True)
        offer(n - int(direct.sum()), t, reorder=True)
    return split


def hamming_targets(moves, goal, *, multiplicities=None):
    """Factor score computation only. S2 still sees every original action.

    Keep labels as bytes and use the smallest unsigned position type.
    Per-column modes minimize the total number of changed entries
    before padding. Price the actual rectangular groups after padding.

    A compressed coordinate can stand for several equal-cost comparisons.
    Moving the permutation from the state to the goal keeps a single
    shared weight vector exactly when every move preserves those weights.
    """
    if multiplicities is not None:
        multiplicities = np.asarray(multiplicities)
        if (multiplicities.dtype != np.uint32 or multiplicities.ndim != 1
                or multiplicities.shape != np.shape(goal) or np.any(multiplicities == 0)
                or multiplicities.sum(dtype=np.uint64) > np.iinfo(np.int32).max):
            raise ValueError("expected positive uint32 multiplicities matching goal with int32 total")
        moves = np.asarray(moves)
        if moves.ndim != 2 or moves.dtype.kind not in "iu" or moves.shape[1:] != multiplicities.shape:
            raise ValueError("expected integer permutations of the weighted coordinates")
    order = np.argsort(moves, axis=1)
    if multiplicities is not None:
        if (np.any(np.take_along_axis(moves, order, axis=1) != np.arange(len(multiplicities)))
                or np.any(multiplicities[order] != multiplicities)):
            raise ValueError("every permutation must preserve coordinate multiplicities")
    targets = _factor_targets(np.asarray(goal)[order].astype(np.uint8))
    if multiplicities is None:
        return targets
    return targets._replace(values=_WeightedRows(targets.values, multiplicities.copy()))


def _factor_targets(inverse):
    distinct, restore = np.unique(inverse, axis=0, return_inverse=True)
    if len(distinct) == len(inverse):
        distinct, restore = inverse, None
    else:
        restore = restore.reshape(-1).astype(np.int32)
    n, width = distinct.shape
    index = np.min_scalar_type(width - 1)
    if n <= 1:
        return HammingTargets(distinct, restore)
    columns = np.arange(width)
    votes = np.zeros((width, np.iinfo(np.uint8).max + 1), np.int32)
    np.add.at(votes, (columns[None, :], distinct), 1)
    best = np.argmax(votes[columns, distinct], axis=0)
    base = distinct[best, columns]
    mismatch = distinct != base
    support = np.count_nonzero(mismatch, axis=1)
    split = _partition(support, width, restore, index.itemsize)
    if split is None:
        stride = int(support.max())
        if (width + 2 * n * stride >= n * width
                or width + (index.itemsize + 1) * n * stride > n * width):
            return HammingTargets(distinct, restore)
    else:
        n, stride, dense_first, reorder = split
        if reorder:
            small = support <= stride
            order = np.concatenate((np.flatnonzero(small), np.flatnonzero(~small)))
            lookup = np.argsort(order).astype(np.int32)
            restore = lookup if restore is None else lookup[restore]
        else:
            small = np.arange(len(support)) < n
            if dense_first:
                small = small[::-1]
        dense = distinct[~small]
        distinct, mismatch = distinct[small], mismatch[small]
    indices = np.zeros((n, stride), index)
    values = np.full(indices.shape, base[0], np.uint8)
    row, col = np.nonzero(mismatch)
    offsets = np.cumsum(mismatch, axis=1)[row, col] - 1
    indices[row, offsets] = col
    values[row, offsets] = distinct[row, col]
    if split is not None:
        values = _MixedRows(values, dense, dense_first)
    return HammingTargets(values, restore, base, indices)


def hamming_q(states, weights):
    """H(x[g], goal) = H(x, goal[g^-1]). Return keys in original move order."""
    targets, restore, base, columns = weights

    multiplicities = None
    if isinstance(targets, _WeightedRows):
        multiplicities = targets.multiplicities
        targets = targets.rows

    def distance(mismatch, dtype):
        if multiplicities is not None:
            mismatch = jnp.where(mismatch, multiplicities, 0)
        return jnp.sum(mismatch, axis=-1, dtype=dtype)

    def direct(rows):
        return distance(states[:, None, :] != rows[None, :, :], jnp.uint32)

    if base is None:
        scores = direct(targets)
    else:
        common = distance(states != base, jnp.int32)
        # A padding entry has old == new, even if position zero changes
        # elsewhere in this move. Use signed differences until the end.
        idx = columns.astype(jnp.int32)
        x = jnp.take(states, idx, axis=1, mode="clip")
        old = jnp.take(base, idx, axis=0, mode="clip")
        delta = targets.delta if isinstance(targets, _MixedRows) else targets
        change = (x == old).astype(jnp.int32) - (x == delta).astype(jnp.int32)
        if multiplicities is not None:
            # Each nonzero correction visits a different column. The
            # absolute sum is bounded by the validated total weight.
            change *= jnp.take(multiplicities, idx, axis=0, mode="clip").astype(jnp.int32)
        scores = (common[:, None] + jnp.sum(change, axis=-1, dtype=jnp.int32)).astype(jnp.uint32)
        if isinstance(targets, _MixedRows):
            dense = direct(targets.dense)
            scores = jnp.concatenate((dense, scores) if targets.dense_first else (scores, dense), axis=1)
    return scores if restore is None else jnp.take(scores, restore, axis=1, mode="clip")
