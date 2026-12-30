"""Trusted driver operations. Never give an updater's execution mask to the scorer."""

from dataclasses import dataclass
from math import floor, isfinite
from operator import index

import numpy as np


def _ids(ids, n):
    ids = np.asarray(ids)
    if ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu":
        raise ValueError("Expected a nonempty vector of integer IDs")
    if ids.min() < 0 or ids.max() >= n or len(np.unique(ids)) != len(ids):
        raise ValueError("IDs must be unique and within [0,n)")
    return ids.astype(np.intp, copy=False)


@dataclass(frozen=True)
class Request:
    """Ordered, disjoint lists S and U held by the driver only."""

    requested: tuple
    substitutes: tuple

    def __post_init__(self):
        m = len(self.requested)
        ids = tuple(self.requested) + tuple(self.substitutes)
        if m == 0 or len(ids) != 2 * m or len(set(ids)) != 2 * m:
            raise ValueError("S and U must have equal nonzero lengths and disjoint unique IDs")
        if any(index(i) < 0 for i in ids):
            raise ValueError("Node IDs must be nonnegative integers")
        object.__setattr__(self, "requested", ids[:m])
        object.__setattr__(self, "substitutes", ids[m:])

    def executed(self, rho):
        """Equation 1. Reuse the same object for all substitution fractions."""
        if not isfinite(rho) or not 0 <= rho <= 1:
            raise ValueError("Substitution fraction must be in [0,1]")
        k = floor(rho * len(self.requested) + 0.5)
        return self.requested[k:] + self.substitutes[:k]


def draw_request(n_nodes, train_ids, rng, *, size=None):
    """Uniform draws without replacement. Supply a numpy.random.Generator."""
    n = index(n_nodes)
    train = _ids(train_ids, n)
    m = n // 10 if size is None else index(size)
    if m < 1 or 2 * m > len(train):
        raise ValueError("Need at least twice the positive request size in training nodes")
    ids = rng.choice(train, size=2 * m, replace=False).tolist()
    return Request(tuple(ids[:m]), tuple(ids[m:]))


def keep_masks(n_nodes, train_ids, edge_index, executed, *, supervision=True, edges=True):
    """Return a retained loss mask and retained directed arc mask. Keep features and IDs."""
    n = index(n_nodes)
    train, deleted = _ids(train_ids, n), _ids(executed, n)
    arcs = np.asarray(edge_index)
    if arcs.ndim != 2 or arcs.shape[0] != 2 or arcs.dtype.kind not in "iu":
        raise ValueError("edge_index must be an integer array of shape (2, number_of_arcs)")
    if arcs.size and (arcs.min() < 0 or arcs.max() >= n):
        raise ValueError("Arc endpoint out of range")
    loss, target = np.zeros((2, n), dtype=bool)
    loss[train] = True
    if not loss[deleted].all():
        raise ValueError("Only training nodes can be deleted")
    target[deleted] = True
    if supervision:
        loss[deleted] = False
    keep = ~(target[arcs[0]] | target[arcs[1]]) if edges else np.ones(arcs.shape[1], bool)
    return loss, keep
