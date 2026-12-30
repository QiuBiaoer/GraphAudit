"""One candidate at a time. The scoring API takes no execution identities or labels."""

import numpy as np

from .metrics import auc
from .protocol import _ids


def _probability(x, shape=None):
    y = np.asarray(x, dtype=np.float64)
    if y.ndim != 2 or not len(y) or y.shape[1] < 2 or (shape and y.shape != shape):
        raise ValueError("Expected matching node-by-class probability matrices")
    if not np.isfinite(y).all() or y.min() < 0 or not np.allclose(y.sum(1), 1, atol=1e-6, rtol=0):
        raise ValueError("Check missing rows, non-finite values and posterior normalization")
    return y


def _distances(x, r):
    midpoint = (x + r) / 2
    eps = 1e-30
    js = (x * np.log((x + eps) / (midpoint + eps))
          + r * np.log((r + eps) / (midpoint + eps))) / 2
    return {
        "l1": np.abs(x - r).sum(1).mean(),
        "sq": np.square(x - r).sum(1).mean(),
        "js": js.sum(1).mean(),
        "disagree": (x.argmax(1) != r.argmax(1)).mean(),
    }


def score_candidate(base, candidate, reference1, reference2, *, requested, train_ids, test_ids):
    """Original 13 rules, 8 paired-offset variants and one denominator diagnostic.

    Use the same inference graph, node order and class order throughout.
    Both independent references must have been trained to delete the requested S.
    """
    p = _probability(base)
    q, r1, r2 = (_probability(x, p.shape) for x in (candidate, reference1, reference2))
    s, train, test = (_ids(ids, len(p)) for ids in (requested, train_ids, test_ids))
    background = np.setdiff1d(train, s)
    if len(background) + len(s) != len(train) or not len(background):
        raise ValueError("S must be a proper subset of training nodes")
    if np.intersect1d(train, test).size or len(test) < len(s):
        raise ValueError("Need at least |S| test nodes disjoint from training IDs")
    v, w = q - p, (r1 + r2) / 2 - p
    drift = np.linalg.norm(v, axis=1)
    product = drift * np.linalg.norm(w, axis=1)
    cosine = np.einsum("ij,ij->i", v, w) / np.maximum(1e-12, product)
    neg = np.sort(test)[:len(s)]
    scores = {
        "cos_S": cosine[s].mean(),
        "cos_diff": cosine[s].mean() - cosine[background].mean(),
        "drift": drift[s].mean(),
        "drift_diff": drift[s].mean() - drift[background].mean(),
        "gap_near": -abs(auc(drift[s], drift[neg]) - 0.5),
        "floor_fraction": (product[s] < 1e-12).mean(),
    }
    for tag, ids in (("S", s), ("test", test)):
        q1, q2 = (_distances(q[ids], r[ids]) for r in (r1, r2))
        p1, p2 = (_distances(p[ids], r[ids]) for r in (r1, r2))
        for rule in q1:
            key = rule + "_" + tag
            scores[key] = -(q1[rule] + q2[rule]) / 2
            scores["centered_" + key] = scores[key] + (p1[rule] + p2[rule]) / 2
    return {name: float(val) for name, val in scores.items()}
