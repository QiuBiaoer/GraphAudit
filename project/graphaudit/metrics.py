"""Label-aware summaries for paired records, after all candidates have been scored."""

from dataclasses import dataclass
from operator import index

import numpy as np


def _vector(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a finite nonempty vector")
    return x


def _pair(a, b):
    a, b = _vector(a), _vector(b)
    if a.shape != b.shape:
        raise ValueError("Align both candidates by request ID before comparison")
    return a, b


def auc(positive, negative):
    """All positive-negative comparisons with half credit for ties."""
    a, b = _vector(positive), np.sort(_vector(negative))
    left = np.searchsorted(b, a, side="left")
    right = np.searchsorted(b, a, side="right")
    return float(np.sum(left + right) / (2 * len(a) * len(b)))


def rankings(correct, wrong):
    """One graph, updater and substitution level. Preserve paired order."""
    a, b = _pair(correct, wrong)
    n = len(a)
    if n < 2:
        raise ValueError("Cross-request rankings need at least two requests")
    r = auc(a, b)
    w = float(np.mean((a > b) + 0.5 * (a == b)))
    return {"auc": r, "within": w, "across": (n * r - w) / (n - 1)}


def offset_bounds(correct, wrong):
    """Sharp worst-case change and sample-specific outer bounds, including ties."""
    a, b = _pair(correct, wrong)
    n = len(a)
    d = np.sort(a - b)
    diag = np.sum(d > 0) + 0.5 * np.sum(d == 0)
    # Count ordered sums by binary search, drop the diagonal, then halve.
    positive = (np.sum(n - np.searchsorted(d, -d, side="right")) - np.sum(d > 0)) // 2
    nonneg = (np.sum(n - np.searchsorted(d, -d, side="left")) - np.sum(d >= 0)) // 2
    return {
        "max_change": (n - 1) / (2 * n),
        "lower": float((diag + nonneg) / n**2),
        "upper": float((diag + n * (n - 1) // 2 + positive) / n**2),
    }


def graph_macro(rows):
    """Equal-weight graph mean of matching metric dictionaries, not pooled AUROC."""
    records = list(rows)
    if not records or not records[0] or any(x.keys() != records[0].keys() for x in records):
        raise ValueError("Expected one matching nonempty metric dictionary per graph")
    return {key: float(np.mean(_vector([x[key] for x in records]))) for key in records[0]}


def cutoff(correct_calibration, order=2):
    """Order statistic of correct calibration scores. Accept equality."""
    v = _vector(correct_calibration)
    order = index(order)
    if not 1 <= order <= len(v):
        raise ValueError("Calibration order outside available sample")
    return float(np.partition(v, order - 1)[order - 1])


@dataclass(frozen=True)
class DriftGate:
    """Use separate correct calibration jobs for each graph and updater."""

    cosine_min: float
    drift_min: float

    @classmethod
    def fit(cls, cosine, drift, order=2):
        cosine, drift = _pair(cosine, drift)
        return cls(cutoff(cosine, order), cutoff(drift, order))

    def accepts(self, cosine, drift):
        cosine, drift = _pair(cosine, drift)
        return (cosine >= self.cosine_min) & (drift >= self.drift_min)


def outcomes(correct_pass, wrong_pass):
    """Count disjoint outcomes and compute FAR/FRR after independent decisions."""
    ok, err = np.asarray(correct_pass), np.asarray(wrong_pass)
    if ok.dtype.kind != "b" or err.dtype.kind != "b":
        raise ValueError("Use boolean gate decisions")
    if ok.ndim != 1 or not ok.size or ok.shape != err.shape:
        raise ValueError("Provide paired decisions in the same request order")
    return {
        "false_accept": int(err.sum()),
        "false_reject": int((~ok).sum()),
        "far": float(err.mean()),
        "frr": float((~ok).mean()),
        "correct_only_pass": int((ok & ~err).sum()),
        "wrong_only_pass": int((~ok & err).sum()),
        "both_pass": int((ok & err).sum()),
        "neither_pass": int((~ok & ~err).sum()),
    }
