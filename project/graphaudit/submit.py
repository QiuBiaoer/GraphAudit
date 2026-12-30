"""Evaluate one external score per candidate on the primary full-substitution FT20 panel."""

import argparse
import csv
import hashlib
import json
from math import isfinite
from pathlib import Path

import numpy as np

from .metrics import cutoff, graph_macro, offset_bounds, outcomes, rankings

DEFAULT = Path(__file__).resolve().parents[2] / "data/primary_scores.csv"
GRAPHS = ("cora", "citeseer", "photo")
DIST = tuple(f"{name}_{probe}" for probe in ("S", "test") for name in ("l1", "sq", "js", "disagree"))
RULES = ("cos_S", "cos_diff", "drift", "drift_diff", "gap_near", *DIST)


def panel(path=DEFAULT):
    """Trusted driver. Join frozen scores by graph and run, retain labels separately."""
    raw = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["view"] != "fixed" or row["variant"] != "random":
                continue
            if (row["method"], row["pct"]) not in {("FT20", "0"), ("FT20", "100"), ("Frozen", "0")}:
                continue
            graph, job = row["dataset"], int(row["run"])
            key = graph, job, row["method"], int(row["pct"])
            if (key in raw or graph not in GRAPHS or not 0 <= job < 60
                    or row["role"] != ("cal" if job < 20 else "test")
                    or (job < 20 and row["pct"] != "0")):
                raise ValueError(f"Invalid or repeated archive job {key}")
            raw[key] = row
    labels, features = {}, {}
    for graph in GRAPHS:
        for job in range(60):
            base = raw[graph, job, "Frozen", 0]
            for pct in ((0,) if job < 20 else (0, 100)):
                candidate = raw[graph, job, "FT20", pct]
                # A deterministic join key for public records, not a confidentiality mechanism.
                token = hashlib.sha256(f"R5/FT20/fixed/{graph}/{job}/{pct}".encode()).hexdigest()
                labels[token] = graph, job, pct
                features[token] = {**{k: float(candidate[k]) for k in RULES},
                                   **{"base_" + k: float(base[k]) for k in DIST}}
                if not all(isfinite(v) for v in features[token].values()):
                    raise ValueError(f"Nonfinite archive score for {token}")
    return labels, features


def centered_sq_S(record):
    """Demo score on one candidate and the frozen reference distance for that request."""
    return record["sq_S"] - record["base_sq_S"]


def export_features(features, path):
    """Distribute candidate records in opaque ID order with no driver labels."""
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        keys = list(next(iter(features.values())))
        writer.writerow(["candidate_id", *keys])
        for token in sorted(features):
            writer.writerow([token, *(features[token][k] for k in keys)])


def read_submission(path):
    predictions = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, []) != ["candidate_id", "score"]:
            raise ValueError("Expected exactly candidate_id,score as the header")
        for line, row in enumerate(reader, 2):
            if len(row) != 2 or not row[0] or row[0] in predictions:
                raise ValueError(f"Malformed or duplicate candidate on line {line}")
            value = float(row[1])
            if not isfinite(value):
                raise ValueError(f"Nonfinite score on line {line}")
            predictions[row[0]] = value
    return predictions


def evaluate(labels, predictions):
    """Driver joins scores to labels only after all individual scores are final."""
    if predictions.keys() != labels.keys():
        missing = len(labels.keys() - predictions.keys())
        extra = len(predictions.keys() - labels.keys())
        raise ValueError(f"ID mismatch. Missing {missing}, unknown {extra}")
    by_job = {label: predictions[token] for token, label in labels.items()}
    reports = {}
    for graph in GRAPHS:
        t = cutoff([by_job[graph, job, 0] for job in range(20)])
        a, b = (np.array([by_job[graph, job, pct] for job in range(20, 60)]) for pct in (0, 100))
        reports[graph] = {"cutoff": t, **rankings(a, b), **offset_bounds(a, b),
                          **outcomes(a >= t, b >= t)}
    rates = ("auc", "within", "across", "far", "frr")
    means = graph_macro([{k: r[k] for k in rates} for r in reports.values()])
    totals = {k: sum(r[k] for r in reports.values()) for k, v in reports["cora"].items()
              if isinstance(v, int)}
    return {"macro_rates": means, "counts": totals, "graphs": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=DEFAULT, help="Archived scores.csv")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("csv", nargs="?", type=Path, help="File with columns candidate_id,score")
    mode.add_argument("--demo", action="store_true", help="Run centered_sq_S on saved scores")
    mode.add_argument("--export-features", type=Path, help="Write input rows without execution labels")
    args = parser.parse_args()
    try:
        labels, features = panel(args.scores)
        if args.export_features:
            export_features(features, args.export_features)
            return
        if args.demo:
            predictions = {t: centered_sq_S(features[t]) for t in sorted(features)}
        else:
            predictions = read_submission(args.csv)
        print(json.dumps(evaluate(labels, predictions), indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
