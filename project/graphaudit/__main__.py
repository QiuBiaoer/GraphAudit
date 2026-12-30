"""Demonstrate the API on the saved full-substitution primary panel."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .metrics import DriftGate, cutoff, graph_macro, offset_bounds, outcomes, rankings

DEFAULT = Path(__file__).resolve().parents[2] / "data/primary_scores.csv"


def primary(path=DEFAULT):
    """Use the driver only to align saved scalar scores. No model training."""
    index = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["variant"] != "random" or row["view"] != "fixed":
                continue
            if (row["method"], row["pct"]) not in {("Frozen", "0"), ("FT20", "0"), ("FT20", "100")}:
                continue
            key = row["dataset"], row["method"], int(row["pct"]), int(row["run"])
            if key in index or row["role"] != ("cal" if key[3] < 20 else "test"):
                raise ValueError(f"Duplicate or misidentified job {key}")
            index[key] = row

    reports = {}
    for graph in ("cora", "citeseer", "photo"):
        def values(rule, pct=0, cal=False, method="FT20"):
            jobs = range(20) if cal else range(20, 60)
            return np.array([float(index[graph, method, pct, i][rule]) for i in jobs])

        per_graph = {}
        for rule in ("cos_S", "l1_test", "centered_l1_test", "centered_l1_S"):
            key = rule.removeprefix("centered_")
            cal, a, b = values(key, cal=True), values(key), values(key, 100)
            if rule != key:
                cal -= values(key, cal=True, method="Frozen")
                frozen = values(key, method="Frozen")
                a, b = a - frozen, b - frozen
            t = cutoff(cal)
            per_graph[rule] = {**rankings(a, b), **offset_bounds(a, b), **outcomes(a >= t, b >= t)}

        for order in (1, 2):
            gate = DriftGate.fit(values("cos_S", cal=True), values("drift", cal=True), order)
            correct = gate.accepts(values("cos_S"), values("drift"))
            wrong = gate.accepts(values("cos_S", 100), values("drift", 100))
            unchanged = gate.accepts(values("cos_S", method="Frozen"), values("drift", method="Frozen"))
            per_graph[f"gate_{order}"] = {**outcomes(correct, wrong), "unchanged_pass": int(unchanged.sum())}

        reports[graph] = per_graph

    summary = {}
    for key in reports["photo"]:
        group = [report[key] for report in reports.values()]
        rates = [k for k in ("auc", "within", "across", "far", "frr") if k in group[0]]
        means = graph_macro([{k: r[k] for k in rates} for r in group])
        sums = {k: sum(r[k] for r in group) for k in group[0] if isinstance(group[0][k], int)}
        summary[key] = {**means, **sums}
    return {"primary": summary, "graphs": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=DEFAULT)
    parser.add_argument("--graphs", action="store_true", help="Include individual graph results")
    args = parser.parse_args()
    result = primary(args.scores)
    print(json.dumps(result if args.graphs else result["primary"], indent=2, allow_nan=False))
