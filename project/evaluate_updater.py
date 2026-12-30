"""Audit an external graph unlearning updater from saved aligned posterior arrays.

Each `.npz` file listed in the manifest must contain float arrays `base`,
`candidate`, `reference1`, `reference2` (shape [N, C], evaluated on the fixed
original graph) and integer ID arrays `requested`, `train`, `test`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
ROOT = PROJECT_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from graphaudit.metrics import cutoff, graph_macro, outcomes, rankings
from graphaudit.scoring import score_candidate


def score_manifest(manifest_path: Path) -> list[dict]:
    """Score every candidate listed in a CSV manifest (columns: graph,job,role,percent,file)."""
    manifest_path = Path(manifest_path)
    rows = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as fh:
        for entry in csv.DictReader(fh):
            npz_path = (manifest_path.parent / entry["file"]).resolve()
            with np.load(npz_path, allow_pickle=False) as data:
                scores = score_candidate(
                    data["base"],
                    data["candidate"],
                    data["reference1"],
                    data["reference2"],
                    requested=data["requested"],
                    train_ids=data["train"],
                    test_ids=data["test"],
                )
            rows.append({
                "graph": entry["graph"],
                "job": int(entry["job"]),
                "role": entry["role"],
                "percent": int(entry["percent"]),
                **scores,
            })
    return rows


def summarize(rows: list[dict], rule: str = "cos_S") -> dict:
    """Compute per-graph and macro AUROC, win rates, and calibrated FAR/FRR."""
    graphs = sorted({r["graph"] for r in rows})
    per_graph = {}
    for g in graphs:
        cal = np.array([r[rule] for r in rows if r["graph"] == g and r["role"] == "cal" and r["percent"] == 0])
        pos = np.array([r[rule] for r in rows if r["graph"] == g and r["role"] == "test" and r["percent"] == 0])
        neg = np.array([r[rule] for r in rows if r["graph"] == g and r["role"] == "test" and r["percent"] == 100])
        t = cutoff(cal)
        per_graph[g] = {**rankings(pos, neg), **outcomes(pos >= t, neg >= t), "cutoff": t}

    macro = graph_macro([{k: per_graph[g][k] for k in ("auc", "within", "across", "far", "frr")} for g in graphs])
    return {"rule": rule, "macro": macro, "graphs": per_graph}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="CSV manifest of aligned .npz prediction files")
    parser.add_argument("--rule", default="cos_S", help="Scoring rule to summarize (default: cos_S)")
    args = parser.parse_args()
    scored = score_manifest(args.manifest)
    print(json.dumps(summarize(scored, args.rule), indent=2))


if __name__ == "__main__":
    main()
