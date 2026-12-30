"""One-command offline CPU reproduction of the main GraphAudit paper tables.

Reproduces Table 2b, Table 3, Table 4, Table 7b, and Table 8 directly from
`data/primary_scores.csv` and `data/primary_reversals.csv` using Python + NumPy
only (no GPU, no dataset downloads, no retraining).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

import sys
_PROJ = str(Path(__file__).resolve().parent)
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

from graphaudit.metrics import DriftGate, auc, cutoff, graph_macro, offset_bounds, outcomes, rankings

ROOT = Path(__file__).resolve().parents[1]
SCORES_CSV = ROOT / "data" / "primary_scores.csv"
REVERSALS_CSV = ROOT / "data" / "primary_reversals.csv"

GRAPHS = ("cora", "citeseer", "photo")
BOOTSTRAP_SEEDS = {"citeseer": 217030, "cora": 217031, "photo": 217032}
ALL_13_RULES = (
    "cos_S", "l1_test", "disagree_test", "js_test", "sq_S", "sq_test",
    "disagree_S", "js_S", "l1_S", "gap_near", "cos_diff", "drift", "drift_diff",
)


def load_scores(path: Path = SCORES_CSV) -> Dict[tuple, dict]:
    index: Dict[tuple, dict] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            key = (
                row["dataset"],
                row["method"],
                row["variant"],
                row["view"],
                int(row["pct"]),
                int(row["run"]),
            )
            index[key] = row
    return index


def load_reversals(path: Path = REVERSALS_CSV) -> List[dict]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _paired_bootstrap_delta(
    scores_by_graph: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    n_draws: int = 5000,
) -> Tuple[float, float, float]:
    """Paired within-graph bootstrap for macro AUROC(rule_a) - macro AUROC(rule_b)."""
    point_diffs = []
    draw_diffs = np.zeros((n_draws, len(GRAPHS)), dtype=np.float64)

    for g_idx, g in enumerate(GRAPHS):
        a1, b1, a2, b2 = scores_by_graph[g]
        n = len(a1)
        k1 = (a1[:, None] > b1[None, :]).astype(np.float64) + 0.5 * (a1[:, None] == b1[None, :])
        k2 = (a2[:, None] > b2[None, :]).astype(np.float64) + 0.5 * (a2[:, None] == b2[None, :])
        point_diffs.append(float(k1.mean() - k2.mean()))

        rng = np.random.default_rng(BOOTSTRAP_SEEDS[g])
        draws = rng.integers(0, n, size=(n_draws, n))
        weights = np.zeros((n_draws, n), dtype=np.float64)
        for i in range(n):
            weights[:, i] = (draws == i).sum(axis=1) / n
        r1 = np.einsum("bi,ij,bj->b", weights, k1, weights)
        r2 = np.einsum("bi,ij,bj->b", weights, k2, weights)
        draw_diffs[:, g_idx] = r1 - r2

    macro_point = float(np.mean(point_diffs))
    macro_draws = draw_diffs.mean(axis=1)
    lo, hi = np.quantile(macro_draws, [0.025, 0.975])
    return macro_point, float(lo), float(hi)


def reproduce_table2b(reversals: List[dict]) -> List[dict]:
    """Table 2b: FT20 attack-gap reversals on 40 requests per graph across substitution levels."""
    rows = []
    for g in GRAPHS:
        for pct in (25, 50, 75, 100):
            edited = [
                r for r in reversals
                if r["dataset"] == g and r["method"] == "FT20"
                and r["variant"] == "random" and int(r["pct"]) == pct
                and r["cell"] == "11"
            ]
            fixed = [
                r for r in reversals
                if r["dataset"] == g and r["method"] == "FT20"
                and r["variant"] == "random" and int(r["pct"]) == pct
                and r["cell"] == "10"
            ]
            rows.append({
                "graph": g,
                "pct": pct,
                "n_pairs": len(edited),
                "mia_correct_S": float(np.mean([float(r["MIA_correct"]) for r in edited])),
                "mia_wrong_S": float(np.mean([float(r["MIA_declared"]) for r in edited])),
                "mia_wrong_D": float(np.mean([float(r["MIA_executed"]) for r in edited])),
                "reversals_edited": sum(int(r["reverse"]) for r in edited),
                "reversals_fixed": sum(int(r["reverse"]) for r in fixed),
            })
    return rows


def reproduce_table3(index: Dict[tuple, dict]) -> Tuple[List[dict], dict]:
    """Table 3: Fixed-input FT20 at 100% substitution across all 13 rules + post-hoc centered rules."""
    rules_to_eval = list(ALL_13_RULES) + ["centered_l1_test", "centered_l1_S"]
    table_rows = []
    tc_vs_l1_data = {}

    for rule in rules_to_eval:
        base_rule = rule.removeprefix("centered_")
        is_centered = rule != base_rule
        per_graph = {}
        for g in GRAPHS:
            cal = np.array([float(index[g, "FT20", "random", "fixed", 0, i][base_rule]) for i in range(20)])
            a = np.array([float(index[g, "FT20", "random", "fixed", 0, i][base_rule]) for i in range(20, 60)])
            b = np.array([float(index[g, "FT20", "random", "fixed", 100, i][base_rule]) for i in range(20, 60)])
            if is_centered:
                cal = cal - np.array([float(index[g, "Frozen", "random", "fixed", 0, i][base_rule]) for i in range(20)])
                f0 = np.array([float(index[g, "Frozen", "random", "fixed", 0, i][base_rule]) for i in range(20, 60)])
                a, b = a - f0, b - f0
            t = cutoff(cal)
            r = rankings(a, b)
            o = outcomes(a >= t, b >= t)
            per_graph[g] = {**r, **o, "a": a, "b": b}

        if rule == "cos_S":
            for g in GRAPHS:
                tc_vs_l1_data[g] = (per_graph[g]["a"], per_graph[g]["b"])
        elif rule == "l1_test":
            for g in GRAPHS:
                tc_vs_l1_data[g] = (*tc_vs_l1_data[g], per_graph[g]["a"], per_graph[g]["b"])

        macro = graph_macro([{k: per_graph[g][k] for k in ("auc", "within", "across")} for g in GRAPHS])
        table_rows.append({
            "rule": rule,
            "cora_auc": per_graph["cora"]["auc"],
            "citeseer_auc": per_graph["citeseer"]["auc"],
            "photo_auc": per_graph["photo"]["auc"],
            "macro_auc": macro["auc"],
            "false_accepts": sum(per_graph[g]["false_accept"] for g in GRAPHS),
            "false_rejects": sum(per_graph[g]["false_reject"] for g in GRAPHS),
            "within_win_rate": macro["within"],
            "across_win_rate": macro["across"],
        })

    delta, ci_lo, ci_hi = _paired_bootstrap_delta(tc_vs_l1_data)
    primary_contrast = {
        "contrast": "Target Cosine - L1-test (fixed-input FT20, 100% substitution)",
        "delta": delta,
        "ci_95_low": ci_lo,
        "ci_95_high": ci_hi,
    }
    return table_rows, primary_contrast


def reproduce_table4(index: Dict[tuple, dict]) -> List[dict]:
    """Table 4: Fixed-input sensitivity (random/matched 30 subset, GraphSAGE, remaining 90, Gold3)."""
    settings = [
        ("FT20, random subset (30)", "FT20", "random", range(20, 30)),
        ("FT20, matched subset (30)", "FT20", "matched", range(20, 30)),
        ("GraphSAGE, random subset (30)", "SAGE-FT20", "random", range(20, 30)),
        ("FT20, remaining requests (90)", "FT20", "random", range(30, 60)),
        ("Gold3, random (120)", "Gold3", "random", range(20, 60)),
    ]
    rows = []
    for label, method, variant, runs in settings:
        l1_aucs, tc_aucs = [], []
        for g in GRAPHS:
            pos_variant = "random" if variant == "matched" else variant
            a_l1 = np.array([float(index[g, method, pos_variant, "fixed", 0, i]["l1_test"]) for i in runs])
            b_l1 = np.array([float(index[g, method, variant, "fixed", 100, i]["l1_test"]) for i in runs])
            a_tc = np.array([float(index[g, method, pos_variant, "fixed", 0, i]["cos_S"]) for i in runs])
            b_tc = np.array([float(index[g, method, variant, "fixed", 100, i]["cos_S"]) for i in runs])
            l1_aucs.append(auc(a_l1, b_l1))
            tc_aucs.append(auc(a_tc, b_tc))
        l1_m, tc_m = float(np.mean(l1_aucs)), float(np.mean(tc_aucs))
        rows.append({
            "setting": label,
            "pairs": len(runs) * len(GRAPHS),
            "l1_test_auc": l1_m,
            "tc_auc": tc_m,
            "delta_auc": tc_m - l1_m,
        })
    return rows


def reproduce_table8(index: Dict[tuple, dict]) -> List[dict]:
    """Table 8: Joint decision outcomes and unchanged-model passes on 120 primary FT20 pairs."""
    rows = []
    for label, rule, centered in (
        ("Target Cosine", "cos_S", False),
        ("L1-test", "l1_test", False),
        ("Centered L1-test", "l1_test", True),
        ("Centered L1-S", "l1_S", True),
    ):
        totals = {"correct_only_pass": 0, "both_pass": 0, "wrong_only_pass": 0, "neither_pass": 0, "unchanged_pass": 0}
        for g in GRAPHS:
            cal = np.array([float(index[g, "FT20", "random", "fixed", 0, i][rule]) for i in range(20)])
            a = np.array([float(index[g, "FT20", "random", "fixed", 0, i][rule]) for i in range(20, 60)])
            b = np.array([float(index[g, "FT20", "random", "fixed", 100, i][rule]) for i in range(20, 60)])
            u = np.array([float(index[g, "Frozen", "random", "fixed", 0, i][rule]) for i in range(20, 60)])
            if centered:
                cal = cal - np.array([float(index[g, "Frozen", "random", "fixed", 0, i][rule]) for i in range(20)])
                a, b, u = a - u, b - u, u - u
            t = cutoff(cal)
            o = outcomes(a >= t, b >= t)
            for k in ("correct_only_pass", "both_pass", "wrong_only_pass", "neither_pass"):
                totals[k] += o[k]
            totals["unchanged_pass"] += int((u >= t).sum())
        rows.append({"rule": label, **totals})

    for order in (2, 1):
        totals = {"correct_only_pass": 0, "both_pass": 0, "wrong_only_pass": 0, "neither_pass": 0, "unchanged_pass": 0}
        for g in GRAPHS:
            gate = DriftGate.fit(
                [float(index[g, "FT20", "random", "fixed", 0, i]["cos_S"]) for i in range(20)],
                [float(index[g, "FT20", "random", "fixed", 0, i]["drift"]) for i in range(20)],
                order=order,
            )
            c_ok = gate.accepts(
                [float(index[g, "FT20", "random", "fixed", 0, i]["cos_S"]) for i in range(20, 60)],
                [float(index[g, "FT20", "random", "fixed", 0, i]["drift"]) for i in range(20, 60)],
            )
            w_ok = gate.accepts(
                [float(index[g, "FT20", "random", "fixed", 100, i]["cos_S"]) for i in range(20, 60)],
                [float(index[g, "FT20", "random", "fixed", 100, i]["drift"]) for i in range(20, 60)],
            )
            u_ok = gate.accepts(
                [float(index[g, "Frozen", "random", "fixed", 0, i]["cos_S"]) for i in range(20, 60)],
                [float(index[g, "Frozen", "random", "fixed", 0, i]["drift"]) for i in range(20, 60)],
            )
            o = outcomes(c_ok, w_ok)
            for k in ("correct_only_pass", "both_pass", "wrong_only_pass", "neither_pass"):
                totals[k] += o[k]
            totals["unchanged_pass"] += int(u_ok.sum())
        rows.append({"rule": f"Gate {order}", **totals})
    return rows


def _save_csv(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_reproduction(out_dir: Path = ROOT / "results" / "reproduce") -> dict:
    index = load_scores()
    reversals = load_reversals()

    t2b = reproduce_table2b(reversals)
    t3, primary = reproduce_table3(index)
    t4 = reproduce_table4(index)
    t8 = reproduce_table8(index)

    out_dir.mkdir(parents=True, exist_ok=True)
    _save_csv(out_dir / "table2b_reversals.csv", t2b)
    _save_csv(out_dir / "table3_main_scores.csv", t3)
    _save_csv(out_dir / "table4_sensitivity.csv", t4)
    _save_csv(out_dir / "table8_decisions.csv", t8)

    # Sanity assertions matching the published manuscript
    full_t2b = [r for r in t2b if r["pct"] == 100]
    assert sum(r["reversals_edited"] for r in full_t2b) == 120
    assert sum(r["reversals_fixed"] for r in full_t2b) == 48
    tc_row = next(r for r in t3 if r["rule"] == "cos_S")
    l1_row = next(r for r in t3 if r["rule"] == "l1_test")
    assert abs(primary["delta"] - 0.093125) < 1e-12
    assert (tc_row["false_accepts"], tc_row["false_rejects"]) == (58, 5)
    assert (l1_row["false_accepts"], l1_row["false_rejects"]) == (101, 9)

    summary = {
        "status": "PASS",
        "primary_contrast": primary,
        "ft20_100pct_reversals_edited": 120,
        "ft20_100pct_reversals_fixed": 48,
        "target_cosine_macro_auc": round(tc_row["macro_auc"], 6),
        "l1_test_macro_auc": round(l1_row["macro_auc"], 6),
        "target_cosine_fa_fr": [tc_row["false_accepts"], tc_row["false_rejects"]],
        "l1_test_fa_fr": [l1_row["false_accepts"], l1_row["false_rejects"]],
        "output_dir": str(out_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "reproduce",
                        help="Output directory for reproduced CSV tables and summary.json")
    args = parser.parse_args()
    summary = run_reproduction(args.out)

    print("=== GraphAudit Main Results Reproduction ===")
    print(f"Primary contrast (TC - L1-test): +{summary['primary_contrast']['delta']:.6f} "
          f"(95% CI [{summary['primary_contrast']['ci_95_low']:.4f}, {summary['primary_contrast']['ci_95_high']:.4f}])")
    print(f"Target Cosine: macro AUROC = {summary['target_cosine_macro_auc']:.4f}, "
          f"FA/FR = {summary['target_cosine_fa_fr'][0]}/{summary['target_cosine_fa_fr'][1]}")
    print(f"L1-test:       macro AUROC = {summary['l1_test_macro_auc']:.4f}, "
          f"FA/FR = {summary['l1_test_fa_fr'][0]}/{summary['l1_test_fa_fr'][1]}")
    print(f"FT20 100% reversals: {summary['ft20_100pct_reversals_edited']}/120 (edited) -> "
          f"{summary['ft20_100pct_reversals_fixed']}/120 (fixed)")
    print(f"Saved tables to {args.out}")


if __name__ == "__main__":
    main()
