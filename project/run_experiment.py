"""Run the GraphAudit primary benchmark experiments from scratch (CPU or GPU).

Examples:
    # Fast synthetic demo (2 epochs, 2 jobs)
    python scripts/run_experiment.py --mode demo --out results/demo

    # Full primary benchmark on Cora (20 calibration + 40 test pairs)
    python scripts/run_experiment.py --mode full --dataset cora --out results/cora
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parent
ROOT = PROJECT_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from graphaudit.datasets import PRIMARY_DATASETS, load_config, load_graph, make_synthetic_graph
from graphaudit.models import GNNTrainer, run_request_pair
from graphaudit.protocol import draw_request


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("demo", "smoke", "full"), default="demo")
    parser.add_argument("--dataset", choices=(*PRIMARY_DATASETS, "all"), default="cora")
    parser.add_argument("--backbone", choices=("gcn", "sage"), default="gcn")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--include-gold3", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "experiment")
    args = parser.parse_args()

    cfg = load_config()
    datasets = PRIMARY_DATASETS if args.dataset == "all" else (args.dataset,)
    if args.mode == "demo":
        datasets = ("synthetic",)

    base_epochs = 2 if args.mode == "demo" else cfg["model"]["base_epochs"]
    ft_steps = 2 if args.mode == "demo" else cfg["model"]["ft_steps"]
    levels = (0, 100) if args.mode == "demo" else tuple(cfg["substitution_levels"])

    all_rows = []
    for ds in datasets:
        graph = make_synthetic_graph() if ds == "synthetic" else load_graph(ds, args.data_dir)
        trainer = GNNTrainer(
            graph=graph,
            backbone=args.backbone,
            hidden_dim=cfg["model"]["hidden_dim"],
            dropout=cfg["model"]["dropout"],
            device=args.device,
        )
        g_idx = 0 if ds == "synthetic" else PRIMARY_DATASETS.index(ds)
        if args.mode == "demo":
            job_ids = [0, 1]
        elif args.mode == "smoke":
            job_ids = [0, cfg["calibration_jobs"]]
        else:
            job_ids = list(range(cfg["calibration_jobs"] + cfg["test_pairs"]))

        n = len(graph["y"])
        m = int(n * cfg["deletion_fraction"])
        for job_id in job_ids:
            seed = cfg["seed_start"] + g_idx * cfg["seed_stride_graph"] + job_id * cfg["seed_stride_pair"]
            role = "cal" if job_id < (1 if args.mode == "demo" else cfg["calibration_jobs"]) else "test"
            req = draw_request(graph["train_ids"], m, seed=seed + 90)
            job_levels = (0,) if role == "cal" else levels
            rows = run_request_pair(
                trainer=trainer,
                request=req,
                seed=seed,
                base_epochs=base_epochs,
                ft_steps=ft_steps,
                levels=job_levels,
                include_gold3=args.include_gold3,
            )
            for row in rows:
                all_rows.append({"dataset": ds, "run": job_id, "role": role, **row})
            print(f"[{ds}] finished job {job_id:02d} ({role}) -> {len(rows)} score rows", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    out_csv = args.out / "scores.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Saved {len(all_rows)} rows to {out_csv}")


if __name__ == "__main__":
    main()
