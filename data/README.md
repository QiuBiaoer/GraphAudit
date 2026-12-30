# GraphAudit Primary Benchmark Data Card

This directory contains the two compact CSV archives needed to reproduce all main results in the paper offline on CPU (without downloading raw graphs or retraining GNNs).

## Files

| File | Rows | Description |
|---|---:|---|
| `primary_scores.csv` | 2,700 | Request-level scores across all 13 scoring rules for Cora, CiteSeer, and Amazon Photo (20 calibration jobs + 40 paired test jobs per graph; `FT20`, `Gold3`, `Frozen`, `SAGE-FT20`; `random` and `matched` variants; `fixed` and `edited` inference views). |
| `primary_reversals.csv` | 2,340 | Paired posterior-change MIA AUROCs (`MIA_correct`, `MIA_declared`, `MIA_executed`) and attack-gap reversal indicators (`reverse`, `tie`) on edited vs. fixed graph inputs. |

## Primary Graphs (80/20 Transductive Splits)

| Graph | Nodes | Directed Arcs | Features | Classes | Train (`|T|`) | Test (`|J|`) | Request Size (`m`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cora | 2,708 | 10,556 | 1,433 | 7 | 2,166 | 541 | 270 |
| CiteSeer | 3,327 | 9,104 | 3,703 | 6 | 2,661 | 665 | 332 |
| Amazon Photo (LCC) | 7,487 | 238,086 | 745 | 8 | 5,989 | 1,497 | 748 |

Exact sorted train/test node IDs are stored in `data/splits/{cora,citeseer,photo}.json`. Raw upstream datasets (Planetoid Cora/CiteSeer and Amazon Photo) are not redistributed and remain subject to their upstream licenses.
