<div align="center">

<p align="center">
  <img src="docs/figures/logo_light.png" alt="GraphAudit" width="420">
</p>
<h3>When Do Metrics Favor Deleting the Wrong Nodes? A Request-Level Benchmark for Graph Unlearning</h3>

<p><strong>KDD 2027 · Datasets and Benchmarks Track</strong></p>

<p>
  <a href="#">Author 1</a><sup>1</sup>,
  <a href="#">Author 2</a><sup>1</sup>,
  <a href="#">Author 3</a><sup>1</sup>
</p>
<p><sup>1</sup>Your Institution</p>

<p>
  <a href="https://arxiv.org/abs/XXXX.XXXXX"><img src="https://img.shields.io/badge/Paper-ArXiv-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="Paper"></a>
  <a href="https://github.com/YOUR_USERNAME/GraphAudit"><img src="https://img.shields.io/badge/GitHub-Code-006400?style=flat-square&logo=github&logoColor=white" alt="GitHub"></a>
  <a href="data/README.md"><img src="https://img.shields.io/badge/Data-Benchmark%20Card-1E88E5?style=flat-square" alt="Dataset"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="License"></a>
</p>

</div>

---

Can a forgetting metric favor deleting the wrong nodes? **GraphAudit** is a request-level benchmark for graph unlearning that evaluates execution fidelity by substituting requested training nodes one-for-one at fixed deletion volume and withholding execution labels from the scorer.

- **Cardinality-Matched Substitution:** We inject wrong node IDs at fixed volume ($m = \lfloor |V|/10 \rfloor$) across nested substitution levels ($`\rho \in \{0, 25\%, 50\%, 75\%, 100\%\}`$) to separate deletion *identity* from deletion *size*.
- **Fixed-Input Audit & Target Cosine:** Querying all models on the original graph $G$ eliminates direct input-edit artifacts (reducing FT20 attack-gap reversals from **120/120** to **48/120**). On fixed inputs, **Target Cosine** outperforms test-node $\ell_1$ distance (**0.7717 vs. 0.6785** macro AUROC, paired 95% CI `[0.0481, 0.1271]`).
- **Offset-Sensitivity & Failure Analysis:** We prove sharp bounds on how request-specific offsets move pooled AUROC without changing any paired margin, and release tools to audit substitution errors, unchanged models, and near-zero updates separately.

## 🎡 GraphAudit Pipeline

<table>
  <tr>
    <td align="center">
      <img src="docs/figures/pipeline.png" width="98%" alt="GraphAudit Pipeline">
    </td>
  </tr>
  <tr>
    <td>
      <b>Overview of GraphAudit:</b> (a) <i>Attack-gap reversal on edited graphs</i> — editing substitute nodes $U$ leaves requested nodes $S$ connected, causing a posterior-change MIA gap closer to chance to favor the wrong edit in all 120/120 pairs. (b) <i>Fixed-input Target Cosine</i> — querying the base model, candidate, and two target retrains on the fixed original graph $G$ isolates learned parameter updates and measures directional alignment over $S$.
    </td>
  </tr>
</table>

## 🚀 News

- `2026.12` Code and primary benchmark records released! Let's audit graph unlearning at the request level!

## Outline

- [🎡 GraphAudit Pipeline](#-graphaudit-pipeline)
- [🚀 News](#-news)
- [⚙ Installation](#-installation)
- [🚀 Getting Started](#-getting-started)
- [📈 Performance](#-performance)
- [Contact](#contact)
- [License](#license)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

## ⚙ Installation

### Step 1: Setup

```bash
git clone https://github.com/YOUR_USERNAME/GraphAudit.git
cd GraphAudit
conda create -n graphaudit python=3.10 -y
conda activate graphaudit
```

### Step 2: Build Environment

**Core Dependencies (for offline reproduction, scoring API, and unit tests):**

```bash
pip install -r docs/requirements.txt
```

**Optional Training Dependencies (only required to train GCN / GraphSAGE from scratch):**

- [PyTorch](https://pytorch.org/) (2.6.0 recommended)
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/) (2.6.1 recommended)

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install torch-geometric==2.6.1
```

### Step 3: Dataset Preparation

All primary benchmark score records and fixed 80/20 transductive splits (Cora, CiteSeer, Amazon Photo) are included under `data/` for immediate offline reproduction (no raw downloads needed). If you run fresh training via `project/run_experiment.py`, PyTorch Geometric will automatically download Planetoid / Amazon datasets into `data/raw/`.

```text
GraphAudit/
├── data/
│   ├── primary_scores.csv       # 2,700 paired request-level scores (all 13 rules)
│   ├── primary_reversals.csv    # 2,340 edited vs. fixed attack-gap reversal records
│   ├── README.md                # Benchmark data card
│   └── splits/
│       ├── cora.json            # Fixed 80/20 split (2,708 nodes, m = 270)
│       ├── citeseer.json        # Fixed 80/20 split (3,327 nodes, m = 332)
│       └── photo.json           # Fixed 80/20 split (7,487 nodes, m = 748)
├── docs/
│   ├── figures/                 # Pipeline and result figures
│   ├── API.md                   # Public scoring & submission API reference
│   └── requirements.txt         # Python dependencies
└── project/
    ├── graphaudit/              # Core package (protocol, scoring, metrics, models, datasets, submit)
    ├── benchmark.json           # Hyperparameters, substitution levels, and seed schedule
    ├── reproduce.py             # One-command reproduction of main paper tables
    ├── run_experiment.py        # Train & evaluate GCN / GraphSAGE from scratch
    ├── evaluate_updater.py      # Audit any external unlearning method's predictions
    └── tests/                   # 19 unit and end-to-end verification tests
```

## 🚀 Getting Started

1. **Reproduce all main paper tables (Table 2b, Table 3, Table 4, Table 8) on CPU in < 2 seconds:**

```bash
python project/reproduce.py --out results/reproduce
```

2. **Run the full unit test suite (19 tests):**

```bash
python -m unittest discover -s project/tests -v
```

3. **Run fresh GNN unlearning experiments (synthetic demo or full primary benchmark):**

```bash
python project/run_experiment.py --mode demo --out results/demo
python project/run_experiment.py --mode full --dataset cora --backbone gcn --out results/cora
```

4. **Audit your own graph unlearning method on aligned fixed-input posteriors:**

```bash
python project/evaluate_updater.py path/to/manifest.csv --rule cos_S
```

On edited `FT20` inputs, mean node MIA AUROC drops toward chance (0.50) on the requested set $S$ while remaining high on the executed set $D$:

<p align="center">
  <img src="docs/figures/reversals.png" width="98%" alt="Attack-gap reversal across substitution levels">
</p>

## 📈 Performance

Comparison of all 13 fixed-input scoring rules across 120 primary `FT20` pairs (40 requests per graph on Cora, CiteSeer, and Amazon Photo):

<p align="center">
  <img src="docs/figures/performance.png" width="98%" alt="GraphAudit Performance">
</p>

- **Primary Contrast (`Target Cosine − L1-test`, 100% substitution):** `+0.093125` (paired 95% bootstrap CI `[0.0481, 0.1271]`).
- **Calibrated Errors (out of 120):** Target Cosine reduces false accepts from `101` to `58` and false rejects from `9` to `5`.
- **Attack-Gap Reversals (100% substitution):** `120/120` (edited inputs) → `48/120` (fixed inputs) for `FT20`; `120/120` → `83/120` for `Gold3`.

## Contact

For questions or feedback, please contact: `your.email@institution.edu`

## License

This project is released under the [MIT License](LICENSE). Upstream graph datasets (Planetoid Cora/CiteSeer and Amazon Photo) remain subject to their original licenses.

## Citation

If you find GraphAudit useful in your research, please consider citing:

```bibtex
@inproceedings{graphaudit2027,
  title     = {When Do Metrics Favor Deleting the Wrong Nodes? A Request-Level Benchmark for Graph Unlearning},
  author    = {Your Name and Coauthors},
  booktitle = {Proceedings of the ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '27), Datasets and Benchmarks Track},
  year      = {2027}
}
```

## Acknowledgements

Our implementation builds upon open-source graph learning and unlearning tools:
- [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric)
- [Planetoid](https://github.com/kimiyoung/planetoid) and [GNN-Benchmark](https://github.com/shchur/gnn-benchmark)

We thank the authors of these open-source projects for their contributions! ❤
