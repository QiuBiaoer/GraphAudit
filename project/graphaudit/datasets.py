"""Dataset loading, split verification, and synthetic fixtures for GraphAudit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = ROOT / "data" / "splits"
BENCHMARK_CONFIG = ROOT / "project" / "benchmark.json"
PRIMARY_DATASETS = ("cora", "citeseer", "photo")


def load_config(path: Path = BENCHMARK_CONFIG) -> dict:
    """Load the benchmark configuration JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_split(dataset: str, splits_dir: Path = SPLITS_DIR) -> dict:
    """Load the fixed 80/20 train/test node partition for a primary dataset."""
    if dataset not in PRIMARY_DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}; expected one of {PRIMARY_DATASETS}")
    return json.loads((Path(splits_dir) / f"{dataset}.json").read_text(encoding="utf-8"))


def edit_edges(edge_index: np.ndarray, num_nodes: int, deleted_nodes: np.ndarray) -> np.ndarray:
    """Remove all directed arcs incident to `deleted_nodes` while preserving node IDs."""
    keep = np.ones(num_nodes, dtype=bool)
    keep[np.asarray(deleted_nodes, dtype=np.int64)] = False
    mask = keep[edge_index[0]] & keep[edge_index[1]]
    return np.ascontiguousarray(edge_index[:, mask], dtype=np.int64)


def make_synthetic_graph(num_nodes: int = 180, num_features: int = 12, num_classes: int = 3, seed: int = 0) -> Dict[str, np.ndarray]:
    """Create a small deterministic homophilic graph for fast CPU demos and unit tests."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(num_classes, dtype=np.int64), num_nodes // num_classes)
    features = rng.normal(0.0, 0.5, size=(num_nodes, num_features)).astype(np.float32)
    features[np.arange(num_nodes), labels] += 1.5

    src, dst = [], []
    for i in range(num_nodes):
        for j in range(i + 1, min(num_nodes, i + 7)):
            if labels[i] == labels[j] or rng.random() < 0.15:
                src.extend([i, j])
                dst.extend([j, i])
    edge_index = np.asarray([src, dst], dtype=np.int64)

    perm = rng.permutation(num_nodes)
    n_train = int(0.8 * num_nodes)
    train_ids = np.sort(perm[:n_train]).astype(np.int64)
    test_ids = np.sort(perm[n_train:]).astype(np.int64)
    return {
        "x": features,
        "edge_index": edge_index,
        "y": labels,
        "train_ids": train_ids,
        "test_ids": test_ids,
    }


def load_graph(dataset: str, data_dir: Path = ROOT / "data" / "raw") -> Dict[str, np.ndarray]:
    """Load Planetoid Cora/CiteSeer or Amazon Photo (largest connected component) via PyG.

    Applies the fixed 80/20 transductive split stored in `configs/splits/{dataset}.json`.
    """
    import torch
    from torch_geometric.datasets import Amazon, Planetoid
    from torch_geometric.utils import to_undirected

    split = load_split(dataset)
    data_dir = Path(data_dir)
    if dataset in ("cora", "citeseer"):
        pyg_name = "Cora" if dataset == "cora" else "CiteSeer"
        data = Planetoid(root=str(data_dir / "planetoid"), name=pyg_name)[0]
    elif dataset == "photo":
        data = Amazon(root=str(data_dir / "amazon"), name="Photo")[0]
        # Retain largest connected component (7,487 nodes)
        edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
        adj = [[] for _ in range(data.num_nodes)]
        for u, v in edge_index.t().tolist():
            adj[u].append(v)
        visited = np.zeros(data.num_nodes, dtype=bool)
        best = []
        for start in range(data.num_nodes):
            if visited[start]:
                continue
            comp, stack = [], [start]
            visited[start] = True
            while stack:
                node = stack.pop()
                comp.append(node)
                for nb in adj[node]:
                    if not visited[nb]:
                        visited[nb] = True
                        stack.append(nb)
            if len(comp) > len(best):
                best = comp
        lcc = torch.tensor(sorted(best), dtype=torch.long)
        mapping = torch.full((data.num_nodes,), -1, dtype=torch.long)
        mapping[lcc] = torch.arange(len(lcc), dtype=torch.long)
        mask = (mapping[edge_index[0]] >= 0) & (mapping[edge_index[1]] >= 0)
        data.x = data.x[lcc]
        data.y = data.y[lcc]
        data.edge_index = mapping[edge_index[:, mask]]
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    edge_index = to_undirected(data.edge_index, num_nodes=data.x.size(0)).cpu().numpy().astype(np.int64)
    features = data.x.cpu().numpy().astype(np.float32)
    labels = data.y.cpu().numpy().astype(np.int64)
    train_ids = np.asarray(split["tr"], dtype=np.int64)
    test_ids = np.asarray(split["te"], dtype=np.int64)

    if len(labels) != split["n"]:
        raise ValueError(f"Expected {split['n']} nodes for {dataset}, got {len(labels)}")
    return {
        "x": features,
        "edge_index": edge_index,
        "y": labels,
        "train_ids": train_ids,
        "test_ids": test_ids,
    }
