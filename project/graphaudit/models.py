"""GNN backbones (GCN, GraphSAGE) and unlearning updaters for GraphAudit."""

from __future__ import annotations

import copy
from typing import Dict, Optional

import numpy as np

from .datasets import edit_edges
from .protocol import Request
from .scoring import score_candidate


def match_by_class_and_degree(
    graph: Dict[str, np.ndarray], requested: np.ndarray, seed: int
) -> np.ndarray:
    """Pair each requested node with the closest unused training node of the same class in log(1+deg)."""
    n = len(graph["y"])
    deg = np.log1p(np.bincount(graph["edge_index"][0], minlength=n))
    rng = np.random.default_rng(seed)
    requested = np.asarray(requested, dtype=np.int64)
    pool = set(np.setdiff1d(graph["train_ids"], requested).tolist())

    order = requested[np.argsort(-deg[requested], kind="stable")]
    matched = []
    for node in order:
        cls = int(graph["y"][node])
        candidates = [u for u in pool if int(graph["y"][u]) == cls]
        if not candidates:
            candidates = list(pool)
        diffs = np.abs(deg[candidates] - deg[node])
        best_diff = diffs.min()
        ties = [candidates[i] for i in np.flatnonzero(np.isclose(diffs, best_diff, atol=1e-12))]
        chosen = int(rng.choice(ties))
        pool.remove(chosen)
        matched.append(chosen)
    return np.asarray(matched, dtype=np.int64)


class GNNTrainer:
    """Two-layer GCN or GraphSAGE trainer supporting FT20, Gold3, Frozen, and 2x2 interventions."""

    def __init__(
        self,
        graph: Dict[str, np.ndarray],
        backbone: str = "gcn",
        hidden_dim: int = 64,
        dropout: float = 0.5,
        device: str = "cpu",
    ):
        import torch
        from torch_geometric.nn import GCNConv, SAGEConv

        if backbone not in ("gcn", "sage"):
            raise ValueError(f"Unsupported backbone {backbone!r}; expected 'gcn' or 'sage'")
        self.torch = torch
        self.conv_cls = GCNConv if backbone == "gcn" else SAGEConv
        self.backbone = backbone
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.device = torch.device(device)

        self.graph = graph
        self.n = len(graph["y"])
        self.train_ids = np.asarray(graph["train_ids"], dtype=np.int64)
        self.test_ids = np.asarray(graph["test_ids"], dtype=np.int64)
        self.num_classes = int(graph["y"][self.train_ids].max()) + 1

        self.x = torch.as_tensor(graph["x"], dtype=torch.float32, device=self.device)
        self.edge_index = torch.as_tensor(graph["edge_index"], dtype=torch.long, device=self.device).contiguous()
        targets = np.full(self.n, -1, dtype=np.int64)
        targets[self.train_ids] = graph["y"][self.train_ids]
        self.targets = torch.as_tensor(targets, dtype=torch.long, device=self.device)

    def _build_model(self):
        torch = self.torch
        conv_cls = self.conv_cls
        in_dim, hidden_dim, out_dim, dropout = (
            self.x.shape[1],
            self.hidden_dim,
            self.num_classes,
            self.dropout,
        )

        class TwoLayerGNN(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = conv_cls(in_dim, hidden_dim)
                self.conv2 = conv_cls(hidden_dim, out_dim)

            def forward(self, x, edge_index):
                h = self.conv1(x, edge_index).relu()
                h = torch.nn.functional.dropout(h, p=dropout, training=self.training)
                return self.conv2(h, edge_index)

        return TwoLayerGNN().to(self.device)

    def edited_edge_index(self, deleted_nodes: np.ndarray):
        if len(deleted_nodes) == 0:
            return self.edge_index
        edited = edit_edges(self.graph["edge_index"], self.n, deleted_nodes)
        return self.torch.as_tensor(edited, dtype=self.torch.long, device=self.device).contiguous()

    def train(
        self,
        deleted_nodes: np.ndarray,
        seed: int,
        epochs: int,
        base_model=None,
        remove_supervision: bool = True,
        remove_edges: bool = True,
        lr: Optional[float] = None,
        weight_decay: float = 1e-6,
    ):
        """Train a model from scratch (base/Gold3/reference) or fine-tune from `base_model` (FT20)."""
        torch = self.torch
        torch.manual_seed(seed)
        model = self._build_model() if base_model is None else copy.deepcopy(base_model)
        model.train()

        deleted = np.asarray(deleted_nodes, dtype=np.int64)
        retained = np.setdiff1d(self.train_ids, deleted) if (remove_supervision and len(deleted)) else self.train_ids
        tr_idx = torch.as_tensor(retained, dtype=torch.long, device=self.device)
        y_tr = self.targets[tr_idx]
        edge_idx = self.edited_edge_index(deleted) if (remove_edges and len(deleted)) else self.edge_index

        if lr is None:
            lr = 0.005 if base_model is None else 0.0005
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            logits = model(self.x, edge_idx)[tr_idx]
            loss = torch.nn.functional.cross_entropy(logits, y_tr)
            loss.backward()
            optimizer.step()
        return model.eval()

    def predict_proba(self, model, edge_index=None) -> np.ndarray:
        """Return float64 class posteriors for all nodes."""
        torch = self.torch
        if edge_index is None:
            edge_index = self.edge_index
        with torch.no_grad():
            logits = model.eval()(self.x, edge_index).detach().cpu().numpy().astype(np.float64)
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)


def run_request_pair(
    trainer: GNNTrainer,
    request: Request,
    seed: int,
    base_epochs: int = 100,
    ft_steps: int = 20,
    levels=(0, 25, 50, 75, 100),
    include_gold3: bool = False,
) -> list[dict]:
    """Execute one request pair (base, two target retrains, and candidates across substitution levels)."""
    req_ids = np.asarray(request.requested, dtype=np.int64)
    base_model = trainer.train(np.array([], dtype=np.int64), seed=seed, epochs=base_epochs)
    ref1_model = trainer.train(req_ids, seed=seed + 1, epochs=base_epochs)
    ref2_model = trainer.train(req_ids, seed=seed + 2, epochs=base_epochs)

    base_p = trainer.predict_proba(base_model)
    ref1_p = trainer.predict_proba(ref1_model)
    ref2_p = trainer.predict_proba(ref2_model)

    rows = []
    for pct in levels:
        executed = np.asarray(request.executed(pct / 100.0), dtype=np.int64)
        edited_edges = trainer.edited_edge_index(executed)

        ft_model = trainer.train(executed, seed=seed + 3, epochs=ft_steps, base_model=base_model)
        candidates = [("FT20", ft_model)]
        if pct in (0, 100):
            candidates.append(("Frozen", base_model))
            if include_gold3:
                g3_model = trainer.train(executed, seed=seed + 4, epochs=base_epochs)
                candidates.append(("Gold3", g3_model))

        for method, model in candidates:
            for view, edges in (("fixed", trainer.edge_index), ("edited", edited_edges)):
                cand_q = trainer.predict_proba(model, edge_index=edges)
                scores = score_candidate(
                    base_p,
                    cand_q,
                    ref1_p,
                    ref2_p,
                    requested=req_ids,
                    train_ids=trainer.train_ids,
                    test_ids=trainer.test_ids,
                )
                rows.append({"method": method, "view": view, "pct": pct, **scores})
    return rows
