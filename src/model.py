"""
GraphSAGE-style fraud detection model.

Implemented with plain PyTorch tensor ops (scatter-mean neighbor
aggregation via index_add_) instead of torch_geometric. This is a
deliberate simplification: torch_geometric + torch-scatter/torch-sparse
wheels are notoriously version-locked to a specific torch build and are
a common source of Windows install failures (the same category of
problem you hit with faiss-cpu/OpenMP). This implementation has zero
extra dependencies beyond torch itself, at the cost of being less
optimized for very large graphs -- fine for a portfolio-scale project.

If you outgrow this later, the architecture maps directly onto
torch_geometric's SAGEConv, so swapping it in is a drop-in change.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def scatter_mean(src: torch.Tensor, index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Average rows of `src` grouped by `index` into `num_nodes` buckets.
    src: [num_edges, dim], index: [num_edges] (destination node per edge)."""
    dim = src.size(1)
    out = torch.zeros(num_nodes, dim, device=src.device, dtype=src.dtype)
    count = torch.zeros(num_nodes, 1, device=src.device, dtype=src.dtype)

    out.index_add_(0, index, src)
    count.index_add_(0, index, torch.ones(src.size(0), 1, device=src.device, dtype=src.dtype))
    count = count.clamp(min=1.0)
    return out / count


class SAGEConv(nn.Module):
    """One GraphSAGE 'mean' aggregator layer:
    h_v = ReLU( W_self * x_v + W_neigh * mean(x_u for u in N(v)) )
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # edge_index: [2, num_edges] = (source, destination)
        num_nodes = x.size(0)
        if edge_index.numel() == 0:
            neigh_agg = torch.zeros_like(x) @ self.lin_neigh.weight.T  # zeros, correct shape
        else:
            src, dst = edge_index[0], edge_index[1]
            neigh_agg = scatter_mean(x[src], dst, num_nodes)
            neigh_agg = self.lin_neigh(neigh_agg)

        out = self.lin_self(x) + neigh_agg
        return out


class FraudGNN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.conv1 = SAGEConv(input_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.dropout = dropout
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, edge_index)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        h = self.conv2(h, edge_index)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        out = self.classifier(h)
        return out

    def embed(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Return hidden-layer node embeddings (pre-classifier) -- used by explain.py."""
        h = self.conv1(x, edge_index)
        h = F.relu(h)
        h = self.conv2(h, edge_index)
        h = F.relu(h)
        return h
