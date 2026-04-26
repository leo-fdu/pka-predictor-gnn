"""GINE-based graph-level pKa regression model."""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GINEConv, global_add_pool, global_max_pool, global_mean_pool


class GINERegressor(nn.Module):
    """A compact GINEConv graph regressor with explicit edge features."""

    def __init__(
        self,
        num_node_features: int,
        num_edge_features: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
        pooling: str = "mean",
        use_batch_norm: bool = True,
        use_residual: bool = False,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if pooling not in {"mean", "sum", "max", "mean_max"}:
            raise ValueError("pooling must be one of: mean, sum, max, mean_max")

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.pooling = pooling
        self.use_batch_norm = use_batch_norm
        self.use_residual = use_residual

        self.node_encoder = nn.Linear(num_node_features, hidden_dim)
        self.edge_encoder = nn.Linear(num_edge_features, hidden_dim)

        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINEConv(mlp))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim) if use_batch_norm else nn.Identity())

        head_input_dim = hidden_dim * 2 if pooling == "mean_max" else hidden_dim
        self.regression_head = nn.Sequential(
            nn.Linear(head_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.activation = nn.ReLU()
        self.dropout_layer = nn.Dropout(dropout)

    def pool(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """Pool node embeddings into graph embeddings."""
        if self.pooling == "mean":
            return global_mean_pool(x, batch)
        if self.pooling == "sum":
            return global_add_pool(x, batch)
        if self.pooling == "max":
            return global_max_pool(x, batch)
        if self.pooling == "mean_max":
            return torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=-1)
        raise ValueError(f"Unsupported pooling mode: {self.pooling}")

    def forward(self, data) -> torch.Tensor:
        """Return graph-level predictions with shape [num_graphs, 1]."""
        x = self.node_encoder(data.x)
        edge_attr = self.edge_encoder(data.edge_attr)

        for conv, batch_norm in zip(self.convs, self.batch_norms):
            residual = x
            x = conv(x, data.edge_index, edge_attr)
            x = batch_norm(x)
            x = self.activation(x)
            x = self.dropout_layer(x)
            if self.use_residual:
                x = x + residual

        graph_embedding = self.pool(x, data.batch)
        return self.regression_head(graph_embedding)
