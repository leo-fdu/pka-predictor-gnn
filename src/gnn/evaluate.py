"""Evaluation helpers for trained GINE pKa models."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from .dataset import MoleculePkaDataset
from .featurizer import get_num_edge_features, get_num_node_features
from .model import GINERegressor
from .utils import regression_metrics


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> pd.DataFrame:
    """Run model inference and return a dataframe of true/predicted pKa values."""
    model.eval()
    rows = []

    for batch in loader:
        batch = batch.to(device)
        predictions = model(batch).view(-1).detach().cpu().numpy()
        targets = batch.y.view(-1).detach().cpu().numpy()
        smiles_values = batch.smiles

        for smiles, y_true, y_pred in zip(smiles_values, targets, predictions):
            rows.append(
                {
                    "smiles": smiles,
                    "y_true": float(y_true),
                    "y_pred": float(y_pred),
                }
            )

    return pd.DataFrame(rows)


def evaluate_predictions(predictions: pd.DataFrame) -> dict[str, float]:
    """Compute MAE, RMSE, and R2 from a prediction dataframe."""
    return regression_metrics(predictions["y_true"].to_numpy(), predictions["y_pred"].to_numpy())


def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Predict over one loader and compute regression metrics."""
    predictions = predict(model, loader, device)
    return evaluate_predictions(predictions), predictions


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | None = None,
) -> tuple[GINERegressor, dict]:
    """Load a saved GINERegressor checkpoint."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model_config = checkpoint["model_config"]
    model = GINERegressor(
        num_node_features=checkpoint.get(
            "num_node_features",
            get_num_node_features(model_config.get("use_chirality", False)),
        ),
        num_edge_features=checkpoint.get(
            "num_edge_features",
            get_num_edge_features(model_config.get("use_bond_stereo", False)),
        ),
        hidden_dim=model_config["hidden_dim"],
        num_layers=model_config["num_layers"],
        dropout=model_config["dropout"],
        pooling=model_config["pooling"],
        use_batch_norm=model_config["use_batch_norm"],
        use_residual=model_config["use_residual"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    return model, checkpoint


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    csv_path: str | Path,
    batch_size: int = 32,
    device: torch.device | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Evaluate a checkpoint on a pKa CSV file."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model_from_checkpoint(checkpoint_path, device=device)
    model_config = checkpoint["model_config"]

    dataset = MoleculePkaDataset(
        csv_path,
        use_chirality=model_config.get("use_chirality", False),
        use_bond_stereo=model_config.get("use_bond_stereo", False),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    return evaluate_loader(model, loader, device)
