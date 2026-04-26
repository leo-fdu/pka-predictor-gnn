"""Training loop for GINE pKa regression."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch_geometric.loader import DataLoader

from .dataset import MoleculePkaDataset
from .evaluate import evaluate_loader
from .featurizer import get_num_edge_features, get_num_node_features
from .model import GINERegressor
from .utils import ensure_dir, ensure_output_dirs, get_device, prefix_metrics, save_json, set_seed


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
) -> float:
    """Train for one epoch and return mean MSE loss."""
    model.train()
    total_loss = 0.0
    total_graphs = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        predictions = model(batch).view(-1)
        targets = batch.y.view(-1)
        loss = loss_fn(predictions, targets)
        loss.backward()
        optimizer.step()

        num_graphs = batch.num_graphs
        total_loss += float(loss.item()) * num_graphs
        total_graphs += num_graphs

    return total_loss / max(total_graphs, 1)


def make_model(
    hidden_dim: int,
    num_layers: int,
    dropout: float,
    pooling: str,
    use_batch_norm: bool,
    use_residual: bool,
    use_chirality: bool,
    use_bond_stereo: bool,
) -> GINERegressor:
    """Construct a GINERegressor from scalar config values."""
    return GINERegressor(
        num_node_features=get_num_node_features(use_chirality=use_chirality),
        num_edge_features=get_num_edge_features(use_bond_stereo=use_bond_stereo),
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        pooling=pooling,
        use_batch_norm=use_batch_norm,
        use_residual=use_residual,
    )


def _save_predictions(
    predictions_by_split: dict[str, pd.DataFrame],
    predictions_path: str | Path,
) -> None:
    """Save predictions for train/val/test splits to one CSV."""
    frames = []
    for split_name, frame in predictions_by_split.items():
        split_frame = frame.copy()
        split_frame.insert(0, "split", split_name)
        frames.append(split_frame[["split", "smiles", "y_true", "y_pred"]])

    predictions_path = Path(predictions_path)
    ensure_dir(predictions_path.parent)
    pd.concat(frames, ignore_index=True).to_csv(predictions_path, index=False)


def fit_gine(
    train_csv: str | Path,
    val_csv: str | Path,
    test_csv: str | Path,
    split: str = "random",
    seed: int = 42,
    hidden_dim: int = 128,
    num_layers: int = 3,
    dropout: float = 0.1,
    pooling: str = "mean",
    use_batch_norm: bool = True,
    use_residual: bool = False,
    use_chirality: bool = False,
    use_bond_stereo: bool = False,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 32,
    epochs: int = 300,
    patience: int = 40,
    outputs_root: str | Path = "outputs/gnn",
    checkpoint_path: str | Path | None = None,
    metrics_path: str | Path | None = None,
    predictions_path: str | Path | None = None,
    save_predictions: bool = True,
    verbose: bool = True,
) -> dict:
    """Train a GINE model, save the best checkpoint, and evaluate on test data."""
    set_seed(seed)
    output_dirs = ensure_output_dirs(outputs_root)
    checkpoint_path = Path(checkpoint_path or output_dirs["checkpoints"] / f"best_gine_{split}_seed{seed}.pt")
    metrics_path = Path(metrics_path or output_dirs["results"] / f"metrics_gine_{split}_seed{seed}.json")
    predictions_path = Path(
        predictions_path or output_dirs["predictions"] / f"predictions_gine_{split}_seed{seed}.csv"
    )

    device = get_device()
    if verbose:
        print(f"Using device: {device}")

    train_dataset = MoleculePkaDataset(train_csv, use_chirality, use_bond_stereo, verbose=verbose)
    val_dataset = MoleculePkaDataset(val_csv, use_chirality, use_bond_stereo, verbose=verbose)
    test_dataset = MoleculePkaDataset(test_csv, use_chirality, use_bond_stereo, verbose=verbose)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = make_model(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        pooling=pooling,
        use_batch_norm=use_batch_norm,
        use_residual=use_residual,
        use_chirality=use_chirality,
        use_bond_stereo=use_bond_stereo,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    model_config = {
        "model_type": "GINE",
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout,
        "pooling": pooling,
        "use_batch_norm": use_batch_norm,
        "use_residual": use_residual,
        "use_chirality": use_chirality,
        "use_bond_stereo": use_bond_stereo,
    }
    training_config = {
        "seed": seed,
        "batch_size": batch_size,
        "epochs": epochs,
        "patience": patience,
        "lr": lr,
        "weight_decay": weight_decay,
        "optimizer": "AdamW",
        "loss": "MSELoss",
        "monitor": "val_mae",
    }

    best_val_mae = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_metrics, _ = evaluate_loader(model, val_loader, device)
        val_mae = val_metrics["mae"]

        improved = val_mae < best_val_mae
        if improved:
            best_val_mae = val_mae
            best_epoch = epoch
            epochs_without_improvement = 0
            ensure_dir(checkpoint_path.parent)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "model_config": model_config,
                    "training_config": training_config,
                    "num_node_features": get_num_node_features(use_chirality),
                    "num_edge_features": get_num_edge_features(use_bond_stereo),
                    "val_metrics": val_metrics,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        if verbose and (epoch == 1 or improved or epoch % 10 == 0):
            print(
                f"Epoch {epoch:03d} | train_mse={train_loss:.4f} | "
                f"val_mae={val_metrics['mae']:.4f} | val_rmse={val_metrics['rmse']:.4f} | "
                f"val_r2={val_metrics['r2']:.4f}"
            )

        if epochs_without_improvement >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
            break

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    train_metrics, train_predictions = evaluate_loader(model, train_loader, device)
    val_metrics, val_predictions = evaluate_loader(model, val_loader, device)
    test_metrics, test_predictions = evaluate_loader(model, test_loader, device)

    all_metrics = {
        "split": split,
        "seed": seed,
        "best_epoch": best_epoch,
        "checkpoint_path": str(checkpoint_path),
        **prefix_metrics(train_metrics, "train"),
        **prefix_metrics(val_metrics, "val"),
        **prefix_metrics(test_metrics, "test"),
        "model": model_config,
        "training": training_config,
    }

    save_json(all_metrics, metrics_path)
    if save_predictions:
        _save_predictions(
            {
                "train": train_predictions,
                "val": val_predictions,
                "test": test_predictions,
            },
            predictions_path,
        )

    if verbose:
        print(f"Best epoch: {best_epoch}")
        print(
            f"Test metrics: MAE={test_metrics['mae']:.4f}, "
            f"RMSE={test_metrics['rmse']:.4f}, R2={test_metrics['r2']:.4f}"
        )
        print(f"Saved checkpoint: {checkpoint_path}")
        print(f"Saved metrics: {metrics_path}")
        if save_predictions:
            print(f"Saved predictions: {predictions_path}")

    return all_metrics
