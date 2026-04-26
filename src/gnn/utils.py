"""Shared utilities for pKa GNN training and evaluation."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def set_seed(seed: int) -> None:
    """Set common random seeds for reproducible experiments."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    """Use CUDA when available, otherwise CPU."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if needed and return it as a Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_output_dirs(root: str | Path = "outputs/gnn") -> dict[str, Path]:
    """Create and return the standard output directories."""
    root = ensure_dir(root)
    return {
        "root": root,
        "checkpoints": ensure_dir(root / "checkpoints"),
        "predictions": ensure_dir(root / "predictions"),
        "results": ensure_dir(root / "results"),
        "logs": ensure_dir(root / "logs"),
    }


def _jsonable(value: Any) -> Any:
    """Convert common NumPy/PyTorch scalar values into JSON-safe Python values."""
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(data: dict[str, Any], path: str | Path) -> None:
    """Save a dictionary as pretty JSON."""
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(data), handle, indent=2)


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def find_column_case_insensitive(columns, required_name: str) -> str:
    """Find a required column regardless of CSV casing."""
    for column in columns:
        if str(column).lower() == required_name.lower():
            return column
    raise ValueError(
        f"Required column '{required_name}' not found. Available columns: "
        f"{', '.join(map(str, columns))}"
    )


def split_csv_paths(split: str) -> dict[str, Path]:
    """Return train/val/test CSV paths for a named split."""
    if split not in {"random", "scaffold"}:
        raise ValueError("split must be either 'random' or 'scaffold'")
    split_dir = Path("data") / "splits" / split
    return {
        "train": split_dir / f"{split}_train.csv",
        "val": split_dir / f"{split}_val.csv",
        "test": split_dir / f"{split}_test.csv",
    }


def regression_metrics(y_true: list[float] | np.ndarray, y_pred: list[float] | np.ndarray) -> dict[str, float]:
    """Compute standard regression metrics."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    if y_true_arr.size == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan")}

    rmse = mean_squared_error(y_true_arr, y_pred_arr) ** 0.5
    r2 = r2_score(y_true_arr, y_pred_arr) if y_true_arr.size >= 2 else float("nan")
    return {
        "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "rmse": float(rmse),
        "r2": float(r2),
    }


def prefix_metrics(metrics: dict[str, float], prefix: str) -> dict[str, float]:
    """Add a split prefix to metric names."""
    return {f"{prefix}_{key}": value for key, value in metrics.items()}
