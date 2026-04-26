"""Small grid search runner for the GINE pKa model."""

from __future__ import annotations

import multiprocessing
import os
from itertools import product
from pathlib import Path

import pandas as pd

from .utils import ensure_output_dirs, save_json, split_csv_paths


DEFAULT_GRID = {
    "hidden_dim": [64, 128],
    "num_layers": [2, 3],
    "dropout": [0.1, 0.2],
    "lr": [1e-3, 3e-4],
    "pooling": ["mean", "sum"],
}


def iter_grid(grid: dict) -> list[dict]:
    """Expand a parameter grid into a list of run dictionaries."""
    keys = list(grid.keys())
    return [dict(zip(keys, values)) for values in product(*(grid[key] for key in keys))]


def run_one_experiment(args: dict) -> dict:
    """Run one hyperparameter configuration in an isolated worker process."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    from .train import fit_gine

    run_idx = args["run_idx"]
    total_runs = args["total_runs"]
    params = args["params"]
    paths = args["paths"]
    split = args["split"]
    seed = args["seed"]
    weight_decay = args["weight_decay"]
    batch_size = args["batch_size"]
    epochs = args["epochs"]
    patience = args["patience"]
    outputs_root = args["outputs_root"]
    checkpoint_path = args["checkpoint_path"]
    metrics_path = args["metrics_path"]

    print(f"\nSweep run {run_idx}/{total_runs}: {params}")
    metrics = fit_gine(
        train_csv=paths["train"],
        val_csv=paths["val"],
        test_csv=paths["test"],
        split=split,
        seed=seed,
        hidden_dim=params["hidden_dim"],
        num_layers=params["num_layers"],
        dropout=params["dropout"],
        pooling=params["pooling"],
        lr=params["lr"],
        weight_decay=weight_decay,
        batch_size=batch_size,
        epochs=epochs,
        patience=patience,
        outputs_root=outputs_root,
        checkpoint_path=checkpoint_path,
        metrics_path=metrics_path,
        save_predictions=False,
        verbose=True,
    )

    return {
        "split": split,
        "seed": seed,
        "hidden_dim": params["hidden_dim"],
        "num_layers": params["num_layers"],
        "dropout": params["dropout"],
        "lr": params["lr"],
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "pooling": params["pooling"],
        "best_epoch": metrics["best_epoch"],
        "val_mae": metrics["val_mae"],
        "val_rmse": metrics["val_rmse"],
        "val_r2": metrics["val_r2"],
        "test_mae": metrics["test_mae"],
        "test_rmse": metrics["test_rmse"],
        "test_r2": metrics["test_r2"],
        "checkpoint_path": metrics["checkpoint_path"],
    }


def run_sweep(
    split: str = "random",
    seed: int = 42,
    weight_decay: float = 1e-4,
    batch_size: int = 32,
    epochs: int = 300,
    patience: int = 40,
    outputs_root: str | Path = "outputs/gnn",
    grid: dict | None = None,
) -> pd.DataFrame:
    """Run the default GINE hyperparameter sweep for one split."""
    multiprocessing.set_start_method("spawn", force=True)

    output_dirs = ensure_output_dirs(outputs_root)
    paths = split_csv_paths(split)
    grid = grid or DEFAULT_GRID

    runs = iter_grid(grid)
    experiment_args = []
    for run_idx, params in enumerate(runs, start=1):
        run_name = (
            f"gine_{split}_seed{seed}_run{run_idx:03d}_"
            f"hd{params['hidden_dim']}_layers{params['num_layers']}_"
            f"drop{params['dropout']}_lr{params['lr']}_pool{params['pooling']}"
        )
        checkpoint_path = output_dirs["checkpoints"] / f"best_{run_name}.pt"
        metrics_path = output_dirs["results"] / f"metrics_{run_name}.json"
        experiment_args.append(
            {
                "run_idx": run_idx,
                "total_runs": len(runs),
                "params": params,
                "paths": paths,
                "split": split,
                "seed": seed,
                "weight_decay": weight_decay,
                "batch_size": batch_size,
                "epochs": epochs,
                "patience": patience,
                "outputs_root": outputs_root,
                "checkpoint_path": checkpoint_path,
                "metrics_path": metrics_path,
            }
        )

    num_workers = max(1, multiprocessing.cpu_count() // 2)
    print(f"Running {len(experiment_args)} sweep jobs with {num_workers} worker processes.")
    with multiprocessing.Pool(processes=num_workers, maxtasksperchild=1) as pool:
        rows = pool.map(run_one_experiment, experiment_args)

    results = pd.DataFrame(rows).sort_values("val_mae", ascending=True)
    sweep_path = output_dirs["results"] / f"gine_sweep_{split}.csv"
    best_config_path = output_dirs["results"] / f"best_gine_config_{split}.json"
    results.to_csv(sweep_path, index=False)
    save_json(results.iloc[0].to_dict(), best_config_path)

    print(f"\nSaved sweep results: {sweep_path}")
    print(f"Saved best config: {best_config_path}")
    return results
