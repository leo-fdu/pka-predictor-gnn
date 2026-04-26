#!/usr/bin/env python
"""Run a small GINE hyperparameter sweep."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gnn.sweep import run_sweep


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a GINE pKa hyperparameter sweep.")
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["random", "scaffold"],
        default=None,
        help="One or more data splits to sweep.",
    )
    parser.add_argument(
        "--split",
        choices=["random", "scaffold"],
        default=None,
        help="Backward-compatible alias for a single split.",
    )
    parser.add_argument("--hidden_dims", nargs="+", type=int, default=[64, 128])
    parser.add_argument("--num_layers_grid", nargs="+", type=int, default=[2, 3])
    parser.add_argument("--poolings", nargs="+", choices=["mean", "sum", "max", "mean_max"], default=["mean", "sum"])
    parser.add_argument("--dropouts", nargs="+", type=float, default=[0.1])
    parser.add_argument("--lrs", nargs="+", type=float, default=[1e-3])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--outputs_root", default="outputs/gnn")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    splits = args.splits or [args.split or "random"]
    grid = {
        "hidden_dim": args.hidden_dims,
        "num_layers": args.num_layers_grid,
        "dropout": args.dropouts,
        "lr": args.lrs,
        "pooling": args.poolings,
    }

    for split in splits:
        print(f"\nStarting GINE sweep for split: {split}")
        run_sweep(
            split=split,
            seed=args.seed,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            epochs=args.epochs,
            patience=args.patience,
            outputs_root=args.outputs_root,
            grid=grid,
        )


if __name__ == "__main__":
    main()
