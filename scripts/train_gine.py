#!/usr/bin/env python
"""Train one GINE model for molecular pKa regression."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gnn.train import fit_gine
from gnn.utils import split_csv_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a GINE pKa regressor.")
    parser.add_argument("--split", choices=["random", "scaffold"], default="random")
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--pooling", choices=["mean", "sum", "max", "mean_max"], default="mean")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outputs_root", default="outputs/gnn")
    parser.add_argument("--no_batch_norm", action="store_true")
    parser.add_argument("--use_residual", action="store_true")
    parser.add_argument("--use_chirality", action="store_true")
    parser.add_argument("--use_bond_stereo", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = split_csv_paths(args.split)

    fit_gine(
        train_csv=paths["train"],
        val_csv=paths["val"],
        test_csv=paths["test"],
        split=args.split,
        seed=args.seed,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        pooling=args.pooling,
        use_batch_norm=not args.no_batch_norm,
        use_residual=args.use_residual,
        use_chirality=args.use_chirality,
        use_bond_stereo=args.use_bond_stereo,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        outputs_root=args.outputs_root,
    )


if __name__ == "__main__":
    main()
