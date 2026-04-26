#!/usr/bin/env python
"""Evaluate a saved GINE checkpoint on a pKa CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gnn.evaluate import evaluate_checkpoint
from gnn.utils import ensure_output_dirs, split_csv_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained GINE pKa regressor.")
    parser.add_argument("--split", choices=["random", "scaffold"], default="random")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--csv", default=None, help="CSV to evaluate. Defaults to the split test CSV.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--outputs_root", default="outputs/gnn")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dirs = ensure_output_dirs(args.outputs_root)
    checkpoint = Path(
        args.checkpoint
        or output_dirs["checkpoints"] / f"best_gine_{args.split}_seed{args.seed}.pt"
    )
    csv_path = Path(args.csv or split_csv_paths(args.split)["test"])

    metrics, predictions = evaluate_checkpoint(
        checkpoint_path=checkpoint,
        csv_path=csv_path,
        batch_size=args.batch_size,
    )
    print(
        f"MAE={metrics['mae']:.4f}, RMSE={metrics['rmse']:.4f}, "
        f"R2={metrics['r2']:.4f}"
    )

    prediction_path = (
        output_dirs["predictions"]
        / f"eval_predictions_gine_{args.split}_seed{args.seed}.csv"
    )
    predictions.insert(0, "split", "eval")
    predictions[["split", "smiles", "y_true", "y_pred"]].to_csv(prediction_path, index=False)
    print(f"Saved predictions: {prediction_path}")


if __name__ == "__main__":
    main()
