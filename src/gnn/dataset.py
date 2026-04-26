"""CSV-backed molecular pKa datasets for PyTorch Geometric."""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
from torch_geometric.data import Data

from .featurizer import smiles_to_data
from .utils import find_column_case_insensitive


class MoleculePkaDataset:
    """Simple list-style dataset of PyG Data objects built from a pKa CSV."""

    def __init__(
        self,
        csv_path: str | Path,
        use_chirality: bool = False,
        use_bond_stereo: bool = False,
        smiles_column: str = "smiles",
        target_column: str = "pka",
        verbose: bool = True,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.use_chirality = use_chirality
        self.use_bond_stereo = use_bond_stereo
        self.data_list: list[Data] = []
        self.skipped = 0

        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {self.csv_path}")

        df = pd.read_csv(self.csv_path)
        smiles_column = find_column_case_insensitive(df.columns, smiles_column)
        target_column = find_column_case_insensitive(df.columns, target_column)

        for row_idx, row in df.iterrows():
            smiles = row[smiles_column]
            try:
                pka = float(row[target_column])
            except (TypeError, ValueError):
                warnings.warn(
                    f"Skipping row {row_idx} in {self.csv_path}: invalid pKa value.",
                    stacklevel=2,
                )
                self.skipped += 1
                continue

            data = smiles_to_data(
                smiles=smiles,
                y=pka,
                use_chirality=use_chirality,
                use_bond_stereo=use_bond_stereo,
            )
            if data is None:
                self.skipped += 1
                continue

            self.data_list.append(data)

        if verbose:
            print(
                f"Loaded {len(self.data_list)} molecules from {self.csv_path} "
                f"(skipped {self.skipped})."
            )

    def __len__(self) -> int:
        return len(self.data_list)

    def __getitem__(self, idx: int) -> Data:
        return self.data_list[idx]

    def as_list(self) -> list[Data]:
        """Return the underlying list for PyG DataLoader compatibility."""
        return self.data_list
