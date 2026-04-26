"""Analyze element distribution in the pKa dataset.

Run from the repository root with:

    python analyze_elements.py
"""

from collections import Counter
import os
from pathlib import Path
import tempfile

import pandas as pd
from rdkit import Chem


DATA_PATH = Path("data/cleaned_pka_dataset.csv")
OUTPUT_PATH = Path("data/element_distribution.csv")
PLOT_PATH = Path("data/element_distribution.png")


def find_column_case_insensitive(df: pd.DataFrame, target_name: str) -> str:
    """Return the actual column name matching target_name, ignoring case."""
    for column in df.columns:
        if column.lower() == target_name.lower():
            return column
    raise ValueError(
        f"Required column '{target_name}' not found. Available columns: "
        f"{', '.join(df.columns)}"
    )


def load_smiles(csv_path: Path) -> pd.Series:
    """Load the dataset and return its SMILES column."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    smiles_column = find_column_case_insensitive(df, "smiles")
    return df[smiles_column]


def analyze_element_distribution(smiles_values: pd.Series) -> tuple[Counter, Counter, int]:
    """Count atom-level and molecule-level element frequencies.

    Returns:
        atom_counts: Total count of atoms for each element across valid molecules.
        molecule_counts: Count of valid molecules containing each element.
        invalid_count: Number of missing or invalid SMILES strings skipped.
    """
    atom_counts: Counter[str] = Counter()
    molecule_counts: Counter[str] = Counter()
    invalid_count = 0

    for smiles in smiles_values:
        # Skip missing/non-string values safely.
        if not isinstance(smiles, str) or not smiles.strip():
            invalid_count += 1
            continue

        # Parse SMILES into an RDKit molecule. Invalid strings return None.
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            invalid_count += 1
            continue

        # Count every atom symbol in the molecule.
        atom_symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
        atom_counts.update(atom_symbols)

        # Count each element at most once per molecule.
        molecule_counts.update(set(atom_symbols))

    return atom_counts, molecule_counts, invalid_count


def save_results(atom_counts: Counter, molecule_counts: Counter, output_path: Path) -> pd.DataFrame:
    """Save combined atom and molecule counts to a CSV file."""
    elements = sorted(
        set(atom_counts) | set(molecule_counts),
        key=lambda element: (-atom_counts[element], element),
    )

    result_df = pd.DataFrame(
        {
            "element": elements,
            "atom_count": [atom_counts[element] for element in elements],
            "molecule_count": [molecule_counts[element] for element in elements],
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False)
    return result_df


def plot_element_counts(result_df: pd.DataFrame, plot_path: Path) -> None:
    """Plot a simple bar chart of atom-level element frequencies if matplotlib exists."""
    # Keep matplotlib robust in restricted environments where the home cache is unwritable.
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping bar chart.")
        return

    if result_df.empty:
        print("No valid element counts to plot.")
        return

    plt.figure(figsize=(10, 6))
    plt.bar(result_df["element"], result_df["atom_count"])
    plt.xlabel("Element")
    plt.ylabel("Atom count")
    plt.title("Element Frequency in pKa Dataset")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"Saved bar chart to: {plot_path}")


def print_summary(
    atom_counts: Counter,
    molecule_counts: Counter,
    total_molecules: int,
    invalid_count: int,
    output_path: Path,
) -> None:
    """Print sorted distributions and a short top-10 summary."""
    valid_count = total_molecules - invalid_count

    print("\nDataset summary")
    print(f"Total rows / molecules: {total_molecules}")
    print(f"Valid molecules: {valid_count}")
    print(f"Invalid or missing SMILES: {invalid_count}")

    print("\nElement atom counts, descending:")
    for element, count in atom_counts.most_common():
        print(f"{element}: {count}")

    print("\nMolecule-level element counts, descending:")
    for element, count in molecule_counts.most_common():
        print(f"{element}: {count}")

    print("\nTop 10 most common elements by atom count:")
    for element, count in atom_counts.most_common(10):
        mol_count = molecule_counts[element]
        print(f"{element}: {count} atoms across {mol_count} molecules")

    rare_elements = sorted(
        (element for element, count in molecule_counts.items() if count < 5),
        key=lambda element: (molecule_counts[element], element),
    )
    if rare_elements:
        rare_summary = ", ".join(
            f"{element} ({molecule_counts[element]} molecules)" for element in rare_elements
        )
        print(f"\nRare elements appearing in fewer than 5 molecules: {rare_summary}")
    else:
        print("\nNo elements appear in fewer than 5 molecules.")

    print(f"\nSaved CSV results to: {output_path}")


def main() -> None:
    """Load the dataset, analyze element counts, save outputs, and print a summary."""
    smiles_values = load_smiles(DATA_PATH)
    atom_counts, molecule_counts, invalid_count = analyze_element_distribution(smiles_values)
    result_df = save_results(atom_counts, molecule_counts, OUTPUT_PATH)

    print_summary(
        atom_counts=atom_counts,
        molecule_counts=molecule_counts,
        total_molecules=len(smiles_values),
        invalid_count=invalid_count,
        output_path=OUTPUT_PATH,
    )
    plot_element_counts(result_df, PLOT_PATH)


if __name__ == "__main__":
    main()
