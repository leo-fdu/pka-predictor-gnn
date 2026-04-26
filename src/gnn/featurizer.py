"""RDKit-to-PyTorch-Geometric molecular graph featurization."""

from __future__ import annotations

import warnings

import torch
from rdkit import Chem
from rdkit.Chem import rdchem
from torch_geometric.data import Data


ATOM_TYPES = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "other"]
DEGREES = [0, 1, 2, 3, 4, 5]
FORMAL_CHARGES = [-2, -1, 0, 1, 2]
HYBRIDIZATIONS = [
    rdchem.HybridizationType.SP,
    rdchem.HybridizationType.SP2,
    rdchem.HybridizationType.SP3,
    rdchem.HybridizationType.SP3D,
    rdchem.HybridizationType.SP3D2,
]
NUM_HS = [0, 1, 2, 3, 4]
CHIRAL_TAGS = [
    rdchem.ChiralType.CHI_UNSPECIFIED,
    rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
]

BOND_TYPES = [
    rdchem.BondType.SINGLE,
    rdchem.BondType.DOUBLE,
    rdchem.BondType.TRIPLE,
    rdchem.BondType.AROMATIC,
]
BOND_STEREO_TYPES = [
    rdchem.BondStereo.STEREONONE,
    rdchem.BondStereo.STEREOANY,
    rdchem.BondStereo.STEREOZ,
    rdchem.BondStereo.STEREOE,
]


def _one_hot_with_other(value, choices: list) -> list[float]:
    """One-hot encode value against choices, appending an 'other' bucket."""
    features = [float(value == choice) for choice in choices]
    features.append(float(value not in choices))
    return features


def _one_hot_atom_type(symbol: str) -> list[float]:
    """One-hot encode atom type, grouping rare/unseen elements into 'other'."""
    mapped_symbol = symbol if symbol in ATOM_TYPES[:-1] else "other"
    return [float(mapped_symbol == atom_type) for atom_type in ATOM_TYPES]


def atom_to_feature_vector(atom, use_chirality: bool = False) -> list[float]:
    """Convert an RDKit atom into a numeric feature vector."""
    features: list[float] = []

    # Element identity, with rare elements grouped as 'other'.
    features.extend(_one_hot_atom_type(atom.GetSymbol()))

    # Local atom topology and charge.
    features.extend(_one_hot_with_other(atom.GetTotalDegree(), DEGREES))
    features.extend(_one_hot_with_other(atom.GetFormalCharge(), FORMAL_CHARGES))
    features.extend(_one_hot_with_other(atom.GetHybridization(), HYBRIDIZATIONS))

    # Simple chemical state indicators.
    features.append(float(atom.GetIsAromatic()))
    features.extend(_one_hot_with_other(atom.GetTotalNumHs(), NUM_HS))
    features.append(float(atom.IsInRing()))

    # Optional hook for stereochemistry experiments.
    if use_chirality:
        features.extend(_one_hot_with_other(atom.GetChiralTag(), CHIRAL_TAGS))

    return features


def get_num_node_features(use_chirality: bool = False) -> int:
    """Return the node feature dimension produced by atom_to_feature_vector."""
    # Use methane as a harmless reference atom to keep this tied to the encoder.
    mol = Chem.MolFromSmiles("C")
    return len(atom_to_feature_vector(mol.GetAtomWithIdx(0), use_chirality=use_chirality))


def bond_to_feature_vector(bond, use_bond_stereo: bool = False) -> list[float]:
    """Convert an RDKit bond into a numeric edge feature vector."""
    features: list[float] = []

    # Bond order/type, with unsupported bond types grouped as 'other'.
    features.extend(_one_hot_with_other(bond.GetBondType(), BOND_TYPES))

    # Bond state indicators.
    features.append(float(bond.GetIsConjugated()))
    features.append(float(bond.IsInRing()))

    # Optional hook for bond stereochemistry experiments.
    if use_bond_stereo:
        features.extend(_one_hot_with_other(bond.GetStereo(), BOND_STEREO_TYPES))

    return features


def get_num_edge_features(use_bond_stereo: bool = False) -> int:
    """Return the edge feature dimension produced by bond_to_feature_vector."""
    mol = Chem.MolFromSmiles("CC")
    return len(
        bond_to_feature_vector(
            mol.GetBondWithIdx(0),
            use_bond_stereo=use_bond_stereo,
        )
    )


def smiles_to_data(
    smiles: str,
    y: float | None = None,
    use_chirality: bool = False,
    use_bond_stereo: bool = False,
) -> Data | None:
    """Convert a SMILES string and optional pKa target into a PyG Data object."""
    if not isinstance(smiles, str) or not smiles.strip():
        warnings.warn("Skipping missing or empty SMILES.", stacklevel=2)
        return None

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        warnings.warn(f"Skipping invalid SMILES: {smiles}", stacklevel=2)
        return None

    atom_features = [
        atom_to_feature_vector(atom, use_chirality=use_chirality)
        for atom in mol.GetAtoms()
    ]
    x = torch.tensor(atom_features, dtype=torch.float)

    edge_indices: list[list[int]] = []
    edge_features: list[list[float]] = []
    for bond in mol.GetBonds():
        begin_idx = bond.GetBeginAtomIdx()
        end_idx = bond.GetEndAtomIdx()
        bond_features = bond_to_feature_vector(
            bond,
            use_bond_stereo=use_bond_stereo,
        )

        # PyG message passing expects directed edges, so add both directions.
        edge_indices.extend([[begin_idx, end_idx], [end_idx, begin_idx]])
        edge_features.extend([bond_features, bond_features])

    if edge_indices:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_features, dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty(
            (0, get_num_edge_features(use_bond_stereo=use_bond_stereo)),
            dtype=torch.float,
        )

    y_tensor = None if y is None else torch.tensor([float(y)], dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y_tensor, smiles=smiles)
