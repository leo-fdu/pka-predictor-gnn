# GINE pKa Regression Pipeline

This project provides a graph-native PyTorch Geometric baseline for molecular pKa prediction. It converts SMILES strings into molecular graphs with explicit atom and bond features, trains a compact GINEConv regressor, evaluates MAE/RMSE/R2, and writes checkpoints, metrics, predictions, and sweep summaries under `outputs/gnn`.

The goal is a clean first baseline: GINEConv, explicit chemical edge features, reproducible training, and simple mean/sum pooling comparisons.

## Dependencies

- Python 3.10
- RDKit
- PyTorch
- PyTorch Geometric
- pandas
- numpy
- scikit-learn
- pyyaml

Example conda-style environment setup:

```bash
conda install -c conda-forge rdkit pandas numpy scikit-learn pyyaml
```

Install PyTorch and PyTorch Geometric using the commands appropriate for your CUDA/CPU setup from their official installation pages.

## Train One Model

From the project root:

```bash
python scripts/train_gine.py \
  --split random \
  --hidden_dim 128 \
  --num_layers 3 \
  --dropout 0.1 \
  --pooling mean \
  --lr 1e-3 \
  --weight_decay 1e-4 \
  --batch_size 32 \
  --epochs 300 \
  --patience 40 \
  --seed 42
```

Use `--split scaffold` to train on the scaffold split. The script automatically reads:

- `data/splits/{split}/{split}_train.csv`
- `data/splits/{split}/{split}_val.csv`
- `data/splits/{split}/{split}_test.csv`

## Evaluate A Checkpoint

```bash
python scripts/evaluate_gine.py --split random --seed 42
```

By default this loads:

```text
outputs/gnn/checkpoints/best_gine_random_seed42.pt
```

and evaluates on:

```text
data/splits/random/random_test.csv
```

You can override either path with `--checkpoint` or `--csv`.

## Run The Sweep

```bash
python scripts/sweep_gine.py --split random --seed 42
```

The default grid is:

```python
hidden_dim = [64, 128]
num_layers = [2, 3]
dropout = [0.1, 0.2]
lr = [1e-3, 3e-4]
pooling = ["mean", "sum"]
```

This gives 32 runs per split.

## Outputs

Training saves:

- Checkpoint: `outputs/gnn/checkpoints/best_gine_{split}_seed{seed}.pt`
- Metrics JSON: `outputs/gnn/results/metrics_gine_{split}_seed{seed}.json`
- Predictions CSV: `outputs/gnn/predictions/predictions_gine_{split}_seed{seed}.csv`

Sweep saves:

- Sweep table: `outputs/gnn/results/gine_sweep_{split}.csv`
- Best config: `outputs/gnn/results/best_gine_config_{split}.json`

Prediction CSV files contain:

```text
split,smiles,y_true,y_pred
```

## Node Features

Node features are defined in `src/gnn/featurizer.py`. RDKit parses each SMILES string without adding explicit hydrogens. The total hydrogen count is encoded as an atom feature.

Each atom feature vector contains:

- Atom type one-hot: `C, N, O, S, F, Cl, Br, I, P, other`
- Total degree one-hot: `0, 1, 2, 3, 4, 5, other`
- Formal charge one-hot: `-2, -1, 0, 1, 2, other`
- Hybridization one-hot: `SP, SP2, SP3, SP3D, SP3D2, other`
- Aromaticity boolean
- Total number of hydrogens one-hot: `0, 1, 2, 3, 4, other`
- Ring membership boolean

Rare elements from this dataset such as `As`, `Si`, `Se`, and `B` are grouped into `other`.

Chirality is disabled by default. If `--use_chirality` is enabled, the atom feature vector also includes:

- `CHI_UNSPECIFIED, CHI_TETRAHEDRAL_CW, CHI_TETRAHEDRAL_CCW, other`

## Edge Features

Each RDKit bond is added in both directions for PyTorch Geometric message passing. Edge attributes are duplicated for `i -> j` and `j -> i`.

Each bond feature vector contains:

- Bond type one-hot: `SINGLE, DOUBLE, TRIPLE, AROMATIC, other`
- Conjugation boolean
- Ring membership boolean

Bond stereo is disabled by default. If `--use_bond_stereo` is enabled, the bond feature vector also includes:

- `STEREONONE, STEREOANY, STEREOZ, STEREOE, other`

Single-atom molecules with no bonds are handled with empty edge tensors:

```python
edge_index.shape == [2, 0]
edge_attr.shape == [0, num_edge_features]
```

## Model

`src/gnn/model.py` implements `GINERegressor`.

The model:

- Projects raw node features with `Linear(num_node_features, hidden_dim)`
- Projects raw edge features with `Linear(num_edge_features, hidden_dim)`
- Applies configurable GINEConv layers
- Optionally applies BatchNorm1d
- Uses ReLU and dropout
- Optionally uses residual connections
- Pools graph embeddings with `mean`, `sum`, `max`, or `mean_max`
- Predicts pKa with `Linear -> ReLU -> Dropout -> Linear`

Validation MAE is monitored for early stopping and checkpoint selection.
